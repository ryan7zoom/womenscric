"""Export precomputed, lightweight Men's Cricket prediction tables to `docs/men/data.json`.

Runs in seconds using only stdlib + numpy + scipy, powering the zero-backend
GitHub Pages Men's Cricket Predictor (`docs/men/index.html`) — defaulting to
the live Australian Big Bash League (BBL).
"""

from __future__ import annotations

import json
import math
import sys
import zipfile
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import t as student_t

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from mcm.config import (  # noqa: E402
    ALL_T20_FEEDS,
    COMP_META,
    EXPORT_ORDER,
    TOP12_MEN_TEAMS,
    canon_team,
    canon_venue,
)
from mcm.moneyline import MenMatch, build_men_moneylines, load_men_matches  # noqa: E402

RAW_MEN = ROOT_DIR / "data" / "raw_men"
OUT_PATH = ROOT_DIR / "docs" / "men" / "data.json"


def _ou_log_loss(y: np.ndarray, p: np.ndarray) -> float:
    pc = np.clip(p, 1e-4, 1.0 - 1e-4)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def _compute_ou_and_totals(
    rows: list[MenMatch],
    today_dt: datetime,
    hl: float = 180.0,
    l2: float = 12.0,
    l2_ven: float = 15.0,
    scale: float = 1.0,
    df: int = 5,
) -> tuple[dict[str, Any], float, dict[str, float], dict[str, float], dict[str, float]]:
    """Run causal 60/40 walk-forward Joint time-decayed Ridge + Student-t calibration."""
    ordered = sorted([r for r in rows if r.is_clean_1st], key=lambda x: (x.date_str, x.match_id))
    teams = sorted({r.team_a for r in ordered} | {r.team_b for r in ordered})
    venues = sorted({r.venue for r in ordered if r.venue})
    ti = {t: k for k, t in enumerate(teams)}
    vi = {v: k for k, v in enumerate(venues)}
    nt, nv = len(teams), len(venues)
    p_dim = 2 * nt + nv

    def _fit_ridge(hist: list[MenMatch], ref_dt: datetime) -> tuple[float, np.ndarray]:
        ws = np.array([0.5 ** (max(0, (ref_dt - h.dt).days) / hl) for h in hist], dtype=float)
        hy = np.array([h.runs_1st for h in hist], dtype=float)
        lg = float(np.sum(ws * hy) / max(np.sum(ws), 1e-6))
        X = np.zeros((len(hist), p_dim), dtype=float)
        for j, h in enumerate(hist):
            bt = h.bat_first
            bo = h.team_b if bt == h.team_a else h.team_a
            if bt in ti and bo in ti:
                X[j, ti[bt]] = 1.0
                X[j, nt + ti[bo]] = 1.0
            if h.venue and h.venue in vi:
                X[j, 2 * nt + vi[h.venue]] = 1.0
        sw = np.sqrt(ws)
        Xw = X * sw[:, None]
        yw = (hy - lg) * sw
        reg = np.full(p_dim, l2, dtype=float)
        reg[2 * nt:] = l2_ven
        beta = np.linalg.solve(Xw.T @ Xw + np.diag(reg), Xw.T @ yw)
        return lg, beta

    split = max(25, int(round(0.60 * len(ordered))))
    ys: list[float] = []
    preds: list[float] = []
    lines: list[float] = []
    for i in range(split, len(ordered)):
        r = ordered[i]
        lg, beta = _fit_ridge(ordered[:i], r.dt)
        bt = r.bat_first
        bo = r.team_b if bt == r.team_a else r.team_a
        pr = lg + (beta[ti[bt]] if bt in ti else 0.0) + (beta[nt + ti[bo]] if bo in ti else 0.0)
        if r.venue and r.venue in vi:
            pr += beta[2 * nt + vi[r.venue]]
        ys.append(r.runs_1st * scale)
        preds.append(float(pr) * scale)
        lines.append(lg * scale)

    y_arr = np.array(ys, dtype=float)
    p_arr = np.array(preds, dtype=float)
    l_arr = np.array(lines, dtype=float)
    resids = y_arr - p_arr
    sig = float(np.std(resids)) if len(resids) > 1 else 25.0 * scale
    mae = float(np.mean(np.abs(resids))) if len(resids) else 0.0
    rmse = float(np.sqrt(np.mean(resids ** 2))) if len(resids) else 0.0

    y_over = (y_arr > l_arr).astype(float)
    erf_vec = np.vectorize(math.erf)
    p_norm = 0.5 * (1.0 + erf_vec((p_arr - l_arr) / max(sig * math.sqrt(2.0), 1.0)))
    ll_norm = _ou_log_loss(y_over, p_norm) if len(y_over) else 0.6931
    t_scale = sig * math.sqrt((df - 2.0) / df)
    p_t = student_t.cdf((p_arr - l_arr) / max(t_scale, 1.0), df=df)
    ll_t = _ou_log_loss(y_over, p_t) if len(y_over) else 0.6931

    full_lg, full_beta = _fit_ridge(ordered, today_dt)
    ridge_bat = {t: round(float(full_beta[ti[t]]) * scale, 2) for t in teams}
    ridge_bowl = {t: round(float(full_beta[nt + ti[t]]) * scale, 2) for t in teams}
    ridge_ven = {v: round(float(full_beta[2 * nt + vi[v]]) * scale, 2) for v in venues}

    ou_payload = {
        "df": int(df),
        "sigma": round(sig, 2),
        "t_scale": round(t_scale, 2),
        "ridge_mae": round(mae, 2),
        "ridge_rmse": round(rmse, 2),
        "normal_ll": round(ll_norm, 4),
        "student_t_ll": round(ll_t, 4),
        "test_n": int(len(y_arr)),
        "model": f"Joint Ridge + Student-t (df={df})",
    }
    return ou_payload, round(full_lg * scale, 2), ridge_bat, ridge_bowl, ridge_ven


def _build_squads_and_ratings(
    all_rows: list[MenMatch],
    today_dt: datetime,
    is_odi: bool,
    hl_days: float = 240.0,
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Compute time-decayed cross-league player batting/bowling run deltas + latest 18-player squads."""
    prior = 240.0 if is_odi else 120.0
    scale_balls = 300.0 if is_odi else 120.0
    qw_map = {c: w for c, _, w in ALL_T20_FEEDS}

    bat_r: dict[str, float] = defaultdict(float)
    bat_b: dict[str, float] = defaultdict(float)
    bowl_r: dict[str, float] = defaultdict(float)
    bowl_b: dict[str, float] = defaultdict(float)
    raw_bb: dict[str, int] = defaultdict(int)
    raw_ob: dict[str, int] = defaultdict(int)
    p_last: dict[str, datetime] = {}
    team_hist: dict[tuple[str, str], list[tuple[str, list[str]]]] = defaultdict(list)
    lg_br = lg_bb = lg_or = lg_ob = 0.0
    lg_last: datetime | None = None

    def _dec(prev: datetime | None, now: datetime) -> float:
        if prev is None:
            return 1.0
        d = max(0, (now - prev).days)
        return 0.5 ** (d / hl_days) if d > 0 else 1.0

    src = [r for r in all_rows if (r.comp_id == "m_odi") == is_odi]
    for r in src:
        if r.comp_id in EXPORT_ORDER:
            if r.players_a:
                team_hist[(r.comp_id, r.team_a)].append((r.date_str, r.players_a))
            if r.players_b:
                team_hist[(r.comp_id, r.team_b)].append((r.date_str, r.players_b))
        if r.is_dls or is_odi:
            continue
        qw = qw_map.get(r.comp_id, 0.75)
        lf = _dec(lg_last, r.dt)
        for p, (runs, balls) in r.bat_stats.items():
            f = _dec(p_last.get(p), r.dt)
            bat_r[p] = bat_r[p] * f + qw * runs
            bat_b[p] = bat_b[p] * f + qw * balls
            bowl_r[p] *= f
            bowl_b[p] *= f
            raw_bb[p] += balls
            p_last[p] = r.dt
            lg_br = lg_br * lf + qw * runs
            lg_bb = lg_bb * lf + qw * balls
            lf = 1.0
        for p, (runs, balls, _w) in r.bowl_stats.items():
            f = _dec(p_last.get(p), r.dt)
            if p not in r.bat_stats:
                bat_r[p] *= f
                bat_b[p] *= f
                bowl_r[p] = bowl_r[p] * f + qw * runs
                bowl_b[p] = bowl_b[p] * f + qw * balls
            else:
                bowl_r[p] += qw * runs
                bowl_b[p] += qw * balls
            raw_ob[p] += balls
            p_last[p] = r.dt
            lg_or = lg_or * lf + qw * runs
            lg_ob = lg_ob * lf + qw * balls
            lf = 1.0
        lg_last = r.dt

    avg_b = lg_br / max(lg_bb, 1.0) if lg_bb > 0 else 1.30
    avg_o = lg_or / max(lg_ob, 1.0) if lg_ob > 0 else 1.30

    out: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(dict)
    for (comp_id, team), entries in team_hist.items():
        entries.sort(key=lambda x: x[0])
        last_xi = set(entries[-1][1])
        seen: list[str] = []
        seen_set: set[str] = set()
        for _, ps in reversed(entries[-6:]):
            for p in ps:
                if p not in seen_set:
                    seen.append(p)
                    seen_set.add(p)
                if len(seen) >= 18:
                    break
            if len(seen) >= 18:
                break
        items: list[dict[str, Any]] = []
        for p in seen:
            f = _dec(p_last.get(p), today_dt)
            br, bb = bat_r[p] * f, bat_b[p] * f
            or_, ob = bowl_r[p] * f, bowl_b[p] * f
            ok_bat = raw_bb[p] >= 20
            ok_bowl = raw_ob[p] >= 20
            bat_d = ((br + prior * avg_b) / (bb + prior) - avg_b) * scale_balls if ok_bat else 0.0
            bowl_d = ((or_ + prior * avg_o) / (ob + prior) - avg_o) * scale_balls if ok_bowl else 0.0
            items.append({
                "name": p,
                "last_xi": p in last_xi,
                "bat_d": round(bat_d, 1),
                "bowl_d": round(bowl_d, 1),
                "bat_b": int(raw_bb[p]),
                "bowl_b": int(raw_ob[p]),
                "neutral": not (ok_bat or ok_bowl),
            })
        items.sort(key=lambda x: (0 if x["last_xi"] else 1, x["name"]))
        out[comp_id][team] = items
    return out


def _build_match_history(
    comp_teams: dict[str, list[str]],
    today_dt: datetime,
    h2h_days: int = 730,
) -> tuple[dict[str, dict[str, list[dict[str, Any]]]], dict[str, dict[str, list[dict[str, Any]]]]]:
    """Extract per-team last 5 matches and recent (<=2y) head-to-head per exported competition."""
    cutoff_iso = (today_dt - timedelta(days=h2h_days)).strftime("%Y-%m-%d")
    feed_map = {c: z for c, z, _ in ALL_T20_FEEDS}
    feed_map["m_odi"] = "m_odi.zip"

    last5_by_comp: dict[str, dict[str, list[dict[str, Any]]]] = {}
    h2h_by_comp: dict[str, dict[str, list[dict[str, Any]]]] = {}

    for comp_id in EXPORT_ORDER:
        zp = RAW_MEN / feed_map[comp_id]
        allowed = set(comp_teams.get(comp_id, []))
        if not zp.exists() or not allowed:
            continue
        matches: list[dict[str, Any]] = []
        with zipfile.ZipFile(zp, "r") as zf:
            for name in sorted(zf.namelist()):
                if not name.endswith(".json"):
                    continue
                d = json.load(zf.open(name))
                info = d.get("info") or {}
                dates = info.get("dates") or []
                ts = info.get("teams") or []
                inns = d.get("innings") or []
                if not dates or len(ts) != 2 or not inns:
                    continue
                ta, tb = canon_team(str(ts[0])), canon_team(str(ts[1]))
                if ta not in allowed or tb not in allowed:
                    continue
                out = info.get("outcome") or {}
                win = canon_team(str(out.get("winner") or "")) if out.get("winner") else ""
                res = str(out.get("result") or "")
                if not win and res not in ("tie", "no result"):
                    continue

                def _sc(inn: dict[str, Any]) -> str:
                    r = w = 0
                    for ov in inn.get("overs", []):
                        for dl in ov.get("deliveries", []):
                            r += int((dl.get("runs") or {}).get("total", 0))
                            w += len(dl.get("wickets") or [])
                    return f"{r}/{w}"

                t1 = canon_team(str(inns[0].get("team") or ta))
                t2 = canon_team(str(inns[1].get("team"))) if len(inns) >= 2 else (tb if t1 == ta else ta)
                v_raw = str(info.get("venue") or "")
                v = canon_venue(v_raw) if comp_id in ("m_bbl", "m_ipl") else v_raw
                entry: dict[str, Any] = {
                    "date": str(dates[0]),
                    "t1": t1,
                    "s1": _sc(inns[0]),
                    "t2": t2,
                    "s2": _sc(inns[1]) if len(inns) >= 2 else "",
                    "win": win if win else ("tie" if res == "tie" else "nr"),
                    "venue": v,
                }
                if out.get("method"):
                    entry["dls"] = True
                matches.append(entry)

        matches.sort(key=lambda m: m["date"], reverse=True)
        t_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
        h_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for m in matches:
            t1, t2 = m["t1"], m["t2"]
            if len(t_map[t1]) < 5:
                t_map[t1].append(m)
            if len(t_map[t2]) < 5:
                t_map[t2].append(m)
            if m["date"] >= cutoff_iso:
                k = f"{min(t1, t2)}||{max(t1, t2)}"
                if len(h_map[k]) < 5:
                    h_map[k].append(m)
        last5_by_comp[comp_id] = dict(t_map)
        h2h_by_comp[comp_id] = dict(h_map)

    return last5_by_comp, h2h_by_comp


def main() -> None:
    today_dt = datetime.now(timezone.utc).replace(tzinfo=None)
    print("Loading all 14 men's Cricsheet feeds...")
    all_rows = load_men_matches(RAW_MEN, include_odi=True)
    print(f"Loaded {len(all_rows)} decisive men's matches.")

    competitions: dict[str, Any] = {}
    comp_teams: dict[str, list[str]] = {}

    for cid in EXPORT_ORDER:
        meta = COMP_META[cid]
        scale = float(meta["scale"])
        if cid in ("m_t20i", "m_odi"):
            rows = [r for r in all_rows if r.comp_id == cid and r.is_top12_pair]
            teams = sorted(TOP12_MEN_TEAMS)
        else:
            rows = [r for r in all_rows if r.comp_id == cid]
            # Keep active teams (recent matches in last 3 years or >= 25 total games for legacy IPL teams)
            cutoff_yr = (today_dt - timedelta(days=1100)).strftime("%Y-%m-%d")
            recent_teams = {r.team_a for r in rows if r.date_str >= cutoff_yr} | {r.team_b for r in rows if r.date_str >= cutoff_yr}
            teams = sorted(recent_teams) if recent_teams else sorted({r.team_a for r in rows} | {r.team_b for r in rows})
        comp_teams[cid] = teams

        hl = 240.0 if cid == "m_odi" else 180.0
        l2 = 10.0 if cid in ("m_t20i", "m_odi") else 12.0
        l2_ven = 18.0 if cid in ("m_t20i", "m_odi") else 15.0
        ou_payload, base_avg, r_bat, r_bowl, r_ven = _compute_ou_and_totals(
            rows, today_dt, hl=hl, l2=l2, l2_ven=l2_ven, scale=scale, df=5
        )

        # Build fast, accurate Joint-Ridge 1st-innings matchup table
        matchups: dict[str, dict[str, float]] = {}
        for bt in teams:
            for bo in teams:
                if bt == bo:
                    continue
                ba = r_bat.get(bt, 0.0)
                bwa = r_bowl.get(bo, 0.0)
                matchups[f"{bt}||{bo}"] = {
                    "pred": round(base_avg + ba + bwa, 1),
                    "rpo_adj": round(ba, 1),
                    "elo_adj": round(bwa, 1),
                    "extra_adj": 0.0,
                }

        # Venue counts, Ridge adjustments, and post-toss chasing win rate
        ven_cnt: dict[str, int] = defaultdict(int)
        ven_chase_w: dict[str, int] = defaultdict(int)
        for r in rows:
            if r.venue:
                ven_cnt[r.venue] += 1
                winner = r.team_a if r.winner_is_a == 1 else r.team_b
                if r.bat_first and winner != r.bat_first:
                    ven_chase_w[r.venue] += 1

        venues = []
        for v, cnt in sorted(ven_cnt.items(), key=lambda kv: (-kv[1], kv[0])):
            if cnt < 2:
                continue
            venues.append({
                "name": v,
                "matches": cnt,
                "adj": round(r_ven.get(v, 0.0), 1),
                "chase_pct": round(100.0 * ven_chase_w[v] / cnt, 1),
            })

        clean_rows = [r for r in rows if r.is_clean_1st]
        team_stats = []
        for t in teams:
            bt_s = [r.runs_1st * scale for r in clean_rows if r.bat_first == t][-15:]
            bo_s = [r.runs_1st * scale for r in clean_rows if (r.team_a == t or r.team_b == t) and r.bat_first != t][-15:]
            ba = r_bat.get(t, 0.0)
            bwa = r_bowl.get(t, 0.0)
            team_stats.append({
                "team": t,
                "elo": round(1500.0 + (ba - bwa) * 10.0, 1),
                "avg_bat": round(float(np.mean(bt_s)), 1) if bt_s else round(base_avg, 1),
                "avg_concede": round(float(np.mean(bo_s)), 1) if bo_s else round(base_avg, 1),
                "bat_adj": round(ba, 1),
                "bowl_adj": round(bwa, 1),
                "matches": len([r for r in rows if r.team_a == t or r.team_b == t]),
            })
        team_stats.sort(key=lambda x: -x["elo"])

        recent_matches = [
            {
                "date": r.date_str,
                "bat": r.bat_first,
                "bowl": r.team_b if r.bat_first == r.team_a else r.team_a,
                "venue": r.venue,
                "runs": int(round(r.runs_1st * scale)),
                "wkts": int(r.wkts_1st),
            }
            for r in reversed(clean_rows[-12:])
        ]

        # Overall recent 60-game average for era context
        era_60 = round(float(np.mean([r.runs_1st * scale for r in clean_rows[-60:]])), 1) if clean_rows else round(base_avg, 1)
        competitions[cid] = {
            "id": cid,
            "label": meta["label"],
            "full_label": meta["full_label"],
            "category": meta["category"],
            "base_avg": round(base_avg, 1),
            "era_60": era_60,
            "clean_matches": len(clean_rows),
            "mae": ou_payload["ridge_mae"],
            "test_n": ou_payload["test_n"],
            "note": meta["note"],
            "teams": teams,
            "venues": venues[:80],
            "matchups": matchups,
            "team_stats": team_stats,
            "ou": ou_payload,
            "recent_matches": recent_matches,
            "xi_alpha": 0.60 if cid == "m_odi" else (0.35 if cid in ("m_t20i", "m_bbl", "m_ipl") else 0.25),
        }
        print(f"  {cid:14s}: {len(clean_rows):4d} clean | base={base_avg:5.1f} | era60={era_60:5.1f} | MAE={ou_payload['ridge_mae']:4.1f} | O/U t5={ou_payload['student_t_ll']:.4f} (norm={ou_payload['normal_ll']:.4f})")

    print("Building time-decayed 13-league squads & match histories...")
    t20_squads = _build_squads_and_ratings(all_rows, today_dt, is_odi=False, hl_days=240.0)
    odi_squads = _build_squads_and_ratings(all_rows, today_dt, is_odi=True, hl_days=365.0)
    last5_by_comp, h2h_by_comp = _build_match_history(comp_teams, today_dt, h2h_days=730)

    print("Building strictly causal Men's Moneylines...")
    ml_payloads, player_net_imp = build_men_moneylines(all_rows, comp_teams, today_dt)
    for cid in EXPORT_ORDER:
        comp = competitions[cid]
        src = odi_squads if cid == "m_odi" else t20_squads
        comp["squads"] = {t: src.get(cid, {}).get(t, []) for t in comp["teams"]}
        comp["team_last5"] = last5_by_comp.get(cid, {})
        comp["h2h"] = h2h_by_comp.get(cid, {})
        if cid in ml_payloads:
            ml = ml_payloads[cid]
            comp["moneyline"] = ml
            m = ml["metrics"]
            print(f"  ML {cid:13s}: LL={m['log_loss']:.4f} (vs Elo24 {m['elo24_log_loss']:.4f})  AUC={m['auc']:.4f}  Acc={m['acc']:4.1f}%  p_coin={m['p_vs_coin']:.4f}  p_e24={m['p_vs_elo24']:.4f}")
        if cid != "m_odi":
            for t, plist in comp["squads"].items():
                for p in plist:
                    p["net_imp"] = round(float(player_net_imp.get(p["name"], 0.0)), 2)

    payload = {
        "generated_at": today_dt.strftime("%Y-%m-%d %H:%M UTC"),
        "order": EXPORT_ORDER,
        "competitions": competitions,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"\nWrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB, {len(competitions)} competitions)")


if __name__ == "__main__":
    main()
