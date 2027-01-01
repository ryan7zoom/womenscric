"""Export precomputed, lightweight prediction tables to `docs/data.json` for GitHub Pages.

Allows `docs/index.html` to compute instant 1st-innings totals for Women's T20I,
ODI, and all active Women's T20 franchise/domestic leagues strictly in the browser
with zero backend server required.

Automatically runs in `.github/workflows/refresh_data.yml` after every Cricsheet sync.
"""

from __future__ import annotations

import csv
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
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from experiments.check_overs_and_t20i_rate import _rpo_and_overs_detail  # noqa: E402
from experiments.elo_bowling_venue_check import _causal_features, _load_match_winners  # noqa: E402
from experiments.fix_intercept_era_backtest import _apply_causal_era_anchor  # noqa: E402
from experiments.odi_t20i_regime_tests import _compute_causal_team_rates  # noqa: E402
from experiments.rigorous_benchmark import RichMatch1st, _load_all_feeds, _parse_date  # noqa: E402
from experiments.serious_untested_checks import _two_step_train_wreck  # noqa: E402
from wcm.config import load_config  # noqa: E402
from wcm.features.team_scope import TeamScopeConfig  # noqa: E402
from wcm.modeling.moneyline import build_all_moneylines  # noqa: E402

OUT_PATH = ROOT_DIR / "docs" / "data.json"

LEAGUE_META: dict[str, dict[str, Any]] = {
    "w_super_smash": {
        "label": "Super Smash (NZ)",
        "full_label": "Women's Super Smash (NZ)",
        "category": "league",
        "mae": 19.4,
        "test_n": 56,
        "note": "6 NZ domestic teams with tight parity — even easier to read than internationals.",
        "scale": 1.0,
    },
    "wbbl": {
        "label": "WBBL (AUS)",
        "full_label": "Women's Big Bash League (AUS)",
        "category": "league",
        "mae": 21.9,
        "test_n": 100,
        "note": "Strong franchise league with 8 balanced teams.",
        "scale": 1.0,
    },
    "wpl": {
        "label": "WPL (IND)",
        "full_label": "Women's Premier League (IND)",
        "category": "league",
        "mae": 24.9,
        "test_n": 29,
        "note": "High-scoring, smaller sample — scores have trended higher recently.",
        "scale": 1.0,
    },
    "w_hundred": {
        "label": "The Hundred (ENG)",
        "full_label": "The Hundred (Women, 100 balls)",
        "category": "league",
        "mae": 18.9,
        "test_n": 60,
        "note": "100-ball format — predictions are shown in native 100-ball runs.",
        "scale": 100.0 / 120.0,
    },
    "w_t20_blast": {
        "label": "T20 Blast (ENG)",
        "full_label": "Women's T20 Blast (ENG)",
        "category": "league",
        "mae": 21.3,
        "test_n": 34,
        "note": "England's current top domestic T20 league (replaced Charlotte Edwards Cup).",
        "scale": 1.0,
    },
    "wcpl": {
        "label": "WCPL (WI)",
        "full_label": "Women's Caribbean Premier League (WI)",
        "category": "league",
        "mae": 17.0,
        "test_n": 10,
        "note": "Compact sample size — treat ballpark range cautiously.",
        "scale": 1.0,
    },
}


def _make_dummy(match_format: str, date_str: str, venue: str, bat: str, bowl: str) -> RichMatch1st:
    return RichMatch1st(
        match_id=f"web_{match_format}_{date_str}_{bat}_{bowl}",
        match_date=date_str,
        match_format=match_format,
        source_id="w_t20i" if match_format == "t20" else "w_odi",
        base_weight=1.0,
        is_international=True,
        is_top10_pair=True,
        batting_team=bat,
        bowling_team=bowl,
        venue=venue,
        city=None,
        toss_winner=bat,
        toss_decision="bat",
        chose_to_bat=1,
        scheduled_overs=20.0 if match_format == "t20" else 50.0,
        outcome_method=None,
        total_runs=0,
        norm_total_runs=0.0,
        wickets_lost=0,
        legal_balls=120 if match_format == "t20" else 300,
        run_rate=0.0,
        pp_runs=0,
        mid_runs=0,
        dth_runs=0,
        pp_wkts=0,
        mid_wkts=0,
        dth_wkts=0,
        is_shortened_or_dls=False,
        is_outlier=False,
        is_clean_full=True,
        shorten_reason="",
        innings_count=0,
        has_missing_meta=False,
        players_1st_inn=[],
    )


def _compute_elos(rows: list[RichMatch1st], winners_map: dict[str, str]) -> dict[str, float]:
    elo: dict[str, float] = defaultdict(lambda: 1500.0)
    for r in sorted(rows, key=lambda x: (x.match_date, x.match_id)):
        win = winners_map.get(r.match_id)
        if win in (r.batting_team, r.bowling_team):
            ra, rb = elo[r.batting_team], elo[r.bowling_team]
            pa = 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))
            ya = 1.0 if win == r.batting_team else 0.0
            elo[r.batting_team] = ra + 24.0 * (ya - pa)
            elo[r.bowling_team] = rb + 24.0 * ((1.0 - ya) - (1.0 - pa))
    return {k: round(v, 1) for k, v in elo.items()}


def _recent_matches_payload(rows: list[RichMatch1st], scale: float = 1.0, limit: int = 12) -> list[dict[str, Any]]:
    out = []
    for r in reversed(rows[-limit:]):
        out.append({
            "date": r.match_date,
            "bat": r.batting_team,
            "bowl": r.bowling_team,
            "venue": r.venue,
            "runs": int(round(r.norm_total_runs * scale)),
            "wkts": int(r.wickets_lost),
        })
    return out


def _ou_log_loss(y: np.ndarray, p: np.ndarray) -> float:
    pc = np.clip(p, 1e-4, 1.0 - 1e-4)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def _compute_ou_calibration(
    rows: list[RichMatch1st],
    today_dt: datetime,
    hl: float = 180.0,
    l2: float = 10.0,
    l2_ven: float = 18.0,
    scale: float = 1.0,
    df: int = 5,
) -> tuple[dict[str, Any], float, dict[str, float], dict[str, float], dict[str, float]]:
    """Run causal 60/40 walk-forward Joint Ridge & fit Student-t O/U calibration.

    Returns (ou_payload, ridge_base, ridge_bat, ridge_bowl, ridge_ven).
    """
    ordered = sorted(rows, key=lambda x: (x.match_date, x.match_id))
    teams = sorted({r.batting_team for r in ordered} | {r.bowling_team for r in ordered})
    venues = sorted({r.venue for r in ordered if r.venue})
    ti = {t: k for k, t in enumerate(teams)}
    vi = {v: k for k, v in enumerate(venues)}
    nt, nv = len(teams), len(venues)
    p_dim = 2 * nt + nv

    def _fit_ridge(hist: list[RichMatch1st], ref_dt: datetime) -> tuple[float, np.ndarray]:
        ws = np.array(
            [0.5 ** (max(0, (ref_dt - (_parse_date(h.match_date) or ref_dt)).days) / hl) for h in hist],
            dtype=float,
        )
        hy = np.array([h.norm_total_runs for h in hist], dtype=float)
        lg = float(np.sum(ws * hy) / max(np.sum(ws), 1e-6))
        X = np.zeros((len(hist), p_dim), dtype=float)
        for j, h in enumerate(hist):
            X[j, ti[h.batting_team]] = 1.0
            X[j, nt + ti[h.bowling_team]] = 1.0
            if h.venue and h.venue in vi:
                X[j, 2 * nt + vi[h.venue]] = 1.0
        sw = np.sqrt(ws)
        Xw = X * sw[:, None]
        yw = (hy - lg) * sw
        reg = np.full(p_dim, l2, dtype=float)
        reg[2 * nt:] = l2_ven
        beta = np.linalg.solve(Xw.T @ Xw + np.diag(reg), Xw.T @ yw)
        return lg, beta

    split = max(20, int(round(0.60 * len(ordered))))
    ys: list[float] = []
    preds: list[float] = []
    lines: list[float] = []
    for i in range(split, len(ordered)):
        r = ordered[i]
        now_dt = _parse_date(r.match_date) or today_dt
        lg, beta = _fit_ridge(ordered[:i], now_dt)
        pr = lg + beta[ti[r.batting_team]] + beta[nt + ti[r.bowling_team]]
        if r.venue and r.venue in vi:
            pr += beta[2 * nt + vi[r.venue]]
        ys.append(r.norm_total_runs * scale)
        preds.append(float(pr) * scale)
        lines.append(lg * scale)

    y_arr = np.array(ys, dtype=float)
    p_arr = np.array(preds, dtype=float)
    l_arr = np.array(lines, dtype=float)
    resids = y_arr - p_arr
    sig = float(np.std(resids)) if len(resids) > 1 else 25.0 * scale
    mae_ridge = float(np.mean(np.abs(resids))) if len(resids) else 0.0
    rmse_ridge = float(np.sqrt(np.mean(resids ** 2))) if len(resids) else 0.0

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
        "ridge_mae": round(mae_ridge, 2),
        "ridge_rmse": round(rmse_ridge, 2),
        "normal_ll": round(ll_norm, 4),
        "student_t_ll": round(ll_t, 4),
        "test_n": int(len(y_arr)),
        "model": f"Joint Ridge + Student-t (df={df})",
    }
    return ou_payload, round(full_lg * scale, 2), ridge_bat, ridge_bowl, ridge_ven


def _build_international(all_rows: list[RichMatch1st], cfg: Any, fmt_key: str, today_dt: datetime) -> dict[str, Any]:
    fmt = "t20" if fmt_key == "t20i" else "odi"
    today_iso = today_dt.strftime("%Y-%m-%d")
    intl_rows = sorted(
        [r for r in all_rows if r.match_format == fmt and r.is_clean_full and r.is_international and r.is_top10_pair],
        key=lambda x: (x.match_date, x.match_id),
    )
    winners_map = _load_match_winners(cfg, fmt)
    elos = _compute_elos(intl_rows, winners_map)
    teams = sorted(set(cfg.settings.get("project", {}).get("top_teams", [])))

    recent_365 = [
        r.norm_total_runs
        for r in intl_rows
        if (_parse_date(r.match_date) or today_dt) >= today_dt - timedelta(days=365)
    ]
    era_avg_365 = float(np.mean(recent_365)) if recent_365 else float(np.mean([r.norm_total_runs for r in intl_rows[-40:]]))
    era_avg_60 = float(np.mean([r.norm_total_runs for r in intl_rows[-60:]]))
    pullback_w = 0.90 if fmt == "t20" else 0.85

    holdout_n = 120 if fmt == "t20" else 100
    hist_test = intl_rows[-holdout_n:]
    hist_train = intl_rows[:-holdout_n] if len(intl_rows) > holdout_n + 40 else intl_rows
    h_rpo_raw, _, _ = _rpo_and_overs_detail(hist_train, hist_test, fmt)
    h_rpo_ref_m = float(np.mean(_rpo_and_overs_detail(hist_train, hist_train[-40:], fmt)[0]))
    h_rpo_era, _ = _apply_causal_era_anchor(hist_train, hist_test, h_rpo_raw, h_rpo_ref_m, fmt, bias_window=30, shrink=0.70)
    last30_resids = [float(r.norm_total_runs - p) for r, p in zip(hist_test[-30:], h_rpo_era[-30:])]
    bias_clip = (-12.0, 18.0) if fmt == "t20" else (-20.0, 30.0)
    bias_offset = max(bias_clip[0], min(bias_clip[1], 0.70 * float(np.mean(last30_resids))))
    up_rpo_ref_m = float(np.mean(_rpo_and_overs_detail(intl_rows, intl_rows[-40:], fmt)[0]))

    # Precompute exact matchup baseline (unknown venue) for all 10x9 pairs
    pair_dummies = [_make_dummy(fmt, today_iso, "__UNKNOWN_VENUE__", b, bo) for b in teams for bo in teams if b != bo]
    rp_arr, _, _ = _rpo_and_overs_detail(intl_rows, pair_dummies, fmt)
    cd_arr, tg_arr, _ = _compute_causal_team_rates(intl_rows, pair_dummies, fmt)
    if fmt == "odi":
        elo_gap, brpo_d, bwpo_d, _ = _causal_features(intl_rows, pair_dummies, winners_map, "odi")

    matchups: dict[str, dict[str, float]] = {}
    for i, d in enumerate(pair_dummies):
        bat_elo = elos.get(d.batting_team, 1500.0)
        bowl_elo = elos.get(d.bowling_team, 1500.0)
        if fmt == "t20":
            damper = float(np.clip(-65.0 * max(float(cd_arr[i]), 0.0), -10.0, 0.0))
            elo_adj = float(np.clip(0.04 * (bat_elo - bowl_elo), -18.0, 18.0))
            rpo_delta = float(rp_arr[i]) - up_rpo_ref_m
            raw_pred = era_avg_365 + rpo_delta + bias_offset + damper + elo_adj
            final_pred = pullback_w * raw_pred + (1.0 - pullback_w) * era_avg_60
            matchups[f"{d.batting_team}||{d.bowling_team}"] = {
                "pred": round(final_pred, 1),
                "rpo_adj": round(rpo_delta + bias_offset, 1),
                "elo_adj": round(elo_adj, 1),
                "extra_adj": round(damper, 1),
            }
        else:
            base_era = era_avg_365 + (float(rp_arr[i]) - up_rpo_ref_m) + bias_offset
            tw_arr, _ = _two_step_train_wreck(np.array([base_era]), np.array([cd_arr[i]]), np.array([tg_arr[i]]), [d], np.array([era_avg_365]), "odi")
            odi_ref = float(tw_arr[0])
            p_elo = odi_ref + float(np.clip(0.12 * elo_gap[i], -32.0, 32.0))
            p_bowl = odi_ref + float(np.clip(10.0 * brpo_d[i] - 60.0 * bwpo_d[i], -30.0, 30.0))
            raw_pred = odi_ref + 0.5 * (p_elo - odi_ref) + 0.5 * (p_bowl - odi_ref)
            final_pred = pullback_w * raw_pred + (1.0 - pullback_w) * era_avg_60
            matchups[f"{d.batting_team}||{d.bowling_team}"] = {
                "pred": round(final_pred, 1),
                "rpo_adj": round(float(rp_arr[i]) - up_rpo_ref_m + bias_offset, 1),
                "elo_adj": round(0.5 * (p_elo - odi_ref), 1),
                "extra_adj": round(0.5 * (p_bowl - odi_ref) + (odi_ref - base_era), 1),
            }

    # Venue adjustments (shrunk residual vs era average, exact for ODI / informational for T20I)
    ven_counts: dict[str, int] = defaultdict(int)
    ven_resids: dict[str, list[float]] = defaultdict(list)
    for r in intl_rows:
        if r.venue:
            ven_counts[r.venue] += 1
            ven_resids[r.venue].append(r.norm_total_runs - era_avg_365)

    venues: list[dict[str, Any]] = []
    for v, cnt in sorted(ven_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if cnt < 2:
            continue
        raw_v = sum(ven_resids[v]) / (len(ven_resids[v]) + 6.0)
        if fmt == "odi":
            # Matches 0.5x * 0.35x shrunk venue adjustment scaled by pullback
            adj = round(pullback_w * 0.5 * 0.35 * raw_v, 1)
        else:
            # Validated T20I shrunk venue adjustment (improves MAE, RMSE & bias)
            adj = round(pullback_w * 0.35 * raw_v, 1)
        venues.append({"name": v, "matches": cnt, "adj": adj})

    # Team summary cards
    team_stats = []
    for t in teams:
        bt_scores = [r.norm_total_runs for r in intl_rows if r.batting_team == t][-20:]
        bo_scores = [r.norm_total_runs for r in intl_rows if r.bowling_team == t][-20:]
        team_stats.append({
            "team": t,
            "elo": elos.get(t, 1500.0),
            "avg_bat": round(float(np.mean(bt_scores)), 1) if bt_scores else round(era_avg_365, 1),
            "avg_concede": round(float(np.mean(bo_scores)), 1) if bo_scores else round(era_avg_365, 1),
            "matches": len([r for r in intl_rows if r.batting_team == t or r.bowling_team == t]),
        })
    team_stats.sort(key=lambda x: -x["elo"])

    ou_payload, _, _, _, _ = _compute_ou_calibration(
        intl_rows,
        today_dt,
        hl=180.0 if fmt == "t20" else 240.0,
        l2=10.0,
        l2_ven=18.0,
        scale=1.0,
        df=5,
    )

    return {
        "id": fmt_key,
        "label": "T20I (Top 10)" if fmt == "t20" else "ODI (Top 10)",
        "full_label": "Women's T20 Internationals" if fmt == "t20" else "Women's One-Day Internationals",
        "category": "international",
        "base_avg": round(era_avg_365, 1),
        "era_60": round(era_avg_60, 1),
        "clean_matches": len(intl_rows),
        "mae": 23.8 if fmt == "t20" else 43.6,
        "test_n": holdout_n,
        "note": (
            "Top-10 women's international teams — calibrated on the last 120 clean games."
            if fmt == "t20"
            else "50-over internationals (top 10) — calibrated on the last 100 clean games."
        ),
        "teams": teams,
        "venues": venues[:80],
        "matchups": matchups,
        "team_stats": team_stats,
        "ou": ou_payload,
        "recent_matches": _recent_matches_payload(intl_rows, 1.0, 12),
    }


def _build_league(all_rows: list[RichMatch1st], sid: str, today_dt: datetime) -> dict[str, Any]:
    meta = LEAGUE_META[sid]
    scale = float(meta["scale"])
    rows = sorted(
        [r for r in all_rows if r.match_format == "t20" and r.is_clean_full and r.source_id == sid],
        key=lambda x: (x.match_date, x.match_id),
    )
    half_life = 180.0
    prior = 8.0
    rw = 0.35

    ws = np.array(
        [0.5 ** (max(0, (today_dt - (_parse_date(r.match_date) or today_dt)).days) / half_life) for r in rows],
        dtype=float,
    )
    ys = np.array([r.norm_total_runs for r in rows], dtype=float)
    league_avg = float(np.sum(ws * ys) / max(np.sum(ws), 1e-6))

    bat_res: dict[str, list[tuple[float, float]]] = defaultdict(list)
    bowl_res: dict[str, list[tuple[float, float]]] = defaultdict(list)
    ven_res: dict[str, list[tuple[float, float]]] = defaultdict(list)
    ven_cnt: dict[str, int] = defaultdict(int)
    for r, w in zip(rows, ws):
        res = r.norm_total_runs - league_avg
        bat_res[r.batting_team].append((res, float(w)))
        bowl_res[r.bowling_team].append((res, float(w)))
        if r.venue:
            ven_res[r.venue].append((res, float(w)))
            ven_cnt[r.venue] += 1

    def shrunk(pairs: list[tuple[float, float]]) -> float:
        if not pairs:
            return 0.0
        return sum(v * w for v, w in pairs) / (sum(w for _, w in pairs) + prior)

    teams = sorted({r.batting_team for r in rows} | {r.bowling_team for r in rows})
    team_bat_adj = {t: round(rw * shrunk(bat_res[t]) * scale, 1) for t in teams}
    team_bowl_adj = {t: round(rw * shrunk(bowl_res[t]) * scale, 1) for t in teams}

    matchups: dict[str, dict[str, float]] = {}
    for bt in teams:
        for bo in teams:
            if bt == bo:
                continue
            ba = rw * shrunk(bat_res[bt]) * scale
            bwa = rw * shrunk(bowl_res[bo]) * scale
            pred = league_avg * scale + ba + bwa
            matchups[f"{bt}||{bo}"] = {
                "pred": round(pred, 1),
                "rpo_adj": round(ba, 1),
                "elo_adj": round(bwa, 1),
                "extra_adj": 0.0,
            }

    venues = [
        {"name": v, "matches": cnt, "adj": round(rw * shrunk(ven_res[v]) * scale, 1)}
        for v, cnt in sorted(ven_cnt.items(), key=lambda kv: (-kv[1], kv[0]))
    ]

    team_stats = []
    for t in teams:
        bt_scores = [r.norm_total_runs * scale for r in rows if r.batting_team == t][-15:]
        bo_scores = [r.norm_total_runs * scale for r in rows if r.bowling_team == t][-15:]
        net = team_bat_adj[t] - team_bowl_adj[t]
        team_stats.append({
            "team": t,
            "elo": round(1500.0 + net * 12.0, 1),
            "avg_bat": round(float(np.mean(bt_scores)), 1) if bt_scores else round(league_avg * scale, 1),
            "avg_concede": round(float(np.mean(bo_scores)), 1) if bo_scores else round(league_avg * scale, 1),
            "bat_adj": team_bat_adj[t],
            "bowl_adj": team_bowl_adj[t],
            "matches": len([r for r in rows if r.batting_team == t or r.bowling_team == t]),
        })
    team_stats.sort(key=lambda x: -x["elo"])

    ou_payload, _, _, _, _ = _compute_ou_calibration(
        rows,
        today_dt,
        hl=180.0,
        l2=12.0,
        l2_ven=15.0,
        scale=scale,
        df=5,
    )

    return {
        "id": sid,
        "label": meta["label"],
        "full_label": meta["full_label"],
        "category": "league",
        "base_avg": round(league_avg * scale, 1),
        "era_60": round(league_avg * scale, 1),
        "clean_matches": len(rows),
        "mae": meta["mae"],
        "test_n": meta["test_n"],
        "note": meta["note"],
        "teams": teams,
        "venues": venues,
        "matchups": matchups,
        "team_stats": team_stats,
        "ou": ou_payload,
        "recent_matches": _recent_matches_payload(rows, scale, 12),
    }


def _load_player_styles(cfg: Any) -> dict[str, str]:
    spin_styles = {"OB", "SLA", "LB", "LWS", "LS", "RS"}
    pace_styles = {"RF", "RMF", "RM", "LF", "LMF", "LM"}
    meta_p = cfg.resolve_path("players_meta_csv")
    out: dict[str, str] = {}
    if not meta_p.exists():
        return out
    lines = [ln for ln in meta_p.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    for row in csv.DictReader(lines):
        nm = (row.get("player_name") or "").strip().lower()
        st = (row.get("bowling_style") or "").strip()
        if not nm:
            continue
        if st in spin_styles:
            out[nm] = "spin"
        elif st in pace_styles:
            out[nm] = "pace"
    return out


def _build_squads_and_ratings(
    raw_dir: Path,
    zips: list[str],
    is_odi: bool,
    styles: dict[str, str],
) -> tuple[dict[str, dict[str, list[dict[str, Any]]]]]:
    """Compute cross-league shrunk ball-by-ball player ratings and latest 18-player squads.

    Low-sample or debut players (< 20 balls) are explicitly marked neutral (0.0 delta)
    so they never skew predictions.
    """
    prior = 240.0 if is_odi else 120.0
    scale_balls = 300.0 if is_odi else 120.0

    pl_bat: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    pl_bowl: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    lg_br = lg_bb = lg_or = lg_ob = 0.0
    # (comp_id, team) -> list of (date, players_list)
    team_hist: dict[tuple[str, str], list[tuple[str, list[str]]]] = defaultdict(list)

    for zn in zips:
        zp = raw_dir / zn
        if not zp.exists():
            continue
        sid = zp.stem
        comp_id = "t20i" if sid == "w_t20i" else ("odi" if sid == "w_odi" else sid)
        with zipfile.ZipFile(zp, "r") as zf:
            for name in sorted(zf.namelist()):
                if not name.endswith(".json"):
                    continue
                d = json.load(zf.open(name))
                info = d.get("info", {})
                dates = info.get("dates", [])
                teams = info.get("teams", [])
                inns = d.get("innings", [])
                pm = info.get("players", {})
                if not dates or len(teams) != 2 or not inns:
                    continue
                d_str = str(dates[0])
                for t in teams:
                    ps = list(pm.get(t, []))
                    if ps:
                        team_hist[(comp_id, str(t))].append((d_str, ps))

                if (info.get("outcome") or {}).get("method") or len(inns) < 2:
                    continue
                for ov in inns[0].get("overs", []):
                    for dl in ov.get("deliveries", []):
                        rs = dl.get("runs", {})
                        tot = int(rs.get("total", 0))
                        br = int(rs.get("batter", 0))
                        ext = dl.get("extras", {})
                        iw = "wides" in ext
                        inb = "noballs" in ext
                        il = not (iw or inb)
                        b = dl.get("batter")
                        bo = dl.get("bowler")
                        if b:
                            pl_bat[b][0] += br
                            lg_br += br
                            if not iw:
                                pl_bat[b][1] += 1
                                lg_bb += 1
                        if bo:
                            r_con = tot - int(ext.get("byes", 0)) - int(ext.get("legbyes", 0))
                            pl_bowl[bo][0] += r_con
                            lg_or += r_con
                            if il:
                                pl_bowl[bo][1] += 1
                                lg_ob += 1

    avg_b = lg_br / max(lg_bb, 1.0)
    avg_o = lg_or / max(lg_ob, 1.0)

    squads_by_comp: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(dict)
    for (comp_id, team), entries in team_hist.items():
        entries.sort(key=lambda x: x[0])
        last_xi = set(entries[-1][1])
        seen: list[str] = []
        seen_set: set[str] = set()
        # Walk backwards through last 6 matches to build ~15-18 player recent squad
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
            br, bb = pl_bat[p]
            or_, ob = pl_bowl[p]
            is_bat_ok = bb >= 20
            is_bowl_ok = ob >= 20
            bat_d = ((br + prior * avg_b) / (bb + prior) - avg_b) * scale_balls if is_bat_ok else 0.0
            bowl_d = ((or_ + prior * avg_o) / (ob + prior) - avg_o) * scale_balls if is_bowl_ok else 0.0
            items.append({
                "name": p,
                "last_xi": p in last_xi,
                "bat_d": round(bat_d, 1),
                "bowl_d": round(bowl_d, 1),
                "bat_b": int(bb),
                "bowl_b": int(ob),
                "neutral": not (is_bat_ok or is_bowl_ok),
                "style": styles.get(p.lower(), ""),
            })
        # Sort so last XI players appear first
        items.sort(key=lambda x: (0 if x["last_xi"] else 1, x["name"]))
        squads_by_comp[comp_id][team] = items

    return (squads_by_comp,)


def _innings_score_str(inn: dict[str, Any]) -> str:
    runs = 0
    wkts = 0
    for ov in inn.get("overs", []):
        for dl in ov.get("deliveries", []):
            runs += int((dl.get("runs") or {}).get("total", 0))
            wkts += len(dl.get("wickets") or [])
    return f"{runs}/{wkts}"


def _build_match_history(
    raw_dir: Path,
    zips: list[str],
    comp_teams: dict[str, list[str]],
    today_dt: datetime,
    h2h_days: int = 730,
) -> tuple[dict[str, dict[str, list[dict[str, Any]]]], dict[str, dict[str, list[dict[str, Any]]]]]:
    """Extract per-team last 5 matches and recent (<=2y) head-to-head games per competition."""
    cutoff_iso = (today_dt - timedelta(days=h2h_days)).strftime("%Y-%m-%d")
    by_comp_matches: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for zn in zips:
        zp = raw_dir / zn
        if not zp.exists():
            continue
        sid = zp.stem
        comp_id = "t20i" if sid == "w_t20i" else ("odi" if sid == "w_odi" else sid)
        allowed = set(comp_teams.get(comp_id, []))
        if not allowed:
            continue
        with zipfile.ZipFile(zp, "r") as zf:
            for name in sorted(zf.namelist()):
                if not name.endswith(".json"):
                    continue
                d = json.load(zf.open(name))
                info = d.get("info", {})
                dates = info.get("dates", [])
                teams = info.get("teams", [])
                inns = d.get("innings", [])
                if not dates or len(teams) != 2 or not inns:
                    continue
                t_a, t_b = str(teams[0]), str(teams[1])
                if t_a not in allowed or t_b not in allowed:
                    continue
                d_str = str(dates[0])
                outcome = info.get("outcome") or {}
                winner = str(outcome.get("winner") or "")
                result_code = str(outcome.get("result") or "")
                if not winner and result_code not in ("tie", "no result"):
                    continue
                t1 = str(inns[0].get("team") or t_a)
                s1 = _innings_score_str(inns[0])
                t2 = str(inns[1].get("team")) if len(inns) >= 2 else (t_b if t1 == t_a else t_a)
                s2 = _innings_score_str(inns[1]) if len(inns) >= 2 else ""
                is_dls = bool(outcome.get("method"))
                entry: dict[str, Any] = {
                    "date": d_str,
                    "t1": t1,
                    "s1": s1,
                    "t2": t2,
                    "s2": s2,
                    "win": winner if winner else ("tie" if result_code == "tie" else "nr"),
                    "venue": str(info.get("venue") or ""),
                }
                if is_dls:
                    entry["dls"] = True
                by_comp_matches[comp_id].append(entry)

    last5_by_comp: dict[str, dict[str, list[dict[str, Any]]]] = {}
    h2h_by_comp: dict[str, dict[str, list[dict[str, Any]]]] = {}

    for comp_id, matches in by_comp_matches.items():
        # Most recent first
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
    cfg = load_config()
    scope = TeamScopeConfig.from_config(cfg)
    all_rows, _ = _load_all_feeds(cfg, scope)
    today_dt = datetime.now(timezone.utc).replace(tzinfo=None)
    raw_dir = cfg.resolve_path("raw_dir")
    styles = _load_player_styles(cfg)

    t20_zips = ["w_t20i.zip", "wbbl.zip", "wpl.zip", "w_hundred.zip", "w_super_smash.zip", "w_t20_blast.zip", "wcpl.zip"]
    (t20_squads,) = _build_squads_and_ratings(raw_dir, t20_zips, is_odi=False, styles=styles)
    (odi_squads,) = _build_squads_and_ratings(raw_dir, ["w_odi.zip"], is_odi=True, styles=styles)

    competitions: dict[str, Any] = {
        "t20i": _build_international(all_rows, cfg, "t20i", today_dt),
        "odi": _build_international(all_rows, cfg, "odi", today_dt),
    }
    for sid in LEAGUE_META:
        competitions[sid] = _build_league(all_rows, sid, today_dt)

    # Attach recent squads, cross-league ratings, and validated XI weights
    alpha_map = {
        "t20i": 0.50,
        "odi": 0.60,
        "w_super_smash": 0.25,
        "wbbl": 0.25,
        "wpl": 0.25,
        "w_hundred": 0.25,
        "w_t20_blast": 0.25,
        "wcpl": 0.25,
    }
    for cid, comp in competitions.items():
        comp["xi_alpha"] = alpha_map.get(cid, 0.25)
        src = odi_squads if cid == "odi" else t20_squads
        comp["squads"] = {t: src.get(cid, {}).get(t, []) for t in comp["teams"]}

    # Build strictly causal, toss-free Moneyline predictions across all 8 competitions
    comp_teams = {cid: comp["teams"] for cid, comp in competitions.items()}
    all_zips = t20_zips + ["w_odi.zip"]
    last5_by_comp, h2h_by_comp = _build_match_history(raw_dir, all_zips, comp_teams, today_dt, h2h_days=730)
    for cid, comp in competitions.items():
        comp["team_last5"] = last5_by_comp.get(cid, {})
        comp["h2h"] = h2h_by_comp.get(cid, {})

    ml_payloads, player_net_imp = build_all_moneylines(raw_dir, comp_teams, today_dt)
    for cid, comp in competitions.items():
        if cid in ml_payloads:
            comp["moneyline"] = ml_payloads[cid]
        if cid != "odi":
            for t, plist in comp["squads"].items():
                for p in plist:
                    p["net_imp"] = round(float(player_net_imp.get(p["name"], 0.0)), 2)

    payload = {
        "generated_at": today_dt.strftime("%Y-%m-%d %H:%M UTC"),
        "order": ["t20i", "odi", "w_super_smash", "wbbl", "wpl", "w_hundred", "w_t20_blast", "wcpl"],
        "competitions": competitions,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    size_kb = OUT_PATH.stat().st_size / 1024.0
    print(f"Wrote {OUT_PATH} ({size_kb:.1f} KB, {len(competitions)} competitions)")


if __name__ == "__main__":
    main()
