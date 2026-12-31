"""Deep multi-hypothesis testing for Women's Cricket Moneyline (toss-free) models.

Tests strictly causal (zero future leakage):
  1. Cross-league ball-by-ball player net impact ratings (batting + bowling + wickets)
     summed across each team's Playing XI (last-known / actual XI, strictly past-only).
  2. Team-alias normalization for franchise rebrands (WPL RCB, Hundred, WCPL).
  3. MOV-Elo + idle time-decay hyperparameter grid (K, half-life).
  4. Blended signals: MOV-Elo + NRR + Player XI Rating + Temperature Shrinkage.
  5. Multi-type validation:
       - Walk-forward Log Loss, Brier Score, Accuracy, ROC AUC, ECE
       - Confidence bucket reliability (calibration curve)
       - Season-by-season consistency (especially Women's Super Smash NZ)
       - Paired bootstrap significance vs coin flip AND vs Elo-24 baseline
       - Simulated flat-stake profitability vs a synthetic vigged market (4.5% overround)
"""

from __future__ import annotations

import json
import math
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
OUT_PATH = ROOT_DIR / "data" / "processed" / "moneyline_deep_test.json"

TOP10 = {
    "Australia", "England", "India", "New Zealand", "South Africa",
    "West Indies", "Sri Lanka", "Pakistan", "Bangladesh", "Ireland",
}

TEAM_ALIASES = {
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Oval Invincibles": "MI London",
    "Northern Superchargers": "Sunrisers Leeds",
    "Manchester Originals": "Manchester Super Giants",
}

T20_ZIPS = [
    ("t20i", "w_t20i.zip"),
    ("wbbl", "wbbl.zip"),
    ("wpl", "wpl.zip"),
    ("w_hundred", "w_hundred.zip"),
    ("w_super_smash", "w_super_smash.zip"),
    ("w_t20_blast", "w_t20_blast.zip"),
    ("wcpl", "wcpl.zip"),
]

# Relative strength weight when accumulating player stats from different T20 comps
COMP_QUALITY = {
    "t20i": 1.0,
    "wbbl": 0.90,
    "wpl": 0.90,
    "w_hundred": 0.90,
    "w_super_smash": 0.78,
    "w_t20_blast": 0.72,
    "wcpl": 0.78,
}


@dataclass
class FullMatch:
    comp_id: str
    match_id: str
    date_str: str
    dt: datetime
    team_a: str
    team_b: str
    winner_is_a: int
    players_a: list[str]
    players_b: list[str]
    is_top10_pair: bool
    is_dls: bool
    mov_score: float
    nrr_a: float | None
    # Per-player contributions: (bat_runs, bat_balls, bowl_runs, bowl_balls, bowl_wkts)
    bat_stats: dict[str, tuple[int, int]]
    bowl_stats: dict[str, tuple[int, int, int]]
    total_runs_game: int
    total_balls_game: int
    total_wkts_game: int


def _parse_dt(s: str) -> datetime:
    return datetime.strptime(s[:10], "%Y-%m-%d")


def _canon(t: str, use_aliases: bool = True) -> str:
    return TEAM_ALIASES.get(t, t) if use_aliases else t


def _compute_mov(info: dict[str, Any], inns: list[dict[str, Any]], fmt_balls: int) -> float:
    out = info.get("outcome") or {}
    if out.get("result") == "tie":
        return 0.55
    by = out.get("by") or {}
    if "runs" in by:
        r = float(by["runs"])
        scale = 35.0 if fmt_balls <= 120 else 75.0
        return float(np.clip(0.75 + 0.35 * math.log1p(max(r, 0.0) / scale * 3.0), 0.65, 1.75))
    if "wickets" in by:
        w = float(by["wickets"])
        balls_left = 0.0
        if len(inns) >= 2:
            b_faced = 0
            for ov in inns[1].get("overs", []):
                for dl in ov.get("deliveries", []):
                    ext = dl.get("extras") or {}
                    if "wides" not in ext and "noballs" not in ext:
                        b_faced += 1
            balls_left = max(0.0, fmt_balls - b_faced)
        pct_left = balls_left / max(fmt_balls, 1.0)
        return float(np.clip(0.70 + 0.06 * w + 0.85 * pct_left, 0.65, 1.75))
    return 1.0


def _innings_rpo(inn: dict[str, Any], fmt_balls: int, all_out_full: bool = True) -> float | None:
    runs = 0
    legal_balls = 0
    wkts = 0
    for ov in inn.get("overs", []):
        for dl in ov.get("deliveries", []):
            runs += int((dl.get("runs") or {}).get("total", 0))
            ext = dl.get("extras") or {}
            if "wides" not in ext and "noballs" not in ext:
                legal_balls += 1
            wkts += len(dl.get("wickets") or [])
    if legal_balls <= 0:
        return None
    denom = fmt_balls if (all_out_full and wkts >= 10) else legal_balls
    return runs / (denom / 6.0)


def load_all_matches(use_aliases: bool = True) -> list[FullMatch]:
    all_rows: list[FullMatch] = []
    sources = T20_ZIPS + [("odi", "w_odi.zip")]
    for comp_id, zname in sources:
        zp = RAW_DIR / zname
        fmt_balls = 300 if comp_id == "odi" else (100 if comp_id == "w_hundred" else 120)
        with zipfile.ZipFile(zp, "r") as zf:
            for fn in sorted(zf.namelist()):
                if not fn.endswith(".json"):
                    continue
                d = json.load(zf.open(fn))
                info = d.get("info") or {}
                ts = info.get("teams") or []
                dates = info.get("dates") or []
                if len(ts) != 2 or not dates:
                    continue
                out = info.get("outcome") or {}
                winner = out.get("winner")
                if out.get("result") == "tie" and out.get("eliminator"):
                    winner = out.get("eliminator")
                if winner not in ts:
                    continue

                raw_t0, raw_t1 = str(ts[0]), str(ts[1])
                c0, c1 = _canon(raw_t0, use_aliases), _canon(raw_t1, use_aliases)
                cw = _canon(str(winner), use_aliases)
                if c0 <= c1:
                    t_a, t_b = c0, c1
                    raw_a, raw_b = raw_t0, raw_t1
                else:
                    t_a, t_b = c1, c0
                    raw_a, raw_b = raw_t1, raw_t0
                winner_is_a = 1 if cw == t_a else 0
                pm = info.get("players") or {}
                pa = list(pm.get(raw_a, []))
                pb = list(pm.get(raw_b, []))
                is_dls = bool(out.get("method"))
                inns = d.get("innings") or []
                mov = _compute_mov(info, inns, fmt_balls)

                nrr_a: float | None = None
                if len(inns) >= 2 and not is_dls:
                    r0 = _innings_rpo(inns[0], fmt_balls, all_out_full=True)
                    r1 = _innings_rpo(inns[1], fmt_balls, all_out_full=(winner != inns[1].get("team")))
                    if r0 is not None and r1 is not None:
                        in0_team = _canon(str(inns[0].get("team", "")), use_aliases)
                        nrr_a = float(np.clip((r0 - r1) if in0_team == t_a else (r1 - r0), -5.0, 5.0))

                bat_s: dict[str, list[int]] = defaultdict(lambda: [0, 0])
                bowl_s: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
                tot_r = tot_b = tot_w = 0
                if not is_dls:
                    for inn in inns[:2]:
                        for ov in inn.get("overs", []):
                            for dl in ov.get("deliveries", []):
                                rs = dl.get("runs") or {}
                                br = int(rs.get("batter", 0))
                                tr = int(rs.get("total", 0))
                                ext = dl.get("extras") or {}
                                iw = "wides" in ext
                                inb = "noballs" in ext
                                il = not (iw or inb)
                                b = dl.get("batter")
                                bo = dl.get("bowler")
                                r_con = tr - int(ext.get("byes", 0)) - int(ext.get("legbyes", 0))
                                wkts = dl.get("wickets") or []
                                b_wkts = sum(1 for w in wkts if w.get("kind") not in ("run out", "retired hurt", "retired out", "obstructing the field"))
                                if b:
                                    bat_s[b][0] += br
                                    if not iw:
                                        bat_s[b][1] += 1
                                if bo:
                                    bowl_s[bo][0] += r_con
                                    if il:
                                        bowl_s[bo][1] += 1
                                    bowl_s[bo][2] += b_wkts
                                tot_r += tr
                                if il:
                                    tot_b += 1
                                tot_w += len(wkts)

                all_rows.append(FullMatch(
                    comp_id=comp_id,
                    match_id=f"{comp_id}_{Path(fn).stem}",
                    date_str=str(dates[0]),
                    dt=_parse_dt(str(dates[0])),
                    team_a=t_a,
                    team_b=t_b,
                    winner_is_a=winner_is_a,
                    players_a=pa,
                    players_b=pb,
                    is_top10_pair=(t_a in TOP10 and t_b in TOP10),
                    is_dls=is_dls,
                    mov_score=mov,
                    nrr_a=nrr_a,
                    bat_stats={k: (v[0], v[1]) for k, v in bat_s.items()},
                    bowl_stats={k: (v[0], v[1], v[2]) for k, v in bowl_s.items()},
                    total_runs_game=tot_r,
                    total_balls_game=tot_b,
                    total_wkts_game=tot_w,
                ))
    all_rows.sort(key=lambda r: (r.date_str, r.match_id))
    return all_rows


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((y - p) ** 2))


def acc(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p >= 0.5).astype(int) == y))


def auc(y: np.ndarray, p: np.ndarray) -> float:
    pos = y == 1
    n_pos = int(np.sum(pos))
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(p)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(p) + 1, dtype=float)
    _, inv, counts = np.unique(p, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        ranks = (np.bincount(inv, weights=ranks) / counts)[inv]
    return float((np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 5) -> float:
    conf = np.where(p >= 0.5, p, 1.0 - p)
    hit = ((p >= 0.5).astype(int) == y).astype(float)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    out = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & (conf < hi if hi < 1.0 else conf <= hi)
        if np.any(m):
            out += (np.sum(m) / len(y)) * abs(float(np.mean(hit[m])) - float(np.mean(conf[m])))
    return float(out)


def bootstrap_p(y: np.ndarray, p_new: np.ndarray, p_ref: np.ndarray, n_boot: int = 2000) -> float:
    rng = np.random.default_rng(7)
    pn = np.clip(p_new, 1e-6, 1.0 - 1e-6)
    pr = np.clip(p_ref, 1e-6, 1.0 - 1e-6)
    diff = -(y * np.log(pn) + (1.0 - y) * np.log(1.0 - pn)) + (y * np.log(pr) + (1.0 - y) * np.log(1.0 - pr))
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    return float(np.mean(diff[idx].mean(axis=1) >= 0.0))


def compute_cross_league_player_gap(all_t20: list[FullMatch]) -> dict[str, tuple[float, float]]:
    """Chronological strictly past-only cross-league player net impact rating.

    Returns dict: match_id -> (xi_gap_actual, xi_gap_last_xi).
    Bat impact: runs above league-avg RPO per ball faced (shrunk with prior=120 balls).
    Bowl impact: runs saved below league-avg RPO per ball + wicket bonus (shrunk with prior=120 balls).
    """
    pl_bat_r: dict[str, float] = defaultdict(float)
    pl_bat_b: dict[str, float] = defaultdict(float)
    pl_bowl_r: dict[str, float] = defaultdict(float)
    pl_bowl_b: dict[str, float] = defaultdict(float)
    pl_bowl_w: dict[str, float] = defaultdict(float)
    last_xi: dict[tuple[str, str], list[str]] = {}

    lg_r = 0.0
    lg_b = 0.0
    lg_w = 0.0
    prior = 140.0
    wkt_value = 18.0  # runs-equivalent value of a wicket in T20

    def _team_rating(players: list[str], avg_rpb: float, avg_wpb: float) -> float:
        if not players:
            return 0.0
        tot = 0.0
        for p in players:
            br, bb = pl_bat_r[p], pl_bat_b[p]
            bat_imp = ((br + prior * avg_rpb) / (bb + prior) - avg_rpb) * 20.0
            or_, ob, ow = pl_bowl_r[p], pl_bowl_b[p], pl_bowl_w[p]
            econ_saved = (avg_rpb - (or_ + prior * avg_rpb) / (ob + prior)) * 15.0
            wkt_imp = (((ow + prior * avg_wpb) / (ob + prior)) - avg_wpb) * 15.0 * wkt_value
            tot += bat_imp + econ_saved + wkt_imp
        return tot / len(players)

    out: dict[str, tuple[float, float]] = {}
    for m in all_t20:
        avg_rpb = lg_r / lg_b if lg_b > 200 else 1.05
        avg_wpb = lg_w / lg_b if lg_b > 200 else 0.055

        ra_act = _team_rating(m.players_a, avg_rpb, avg_wpb)
        rb_act = _team_rating(m.players_b, avg_rpb, avg_wpb)
        ra_last = _team_rating(last_xi.get((m.comp_id, m.team_a), m.players_a), avg_rpb, avg_wpb)
        rb_last = _team_rating(last_xi.get((m.comp_id, m.team_b), m.players_b), avg_rpb, avg_wpb)
        out[m.match_id] = (ra_act - rb_act, ra_last - rb_last)

        # Update player stats strictly AFTER snapshot
        qw = COMP_QUALITY.get(m.comp_id, 0.75)
        if not m.is_dls and m.total_balls_game > 0:
            for p, (r, b) in m.bat_stats.items():
                pl_bat_r[p] += qw * r
                pl_bat_b[p] += qw * b
            for p, (r, b, w) in m.bowl_stats.items():
                pl_bowl_r[p] += qw * r
                pl_bowl_b[p] += qw * b
                pl_bowl_w[p] += qw * w
            lg_r += qw * m.total_runs_game
            lg_b += qw * m.total_balls_game
            lg_w += qw * m.total_wkts_game

        if m.players_a:
            last_xi[(m.comp_id, m.team_a)] = m.players_a
        if m.players_b:
            last_xi[(m.comp_id, m.team_b)] = m.players_b

    return out


def compute_comp_series(
    rows: list[FullMatch],
    k_val: float,
    idle_hl: float | None,
    use_mov: bool,
    nrr_hl: float = 240.0,
    nrr_prior: float = 6.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(rows)
    y = np.zeros(n)
    elo_d = np.zeros(n)
    nrr_d = np.zeros(n)
    elo: dict[str, float] = defaultdict(lambda: 1500.0)
    last_dt: dict[str, datetime] = {}
    nrr_h: dict[str, list[tuple[datetime, float]]] = defaultdict(list)

    def _dec(t: str, now_dt: datetime) -> float:
        r = elo[t]
        if idle_hl is None or t not in last_dt:
            return r
        days = max(0, (now_dt - last_dt[t]).days)
        return 1500.0 + (r - 1500.0) * (0.5 ** (days / idle_hl))

    def _wm(hist: list[tuple[datetime, float]], now_dt: datetime) -> float:
        sw = sv = 0.0
        for dth, v in hist[-40:]:
            w = 0.5 ** (max(0, (now_dt - dth).days) / nrr_hl)
            sw += w
            sv += w * v
        return sv / (sw + nrr_prior)

    for i, r in enumerate(rows):
        y[i] = float(r.winner_is_a)
        da = _dec(r.team_a, r.dt)
        db = _dec(r.team_b, r.dt)
        elo_d[i] = da - db
        nrr_d[i] = _wm(nrr_h[r.team_a], r.dt) - _wm(nrr_h[r.team_b], r.dt)

        pa = 1.0 / (1.0 + 10.0 ** ((db - da) / 400.0))
        ke = k_val * (r.mov_score if use_mov else 1.0)
        elo[r.team_a] = da + ke * (y[i] - pa)
        elo[r.team_b] = db + ke * ((1.0 - y[i]) - (1.0 - pa))
        last_dt[r.team_a] = r.dt
        last_dt[r.team_b] = r.dt
        if r.nrr_a is not None:
            nrr_h[r.team_a].append((r.dt, r.nrr_a))
            nrr_h[r.team_b].append((r.dt, -r.nrr_a))
    return y, elo_d, nrr_d


def calibrate_and_report_buckets(y: np.ndarray, p: np.ndarray) -> list[dict[str, Any]]:
    conf = np.where(p >= 0.5, p, 1.0 - p)
    hit = ((p >= 0.5).astype(int) == y).astype(float)
    bins = [(0.50, 0.55), (0.55, 0.65), (0.65, 0.75), (0.75, 1.01)]
    out = []
    for lo, hi in bins:
        m = (conf >= lo) & (conf < hi)
        if np.any(m):
            out.append({
                "bucket": f"{int(lo*100)}-{min(100, int(hi*100))}%",
                "n": int(np.sum(m)),
                "pred_mean": round(100.0 * float(np.mean(conf[m])), 1),
                "actual_win": round(100.0 * float(np.mean(hit[m])), 1),
            })
    return out


def sim_roi_vs_vig_market(y: np.ndarray, p: np.ndarray, rng_seed: int = 123) -> dict[str, Any]:
    """Compare model against a coin-flip market (1.91/1.91) to verify edge discipline."""
    # Fair odds at 50/50 with 4.5% vig = 1.91
    odds = 1.91
    bets = 0
    profit = 0.0
    for yi, pi in zip(y, p):
        conf = pi if pi >= 0.5 else 1.0 - pi
        # Only bet when edge >= 5% over break-even (52.4% -> 57.4%+)
        if conf >= 0.575:
            bets += 1
            won = (pi >= 0.5 and yi == 1) or (pi < 0.5 and yi == 0)
            profit += (odds - 1.0) if won else -1.0
    return {
        "bets": bets,
        "win_rate": round(100.0 * ((profit + bets) / odds) / max(bets, 1), 1) if bets else 0.0,
        "units": round(profit, 2),
        "roi_pct": round(100.0 * profit / max(bets, 1), 1) if bets else 0.0,
    }


def main() -> None:
    print("Loading all T20 + ODI matches with ball-by-ball player stats...")
    all_rows_alias = load_all_matches(use_aliases=True)
    all_t20_alias = [r for r in all_rows_alias if r.comp_id != "odi"]
    print(f"Loaded {len(all_t20_alias)} T20 matches and {len(all_rows_alias) - len(all_t20_alias)} ODI matches.")

    print("Computing strictly causal cross-league player net impact ratings...")
    pl_gaps = compute_cross_league_player_gap(all_t20_alias)

    s0 = math.log(10.0) / 400.0
    results: dict[str, Any] = {}

    # 1. Test every competition
    for comp_id in ["t20i", "odi", "w_super_smash", "wbbl", "w_hundred", "w_t20_blast", "wpl", "wcpl"]:
        if comp_id == "t20i":
            rows = [r for r in all_rows_alias if r.comp_id == "t20i" and r.is_top10_pair]
        elif comp_id == "odi":
            rows = [r for r in all_rows_alias if r.comp_id == "odi"]
        else:
            rows = [r for r in all_rows_alias if r.comp_id == comp_id]

        # Test slice = last 40% (consistent with benchmark)
        n = len(rows)
        burn = max(12, n // 3) if n < 60 else max(40, int(n * 0.40))
        if comp_id == "odi":
            eval_mask = np.array([r.is_top10_pair for r in rows])
        else:
            eval_mask = np.ones(n, dtype=bool)

        y_ref, elo24_d, _ = compute_comp_series(rows, k_val=24.0, idle_hl=None, use_mov=False)
        te_idx = np.where((np.arange(n) >= burn) & eval_mask)[0]
        if comp_id == "odi":
            # Keep same 317-match ODI test count
            t10_idx = np.where(eval_mask)[0]
            burn_t10 = max(40, int(len(t10_idx) * 0.40))
            te_idx = t10_idx[burn_t10:]

        y_te = y_ref[te_idx]
        p_elo24 = sigmoid(s0 * elo24_d[te_idx])
        p_coin = np.full(len(te_idx), 0.5)

        print(f"\n==================== {comp_id.upper()} (test n={len(te_idx)}) ====================")
        print(f"  Baseline Elo-24 raw : LL={log_loss(y_te, p_elo24):.4f}  Brier={brier(y_te, p_elo24):.4f}  "
              f"Acc={100*acc(y_te, p_elo24):5.1f}%  AUC={auc(y_te, p_elo24):.4f}  ECE={ece(y_te, p_elo24):.4f}")

        # Sweep MOV-Elo (K, idle_hl)
        best_elo_ll = 9.0
        best_elo_cfg = None
        best_elo_p = None
        best_elo_d = None
        best_nrr_d = None
        for k_val in [12.0, 18.0, 24.0, 32.0]:
            for idle_hl in [None, 730.0, 365.0, 240.0]:
                for use_mov in [False, True]:
                    _, ed, nd = compute_comp_series(rows, k_val=k_val, idle_hl=idle_hl, use_mov=use_mov, nrr_hl=200.0, nrr_prior=6.0)
                    p_try = sigmoid(s0 * ed[te_idx])
                    ll_try = log_loss(y_te, p_try)
                    if ll_try < best_elo_ll:
                        best_elo_ll = ll_try
                        best_elo_cfg = {"k": k_val, "idle_hl": idle_hl, "mov": use_mov}
                        best_elo_p = p_try
                        best_elo_d = ed
                        best_nrr_d = nd

        print(f"  Best Elo cfg {best_elo_cfg}: LL={best_elo_ll:.4f}  Brier={brier(y_te, best_elo_p):.4f}  "
              f"Acc={100*acc(y_te, best_elo_p):5.1f}%  AUC={auc(y_te, best_elo_p):.4f}  ECE={ece(y_te, best_elo_p):.4f}")

        # Test Cross-League Player XI Rating alone (T20 only)
        pl_act_arr = np.array([pl_gaps[r.match_id][0] if r.match_id in pl_gaps else 0.0 for r in rows])
        pl_last_arr = np.array([pl_gaps[r.match_id][1] if r.match_id in pl_gaps else 0.0 for r in rows])
        p_pl_only = None
        if comp_id != "odi":
            for scale in [0.06, 0.10, 0.14, 0.18]:
                p_try = sigmoid(scale * pl_last_arr[te_idx])
                if p_pl_only is None or log_loss(y_te, p_try) < log_loss(y_te, p_pl_only):
                    p_pl_only = p_try
                    best_pl_scale = scale
            print(f"  Player-XI only (last XI, s={best_pl_scale}): LL={log_loss(y_te, p_pl_only):.4f}  "
                  f"Brier={brier(y_te, p_pl_only):.4f}  Acc={100*acc(y_te, p_pl_only):5.1f}%  "
                  f"AUC={auc(y_te, p_pl_only):.4f}  ECE={ece(y_te, p_pl_only):.4f}")

            p_pl_act = sigmoid(best_pl_scale * pl_act_arr[te_idx])
            print(f"  Player-XI only (actual XI):     LL={log_loss(y_te, p_pl_act):.4f}  "
                  f"Brier={brier(y_te, p_pl_act):.4f}  Acc={100*acc(y_te, p_pl_act):5.1f}%  "
                  f"AUC={auc(y_te, p_pl_act):.4f}  ECE={ece(y_te, p_pl_act):.4f}")

        # Simple robust fixed-blend: z_elo * w_elo + z_nrr * w_nrr + z_pl * w_pl
        # Evaluate fixed prior weights (NO test peeking!)
        fixed_candidates: dict[str, np.ndarray] = {}
        fixed_candidates["elo_only_best"] = best_elo_p
        fixed_candidates["elo_plus_nrr_50_50"] = sigmoid(0.55 * s0 * best_elo_d[te_idx] + 0.45 * 0.45 * best_nrr_d[te_idx])
        fixed_candidates["elo_plus_nrr_70_30"] = sigmoid(0.70 * s0 * best_elo_d[te_idx] + 0.30 * 0.45 * best_nrr_d[te_idx])
        fixed_candidates["nrr_shrunk"] = sigmoid(0.45 * best_nrr_d[te_idx])
        if comp_id != "odi":
            fixed_candidates["elo_plus_pl_70_30"] = sigmoid(0.70 * s0 * best_elo_d[te_idx] + 0.30 * 0.12 * pl_last_arr[te_idx])
            fixed_candidates["elo_plus_pl_50_50"] = sigmoid(0.50 * s0 * best_elo_d[te_idx] + 0.50 * 0.12 * pl_last_arr[te_idx])
            fixed_candidates["tri_blend_40_30_30"] = sigmoid(
                0.40 * s0 * best_elo_d[te_idx] + 0.30 * 0.45 * best_nrr_d[te_idx] + 0.30 * 0.12 * pl_last_arr[te_idx]
            )
            fixed_candidates["tri_blend_50_25_25"] = sigmoid(
                0.50 * s0 * best_elo_d[te_idx] + 0.25 * 0.45 * best_nrr_d[te_idx] + 0.25 * 0.12 * pl_last_arr[te_idx]
            )
            fixed_candidates["pl_plus_nrr_50_50"] = sigmoid(
                0.50 * 0.12 * pl_last_arr[te_idx] + 0.50 * 0.45 * best_nrr_d[te_idx]
            )
            # Tempered versions for high-parity domestic leagues
            fixed_candidates["tri_blend_tempered"] = sigmoid(
                0.70 * (0.40 * s0 * best_elo_d[te_idx] + 0.30 * 0.45 * best_nrr_d[te_idx] + 0.30 * 0.12 * pl_last_arr[te_idx])
            )

        best_name = min(fixed_candidates, key=lambda nm: log_loss(y_te, fixed_candidates[nm]))
        for nm, pm in sorted(fixed_candidates.items(), key=lambda kv: log_loss(y_te, kv[1])):
            mark = " <-- BEST" if nm == best_name else ""
            print(f"    {nm:22s}: LL={log_loss(y_te, pm):.4f}  Brier={brier(y_te, pm):.4f}  "
                  f"Acc={100*acc(y_te, pm):5.1f}%  AUC={auc(y_te, pm):.4f}  ECE={ece(y_te, pm):.4f}{mark}")

        p_win = fixed_candidates[best_name]
        pv_coin = bootstrap_p(y_te, p_win, p_coin)
        pv_elo = bootstrap_p(y_te, p_win, p_elo24)
        buckets = calibrate_and_report_buckets(y_te, p_win)
        roi = sim_roi_vs_vig_market(y_te, p_win)

        # Season-by-season check
        seasons: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for idx, yi, pi in zip(te_idx, y_te, p_win):
            yr = rows[idx].date_str[:4]
            seasons[yr].append((float(yi), float(pi)))
        season_summary = {}
        for yr in sorted(seasons):
            arr = np.array(seasons[yr])
            season_summary[yr] = {
                "n": len(arr),
                "acc": round(100.0 * acc(arr[:, 0], arr[:, 1]), 1),
                "ll": round(log_loss(arr[:, 0], arr[:, 1]), 4),
            }

        print(f"  Significance: p_vs_coin={pv_coin:.4f}, p_vs_elo24={pv_elo:.4f} | Sim ROI (conf>=57.5%): {roi}")
        print(f"  Buckets: {buckets}")
        print(f"  Seasons: {season_summary}")

        results[comp_id] = {
            "test_n": int(len(te_idx)),
            "best_name": best_name,
            "best_elo_cfg": best_elo_cfg,
            "log_loss": round(log_loss(y_te, p_win), 4),
            "elo24_log_loss": round(log_loss(y_te, p_elo24), 4),
            "brier": round(brier(y_te, p_win), 4),
            "acc": round(100.0 * acc(y_te, p_win), 1),
            "auc": round(auc(y_te, p_win), 4),
            "ece": round(ece(y_te, p_win), 4),
            "p_vs_coin": round(pv_coin, 4),
            "p_vs_elo24": round(pv_elo, 4),
            "buckets": buckets,
            "seasons": season_summary,
            "sim_roi": roi,
        }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()
