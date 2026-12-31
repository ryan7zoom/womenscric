"""Round 2 strictly causal experiments for Moneyline & Over/Under (1st-innings totals).

Focuses on the user's target competitions:
  - Women's Super Smash (NZ)
  - Women's T20I (Top 10)
  - Women's ODI (Top 10)

Every feature is strictly causal (computed strictly from matches BEFORE match i).
No future leakage. Reports both full 40% walk-forward holdout AND recent 2025+ regime.
"""

from __future__ import annotations

import json
import math
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
OUT_PATH = ROOT_DIR / "data" / "processed" / "moneyline_and_totals_round2.json"
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from wcm.modeling.moneyline import (  # noqa: E402
    COMP_QUALITY,
    ELO_SCALE,
    INTL_HOME_MAP,
    MONEYLINE_RECIPES,
    NRR_HALF_LIFE_DAYS,
    NRR_LOGIT_SCALE,
    NRR_PRIOR,
    PL_LOGIT_SCALE,
    PLAYER_PRIOR_BALLS,
    TOP10_TEAMS,
    WICKET_RUN_EQUIV,
    _bootstrap_p,
    _brier,
    _compute_mov,
    _ece,
    _innings_rpo,
    _log_loss,
    _roc_auc,
    canon_team,
    infer_home_team,
    load_moneyline_matches,
    sigmoid,
)

# Expanded unambiguous Top-10 international ground keywords (fixing missing ODI/T20I grounds)
INTL_HOME_MAP_V2: tuple[tuple[str, str], ...] = INTL_HOME_MAP + (
    # England missing
    ("leicester", "England"), ("grace road", "England"),
    ("worcester", "England"), ("new road", "England"),
    ("chester-le-street", "England"), ("riverside ground", "England"),
    ("northampton", "England"), ("county ground, northampton", "England"),
    ("nottingham", "England"), ("bristol", "England"), ("cardiff", "England"),
    ("sophia gardens", "England"), ("cheltenham", "England"), ("loughborough", "England"),
    ("blackpool", "England"), ("uxbridge", "England"), ("beckenham", "England"),
    # Pakistan missing
    ("karachi", "Pakistan"), ("lahore", "Pakistan"), ("faisalabad", "Pakistan"),
    # New Zealand missing
    ("lincoln", "New Zealand"), ("bert sutcliffe", "New Zealand"),
    ("queenstown", "New Zealand"), ("pukekura park", "New Zealand"),
    ("fitzherbert", "New Zealand"), ("palmerston north", "New Zealand"),
    ("molyneux", "New Zealand"), ("cobham oval", "New Zealand"),
    ("owen delany", "New Zealand"), ("tauranga", "New Zealand"),
    ("hamilton", "New Zealand"), ("wellington", "New Zealand"),
    ("christchurch", "New Zealand"), ("dunedin", "New Zealand"),
    ("auckland", "New Zealand"), ("napier", "New Zealand"), ("nelson", "New Zealand"),
    # West Indies missing
    ("antigua", "West Indies"), ("coolidge", "West Indies"),
    ("trinidad", "West Indies"), ("barbados", "West Indies"),
    ("guyana", "West Indies"), ("jamaica", "West Indies"),
    ("st lucia", "West Indies"), ("st kitts", "West Indies"),
    ("grenada", "West Indies"), ("national cricket stadium, st george's", "West Indies"),
    # Sri Lanka missing
    ("sinhalese sports club", "Sri Lanka"), ("saravanamuttu", "Sri Lanka"),
    ("rangiri", "Sri Lanka"), ("katunayake", "Sri Lanka"),
    ("welagedara", "Sri Lanka"), ("asgiriya", "Sri Lanka"), ("moratuwa", "Sri Lanka"),
    # Australia missing
    ("mackay", "Australia"), ("cairns", "Australia"), ("coffs harbour", "Australia"),
    ("alice springs", "Australia"), ("ballarat", "Australia"), ("geelong", "Australia"),
    ("drummoyne", "Australia"), ("karen rolton", "Australia"), ("allan border", "Australia"),
    ("bellerive", "Australia"), ("w.a.c.a", "Australia"), ("waca", "Australia"),
    ("optus stadium", "Australia"), ("gabba", "Australia"), ("mcg", "Australia"), ("scg", "Australia"),
    # South Africa missing
    ("east london", "South Africa"), ("paarl", "South Africa"), ("benoni", "South Africa"),
    ("bloemfontein", "South Africa"), ("mangaung", "South Africa"), ("pietermaritzburg", "South Africa"),
    ("senwes park", "South Africa"), ("gqeberha", "South Africa"), ("port elizabeth", "South Africa"),
    # India missing
    ("c.a.b", "India"), ("mullanpur", "India"), ("ranchi", "India"), ("raipur", "India"),
    ("dharamsala", "India"), ("jaipur", "India"), ("kanpur", "India"), ("hyderabad", "India"),
    ("thiruvananthapuram", "India"), ("chennai", "India"), ("kolkata", "India"),
    ("mumbai", "India"), ("bengaluru", "India"), ("bangalore", "India"), ("delhi", "India"),
    ("arun jaitley", "India"), ("feroz shah kotla", "India"), ("pune", "India"),
    ("ahmedabad", "India"), ("baroda", "India"), ("mysore", "India"), ("vijayawada", "India"),
    # Bangladesh missing
    ("cox's bazar", "Bangladesh"), ("fatullah", "Bangladesh"), ("bogra", "Bangladesh"),
    ("khulna", "Bangladesh"), ("dhaka", "Bangladesh"), ("chittagong", "Bangladesh"),
    # Ireland missing
    ("dublin", "Ireland"), ("belfast", "Ireland"), ("eglinton", "Ireland"),
    ("the hills", "Ireland"), ("castle avenue", "Ireland"),
)


def infer_home_team_v2(venue: str, city: str = "") -> str | None:
    text = f"{venue} {city}".lower()
    for kw, team in INTL_HOME_MAP_V2:
        if kw in text:
            return team
    return None


def _eval_probs(y: np.ndarray, p: np.ndarray, dts: list[datetime], ref_p: np.ndarray | None = None) -> dict[str, Any]:
    p_c = np.clip(p, 1e-4, 1.0 - 1e-4)
    ll = _log_loss(y, p_c)
    mask25 = np.array([d.year >= 2025 for d in dts], dtype=bool)
    ll25 = _log_loss(y[mask25], p_c[mask25]) if mask25.sum() >= 10 else ll
    res = {
        "ll": round(ll, 4),
        "dll": round(ll - _log_loss(y, np.clip(ref_p, 1e-4, 1 - 1e-4)), 4) if ref_p is not None else 0.0,
        "ll_2025p": round(ll25, 4),
        "brier": round(_brier(y, p_c), 4),
        "acc": round(100.0 * float(np.mean((p_c >= 0.5) == y)), 1),
        "auc": round(_roc_auc(y, p_c), 4),
        "ece": round(_ece(y, p_c), 4),
        "n": int(len(y)),
        "n25": int(mask25.sum()),
    }
    if ref_p is not None:
        res["p_vs_prod"] = round(_bootstrap_p(y, p_c, np.clip(ref_p, 1e-4, 1 - 1e-4)), 4)
    return res


def _build_causal_player_and_intl_caps(all_t20: list[Any], target_comp: str, prior_balls: float = PLAYER_PRIOR_BALLS):
    """Build strictly causal player net-impact + recent international-cap flag."""
    pl_bat = defaultdict(lambda: [0.0, 0.0])
    pl_bowl = defaultdict(lambda: [0.0, 0.0])
    lg_br = lg_bb = lg_or = lg_ob = 0.0
    last_intl_dt: dict[str, datetime] = {}

    pl_diff: dict[str, float] = {}
    cap_diff: dict[str, float] = {}  # frac of XI played T20I in last 365d

    for r in all_t20:
        q = COMP_QUALITY.get(r.comp_id, 0.75)
        if r.comp_id == target_comp:
            mean_br = lg_br / max(lg_bb, 1.0)
            mean_or = lg_or / max(lg_ob, 1.0)

            def _xi_val(players: list[str]) -> tuple[float, float]:
                if not players:
                    return 0.0, 0.0
                vals = []
                caps = 0
                for pid in players:
                    br, bb = pl_bat[pid]
                    orr, ob = pl_bowl[pid]
                    bv = (br - bb * mean_br) / (bb + prior_balls) * 12.0 if bb > 0 else 0.0
                    wv = -(orr - ob * mean_or) / (ob + prior_balls) * 12.0 if ob > 0 else 0.0
                    vals.append(bv + wv)
                    if pid in last_intl_dt and (r.dt - last_intl_dt[pid]).days <= 365:
                        caps += 1
                return float(sum(vals)), caps / max(len(players), 1)

            va, ca = _xi_val(r.players_a)
            vb, cb = _xi_val(r.players_b)
            pl_diff[r.match_id] = va - vb
            cap_diff[r.match_id] = ca - cb

        # Update after match (strictly causal)
        for pid, (runs, balls) in r.bat_stats.items():
            pl_bat[pid][0] += runs * q
            pl_bat[pid][1] += balls * q
            lg_br += runs * q
            lg_bb += balls * q
        for pid, (rc, balls, wkts) in r.bowl_stats.items():
            eff = rc + WICKET_RUN_EQUIV * wkts
            pl_bowl[pid][0] += eff * q
            pl_bowl[pid][1] += balls * q
            lg_or += eff * q
            lg_ob += balls * q
        if r.comp_id == "t20i" and (r.team_a in TOP10_TEAMS or r.team_b in TOP10_TEAMS):
            for pid in r.players_a + r.players_b:
                last_intl_dt[pid] = r.dt
    return pl_diff, cap_diff


def _build_cross_format_elo_map(rows: list[Any], k_val: float = 24.0, use_mov: bool = True) -> dict[str, list[tuple[datetime, float]]]:
    """Chronological Elo history per team for cross-format transfer."""
    elo = defaultdict(lambda: 1500.0)
    hist: dict[str, list[tuple[datetime, float]]] = defaultdict(list)
    for r in rows:
        ra, rb = elo[r.team_a], elo[r.team_b]
        pa = 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))
        ya = float(r.winner_is_a)
        ke = k_val * (r.mov_score if use_mov else 1.0)
        elo[r.team_a] = ra + ke * (ya - pa)
        elo[r.team_b] = rb + ke * ((1.0 - ya) - (1.0 - pa))
        hist[r.team_a].append((r.dt, elo[r.team_a]))
        hist[r.team_b].append((r.dt, elo[r.team_b]))
    return hist


def _lookup_elo_before(hist: dict[str, list[tuple[datetime, float]]], team: str, now_dt: datetime) -> float:
    arr = hist.get(team)
    if not arr:
        return 1500.0
    val = 1500.0
    for d, e in arr:
        if d < now_dt:
            val = e
        else:
            break
    return val


def run_moneyline_round2() -> dict[str, Any]:
    print("=== MONEYLINE ROUND 2 ===")
    t20_all = load_moneyline_matches(RAW_DIR, ["t20i", "wbbl", "wpl", "w_hundred", "w_super_smash", "w_t20_blast", "wcpl"])
    odi_all = load_moneyline_matches(RAW_DIR, ["odi"])

    t20i_full = [r for r in t20_all if r.comp_id == "t20i"]
    t20i_top10 = [r for r in t20i_full if r.team_a in TOP10_TEAMS and r.team_b in TOP10_TEAMS]
    ss_rows = [r for r in t20_all if r.comp_id == "w_super_smash"]

    # Cross-format Elo histories (strictly causal lookups using d < now_dt)
    odi_elo_hist = _build_cross_format_elo_map(odi_all, k_val=24.0, use_mov=True)
    t20i_elo_hist = _build_cross_format_elo_map(t20i_top10, k_val=24.0, use_mov=True)

    results: dict[str, Any] = {}

    # ------------------------------------------------------------
    # 1. ODI ROUND 2
    # ------------------------------------------------------------
    def sim_odi(
        home_fn=infer_home_team,
        home_bonus: float = 35.0,
        k_val: float = 24.0,
        season_reg: float | None = None,
        x_fmt_w: float = 0.0,
        w_nrr: float = 0.0,
        w_h2h: float = 0.0,
        mov_pow: float = 1.0,
        use_temp_cal: bool = False,
        only_top10_home: bool = False,
    ):
        elo = defaultdict(lambda: 1500.0)
        last_dt: dict[str, datetime] = {}
        nrr_h = defaultdict(list)
        h2h = defaultdict(lambda: [0.0, 0.0])  # (t1, t2) -> [wins_t1, games]
        y_all, l_all, dts = [], [], []
        for r in odi_all:
            def _dec(t: str) -> float:
                v = elo[t]
                if season_reg is not None and t in last_dt and (r.dt - last_dt[t]).days > 120:
                    return 1500.0 + (v - 1500.0) * season_reg
                return v
            da, db = _dec(r.team_a), _dec(r.team_b)
            ht = home_fn(r.venue)
            ha = 0.0
            if ht == r.team_a:
                ha = 1.0
            elif ht == r.team_b:
                ha = -1.0
            if only_top10_home and ht not in TOP10_TEAMS:
                ha = 0.0
            h_shift = home_bonus * ha
            x_diff = 0.0
            if x_fmt_w > 0:
                x_diff = _lookup_elo_before(t20i_elo_hist, r.team_a, r.dt) - _lookup_elo_before(t20i_elo_hist, r.team_b, r.dt)
            elo_d = (1.0 - x_fmt_w) * (da - db) + x_fmt_w * x_diff + h_shift

            def _nrr(t: str) -> float:
                hist = nrr_h[t]
                if not hist:
                    return 0.0
                num = den = 0.0
                for d, m in hist:
                    w = 0.5 ** (max(0, (r.dt - d).days) / NRR_HALF_LIFE_DAYS)
                    num += w * m
                    den += w
                return num / (den + NRR_PRIOR)

            nrr_d = _nrr(r.team_a) - _nrr(r.team_b)
            key = (r.team_a, r.team_b) if r.team_a < r.team_b else (r.team_b, r.team_a)
            hw, hg = h2h[key]
            hr = (hw + 2.0) / (hg + 4.0)
            if r.team_a > r.team_b:
                hr = 1.0 - hr
            h2h_l = math.log(hr / (1.0 - hr)) if w_h2h > 0 else 0.0

            w_elo = 1.0 - w_nrr - w_h2h
            logit = w_elo * ELO_SCALE * elo_d + w_nrr * NRR_LOGIT_SCALE * nrr_d + w_h2h * h2h_l
            ya = float(r.winner_is_a)
            y_all.append(ya)
            l_all.append(logit)
            dts.append(r.dt)

            pa = sigmoid(ELO_SCALE * (da - db + h_shift))
            mv = (r.mov_score ** mov_pow)
            ke = k_val * mv
            elo[r.team_a] = da + ke * (ya - pa)
            elo[r.team_b] = db + ke * ((1.0 - ya) - (1.0 - pa))
            last_dt[r.team_a] = r.dt
            last_dt[r.team_b] = r.dt
            nrr_h[r.team_a].append((r.dt, (r.nrr_a or 0.0)))
            nrr_h[r.team_b].append((r.dt, -(r.nrr_a or 0.0)))
            h2h[key][1] += 1.0
            if (ya == 1.0 and r.team_a < r.team_b) or (ya == 0.0 and r.team_b < r.team_a):
                h2h[key][0] += 1.0

        y_arr = np.array(y_all, dtype=float)
        l_arr = np.array(l_all, dtype=float)
        t10_idx = np.where([r.is_top10_pair for r in odi_all])[0]
        te_idx = t10_idx[max(40, int(len(t10_idx) * 0.40)):]
        dts_te = [dts[i] for i in te_idx]
        if use_temp_cal:
            ps = []
            for idx in te_idx:
                yt, lt = y_arr[:idx], l_arr[:idx]
                res = minimize(lambda a: _log_loss(yt, sigmoid(a[0] * lt)) + 0.5 * (a[0] - 1.0) ** 2, [1.0], bounds=[(0.5, 1.8)])
                ps.append(sigmoid(float(res.x[0]) * l_arr[idx]))
            return y_arr[te_idx], np.array(ps), dts_te
        return y_arr[te_idx], sigmoid(l_arr[te_idx]), dts_te

    y_o, p_o_prod, dt_o = sim_odi()
    odi_tests = {
        "PROD_CURRENT (v1 +35)": (y_o, p_o_prod, dt_o),
        "home_v2_bonus_35": sim_odi(home_fn=infer_home_team_v2, home_bonus=35.0),
        "home_v2_bonus_30": sim_odi(home_fn=infer_home_team_v2, home_bonus=30.0),
        "home_v2_bonus_40": sim_odi(home_fn=infer_home_team_v2, home_bonus=40.0),
        "home_v2_bonus_45": sim_odi(home_fn=infer_home_team_v2, home_bonus=45.0),
        "home_v2_bonus_50": sim_odi(home_fn=infer_home_team_v2, home_bonus=50.0),
        "home_v2_bonus_35_top10": sim_odi(home_fn=infer_home_team_v2, home_bonus=35.0, only_top10_home=True),
        "home_v2_35+xfmt_0.10": sim_odi(home_fn=infer_home_team_v2, home_bonus=35.0, x_fmt_w=0.10),
        "home_v2_35+xfmt_0.15": sim_odi(home_fn=infer_home_team_v2, home_bonus=35.0, x_fmt_w=0.15),
        "home_v2_35+xfmt_0.20": sim_odi(home_fn=infer_home_team_v2, home_bonus=35.0, x_fmt_w=0.20),
        "home_v2_35+reg_0.90": sim_odi(home_fn=infer_home_team_v2, home_bonus=35.0, season_reg=0.90),
        "home_v2_35+reg_0.85": sim_odi(home_fn=infer_home_team_v2, home_bonus=35.0, season_reg=0.85),
        "home_v2_35+nrr_0.10": sim_odi(home_fn=infer_home_team_v2, home_bonus=35.0, w_nrr=0.10),
        "home_v2_35+h2h_0.08": sim_odi(home_fn=infer_home_team_v2, home_bonus=35.0, w_h2h=0.08),
        "home_v2_35+K20": sim_odi(home_fn=infer_home_team_v2, home_bonus=35.0, k_val=20.0),
        "home_v2_35+K28": sim_odi(home_fn=infer_home_team_v2, home_bonus=35.0, k_val=28.0),
        "home_v2_35+mov1.3": sim_odi(home_fn=infer_home_team_v2, home_bonus=35.0, mov_pow=1.3),
        "home_v2_35+tempcal": sim_odi(home_fn=infer_home_team_v2, home_bonus=35.0, use_temp_cal=True),
        "home_v1_35+xfmt_0.15": sim_odi(home_fn=infer_home_team, home_bonus=35.0, x_fmt_w=0.15),
    }
    results["odi"] = {k: _eval_probs(y, p, d, p_o_prod) for k, (y, p, d) in odi_tests.items()}

    # ------------------------------------------------------------
    # 2. T20I ROUND 2 (Top-10 target, test All-teams Elo + Cross-format ODI Elo + Home v2)
    # ------------------------------------------------------------
    def sim_t20i(
        use_all_teams_elo: bool = False,
        x_fmt_w: float = 0.0,
        home_bonus: float = 0.0,
        home_fn=infer_home_team_v2,
        season_reg: float | None = None,
        k_val: float = 24.0,
        w_nrr: float = 0.0,
        use_vel_w: float = 0.0,
        use_temp_cal: bool = False,
    ):
        src = t20i_full if use_all_teams_elo else t20i_top10
        elo = defaultdict(lambda: 1500.0)
        elo_hist = defaultdict(list)
        last_dt: dict[str, datetime] = {}
        nrr_h = defaultdict(list)
        y_all, l_all, dts = [], [], []
        for r in src:
            def _dec(t: str) -> float:
                v = elo[t]
                if season_reg is not None and t in last_dt and (r.dt - last_dt[t]).days > 120:
                    return 1500.0 + (v - 1500.0) * season_reg
                return v
            da, db = _dec(r.team_a), _dec(r.team_b)
            ht = home_fn(r.venue)
            ha = 1.0 if ht == r.team_a else (-1.0 if ht == r.team_b else 0.0)
            h_shift = home_bonus * ha
            is_target = r.team_a in TOP10_TEAMS and r.team_b in TOP10_TEAMS
            if is_target:
                x_diff = 0.0
                if x_fmt_w > 0:
                    x_diff = _lookup_elo_before(odi_elo_hist, r.team_a, r.dt) - _lookup_elo_before(odi_elo_hist, r.team_b, r.dt)
                vel_diff = 0.0
                if use_vel_w > 0:
                    def _vel(t: str) -> float:
                        eh = elo_hist[t]
                        if len(eh) < 5:
                            return 0.0
                        return eh[-1] - eh[max(0, len(eh) - 8)]
                    vel_diff = _vel(r.team_a) - _vel(r.team_b)
                nrr_d = 0.0
                if w_nrr > 0:
                    def _nrr(t: str) -> float:
                        hist = nrr_h[t]
                        if not hist:
                            return 0.0
                        num = den = 0.0
                        for d, m in hist:
                            w = 0.5 ** (max(0, (r.dt - d).days) / NRR_HALF_LIFE_DAYS)
                            num += w * m
                            den += w
                        return num / (den + NRR_PRIOR)
                    nrr_d = _nrr(r.team_a) - _nrr(r.team_b)
                elo_d = (1.0 - x_fmt_w) * (da - db) + x_fmt_w * x_diff + h_shift + use_vel_w * vel_diff
                logit = (1.0 - w_nrr) * ELO_SCALE * elo_d + w_nrr * NRR_LOGIT_SCALE * nrr_d
                y_all.append(float(r.winner_is_a))
                l_all.append(logit)
                dts.append(r.dt)

            ya = float(r.winner_is_a)
            pa = sigmoid(ELO_SCALE * (da - db + h_shift))
            ke = k_val * r.mov_score
            elo[r.team_a] = da + ke * (ya - pa)
            elo[r.team_b] = db + ke * ((1.0 - ya) - (1.0 - pa))
            elo_hist[r.team_a].append(elo[r.team_a])
            elo_hist[r.team_b].append(elo[r.team_b])
            last_dt[r.team_a] = r.dt
            last_dt[r.team_b] = r.dt
            nrr_h[r.team_a].append((r.dt, (r.nrr_a or 0.0)))
            nrr_h[r.team_b].append((r.dt, -(r.nrr_a or 0.0)))

        y_arr = np.array(y_all, dtype=float)
        l_arr = np.array(l_all, dtype=float)
        split = max(40, int(len(y_arr) * 0.40))
        if use_temp_cal:
            ps = []
            for i in range(split, len(y_arr)):
                yt, lt = y_arr[:i], l_arr[:i]
                res = minimize(lambda a: _log_loss(yt, sigmoid(a[0] * lt)) + 0.5 * (a[0] - 1.0) ** 2, [1.0], bounds=[(0.5, 1.8)])
                ps.append(sigmoid(float(res.x[0]) * l_arr[i]))
            return y_arr[split:], np.array(ps), dts[split:]
        return y_arr[split:], sigmoid(l_arr[split:]), dts[split:]

    y_t, p_t_prod, dt_t = sim_t20i()
    t20i_tests = {
        "PROD_CURRENT (Top10)": (y_t, p_t_prod, dt_t),
        "all_teams_elo": sim_t20i(use_all_teams_elo=True),
        "xfmt_odi_0.10": sim_t20i(x_fmt_w=0.10),
        "xfmt_odi_0.15": sim_t20i(x_fmt_w=0.15),
        "xfmt_odi_0.20": sim_t20i(x_fmt_w=0.20),
        "xfmt_odi_0.25": sim_t20i(x_fmt_w=0.25),
        "xfmt_odi_0.30": sim_t20i(x_fmt_w=0.30),
        "home_v2_15": sim_t20i(home_bonus=15.0),
        "home_v2_25": sim_t20i(home_bonus=25.0),
        "home_v2_15+xfmt_0.20": sim_t20i(home_bonus=15.0, x_fmt_w=0.20),
        "reg_0.90": sim_t20i(season_reg=0.90),
        "K20": sim_t20i(k_val=20.0),
        "K28": sim_t20i(k_val=28.0),
        "nrr_0.10": sim_t20i(w_nrr=0.10),
        "vel_0.15": sim_t20i(use_vel_w=0.15),
        "all_teams+xfmt_0.20": sim_t20i(use_all_teams_elo=True, x_fmt_w=0.20),
        "tempcal": sim_t20i(use_temp_cal=True),
    }
    results["t20i"] = {k: _eval_probs(y, p, d, p_t_prod) for k, (y, p, d) in t20i_tests.items()}

    # ------------------------------------------------------------
    # 3. WOMEN'S SUPER SMASH (NZ) ROUND 2
    # ------------------------------------------------------------
    pl_diff_ss, cap_diff_ss = _build_causal_player_and_intl_caps(t20_all, "w_super_smash")

    def sim_ss(
        k_val: float = 28.0,
        season_reg: float | None = 0.80,
        w_elo: float = 0.80,
        w_nrr: float = 0.10,
        w_pl: float = 0.10,
        w_cap: float = 0.0,
        mov_pow: float = 1.0,
        nrr_hl: float = NRR_HALF_LIFE_DAYS,
        use_temp_cal: bool = False,
    ):
        elo = defaultdict(lambda: 1500.0)
        last_dt: dict[str, datetime] = {}
        nrr_h = defaultdict(list)
        y_all, l_all, dts = [], [], []
        for r in ss_rows:
            def _dec(t: str) -> float:
                v = elo[t]
                if season_reg is not None and t in last_dt and (r.dt - last_dt[t]).days > 120:
                    return 1500.0 + (v - 1500.0) * season_reg
                return v
            da, db = _dec(r.team_a), _dec(r.team_b)

            def _nrr(t: str) -> float:
                hist = nrr_h[t]
                if not hist:
                    return 0.0
                num = den = 0.0
                for d, m in hist:
                    w = 0.5 ** (max(0, (r.dt - d).days) / nrr_hl)
                    num += w * m
                    den += w
                return num / (den + NRR_PRIOR)

            nrr_d = _nrr(r.team_a) - _nrr(r.team_b)
            pl_d = pl_diff_ss.get(r.match_id, 0.0)
            cap_d = cap_diff_ss.get(r.match_id, 0.0)

            logit = (
                w_elo * ELO_SCALE * (da - db)
                + w_nrr * NRR_LOGIT_SCALE * nrr_d
                + w_pl * PL_LOGIT_SCALE * pl_d
                + w_cap * cap_d
            )
            ya = float(r.winner_is_a)
            y_all.append(ya)
            l_all.append(logit)
            dts.append(r.dt)

            pa = sigmoid(ELO_SCALE * (da - db))
            ke = k_val * (r.mov_score ** mov_pow)
            elo[r.team_a] = da + ke * (ya - pa)
            elo[r.team_b] = db + ke * ((1.0 - ya) - (1.0 - pa))
            last_dt[r.team_a] = r.dt
            last_dt[r.team_b] = r.dt
            nrr_h[r.team_a].append((r.dt, (r.nrr_a or 0.0)))
            nrr_h[r.team_b].append((r.dt, -(r.nrr_a or 0.0)))

        y_arr = np.array(y_all, dtype=float)
        l_arr = np.array(l_all, dtype=float)
        split = max(40, int(len(y_arr) * 0.40))
        if use_temp_cal:
            ps = []
            for i in range(split, len(y_arr)):
                yt, lt = y_arr[:i], l_arr[:i]
                res = minimize(lambda a: _log_loss(yt, sigmoid(a[0] * lt)) + 0.5 * (a[0] - 1.0) ** 2, [1.0], bounds=[(0.5, 1.8)])
                ps.append(sigmoid(float(res.x[0]) * l_arr[i]))
            return y_arr[split:], np.array(ps), dts[split:]
        return y_arr[split:], sigmoid(l_arr[split:]), dts[split:]

    y_s, p_s_prod, dt_s = sim_ss()
    ss_tests = {
        "PROD_CURRENT (reg0.80)": (y_s, p_s_prod, dt_s),
        "reg0.80_wpl_0.20": sim_ss(w_elo=0.70, w_nrr=0.10, w_pl=0.20),
        "reg0.80_wpl_0.30": sim_ss(w_elo=0.60, w_nrr=0.10, w_pl=0.30),
        "reg0.80_wpl_0.40": sim_ss(w_elo=0.50, w_nrr=0.10, w_pl=0.40),
        "reg0.80_wpl_0.50": sim_ss(w_elo=0.45, w_nrr=0.05, w_pl=0.50),
        "reg0.80_pl_only": sim_ss(w_elo=0.0, w_nrr=0.0, w_pl=1.0),
        "reg0.80_elo_only": sim_ss(w_elo=1.0, w_nrr=0.0, w_pl=0.0),
        "reg0.80_wnrr_0.20": sim_ss(w_elo=0.70, w_nrr=0.20, w_pl=0.10),
        "reg0.80_cap_0.5": sim_ss(w_cap=0.5),
        "reg0.80_cap_1.0": sim_ss(w_cap=1.0),
        "reg0.80_cap_1.5": sim_ss(w_cap=1.5),
        "reg0.80_K20": sim_ss(k_val=20.0),
        "reg0.80_K36": sim_ss(k_val=36.0),
        "reg0.80_mov1.5": sim_ss(mov_pow=1.5),
        "reg0.80_mov1.5+wpl0.25": sim_ss(mov_pow=1.5, w_elo=0.65, w_nrr=0.10, w_pl=0.25),
        "reg0.85_wpl0.20": sim_ss(season_reg=0.85, w_elo=0.70, w_nrr=0.10, w_pl=0.20),
        "reg0.85_elo0.8_nrr0.1_pl0.1": sim_ss(season_reg=0.85),
        "reg0.80_nrr_hl120": sim_ss(nrr_hl=120.0),
        "reg0.80_nrr_hl365": sim_ss(nrr_hl=365.0),
        "reg0.80_tempcal": sim_ss(use_temp_cal=True),
    }
    results["w_super_smash"] = {k: _eval_probs(y, p, d, p_s_prod) for k, (y, p, d) in ss_tests.items()}

    for cid, tbl in results.items():
        print(f"\n--- {cid} ---")
        for name, m in sorted(tbl.items(), key=lambda kv: kv[1]["ll"]):
            print(f"  {name:28s} ll={m['ll']:.4f} ({m['dll']:+.4f}) ll25={m['ll_2025p']:.4f} acc={m['acc']:5.1f}% auc={m['auc']:.4f} ece={m['ece']:.4f} p={m.get('p_vs_prod', 0.5):.3f}")
    return results


def run_totals_round2() -> dict[str, Any]:
    """Strictly causal Over/Under & 1st-innings totals backtest for Super Smash, T20I, and ODI."""
    print("\n=== OVER/UNDER (1ST-INNINGS TOTALS) ROUND 2 ===")
    from experiments.rigorous_benchmark import _load_all_feeds, _parse_date
    from wcm.config import load_config
    from wcm.features.team_scope import TeamScopeConfig
    cfg = load_config(ROOT_DIR / "config")
    scope = TeamScopeConfig.from_config(cfg)
    all_rows = _load_all_feeds(cfg, scope)[0]

    def _eval_totals(y: np.ndarray, p: np.ndarray, line: np.ndarray, sigma: float, dts: list[datetime]) -> dict[str, Any]:
        err = y - p
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        bias = float(np.mean(err))
        # Over/Under log loss relative to causal rolling line
        z = (p - line) / max(sigma, 1.0)
        p_over = np.clip(0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0))), 1e-4, 1 - 1e-4)
        y_over = (y > line).astype(float)
        ou_ll = _log_loss(y_over, p_over)
        ou_acc = 100.0 * float(np.mean((p_over >= 0.5) == y_over))
        mask25 = np.array([d.year >= 2025 for d in dts], dtype=bool)
        mae25 = float(np.mean(np.abs(err[mask25]))) if mask25.sum() >= 10 else mae
        return {
            "mae": round(mae, 2),
            "mae_2025p": round(mae25, 2),
            "rmse": round(rmse, 2),
            "bias": round(bias, 2),
            "ou_ll": round(ou_ll, 4),
            "ou_acc": round(ou_acc, 1),
            "n": int(len(y)),
        }

    # --- Super Smash 1st-innings totals ---
    ss = sorted(
        [r for r in all_rows if r.match_format == "t20" and r.is_clean_full and r.source_id == "w_super_smash"],
        key=lambda x: (x.match_date, x.match_id),
    )

    def sim_ss_totals(hl=180.0, prior=8.0, w_bat=0.35, w_bowl=0.35, w_ven=0.35, era_win: int | None = None, toss_adj: float = 0.0):
        split = int(round(0.60 * len(ss)))
        ys, ps, lines, dts = [], [], [], []
        for i in range(split, len(ss)):
            r = ss[i]
            now_dt = _parse_date(r.match_date) or datetime(2025, 1, 1)
            hist = ss[:i]
            ws = np.array([0.5 ** (max(0, (now_dt - (_parse_date(h.match_date) or now_dt)).days) / hl) for h in hist])
            hy = np.array([h.norm_total_runs for h in hist])
            lg_avg = float(np.sum(ws * hy) / max(np.sum(ws), 1e-6))
            if era_win is not None:
                lg_avg = float(np.mean(hy[-era_win:]))
            bat_r, bowl_r, ven_r = [], [], []
            for h, w in zip(hist, ws):
                res = h.norm_total_runs - lg_avg
                if h.batting_team == r.batting_team:
                    bat_r.append((res, w))
                if h.bowling_team == r.bowling_team:
                    bowl_r.append((res, w))
                if r.venue and h.venue == r.venue:
                    ven_r.append((res, w))
            def sh(pairs):
                return sum(v * w for v, w in pairs) / (sum(w for _, w in pairs) + prior) if pairs else 0.0
            pred = lg_avg + w_bat * sh(bat_r) + w_bowl * sh(bowl_r) + w_ven * sh(ven_r)
            if toss_adj != 0.0:
                pred += toss_adj * (1.0 if r.chose_to_bat else -1.0)
            ys.append(r.norm_total_runs)
            ps.append(pred)
            lines.append(lg_avg)
            dts.append(now_dt)
        sig = float(np.std(np.array(ys) - np.array(ps)))
        return _eval_totals(np.array(ys), np.array(ps), np.array(lines), sig, dts)

    # --- T20I & ODI venue/home check on 1st-innings totals ---
    def sim_intl_totals(fmt: str, home_runs_bonus: float = 0.0, venue_w: float = 0.0, hl: float = 180.0, prior: float = 6.0):
        rows = sorted(
            [r for r in all_rows if r.match_format == fmt and r.is_clean_full and r.is_international and r.is_top10_pair],
            key=lambda x: (x.match_date, x.match_id),
        )
        split = int(round(0.60 * len(rows)))
        ys, ps, lines, dts = [], [], [], []
        for i in range(split, len(rows)):
            r = rows[i]
            now_dt = _parse_date(r.match_date) or datetime(2025, 1, 1)
            hist = rows[:i]
            ws = np.array([0.5 ** (max(0, (now_dt - (_parse_date(h.match_date) or now_dt)).days) / hl) for h in hist])
            hy = np.array([h.norm_total_runs for h in hist])
            lg_avg = float(np.sum(ws * hy) / max(np.sum(ws), 1e-6))
            bat_r, bowl_r, ven_r = [], [], []
            for h, w in zip(hist, ws):
                res = h.norm_total_runs - lg_avg
                if h.batting_team == r.batting_team:
                    bat_r.append((res, w))
                if h.bowling_team == r.bowling_team:
                    bowl_r.append((res, w))
                if r.venue and h.venue == r.venue:
                    ven_r.append((res, w))
            def sh(pairs):
                return sum(v * w for v, w in pairs) / (sum(w for _, w in pairs) + prior) if pairs else 0.0
            pred = lg_avg + 0.45 * sh(bat_r) + 0.45 * sh(bowl_r) + venue_w * sh(ven_r)
            if home_runs_bonus != 0.0:
                ht = infer_home_team_v2(r.venue)
                if ht == r.batting_team:
                    pred += home_runs_bonus
                elif ht == r.bowling_team:
                    pred -= home_runs_bonus
            ys.append(r.norm_total_runs)
            ps.append(pred)
            lines.append(lg_avg)
            dts.append(now_dt)
        sig = float(np.std(np.array(ys) - np.array(ps)))
        return _eval_totals(np.array(ys), np.array(ps), np.array(lines), sig, dts)

    out = {
        "w_super_smash": {
            "PROD (hl180,p8,0.35/0.35/0.35)": sim_ss_totals(180, 8, 0.35, 0.35, 0.35),
            "hl365_p8_0.35": sim_ss_totals(365, 8, 0.35, 0.35, 0.35),
            "hl730_p8_0.35": sim_ss_totals(730, 8, 0.35, 0.35, 0.35),
            "hl365_p6_0.5/0.5/0.35": sim_ss_totals(365, 6, 0.50, 0.50, 0.35),
            "hl365_p8_0.3/0.3/0.6": sim_ss_totals(365, 8, 0.30, 0.30, 0.60),
            "hl365_p5_0.4/0.4/0.5": sim_ss_totals(365, 5, 0.40, 0.40, 0.50),
            "hl365_p12_0.25/0.25/0.25": sim_ss_totals(365, 12, 0.25, 0.25, 0.25),
            "hl180_venue_only_0.5": sim_ss_totals(180, 8, 0.0, 0.0, 0.50),
            "hl365_venue_only_0.6": sim_ss_totals(365, 6, 0.0, 0.0, 0.60),
            "hl180_team_only_0.35": sim_ss_totals(180, 8, 0.35, 0.35, 0.0),
            "hl365_era25": sim_ss_totals(365, 8, 0.35, 0.35, 0.35, era_win=25),
            "hl180_toss_adj_+4": sim_ss_totals(180, 8, 0.35, 0.35, 0.35, toss_adj=4.0),
            "hl180_toss_adj_-4": sim_ss_totals(180, 8, 0.35, 0.35, 0.35, toss_adj=-4.0),
            "hl365_p10_0.5/0.5/0.5": sim_ss_totals(365, 10, 0.50, 0.50, 0.50),
        },
        "t20i": {
            "base (no venue, no home)": sim_intl_totals("t20", 0.0, 0.0),
            "venue_w_0.25": sim_intl_totals("t20", 0.0, 0.25),
            "venue_w_0.40": sim_intl_totals("t20", 0.0, 0.40),
            "venue_w_0.60": sim_intl_totals("t20", 0.0, 0.60),
            "home_bonus_+4": sim_intl_totals("t20", 4.0, 0.0),
            "home_bonus_+6": sim_intl_totals("t20", 6.0, 0.0),
            "home_bonus_+6+ven0.4": sim_intl_totals("t20", 6.0, 0.40),
        },
        "odi": {
            "base (no venue, no home)": sim_intl_totals("odi", 0.0, 0.0),
            "venue_w_0.25": sim_intl_totals("odi", 0.0, 0.25),
            "venue_w_0.40": sim_intl_totals("odi", 0.0, 0.40),
            "home_bonus_+8": sim_intl_totals("odi", 8.0, 0.0),
            "home_bonus_+12": sim_intl_totals("odi", 12.0, 0.0),
            "home_bonus_+12+ven0.25": sim_intl_totals("odi", 12.0, 0.25),
        },
    }

    for cid, tbl in out.items():
        print(f"\n--- {cid} (totals) ---")
        for name, m in sorted(tbl.items(), key=lambda kv: kv[1]["mae"]):
            print(f"  {name:32s} mae={m['mae']:5.2f} mae25={m['mae_2025p']:5.2f} rmse={m['rmse']:5.2f} bias={m['bias']:+5.2f} ou_ll={m['ou_ll']:.4f} ou_acc={m['ou_acc']:5.1f}%")
    return out


def main() -> None:
    ml = run_moneyline_round2()
    tot = run_totals_round2()
    OUT_PATH.write_text(json.dumps({"moneyline": ml, "totals": tot}, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()
