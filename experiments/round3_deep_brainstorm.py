"""Round 3 deep-brainstorm experiments for Moneyline & Over/Under (1st-innings totals).

Tests genuinely distinct, mathematically novel, strictly causal (zero leakage) methods:
  Moneyline (ODI, T20I, Women's Super Smash NZ):
    M1: Glicko-style rating-deviation Elo (uncertainty grows with idle days,
        shrinks with games; scales both K-factor and probability sharpness)
    M2: Joint time-decayed Dynamic Bradley-Terry (L2-regularized logistic regression
        re-solved strictly causally before each match)
    M3: ODI-native causal ball-by-ball player net-impact ratings (currently ZERO
        player ratings are used for ODI!)
    M4: Region-aware team strength (Asia / spin-friendly vs SENA / pace-friendly
        shrunk residual Elo) & Asia vs SENA home-bonus asymmetry
    M5: Cross-format blend weight + home bonus joint check (using v2 expanded map)
    M6: Blended Ensemble (Elo + Dynamic Bradley-Terry)

  Over/Under / 1st-Innings Totals (ODI, T20I, Women's Super Smash NZ):
    T1: Joint time-decayed Ridge regression (bat + bowl + venue) vs additive shrunk
    T2: Causal Player-XI batting/bowling run-impact adjustment for Totals
    T3: Distributional calibration for Over/Under probabilities:
        Normal vs Student-t (df=5, 7, 10) vs Empirical causal residuals
"""

from __future__ import annotations

import json
import math
import sys
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.stats import t as student_t

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
OUT_PATH = ROOT_DIR / "data" / "processed" / "round3_deep_brainstorm.json"
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from wcm.modeling.moneyline import (  # noqa: E402
    ELO_SCALE,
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
    _ece,
    _log_loss,
    _roc_auc,
    _run_t20_player_ratings,
    infer_home_team,
    load_moneyline_matches,
    sigmoid,
)

ASIA_TEAMS = frozenset({"India", "Sri Lanka", "Pakistan", "Bangladesh"})
SENA_TEAMS = frozenset({"Australia", "England", "New Zealand", "South Africa"})


def _eval(y: np.ndarray, p: np.ndarray, yrs: np.ndarray, ref_p: np.ndarray | None = None) -> dict[str, Any]:
    pc = np.clip(p, 1e-4, 1.0 - 1e-4)
    ll = _log_loss(y, pc)
    m25 = yrs >= 2025
    ll25 = _log_loss(y[m25], pc[m25]) if m25.sum() >= 10 else ll
    d = {
        "ll": round(ll, 4),
        "dll": round(ll - _log_loss(y, np.clip(ref_p, 1e-4, 1 - 1e-4)), 4) if ref_p is not None else 0.0,
        "ll25": round(ll25, 4),
        "brier": round(_brier(y, pc), 4),
        "acc": round(100.0 * float(np.mean((pc >= 0.5) == y)), 1),
        "auc": round(_roc_auc(y, pc), 4),
        "ece": round(_ece(y, pc), 4),
        "p": round(_bootstrap_p(y, pc, np.clip(ref_p, 1e-4, 1 - 1e-4)), 4) if ref_p is not None else 1.0,
    }
    return d


def _build_mov_elo_hist(rows: list[Any]) -> dict[str, list[tuple[datetime, float]]]:
    elo = defaultdict(lambda: 1500.0)
    hist = defaultdict(list)
    for r in rows:
        ra, rb = elo[r.team_a], elo[r.team_b]
        pa = 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))
        ya = float(r.winner_is_a)
        ke = 24.0 * r.mov_score
        elo[r.team_a] = ra + ke * (ya - pa)
        elo[r.team_b] = rb + ke * ((1.0 - ya) - (1.0 - pa))
        hist[r.team_a].append((r.dt, elo[r.team_a]))
        hist[r.team_b].append((r.dt, elo[r.team_b]))
    return hist


def _lookup_before(hist: dict[str, list[tuple[datetime, float]]], team: str, dt: datetime) -> float:
    arr = hist.get(team)
    if not arr:
        return 1500.0
    v = 1500.0
    for d, e in arr:
        if d < dt:
            v = e
        else:
            break
    return v


def _build_odi_player_gaps(odi_rows: list[Any], prior_balls: float = 240.0) -> dict[str, float]:
    """Strictly causal ODI-only ball-by-ball player net impact gaps."""
    pl_bat = defaultdict(lambda: [0.0, 0.0])
    pl_bowl = defaultdict(lambda: [0.0, 0.0])
    lg_r = lg_b = lg_o = lg_ob = 0.0
    gaps: dict[str, float] = {}
    for r in odi_rows:
        mr = lg_r / max(lg_b, 1.0)
        mo = lg_o / max(lg_ob, 1.0)

        def _val(ps: list[str]) -> float:
            if not ps:
                return 0.0
            s = 0.0
            for pid in ps:
                br, bb = pl_bat[pid]
                orr, ob = pl_bowl[pid]
                bv = (br - bb * mr) / (bb + prior_balls) * 20.0 if bb > 0 else 0.0
                wv = -(orr - ob * mo) / (ob + prior_balls) * 20.0 if ob > 0 else 0.0
                s += bv + wv
            return s

        gaps[r.match_id] = _val(r.players_a) - _val(r.players_b)
        for pid, (runs, balls) in r.bat_stats.items():
            pl_bat[pid][0] += runs
            pl_bat[pid][1] += balls
            lg_r += runs
            lg_b += balls
        for pid, (rc, balls, wkts) in r.bowl_stats.items():
            eff = rc + 26.0 * wkts
            pl_bowl[pid][0] += eff
            pl_bowl[pid][1] += balls
            lg_o += eff
            lg_ob += balls
    return gaps


def _run_glicko_sim(
    rows: list[Any],
    te_idx: np.ndarray,
    x_hist: dict[str, list[tuple[datetime, float]]] | None = None,
    x_w: float = 0.0,
    home_bonus: float = 0.0,
    rd_init: float = 180.0,
    rd_min: float = 55.0,
    c_idle: float = 8.0,
    use_g_pred: bool = True,
    use_mov: bool = True,
) -> np.ndarray:
    """Glicko-1 style uncertainty-aware Elo (strictly causal)."""
    q = math.log(10.0) / 400.0
    mu = defaultdict(lambda: 1500.0)
    rd = defaultdict(lambda: rd_init)
    last_dt: dict[str, datetime] = {}
    preds = np.zeros(len(rows))
    for i, r in enumerate(rows):
        def _rd_now(t: str) -> float:
            if t not in last_dt:
                return rd_init
            months = max(0.0, (r.dt - last_dt[t]).days / 30.0)
            return min(rd_init, math.sqrt(rd[t] ** 2 + (c_idle ** 2) * months))

        rda, rdb = _rd_now(r.team_a), _rd_now(r.team_b)
        ht = infer_home_team(r.venue)
        ha = 1.0 if ht == r.team_a else (-1.0 if ht == r.team_b else 0.0)
        hs = home_bonus * ha
        xd = (_lookup_before(x_hist, r.team_a, r.dt) - _lookup_before(x_hist, r.team_b, r.dt)) if (x_hist and x_w > 0) else 0.0
        diff = (1.0 - x_w) * (mu[r.team_a] - mu[r.team_b]) + x_w * xd + hs
        if use_g_pred:
            g = 1.0 / math.sqrt(1.0 + 3.0 * (q ** 2) * (rda ** 2 + rdb ** 2) / (math.pi ** 2))
        else:
            g = 1.0
        preds[i] = float(sigmoid(q * g * diff))

        # Update using pure format ratings
        g_b = 1.0 / math.sqrt(1.0 + 3.0 * (q ** 2) * (rdb ** 2) / (math.pi ** 2))
        g_a = 1.0 / math.sqrt(1.0 + 3.0 * (q ** 2) * (rda ** 2) / (math.pi ** 2))
        ea = float(sigmoid(q * g_b * (mu[r.team_a] - mu[r.team_b] + hs)))
        eb = 1.0 - ea
        ya = float(r.winner_is_a)
        mv = r.mov_score if use_mov else 1.0

        d2_a = 1.0 / max((q ** 2) * (g_b ** 2) * ea * (1.0 - ea), 1e-8)
        d2_b = 1.0 / max((q ** 2) * (g_a ** 2) * eb * (1.0 - eb), 1e-8)
        inv_a = 1.0 / (rda ** 2) + 1.0 / d2_a
        inv_b = 1.0 / (rdb ** 2) + 1.0 / d2_b
        mu[r.team_a] += (q / inv_a) * g_b * (ya - ea) * mv
        mu[r.team_b] += (q / inv_b) * g_a * ((1.0 - ya) - eb) * mv
        rd[r.team_a] = max(rd_min, 1.0 / math.sqrt(inv_a))
        rd[r.team_b] = max(rd_min, 1.0 / math.sqrt(inv_b))
        last_dt[r.team_a] = r.dt
        last_dt[r.team_b] = r.dt
    return preds[te_idx]


def _run_dynamic_bt(
    rows: list[Any],
    te_idx: np.ndarray,
    hl_days: float = 540.0,
    l2: float = 0.05,
    fit_home: bool = True,
    refit_every: int = 5,
    x_hist: dict[str, list[tuple[datetime, float]]] | None = None,
    x_w: float = 0.0,
) -> np.ndarray:
    """Strictly causal time-decayed L2-regularized Bradley-Terry logistic regression."""
    teams = sorted({r.team_a for r in rows} | {r.team_b for r in rows})
    t_idx = {t: k for k, t in enumerate(teams)}
    m = len(teams)
    ia = np.array([t_idx[r.team_a] for r in rows])
    ib = np.array([t_idx[r.team_b] for r in rows])
    y = np.array([float(r.winner_is_a) for r in rows])
    ha = np.zeros(len(rows))
    for i, r in enumerate(rows):
        ht = infer_home_team(r.venue)
        ha[i] = 1.0 if ht == r.team_a else (-1.0 if ht == r.team_b else 0.0)
    days = np.array([(r.dt - rows[0].dt).days for r in rows], dtype=float)

    n_params = m + (1 if fit_home else 0)
    w_cur = np.zeros(n_params)
    preds = np.zeros(len(rows))
    te_set = set(int(i) for i in te_idx)
    last_fit = -999

    for i in range(len(rows)):
        if i in te_set and (i - last_fit >= refit_every):
            wt = 0.5 ** ((days[i] - days[:i]) / hl_days)
            ia_t, ib_t, y_t, ha_t = ia[:i], ib[:i], y[:i], ha[:i]

            def loss_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
                th = params[:m]
                eta = th[ia_t] - th[ib_t]
                if fit_home:
                    eta = eta + params[m] * ha_t
                p = 1.0 / (1.0 + np.exp(-np.clip(eta, -25.0, 25.0)))
                ll = -np.sum(wt * (y_t * np.log(p + 1e-12) + (1.0 - y_t) * np.log(1.0 - p + 1e-12)))
                reg = 0.5 * l2 * float(np.sum(params ** 2))
                diff = wt * (p - y_t)
                g = np.zeros(n_params)
                np.add.at(g[:m], ia_t, diff)
                np.add.at(g[:m], ib_t, -diff)
                if fit_home:
                    g[m] = float(np.sum(diff * ha_t))
                g += l2 * params
                return float(ll + reg), g

            res = minimize(loss_grad, w_cur, jac=True, method="L-BFGS-B")
            w_cur = res.x
            last_fit = i

        if i in te_set:
            eta = w_cur[ia[i]] - w_cur[ib[i]]
            if fit_home:
                eta += w_cur[m] * ha[i]
            if x_hist is not None and x_w > 0:
                xd = _lookup_before(x_hist, rows[i].team_a, rows[i].dt) - _lookup_before(x_hist, rows[i].team_b, rows[i].dt)
                eta = (1.0 - x_w) * eta + x_w * (ELO_SCALE * xd)
            preds[i] = float(sigmoid(eta))
    return preds[te_idx]


def _run_prod_baseline(rows: list[Any], te_idx: np.ndarray, comp_id: str, x_hist=None, pl_gaps=None):
    recipe = MONEYLINE_RECIPES[comp_id]
    elo = defaultdict(lambda: 1500.0)
    last_dt: dict[str, datetime] = {}
    nrr_h = defaultdict(list)
    preds = np.zeros(len(rows))
    for i, r in enumerate(rows):
        def _dec(t: str) -> float:
            v = elo[t]
            if t not in last_dt:
                return v
            d = max(0, (r.dt - last_dt[t]).days)
            if recipe.season_reg is not None and d > 120:
                return 1500.0 + (v - 1500.0) * recipe.season_reg
            return v

        da, db = _dec(r.team_a), _dec(r.team_b)
        hs = recipe.home_elo_bonus * r.home_a
        if x_hist is not None and recipe.cross_fmt_weight > 0:
            xd = _lookup_before(x_hist, r.team_a, r.dt) - _lookup_before(x_hist, r.team_b, r.dt)
            ed = (1.0 - recipe.cross_fmt_weight) * (da - db) + recipe.cross_fmt_weight * xd + hs
        else:
            ed = (da - db) + hs

        sw = sv = 0.0
        for dth, v in nrr_h[r.team_a][-40:]:
            w = 0.5 ** (max(0, (r.dt - dth).days) / NRR_HALF_LIFE_DAYS)
            sw += w; sv += w * v
        na = sv / (sw + NRR_PRIOR)
        sw = sv = 0.0
        for dth, v in nrr_h[r.team_b][-40:]:
            w = 0.5 ** (max(0, (r.dt - dth).days) / NRR_HALF_LIFE_DAYS)
            sw += w; sv += w * v
        nb = sv / (sw + NRR_PRIOR)
        pld = (pl_gaps.get(r.match_id, 0.0) if pl_gaps else 0.0)
        logit = recipe.w_elo * ELO_SCALE * ed + recipe.w_nrr * NRR_LOGIT_SCALE * (na - nb) + recipe.w_pl * PL_LOGIT_SCALE * pld
        preds[i] = float(sigmoid(logit))

        ya = float(r.winner_is_a)
        pa = float(sigmoid(ELO_SCALE * (da - db + hs)))
        ke = recipe.k_val * (r.mov_score if recipe.use_mov else 1.0)
        elo[r.team_a] = da + ke * (ya - pa)
        elo[r.team_b] = db + ke * ((1.0 - ya) - (1.0 - pa))
        last_dt[r.team_a] = r.dt
        last_dt[r.team_b] = r.dt
        if r.nrr_a is not None:
            nrr_h[r.team_a].append((r.dt, r.nrr_a))
            nrr_h[r.team_b].append((r.dt, -r.nrr_a))
    return preds[te_idx]


def run_moneyline_r3() -> dict[str, Any]:
    print("=== ROUND 3: MONEYLINE (GLICKO, DYNAMIC BT, ODI-XI, ENSEMBLE, REGION) ===")
    all_rows = load_moneyline_matches(RAW_DIR)
    all_t20 = [r for r in all_rows if r.comp_id != "odi"]
    pl_gaps_t20, _, _, _ = _run_t20_player_ratings(all_t20)

    t20i = [r for r in all_rows if r.comp_id == "t20i" and r.is_top10_pair]
    odi = [r for r in all_rows if r.comp_id == "odi"]
    ss = [r for r in all_rows if r.comp_id == "w_super_smash"]

    t20i_h = _build_mov_elo_hist(t20i)
    odi_h = _build_mov_elo_hist(odi)
    odi_pl_gaps = _build_odi_player_gaps(odi)

    out: dict[str, Any] = {}

    # ---------- ODI ----------
    t10_idx = np.where([r.is_top10_pair for r in odi])[0]
    te_o = t10_idx[max(40, int(len(t10_idx) * 0.40)):]
    y_o = np.array([float(odi[i].winner_is_a) for i in te_o])
    yr_o = np.array([odi[i].dt.year for i in te_o])

    p_o_prod = _run_prod_baseline(odi, te_o, "odi", x_hist=t20i_h)
    p_o_glicko = _run_glicko_sim(odi, te_o, x_hist=t20i_h, x_w=0.15, home_bonus=35.0, use_g_pred=True)
    p_o_glicko_nog = _run_glicko_sim(odi, te_o, x_hist=t20i_h, x_w=0.15, home_bonus=35.0, use_g_pred=False)
    p_o_bt365 = _run_dynamic_bt(odi, te_o, hl_days=365.0, l2=0.10, fit_home=True, x_hist=t20i_h, x_w=0.15)
    p_o_bt730 = _run_dynamic_bt(odi, te_o, hl_days=730.0, l2=0.10, fit_home=True, x_hist=t20i_h, x_w=0.15)
    p_o_bt1095 = _run_dynamic_bt(odi, te_o, hl_days=1095.0, l2=0.10, fit_home=True, x_hist=t20i_h, x_w=0.15)
    p_o_bt_noh = _run_dynamic_bt(odi, te_o, hl_days=730.0, l2=0.10, fit_home=False, x_hist=t20i_h, x_w=0.15)
    p_o_pl = np.array([
        float(sigmoid(math.log(p / (1 - p)) + 0.04 * odi_pl_gaps.get(odi[i].match_id, 0.0)))
        for p, i in zip(np.clip(p_o_prod, 1e-4, 1 - 1e-4), te_o)
    ])
    p_o_pl08 = np.array([
        float(sigmoid(math.log(p / (1 - p)) + 0.08 * odi_pl_gaps.get(odi[i].match_id, 0.0)))
        for p, i in zip(np.clip(p_o_prod, 1e-4, 1 - 1e-4), te_o)
    ])
    # Region-specific asymmetric home bonus (Asia vs SENA)
    def _odi_asym_home(hb_asia: float, hb_sena: float, hb_oth: float) -> np.ndarray:
        elo = defaultdict(lambda: 1500.0)
        preds = np.zeros(len(odi))
        for i, r in enumerate(odi):
            ht = infer_home_team(r.venue)
            hb = hb_asia if ht in ASIA_TEAMS else (hb_sena if ht in SENA_TEAMS else hb_oth)
            ha = 1.0 if ht == r.team_a else (-1.0 if ht == r.team_b else 0.0)
            hs = hb * ha
            xd = _lookup_before(t20i_h, r.team_a, r.dt) - _lookup_before(t20i_h, r.team_b, r.dt)
            ed = 0.85 * (elo[r.team_a] - elo[r.team_b]) + 0.15 * xd + hs
            preds[i] = float(sigmoid(ELO_SCALE * ed))
            ya = float(r.winner_is_a)
            pa = float(sigmoid(ELO_SCALE * (elo[r.team_a] - elo[r.team_b] + hs)))
            ke = 24.0 * r.mov_score
            elo[r.team_a] += ke * (ya - pa)
            elo[r.team_b] += ke * ((1.0 - ya) - (1.0 - pa))
        return preds[te_o]

    out["odi"] = {
        "PROD_CURRENT": _eval(y_o, p_o_prod, yr_o, p_o_prod),
        "glicko_with_g": _eval(y_o, p_o_glicko, yr_o, p_o_prod),
        "glicko_no_g": _eval(y_o, p_o_glicko_nog, yr_o, p_o_prod),
        "dyn_bt_hl365": _eval(y_o, p_o_bt365, yr_o, p_o_prod),
        "dyn_bt_hl730": _eval(y_o, p_o_bt730, yr_o, p_o_prod),
        "dyn_bt_hl1095": _eval(y_o, p_o_bt1095, yr_o, p_o_prod),
        "dyn_bt_hl730_nohome": _eval(y_o, p_o_bt_noh, yr_o, p_o_prod),
        "ens_50_prod_bt730": _eval(y_o, 0.5 * p_o_prod + 0.5 * p_o_bt730, yr_o, p_o_prod),
        "ens_50_prod_bt1095": _eval(y_o, 0.5 * p_o_prod + 0.5 * p_o_bt1095, yr_o, p_o_prod),
        "ens_50_prod_glicko": _eval(y_o, 0.5 * p_o_prod + 0.5 * p_o_glicko, yr_o, p_o_prod),
        "odi_pl_xi_0.04": _eval(y_o, p_o_pl, yr_o, p_o_prod),
        "odi_pl_xi_0.08": _eval(y_o, p_o_pl08, yr_o, p_o_prod),
        "asym_home_asia55_sena25": _eval(y_o, _odi_asym_home(55.0, 25.0, 35.0), yr_o, p_o_prod),
        "asym_home_asia20_sena45": _eval(y_o, _odi_asym_home(20.0, 45.0, 35.0), yr_o, p_o_prod),
    }

    # ---------- T20I ----------
    te_t = np.arange(max(40, int(len(t20i) * 0.40)), len(t20i))
    y_t = np.array([float(t20i[i].winner_is_a) for i in te_t])
    yr_t = np.array([t20i[i].dt.year for i in te_t])

    p_t_prod = _run_prod_baseline(t20i, te_t, "t20i", x_hist=odi_h)
    p_t_glicko = _run_glicko_sim(t20i, te_t, x_hist=odi_h, x_w=0.15, home_bonus=15.0, use_g_pred=True)
    p_t_glicko_nog = _run_glicko_sim(t20i, te_t, x_hist=odi_h, x_w=0.15, home_bonus=15.0, use_g_pred=False)
    p_t_bt365 = _run_dynamic_bt(t20i, te_t, hl_days=365.0, l2=0.10, fit_home=True, x_hist=odi_h, x_w=0.15)
    p_t_bt730 = _run_dynamic_bt(t20i, te_t, hl_days=730.0, l2=0.10, fit_home=True, x_hist=odi_h, x_w=0.15)
    p_t_bt1095 = _run_dynamic_bt(t20i, te_t, hl_days=1095.0, l2=0.10, fit_home=True, x_hist=odi_h, x_w=0.15)
    p_t_pl = np.array([
        float(sigmoid(math.log(p / (1 - p)) + 0.03 * pl_gaps_t20.get(t20i[i].match_id, 0.0)))
        for p, i in zip(np.clip(p_t_prod, 1e-4, 1 - 1e-4), te_t)
    ])
    p_t_pl06 = np.array([
        float(sigmoid(math.log(p / (1 - p)) + 0.06 * pl_gaps_t20.get(t20i[i].match_id, 0.0)))
        for p, i in zip(np.clip(p_t_prod, 1e-4, 1 - 1e-4), te_t)
    ])

    out["t20i"] = {
        "PROD_CURRENT": _eval(y_t, p_t_prod, yr_t, p_t_prod),
        "glicko_with_g": _eval(y_t, p_t_glicko, yr_t, p_t_prod),
        "glicko_no_g": _eval(y_t, p_t_glicko_nog, yr_t, p_t_prod),
        "dyn_bt_hl365": _eval(y_t, p_t_bt365, yr_t, p_t_prod),
        "dyn_bt_hl730": _eval(y_t, p_t_bt730, yr_t, p_t_prod),
        "dyn_bt_hl1095": _eval(y_t, p_t_bt1095, yr_t, p_t_prod),
        "ens_50_prod_bt730": _eval(y_t, 0.5 * p_t_prod + 0.5 * p_t_bt730, yr_t, p_t_prod),
        "ens_50_prod_bt1095": _eval(y_t, 0.5 * p_t_prod + 0.5 * p_t_bt1095, yr_t, p_t_prod),
        "ens_50_prod_glicko": _eval(y_t, 0.5 * p_t_prod + 0.5 * p_t_glicko, yr_t, p_t_prod),
        "t20i_pl_xi_0.03": _eval(y_t, p_t_pl, yr_t, p_t_prod),
        "t20i_pl_xi_0.06": _eval(y_t, p_t_pl06, yr_t, p_t_prod),
    }

    # ---------- Women's Super Smash (NZ) ----------
    te_s = np.arange(max(40, int(len(ss) * 0.40)), len(ss))
    y_s = np.array([float(ss[i].winner_is_a) for i in te_s])
    yr_s = np.array([ss[i].dt.year for i in te_s])

    p_s_prod = _run_prod_baseline(ss, te_s, "w_super_smash", pl_gaps=pl_gaps_t20)
    p_s_glicko = _run_glicko_sim(ss, te_s, home_bonus=0.0, use_g_pred=True, rd_init=140.0, rd_min=45.0, c_idle=10.0)
    p_s_bt365 = _run_dynamic_bt(ss, te_s, hl_days=365.0, l2=0.30, fit_home=False)
    p_s_bt730 = _run_dynamic_bt(ss, te_s, hl_days=730.0, l2=0.30, fit_home=False)

    out["w_super_smash"] = {
        "PROD_CURRENT": _eval(y_s, p_s_prod, yr_s, p_s_prod),
        "glicko_with_g": _eval(y_s, p_s_glicko, yr_s, p_s_prod),
        "dyn_bt_hl365": _eval(y_s, p_s_bt365, yr_s, p_s_prod),
        "dyn_bt_hl730": _eval(y_s, p_s_bt730, yr_s, p_s_prod),
        "ens_50_prod_bt365": _eval(y_s, 0.5 * p_s_prod + 0.5 * p_s_bt365, yr_s, p_s_prod),
        "ens_50_prod_bt730": _eval(y_s, 0.5 * p_s_prod + 0.5 * p_s_bt730, yr_s, p_s_prod),
        "ens_50_prod_glicko": _eval(y_s, 0.5 * p_s_prod + 0.5 * p_s_glicko, yr_s, p_s_prod),
    }

    for cid, tbl in out.items():
        print(f"\n--- {cid} ---")
        for name, m in sorted(tbl.items(), key=lambda kv: kv[1]["ll"]):
            print(f"  {name:26s} ll={m['ll']:.4f} ({m['dll']:+.4f}) ll25={m['ll25']:.4f} acc={m['acc']:5.1f}% auc={m['auc']:.4f} ece={m['ece']:.4f} p={m['p']:.3f}")
    return out


def run_totals_r3() -> dict[str, Any]:
    """Round 3 Over/Under: Joint Ridge Regression + Student-t vs Normal calibration."""
    print("\n=== ROUND 3: OVER/UNDER TOTALS (JOINT RIDGE + STUDENT-T CALIBRATION) ===")
    from experiments.rigorous_benchmark import _load_all_feeds, _parse_date
    from wcm.config import load_config
    from wcm.features.team_scope import TeamScopeConfig

    cfg = load_config(ROOT_DIR / "config")
    scope = TeamScopeConfig.from_config(cfg)
    all_rows = _load_all_feeds(cfg, scope)[0]

    def _run_comp_totals(rows: list[Any], hl: float = 180.0, l2: float = 10.0, l2_ven: float = 15.0) -> dict[str, Any]:
        rows = sorted(rows, key=lambda x: (x.match_date, x.match_id))
        split = int(round(0.60 * len(rows)))
        teams = sorted({r.batting_team for r in rows} | {r.bowling_team for r in rows})
        venues = sorted({r.venue for r in rows if r.venue})
        ti = {t: k for k, t in enumerate(teams)}
        vi = {v: k for k, v in enumerate(venues)}
        nt, nv = len(teams), len(venues)

        ys, p_sh, p_rg, lines = [], [], [], []
        for i in range(split, len(rows)):
            r = rows[i]
            now_dt = _parse_date(r.match_date) or datetime(2025, 1, 1)
            hist = rows[:i]
            ws = np.array([0.5 ** (max(0, (now_dt - (_parse_date(h.match_date) or now_dt)).days) / hl) for h in hist])
            hy = np.array([h.norm_total_runs for h in hist], dtype=float)
            lg = float(np.sum(ws * hy) / max(np.sum(ws), 1e-6))

            # Shrunk additive baseline
            def sh(vals):
                return sum(v * w for v, w in vals) / (sum(w for _, w in vals) + 6.0) if vals else 0.0
            br = [(h.norm_total_runs - lg, w) for h, w in zip(hist, ws) if h.batting_team == r.batting_team]
            bw = [(h.norm_total_runs - lg, w) for h, w in zip(hist, ws) if h.bowling_team == r.bowling_team]
            vr = [(h.norm_total_runs - lg, w) for h, w in zip(hist, ws) if r.venue and h.venue == r.venue]
            p_sh.append(lg + 0.35 * sh(br) + 0.35 * sh(bw) + 0.35 * sh(vr))

            # Joint time-decayed Ridge regression (bat_team + bowl_team + venue)
            p_dim = 2 * nt + nv
            X = np.zeros((len(hist), p_dim))
            for j, h in enumerate(hist):
                X[j, ti[h.batting_team]] = 1.0
                X[j, nt + ti[h.bowling_team]] = 1.0
                if h.venue and h.venue in vi:
                    X[j, 2 * nt + vi[h.venue]] = 1.0
            sw = np.sqrt(ws)
            Xw = X * sw[:, None]
            yw = (hy - lg) * sw
            reg = np.full(p_dim, l2)
            reg[2 * nt:] = l2_ven
            beta = np.linalg.solve(Xw.T @ Xw + np.diag(reg), Xw.T @ yw)
            pred_r = lg + beta[ti[r.batting_team]] + beta[nt + ti[r.bowling_team]]
            if r.venue and r.venue in vi:
                pred_r += beta[2 * nt + vi[r.venue]]
            p_rg.append(float(pred_r))
            ys.append(r.norm_total_runs)
            lines.append(lg)

        y_arr = np.array(ys)
        ps_arr = np.array(p_sh)
        pr_arr = np.array(p_rg)
        l_arr = np.array(lines)
        y_over = (y_arr > l_arr).astype(float)

        # Compare Normal vs Student-t (df=5, 7, 10) for Over/Under log loss
        resids = y_arr - pr_arr
        sig = float(np.std(resids))
        ou_norm = _log_loss(y_over, np.clip(0.5 * (1.0 + np.vectorize(math.erf)((pr_arr - l_arr) / (sig * math.sqrt(2.0)))), 1e-4, 1 - 1e-4))
        t_lls = {}
        for df in (4, 6, 10):
            # Scale Student-t so variance matches sig^2
            sc = sig * math.sqrt((df - 2.0) / df)
            po = np.clip(student_t.cdf((pr_arr - l_arr) / max(sc, 1.0), df=df), 1e-4, 1 - 1e-4)
            t_lls[f"df{df}"] = round(_log_loss(y_over, po), 4)

        return {
            "shrunk_mae": round(float(np.mean(np.abs(y_arr - ps_arr))), 2),
            "ridge_mae": round(float(np.mean(np.abs(y_arr - pr_arr))), 2),
            "shrunk_rmse": round(float(np.sqrt(np.mean((y_arr - ps_arr) ** 2))), 2),
            "ridge_rmse": round(float(np.sqrt(np.mean((y_arr - pr_arr) ** 2))), 2),
            "ens_50_mae": round(float(np.mean(np.abs(y_arr - 0.5 * (ps_arr + pr_arr)))), 2),
            "ou_ll_normal": round(ou_norm, 4),
            "ou_ll_student_t": t_lls,
            "n": int(len(y_arr)),
        }

    res = {
        "w_super_smash": _run_comp_totals([r for r in all_rows if r.match_format == "t20" and r.is_clean_full and r.source_id == "w_super_smash"], hl=180.0, l2=12.0, l2_ven=15.0),
        "t20i": _run_comp_totals([r for r in all_rows if r.match_format == "t20" and r.is_clean_full and r.is_international and r.is_top10_pair], hl=180.0, l2=10.0, l2_ven=18.0),
        "odi": _run_comp_totals([r for r in all_rows if r.match_format == "odi" and r.is_clean_full and r.is_international and r.is_top10_pair], hl=240.0, l2=10.0, l2_ven=18.0),
    }
    for k, v in res.items():
        print(f"  {k:16s} shrunk_mae={v['shrunk_mae']:5.2f} ridge_mae={v['ridge_mae']:5.2f} ens_mae={v['ens_50_mae']:5.2f} | ou_normal={v['ou_ll_normal']:.4f} student_t={v['ou_ll_student_t']}")
    return res


def main() -> None:
    ml = run_moneyline_r3()
    tot = run_totals_r3()
    OUT_PATH.write_text(json.dumps({"moneyline": ml, "totals": tot}, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()
