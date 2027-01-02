"""Round 2 Men's BBL Moneyline deep dive: MOV-Elo + Home + Glicko-1 + Season Reset + Bootstrap p-values."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.men_bbl_research import (
    ELO_SCALE,
    MatchRow,
    brier,
    compute_player_gaps,
    ece,
    load_all_t20,
    log_loss,
    roc_auc,
    sigmoid,
)


def bootstrap_p(y: np.ndarray, p_new: np.ndarray, p_ref: np.ndarray, n_boot: int = 2000) -> float:
    rng = np.random.default_rng(42)
    pn = np.clip(p_new, 1e-6, 1.0 - 1e-6)
    pr = np.clip(p_ref, 1e-6, 1.0 - 1e-6)
    diff = -(y * np.log(pn) + (1.0 - y) * np.log(1.0 - pn)) + (y * np.log(pr) + (1.0 - y) * np.log(1.0 - pr))
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    return float(np.mean(diff[idx].mean(axis=1) >= 0.0))


def run_pred(
    bbl: list[MatchRow],
    pl_gaps: dict[str, float],
    k_val: float = 24.0,
    idle_hl: float | None = 240.0,
    season_reg: float | None = None,
    use_mov: bool = True,
    home_elo: float = 35.0,
    w_elo: float = 1.0,
    w_nrr: float = 0.0,
    w_pl: float = 0.0,
    glicko_blend: float = 0.0,
    c_rd: float = 8.0,
    rd_min: float = 55.0,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(bbl)
    y = np.zeros(n)
    mov_d = np.zeros(n)
    nrr_d = np.zeros(n)
    pl_d = np.array([pl_gaps.get(r.match_id, 0.0) for r in bbl])
    g_pred = np.zeros(n)

    elo: dict[str, float] = defaultdict(lambda: 1500.0)
    last_dt: dict[str, datetime] = {}
    nrr_h: dict[str, list[tuple[datetime, float]]] = defaultdict(list)

    g_mu: dict[str, float] = defaultdict(lambda: 1500.0)
    g_rd: dict[str, float] = defaultdict(lambda: 180.0)
    g_last: dict[str, datetime] = {}

    def _dec(t: str, now_dt: datetime) -> float:
        r = elo[t]
        if t not in last_dt:
            return r
        days = max(0, (now_dt - last_dt[t]).days)
        if season_reg is not None and days > 120:
            return 1500.0 + (r - 1500.0) * season_reg
        if idle_hl is None or days <= 0:
            return r
        return 1500.0 + (r - 1500.0) * (0.5 ** (days / idle_hl))

    def _nrr(t: str, now_dt: datetime) -> float:
        sw = sv = 0.0
        for dth, v in nrr_h[t][-40:]:
            w = 0.5 ** (max(0, (now_dt - dth).days) / 200.0)
            sw += w
            sv += w * v
        return sv / (sw + 6.0)

    def _rd_now(t: str, now_dt: datetime) -> float:
        if t not in g_last:
            return 180.0
        months = max(0.0, (now_dt - g_last[t]).days / 30.0)
        return min(180.0, math.sqrt(g_rd[t] ** 2 + (c_rd ** 2) * months))

    for i, r in enumerate(bbl):
        y[i] = float(r.winner_is_a)
        da, db = _dec(r.team_a, r.dt), _dec(r.team_b, r.dt)
        hshift = home_elo * r.home_a
        mov_d[i] = (da - db) + hshift
        nrr_d[i] = _nrr(r.team_a, r.dt) - _nrr(r.team_b, r.dt)

        if glicko_blend > 0:
            rda, rdb = _rd_now(r.team_a, r.dt), _rd_now(r.team_b, r.dt)
            gp = 1.0 / math.sqrt(1.0 + 3.0 * (ELO_SCALE ** 2) * (rda ** 2 + rdb ** 2) / (math.pi ** 2))
            g_pred[i] = float(sigmoid(ELO_SCALE * gp * (g_mu[r.team_a] - g_mu[r.team_b] + hshift)))
            gb = 1.0 / math.sqrt(1.0 + 3.0 * (ELO_SCALE ** 2) * (rdb ** 2) / (math.pi ** 2))
            ga = 1.0 / math.sqrt(1.0 + 3.0 * (ELO_SCALE ** 2) * (rda ** 2) / (math.pi ** 2))
            ea = float(sigmoid(ELO_SCALE * gb * (g_mu[r.team_a] - g_mu[r.team_b] + hshift)))
            eb = 1.0 - ea
            mv = r.mov if use_mov else 1.0
            d2a = 1.0 / max((ELO_SCALE ** 2) * (gb ** 2) * ea * (1.0 - ea), 1e-8)
            d2b = 1.0 / max((ELO_SCALE ** 2) * (ga ** 2) * eb * (1.0 - eb), 1e-8)
            inva = 1.0 / (rda ** 2) + 1.0 / d2a
            invb = 1.0 / (rdb ** 2) + 1.0 / d2b
            g_mu[r.team_a] += (ELO_SCALE / inva) * gb * (y[i] - ea) * mv
            g_mu[r.team_b] += (ELO_SCALE / invb) * ga * ((1.0 - y[i]) - eb) * mv
            g_rd[r.team_a] = max(rd_min, 1.0 / math.sqrt(inva))
            g_rd[r.team_b] = max(rd_min, 1.0 / math.sqrt(invb))
            g_last[r.team_a] = r.dt
            g_last[r.team_b] = r.dt

        pa = 1.0 / (1.0 + 10.0 ** ((db - da - hshift) / 400.0))
        ke = k_val * (r.mov if use_mov else 1.0)
        elo[r.team_a] = da + ke * (y[i] - pa)
        elo[r.team_b] = db + ke * ((1.0 - y[i]) - (1.0 - pa))
        last_dt[r.team_a] = r.dt
        last_dt[r.team_b] = r.dt
        if r.nrr_a is not None:
            nrr_h[r.team_a].append((r.dt, r.nrr_a))
            nrr_h[r.team_b].append((r.dt, -r.nrr_a))

    logit = w_elo * (ELO_SCALE * mov_d) + w_nrr * (0.45 * nrr_d) + w_pl * (0.14 * pl_d)
    p = np.asarray(sigmoid(logit), dtype=float)
    if glicko_blend > 0:
        p = (1.0 - glicko_blend) * p + glicko_blend * g_pred
    return y, p


def main() -> None:
    all_t20 = load_all_t20()
    bbl = [r for r in all_t20 if r.comp_id == "m_bbl"]
    pl_240 = compute_player_gaps(all_t20, hl_days=240.0)
    burn = int(0.40 * len(bbl))

    y_all, p_base = run_pred(bbl, pl_240, k_val=24, idle_hl=None, use_mov=False, home_elo=0.0)
    yt = y_all[burn:]
    pt_base = p_base[burn:]
    print(f"Baseline Elo-24 (n={len(yt)}): LL={log_loss(yt, pt_base):.5f}  AUC={roc_auc(yt, pt_base):.4f}  Acc={100*np.mean((pt_base>=0.5)==yt):.1f}%")

    print("\n--- 1. Pure MOV-Elo + Home Bonus Sweep (hl=240 vs sreg=0.80 vs no-decay) ---")
    for h in (0, 20, 30, 35, 40, 45, 50):
        for tag, kw in [
            ("nodecay", dict(idle_hl=None, season_reg=None)),
            ("hl365  ", dict(idle_hl=365,  season_reg=None)),
            ("hl240  ", dict(idle_hl=240,  season_reg=None)),
            ("sreg80 ", dict(idle_hl=None, season_reg=0.80)),
        ]:
            _, p = run_pred(bbl, pl_240, k_val=24, use_mov=True, home_elo=h, **kw)
            pt = p[burn:]
            if h in (0, 30, 35, 40, 45, 50) and tag in ("nodecay", "sreg80 ", "hl240  "):
                print(f"  h={h:2d} {tag}  LL={log_loss(yt, pt):.5f}  AUC={roc_auc(yt, pt):.4f}  Acc={100*np.mean((pt>=0.5)==yt):4.1f}%  ECE={ece(yt, pt):.4f}")

    print("\n--- 2. Glicko-1 & K-value & Small Player-XI Blend (on sreg=0.80 / hl=None, h=35..40) ---")
    cands = [
        ("mov_k20_nodec_h35",     dict(k_val=20, idle_hl=None, home_elo=35)),
        ("mov_k24_nodec_h35",     dict(k_val=24, idle_hl=None, home_elo=35)),
        ("mov_k28_nodec_h35",     dict(k_val=28, idle_hl=None, home_elo=35)),
        ("mov_k24_nodec_h40",     dict(k_val=24, idle_hl=None, home_elo=40)),
        ("mov_k24_sreg80_h35",    dict(k_val=24, idle_hl=None, season_reg=0.80, home_elo=35)),
        ("mov_k24_sreg80_h40",    dict(k_val=24, idle_hl=None, season_reg=0.80, home_elo=40)),
        ("mov_k24_sreg85_h35",    dict(k_val=24, idle_hl=None, season_reg=0.85, home_elo=35)),
        ("mov_k24_sreg80_h35_g50",dict(k_val=24, idle_hl=None, season_reg=0.80, home_elo=35, glicko_blend=0.50)),
        ("mov_k24_sreg80_h40_g50",dict(k_val=24, idle_hl=None, season_reg=0.80, home_elo=40, glicko_blend=0.50)),
        ("mov_k24_nodec_h35_g50", dict(k_val=24, idle_hl=None, home_elo=35, glicko_blend=0.50)),
        ("glicko_only_h35",       dict(k_val=24, idle_hl=None, home_elo=35, glicko_blend=1.00)),
        ("glicko_only_h40",       dict(k_val=24, idle_hl=None, home_elo=40, glicko_blend=1.00)),
        ("blend_90elo_10pl_h35",  dict(k_val=24, idle_hl=None, season_reg=0.80, home_elo=35, w_elo=0.90, w_pl=0.10)),
        ("blend_85elo_15pl_h35",  dict(k_val=24, idle_hl=None, season_reg=0.80, home_elo=35, w_elo=0.85, w_pl=0.15)),
        ("blend_85elo_15pl_h40",  dict(k_val=24, idle_hl=None, season_reg=0.80, home_elo=40, w_elo=0.85, w_pl=0.15)),
        ("blend_80elo_10nrr_10pl",dict(k_val=24, idle_hl=None, season_reg=0.80, home_elo=35, w_elo=0.80, w_nrr=0.10, w_pl=0.10)),
    ]
    for name, kw in cands:
        _, p = run_pred(bbl, pl_240, **kw)
        pt = p[burn:]
        pv_coin = bootstrap_p(yt, pt, np.full_like(yt, 0.5))
        pv_base = bootstrap_p(yt, pt, pt_base)
        print(f"  {name:24s}  LL={log_loss(yt, pt):.5f}  AUC={roc_auc(yt, pt):.4f}  Acc={100*np.mean((pt>=0.5)==yt):4.1f}%  ECE={ece(yt, pt):.4f}  p_coin={pv_coin:.4f}  p_vs_e24={pv_base:.4f}")

    # Season-by-season check for best candidate vs baseline Elo-24
    _, p_best = run_pred(bbl, pl_240, k_val=24, idle_hl=None, season_reg=0.80, home_elo=35, glicko_blend=0.50)
    print("\n--- 3. Season-by-Season Check (MOV-Elo sreg=0.80 + Glicko-1 50/50 + Home +35 vs Elo-24) ---")
    seasons = sorted({r.season for r in bbl[burn:]})
    wins = 0
    for s in seasons:
        idx = [i for i in range(burn, len(bbl)) if bbl[i].season == s]
        if len(idx) < 5:
            continue
        ys, pb, pe = y_all[idx], p_best[idx], p_base[idx]
        lb, le = log_loss(ys, pb), log_loss(ys, pe)
        if lb < le:
            wins += 1
        print(f"  {s:8s} (n={len(idx):2d}):  new_LL={lb:.4f}  elo24_LL={le:.4f}  diff={lb-le:+.4f}  acc={100*np.mean((pb>=0.5)==ys):4.1f}%")
    print(f"  Beats Elo-24 in {wins} seasons.")

    # Venue diagnostic: Home win % & Chasing win % at top BBL venues
    print("\n--- 4. BBL Venue Home & Chase Diagnostics (n >= 15) ---")
    v_home: dict[str, list[int]] = defaultdict(list)
    v_chase: dict[str, list[int]] = defaultdict(list)
    for r in bbl:
        if r.home_a != 0.0:
            hw = 1 if (r.home_a == 1.0 and r.winner_is_a == 1) or (r.home_a == -1.0 and r.winner_is_a == 0) else 0
            v_home[r.venue].append(hw)
        cw = 1 if r.bat_first != (r.team_a if r.winner_is_a == 1 else r.team_b) else 0
        v_chase[r.venue].append(cw)
    for v, hs in sorted(v_home.items(), key=lambda kv: -len(kv[1])):
        if len(hs) < 15:
            continue
        cs = v_chase[v]
        print(f"  {v:40s}  n={len(hs):3d}  home_win={100*np.mean(hs):5.1f}%  chase_win={100*np.mean(cs):5.1f}%")


if __name__ == "__main__":
    main()
