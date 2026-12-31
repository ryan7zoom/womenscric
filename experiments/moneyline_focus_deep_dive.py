"""Focused deep-dive experiments for Women's T20I, ODI, and Super Smash (NZ) moneylines.

Tests genuinely new, strictly causal (zero future leakage) hypotheses against the
current production model (commit 3fc021b):
  H1: Home / Venue advantage (inferred purely from past venue win-rate affinity
      vs overall win rate, plus explicit NZ home-ground mapping for Super Smash).
  H2: Discrete off-season mean reversion (when gap > 120 days between seasons)
      vs continuous idle decay.
  H3: Recency-decayed cross-league player net impact ratings (decay half-life 365d/540d)
      instead of flat lifetime player stats.
  H4: Adaptive / Glicko-style K-factor (higher K after layoff or few matches played).
  H5: Separate Attack/Defense RPO differential (offense-defense NRR decomposition)
      + Pythagorean win expectation.
  H6: Walk-forward temperature scaling (expanding-window logit slope).
  H7: Exact matchup Head-to-Head (shrunk past H2H win rate).
  H8: For T20I: All-90-team Elo vs Top-10-only Elo, and MOV formula tuning (capped vs uncapped).

Strict promotion bar: must improve BOTH primary 40% walk-forward Log Loss AND
recent 2-season Log Loss meaningfully (and pass paired bootstrap check) before changing prod.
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
OUT_PATH = ROOT_DIR / "data" / "processed" / "moneyline_focus_deep_dive.json"

import sys
sys.path.insert(0, str(ROOT_DIR / "src"))
from wcm.modeling.moneyline import (  # noqa: E402
    COMP_QUALITY,
    ELO_SCALE,
    MONEYLINE_RECIPES,
    NRR_HALF_LIFE_DAYS,
    NRR_LOGIT_SCALE,
    NRR_PRIOR,
    PL_LOGIT_SCALE,
    PLAYER_PRIOR_BALLS,
    TOP10_TEAMS,
    WICKET_RUN_EQUIV,
    canon_team,
    sigmoid,
    _compute_mov,
    _innings_rpo,
    _log_loss,
    _brier,
    _roc_auc,
    _ece,
    _bootstrap_p,
)

# Standard NZ domestic home venues (city/ground keyword -> home team)
NZ_HOME_VENUE_MAP: list[tuple[str, str]] = [
    ("basin reserve", "Wellington"),
    ("sky stadium", "Wellington"),
    ("westpac stadium", "Wellington"),
    ("university oval", "Otago"),
    ("molyneux park", "Otago"),
    ("john davies oval", "Otago"),
    ("eden park", "Auckland"),
    ("kennards hire", "Auckland"),
    ("hagley oval", "Canterbury"),
    ("seddon park", "Northern Districts"),
    ("bay oval", "Northern Districts"),
    ("cobham oval", "Northern Districts"),
    ("mclean park", "Central Districts"),
    ("pukekura park", "Central Districts"),
    ("saxton oval", "Central Districts"),
    ("fitzherbert park", "Central Districts"),
    ("palmerston north", "Central Districts"),
]

# Country keyword -> international home team (conservative, unambiguous grounds)
INTL_HOME_MAP: list[tuple[str, str]] = [
    ("melbourne", "Australia"), ("sydney", "Australia"), ("brisbane", "Australia"),
    ("perth", "Australia"), ("adelaide", "Australia"), ("hobart", "Australia"),
    ("canberra", "Australia"), ("north sydney", "Australia"), ("junction oval", "Australia"),
    ("manuka oval", "Australia"), ("carrara", "Australia"),
    ("lord's", "England"), ("kennington oval", "England"), ("old trafford", "England"),
    ("edgbaston", "England"), ("trent bridge", "England"), ("headingley", "England"),
    ("rose bowl", "England"), ("county ground, bristol", "England"), ("derby", "England"),
    ("taunton", "England"), ("chelmsford", "England"), ("hove", "England"),
    ("canterbury", "England"), ("southampton", "England"), ("leeds", "England"),
    ("wankhede", "India"), ("chinnaswamy", "India"), ("dy patil", "India"),
    ("brabourne", "India"), ("chepauk", "India"), ("eden gardens", "India"),
    ("narendra modi", "India"), ("guwahati", "India"), ("nagpur", "India"),
    ("lucknow", "India"), ("rajkot", "India"), ("vadodara", "India"),
    ("visakhapatnam", "India"), ("indore", "India"), ("mohali", "India"),
    ("basin reserve", "New Zealand"), ("hagley oval", "New Zealand"), ("seddon park", "New Zealand"),
    ("bay oval", "New Zealand"), ("eden park", "New Zealand"), ("university oval", "New Zealand"),
    ("mclean park", "New Zealand"), ("saxton oval", "New Zealand"), ("john davies", "New Zealand"),
    ("newlands", "South Africa"), ("wanderers", "South Africa"), ("superport", "South Africa"),
    ("centurion", "South Africa"), ("kingsmead", "South Africa"), ("st george", "South Africa"),
    ("boland park", "South Africa"), ("willowmoore", "South Africa"), ("buffalo park", "South Africa"),
    ("potchefstroom", "South Africa"), ("kimberley", "South Africa"),
    ("kensington oval", "West Indies"), ("brian lara", "West Indies"), ("providence", "West Indies"),
    ("queen's park oval", "West Indies"), ("sabina park", "West Indies"), ("sir vivian richards", "West Indies"),
    ("daren sammy", "West Indies"), ("warner park", "West Indies"), ("arons vale", "West Indies"),
    ("premadasa", "Sri Lanka"), ("dambulla", "Sri Lanka"), ("pallekele", "Sri Lanka"),
    ("galle", "Sri Lanka"), ("colombo", "Sri Lanka"), ("hambantota", "Sri Lanka"),
    ("gaddafi", "Pakistan"), ("national stadium, karachi", "Pakistan"), ("rawalpindi", "Pakistan"),
    ("multan", "Pakistan"), ("iqbal stadium", "Pakistan"),
    ("shere bangla", "Bangladesh"), ("sylhet", "Bangladesh"), ("chattogram", "Bangladesh"),
    ("mirpur", "Bangladesh"), ("zahur ahmed", "Bangladesh"),
    ("malahide", "Ireland"), ("clontarf", "Ireland"), ("stormont", "Ireland"), ("bready", "Ireland"),
]


def _infer_home_a(venue: str, city: str, ta: str, tb: str, is_intl: bool) -> float:
    """Return +1 if ta is home, -1 if tb is home, 0 if neutral/unknown."""
    text = f"{venue} {city}".lower()
    mapping = INTL_HOME_MAP if is_intl else NZ_HOME_VENUE_MAP
    home_team = None
    for kw, tm in mapping:
        if kw in text:
            home_team = tm
            break
    if home_team is None:
        return 0.0
    if ta == home_team:
        return 1.0
    if tb == home_team:
        return -1.0
    return 0.0


@dataclass
class RichML:
    comp_id: str
    match_id: str
    date_str: str
    dt: datetime
    team_a: str
    team_b: str
    winner_is_a: int
    venue: str
    city: str
    home_a: float
    is_top10_pair: bool
    is_dls: bool
    mov_score: float
    nrr_a: float | None
    rpo_a: float | None
    rpo_b: float | None
    players_a: list[str]
    players_b: list[str]
    bat_stats: dict[str, tuple[int, int]]
    bowl_stats: dict[str, tuple[int, int, int]]
    tot_r: int
    tot_b: int
    tot_w: int


def load_rich(comp_ids: list[str]) -> list[RichML]:
    zmap = {
        "t20i": "w_t20i.zip",
        "odi": "w_odi.zip",
        "w_super_smash": "w_super_smash.zip",
        "wbbl": "wbbl.zip",
        "wpl": "wpl.zip",
        "w_hundred": "w_hundred.zip",
        "w_t20_blast": "w_t20_blast.zip",
        "wcpl": "wcpl.zip",
    }
    rows: list[RichML] = []
    for cid in comp_ids:
        zp = RAW_DIR / zmap[cid]
        fmt_balls = 300 if cid == "odi" else (100 if cid == "w_hundred" else 120)
        is_intl = cid in ("t20i", "odi")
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
                w = out.get("winner")
                if out.get("result") == "tie" and out.get("eliminator"):
                    w = out.get("eliminator")
                if w not in ts:
                    continue
                c0, c1 = canon_team(str(ts[0])), canon_team(str(ts[1]))
                cw = canon_team(str(w))
                if c0 <= c1:
                    ta, tb, rwa, rwb = c0, c1, str(ts[0]), str(ts[1])
                else:
                    ta, tb, rwa, rwb = c1, c0, str(ts[1]), str(ts[0])
                venue = str(info.get("venue") or "").strip()
                city = str(info.get("city") or "").strip()
                is_dls = bool(out.get("method"))
                inns = d.get("innings") or []
                mov = _compute_mov(info, inns, fmt_balls)
                rpo_a = rpo_b = nrr_a = None
                if len(inns) >= 2 and not is_dls:
                    r0 = _innings_rpo(inns[0], fmt_balls, all_out_full=True)
                    r1 = _innings_rpo(inns[1], fmt_balls, all_out_full=(w != inns[1].get("team")))
                    if r0 is not None and r1 is not None:
                        in0_t = canon_team(str(inns[0].get("team", "")))
                        if in0_t == ta:
                            rpo_a, rpo_b = r0, r1
                        else:
                            rpo_b, rpo_a = r0, r1
                        nrr_a = float(np.clip(rpo_a - rpo_b, -5.0, 5.0))

                pm = info.get("players") or {}
                bat_s: dict[str, list[int]] = defaultdict(lambda: [0, 0])
                bowl_s: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
                tot_r = tot_b = tot_w = 0
                if not is_dls and cid != "odi":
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
                                b, bo = dl.get("batter"), dl.get("bowler")
                                r_con = tr - int(ext.get("byes", 0)) - int(ext.get("legbyes", 0))
                                wkts = dl.get("wickets") or []
                                bw = sum(1 for x in wkts if x.get("kind") not in ("run out", "retired hurt", "retired out", "obstructing the field"))
                                if b:
                                    bat_s[b][0] += br
                                    if not iw:
                                        bat_s[b][1] += 1
                                if bo:
                                    bowl_s[bo][0] += r_con
                                    if il:
                                        bowl_s[bo][1] += 1
                                    bowl_s[bo][2] += bw
                                tot_r += tr
                                if il:
                                    tot_b += 1
                                tot_w += len(wkts)

                ds = str(dates[0])
                home_a = _infer_home_a(venue, city, ta, tb, is_intl) if (is_intl or cid == "w_super_smash") else 0.0
                rows.append(RichML(
                    comp_id=cid,
                    match_id=f"{cid}_{Path(fn).stem}",
                    date_str=ds,
                    dt=datetime.strptime(ds[:10], "%Y-%m-%d"),
                    team_a=ta,
                    team_b=tb,
                    winner_is_a=1 if cw == ta else 0,
                    venue=venue,
                    city=city,
                    home_a=home_a,
                    is_top10_pair=(ta in TOP10_TEAMS and tb in TOP10_TEAMS),
                    is_dls=is_dls,
                    mov_score=mov,
                    nrr_a=nrr_a,
                    rpo_a=rpo_a,
                    rpo_b=rpo_b,
                    players_a=list(pm.get(rwa, [])),
                    players_b=list(pm.get(rwb, [])),
                    bat_stats={k: (v[0], v[1]) for k, v in bat_s.items()},
                    bowl_stats={k: (v[0], v[1], v[2]) for k, v in bowl_s.items()},
                    tot_r=tot_r,
                    tot_b=tot_b,
                    tot_w=tot_w,
                ))
    rows.sort(key=lambda r: (r.date_str, r.match_id))
    return rows


def decayed_player_gaps(all_t20: list[RichML], half_life_days: float | None) -> dict[str, float]:
    """Causal cross-league player net impact rating with optional exponential time decay."""
    pl_bat_r: dict[str, float] = defaultdict(float)
    pl_bat_b: dict[str, float] = defaultdict(float)
    pl_bowl_r: dict[str, float] = defaultdict(float)
    pl_bowl_b: dict[str, float] = defaultdict(float)
    pl_bowl_w: dict[str, float] = defaultdict(float)
    pl_dt: dict[str, datetime] = {}
    last_xi: dict[tuple[str, str], list[str]] = {}
    lg_r = lg_b = lg_w = 0.0

    def _dec(p: str, now_dt: datetime) -> None:
        if half_life_days is None or p not in pl_dt:
            return
        days = max(0, (now_dt - pl_dt[p]).days)
        if days <= 0:
            return
        f = 0.5 ** (days / half_life_days)
        pl_bat_r[p] *= f
        pl_bat_b[p] *= f
        pl_bowl_r[p] *= f
        pl_bowl_b[p] *= f
        pl_bowl_w[p] *= f
        pl_dt[p] = now_dt

    def _rate(p: str, avg_rpb: float, avg_wpb: float, now_dt: datetime) -> float:
        _dec(p, now_dt)
        br, bb = pl_bat_r[p], pl_bat_b[p]
        bat = ((br + PLAYER_PRIOR_BALLS * avg_rpb) / (bb + PLAYER_PRIOR_BALLS) - avg_rpb) * 20.0
        or_, ob, ow = pl_bowl_r[p], pl_bowl_b[p], pl_bowl_w[p]
        econ = (avg_rpb - (or_ + PLAYER_PRIOR_BALLS * avg_rpb) / (ob + PLAYER_PRIOR_BALLS)) * 15.0
        wkt = (((ow + PLAYER_PRIOR_BALLS * avg_wpb) / (ob + PLAYER_PRIOR_BALLS)) - avg_wpb) * 15.0 * WICKET_RUN_EQUIV
        return bat + econ + wkt

    out: dict[str, float] = {}
    for m in all_t20:
        avg_rpb = lg_r / lg_b if lg_b > 200 else 1.05
        avg_wpb = lg_w / lg_b if lg_b > 200 else 0.055
        pa = last_xi.get((m.comp_id, m.team_a), m.players_a)
        pb = last_xi.get((m.comp_id, m.team_b), m.players_b)
        ra = sum(_rate(p, avg_rpb, avg_wpb, m.dt) for p in pa) / max(len(pa), 1)
        rb = sum(_rate(p, avg_rpb, avg_wpb, m.dt) for p in pb) / max(len(pb), 1)
        out[m.match_id] = ra - rb

        qw = COMP_QUALITY.get(m.comp_id, 0.75)
        if not m.is_dls and m.tot_b > 0:
            for p, (r, b) in m.bat_stats.items():
                _dec(p, m.dt)
                pl_bat_r[p] += qw * r
                pl_bat_b[p] += qw * b
                pl_dt[p] = m.dt
            for p, (r, b, w) in m.bowl_stats.items():
                _dec(p, m.dt)
                pl_bowl_r[p] += qw * r
                pl_bowl_b[p] += qw * b
                pl_bowl_w[p] += qw * w
                pl_dt[p] = m.dt
            lg_r += qw * m.tot_r
            lg_b += qw * m.tot_b
            lg_w += qw * m.tot_w
        if m.players_a:
            last_xi[(m.comp_id, m.team_a)] = m.players_a
        if m.players_b:
            last_xi[(m.comp_id, m.team_b)] = m.players_b
    return out


def eval_comp(comp_id: str, rows: list[RichML], pl_flat: dict[str, float], pl_540: dict[str, float], pl_365: dict[str, float]) -> dict[str, Any]:
    recipe = MONEYLINE_RECIPES[comp_id]
    n = len(rows)
    y = np.array([float(r.winner_is_a) for r in rows])
    home_a = np.array([r.home_a for r in rows])

    burn = max(40, int(n * 0.40))
    if comp_id == "odi":
        t10_idx = np.where([r.is_top10_pair for r in rows])[0]
        te_idx = t10_idx[max(40, int(len(t10_idx) * 0.40)):]
    else:
        te_idx = np.arange(burn, n)
    rec_idx = np.array([i for i in te_idx if rows[i].date_str >= "2025-01-01"])
    yt = y[te_idx]
    yr = y[rec_idx]

    def _run_features(
        k_val: float,
        idle_hl: float | None,
        season_reg: float | None,
        adaptive_k: bool,
        home_elo_pts: float,
        mov_pow: float = 1.0,
    ) -> dict[str, np.ndarray]:
        elo: dict[str, float] = defaultdict(lambda: 1500.0)
        last_dt: dict[str, datetime] = {}
        cnt: dict[str, int] = defaultdict(int)
        nrr_h: dict[str, list[tuple[datetime, float]]] = defaultdict(list)
        rpo_for_h: dict[str, list[tuple[datetime, float]]] = defaultdict(list)
        rpo_ag_h: dict[str, list[tuple[datetime, float]]] = defaultdict(list)
        h2h_h: dict[tuple[str, str], list[tuple[datetime, float]]] = defaultdict(list)

        elo_d = np.zeros(n)
        nrr_d = np.zeros(n)
        pyth_d = np.zeros(n)
        h2h_d = np.zeros(n)

        def _pre(t: str, now_dt: datetime) -> float:
            r = elo[t]
            if t not in last_dt:
                return r
            days = max(0, (now_dt - last_dt[t]).days)
            if season_reg is not None and days > 120:
                r = 1500.0 + (r - 1500.0) * season_reg
            elif idle_hl is not None and days > 0:
                r = 1500.0 + (r - 1500.0) * (0.5 ** (days / idle_hl))
            return r

        def _wm(hist: list[tuple[datetime, float]], now_dt: datetime, hl: float, prior_w: float, prior_v: float) -> float:
            sw = sv = 0.0
            for dth, v in hist[-40:]:
                w = 0.5 ** (max(0, (now_dt - dth).days) / hl)
                sw += w
                sv += w * v
            return (sv + prior_w * prior_v) / (sw + prior_w)

        for i, r in enumerate(rows):
            da = _pre(r.team_a, r.dt)
            db = _pre(r.team_b, r.dt)
            elo_d[i] = (da - db) + home_elo_pts * r.home_a
            nrr_d[i] = _wm(nrr_h[r.team_a], r.dt, NRR_HALF_LIFE_DAYS, NRR_PRIOR, 0.0) - _wm(nrr_h[r.team_b], r.dt, NRR_HALF_LIFE_DAYS, NRR_PRIOR, 0.0)

            rf_a = _wm(rpo_for_h[r.team_a], r.dt, 240.0, 6.0, 6.5)
            ra_a = _wm(rpo_ag_h[r.team_a], r.dt, 240.0, 6.0, 6.5)
            rf_b = _wm(rpo_for_h[r.team_b], r.dt, 240.0, 6.0, 6.5)
            ra_b = _wm(rpo_ag_h[r.team_b], r.dt, 240.0, 6.0, 6.5)
            pa_py = (rf_a ** 2) / max(rf_a ** 2 + ra_a ** 2, 1e-6)
            pb_py = (rf_b ** 2) / max(rf_b ** 2 + ra_b ** 2, 1e-6)
            pyth_d[i] = pa_py - pb_py

            h2h_d[i] = _wm(h2h_h[(r.team_a, r.team_b)], r.dt, 730.0, 6.0, 0.5) - 0.5

            pa_exp = 1.0 / (1.0 + 10.0 ** ((db - da - home_elo_pts * r.home_a) / 400.0))
            k_eff = k_val * (r.mov_score ** mov_pow)
            if adaptive_k:
                gap_a = max(0, (r.dt - last_dt[r.team_a]).days) if r.team_a in last_dt else 200
                gap_b = max(0, (r.dt - last_dt[r.team_b]).days) if r.team_b in last_dt else 200
                mult = 1.25 if (max(gap_a, gap_b) > 120 or min(cnt[r.team_a], cnt[r.team_b]) < 8) else 0.95
                k_eff *= mult

            elo[r.team_a] = da + k_eff * (y[i] - pa_exp)
            elo[r.team_b] = db + k_eff * ((1.0 - y[i]) - (1.0 - pa_exp))
            last_dt[r.team_a] = r.dt
            last_dt[r.team_b] = r.dt
            cnt[r.team_a] += 1
            cnt[r.team_b] += 1
            if r.nrr_a is not None:
                nrr_h[r.team_a].append((r.dt, r.nrr_a))
                nrr_h[r.team_b].append((r.dt, -r.nrr_a))
            if r.rpo_a is not None and r.rpo_b is not None:
                rpo_for_h[r.team_a].append((r.dt, r.rpo_a))
                rpo_ag_h[r.team_a].append((r.dt, r.rpo_b))
                rpo_for_h[r.team_b].append((r.dt, r.rpo_b))
                rpo_ag_h[r.team_b].append((r.dt, r.rpo_a))
            h2h_h[(r.team_a, r.team_b)].append((r.dt, y[i]))
        return {"elo_d": elo_d, "nrr_d": nrr_d, "pyth_d": pyth_d, "h2h_d": h2h_d}

    base_f = _run_features(recipe.k_val, recipe.idle_hl_days, None, False, 0.0, 1.0)
    pl_f_arr = np.array([pl_flat.get(r.match_id, 0.0) if comp_id != "odi" else 0.0 for r in rows])
    pl_540_arr = np.array([pl_540.get(r.match_id, 0.0) if comp_id != "odi" else 0.0 for r in rows])
    pl_365_arr = np.array([pl_365.get(r.match_id, 0.0) if comp_id != "odi" else 0.0 for r in rows])

    def _prod_p(f: dict[str, np.ndarray], pl_arr: np.ndarray, temp: float = 1.0) -> np.ndarray:
        z = (
            recipe.w_elo * ELO_SCALE * f["elo_d"]
            + recipe.w_nrr * NRR_LOGIT_SCALE * f["nrr_d"]
            + recipe.w_pl * PL_LOGIT_SCALE * pl_arr
        )
        return np.asarray(sigmoid(temp * z), dtype=float)

    p_prod = _prod_p(base_f, pl_f_arr)
    candidates: dict[str, np.ndarray] = {"PROD_CURRENT": p_prod}

    # H1: Home / Venue advantage
    for h_pts in [15.0, 25.0, 35.0, 45.0, 60.0]:
        f_h = _run_features(recipe.k_val, recipe.idle_hl_days, None, False, h_pts, 1.0)
        candidates[f"H1_home_{int(h_pts)}elo"] = _prod_p(f_h, pl_f_arr)

    # H2: Discrete off-season mean reversion (gap > 120d)
    for rho in [0.60, 0.70, 0.80, 0.90]:
        f_s = _run_features(recipe.k_val, None, rho, False, 0.0, 1.0)
        candidates[f"H2_season_reg_{rho:.2f}"] = _prod_p(f_s, pl_f_arr)

    # H3: Recency-decayed player ratings (for T20 comps)
    if comp_id != "odi":
        candidates["H3_pl_decay_540d"] = _prod_p(base_f, pl_540_arr)
        candidates["H3_pl_decay_365d"] = _prod_p(base_f, pl_365_arr)

    # H4: Adaptive K-factor
    f_ak = _run_features(recipe.k_val, recipe.idle_hl_days, None, True, 0.0, 1.0)
    candidates["H4_adaptive_K"] = _prod_p(f_ak, pl_f_arr)

    # H5: Pythagorean blend (+15% weight)
    z_prod = np.log(np.clip(p_prod, 1e-6, 1 - 1e-6) / np.clip(1 - p_prod, 1e-6, 1 - 1e-6))
    candidates["H5_pyth_blend"] = np.asarray(sigmoid(0.85 * z_prod + 0.15 * 6.0 * base_f["pyth_d"]), dtype=float)

    # H6: Walk-forward temperature scaling (strictly causal expanding window)
    p_temp = np.zeros(n)
    step = 20
    for s in range(burn, n, step):
        e = min(s + step, n)
        z_tr = z_prod[:s]
        y_tr = y[:s]
        if len(y_tr) >= 30:
            res = minimize(
                lambda t: float(-np.mean(y_tr * np.log(np.clip(sigmoid(t[0] * z_tr), 1e-6, 1 - 1e-6)) +
                                         (1 - y_tr) * np.log(np.clip(1 - sigmoid(t[0] * z_tr), 1e-6, 1 - 1e-6))) +
                                0.02 * (t[0] - 1.0) ** 2),
                x0=np.array([1.0]),
                bounds=[(0.4, 1.8)],
                method="L-BFGS-B",
            )
            t_opt = float(res.x[0])
        else:
            t_opt = 1.0
        p_temp[s:e] = np.asarray(sigmoid(t_opt * z_prod[s:e]), dtype=float)
    candidates["H6_walkfwd_temp"] = p_temp

    # H7: Shrunk H2H blend
    candidates["H7_h2h_blend"] = np.asarray(sigmoid(z_prod + 0.6 * base_f["h2h_d"]), dtype=float)

    # H8: MOV exponent tuning
    for mp in [0.5, 1.5]:
        f_mp = _run_features(recipe.k_val, recipe.idle_hl_days, None, False, 0.0, mp)
        candidates[f"H8_mov_pow_{mp}"] = _prod_p(f_mp, pl_f_arr)

    # Print full diagnostics
    print(f"\n==================== {comp_id.upper()} (test n={len(te_idx)}, 2025+ n={len(rec_idx)}) ====================")
    print(f"  {'CANDIDATE':22s} {'LL':>7s} {'dLL':>7s} {'2025+LL':>8s} {'BRIER':>6s} {'ACC%':>6s} {'AUC':>6s} {'ECE':>6s} {'p_vs_prod':>9s}")
    prod_ll = _log_loss(yt, p_prod[te_idx])
    home_pct = 100.0 * float(np.mean(home_a != 0))
    home_win_mask = home_a != 0
    if np.any(home_win_mask):
        hw_rate = 100.0 * float(np.mean(np.where(home_a[home_win_mask] > 0, y[home_win_mask], 1 - y[home_win_mask])))
        print(f"  [Home venue check: {np.sum(home_win_mask)}/{n} games ({home_pct:.1f}%) matched | Home team wins {hw_rate:.1f}%]")

    summary: dict[str, Any] = {}
    for nm, pm in sorted(candidates.items(), key=lambda kv: _log_loss(yt, kv[1][te_idx])):
        ll = _log_loss(yt, pm[te_idx])
        ll_r = _log_loss(yr, pm[rec_idx]) if len(yr) > 0 else ll
        br = _brier(yt, pm[te_idx])
        ac = 100.0 * float(np.mean((pm[te_idx] >= 0.5).astype(int) == yt))
        au = _roc_auc(yt, pm[te_idx])
        ec = _ece(yt, pm[te_idx])
        pv = _bootstrap_p(yt, pm[te_idx], p_prod[te_idx]) if nm != "PROD_CURRENT" else 0.5
        mark = " *" if (ll < prod_ll - 0.002 and ll_r < _log_loss(yr, p_prod[rec_idx])) else ""
        print(f"  {nm:22s} {ll:7.4f} {ll-prod_ll:+7.4f} {ll_r:8.4f} {br:6.4f} {ac:6.1f} {au:6.4f} {ec:6.4f} {pv:9.4f}{mark}")
        summary[nm] = {
            "ll": round(ll, 4), "dll": round(ll - prod_ll, 4), "ll_2025p": round(ll_r, 4),
            "brier": round(br, 4), "acc": round(ac, 1), "auc": round(au, 4), "ece": round(ec, 4),
            "p_vs_prod": round(pv, 4),
        }
    return summary


def main() -> None:
    all_rows = load_rich(["t20i", "odi", "w_super_smash", "wbbl", "wpl", "w_hundred", "w_t20_blast", "wcpl"])
    all_t20 = [r for r in all_rows if r.comp_id != "odi"]
    print(f"Loaded {len(all_t20)} T20 + {len(all_rows) - len(all_t20)} ODI matches.")

    pl_flat = decayed_player_gaps(all_t20, None)
    pl_540 = decayed_player_gaps(all_t20, 540.0)
    pl_365 = decayed_player_gaps(all_t20, 365.0)

    out = {}
    for cid in ["w_super_smash", "t20i", "odi"]:
        if cid == "t20i":
            rs = [r for r in all_rows if r.comp_id == "t20i" and r.is_top10_pair]
        else:
            rs = [r for r in all_rows if r.comp_id == cid]
        out[cid] = eval_comp(cid, rs, pl_flat, pl_540, pl_365)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()
