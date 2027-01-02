"""Strictly causal walk-forward research suite for Men's Cricket (focus: BBL).

Tests men's-specific improvements over the women's baseline system:
  1. Expanded 13-feed cross-league T20 player pool (~9,500 matches)
  2. Time-decayed player ratings (vs unweighted cumulative lifetime sums)
  3. BBL home-ground advantage (explicit franchise home venue map)
  4. Season reset / idle decay & Glicko-1 uncertainty blend
  5. Post-toss chasing/bat-first bias by venue
  6. 1st-innings Totals: venue canonicalization, Joint Ridge half-lives,
     fast era/season anchor (BBL 2026/27 surge), player-XI adjustments,
     and Student-t tail df calibration.

Zero future leakage: every prediction uses strictly prior match data.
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
from scipy.stats import t as student_t

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_MEN = ROOT_DIR / "data" / "raw_men"
OUT_JSON = ROOT_DIR / "data" / "processed" / "men_bbl_research.json"

ELO_SCALE = math.log(10.0) / 400.0

T20_FEEDS: list[tuple[str, str, float]] = [
    ("m_t20i", "m_t20i.zip", 1.00),
    ("m_ipl", "m_ipl.zip", 1.00),
    ("m_bbl", "m_bbl.zip", 0.92),
    ("m_sa20", "m_sa20.zip", 0.92),
    ("m_hundred", "m_hundred.zip", 0.90),
    ("m_psl", "m_psl.zip", 0.88),
    ("m_cpl", "m_cpl.zip", 0.85),
    ("m_ilt20", "m_ilt20.zip", 0.85),
    ("m_mlc", "m_mlc.zip", 0.88),
    ("m_t20_blast", "m_t20_blast.zip", 0.78),
    ("m_super_smash", "m_super_smash.zip", 0.75),
    ("m_bpl", "m_bpl.zip", 0.78),
    ("m_lpl", "m_lpl.zip", 0.78),
]

BBL_VENUE_CANON: dict[str, str] = {
    "Etihad Stadium, Melbourne": "Marvel Stadium, Melbourne",
    "Sydney Showground Stadium": "ENGIE Stadium, Sydney",
    "Docklands Stadium, Melbourne": "Marvel Stadium, Melbourne",
}

BBL_HOME_MAP: tuple[tuple[str, str], ...] = (
    ("adelaide oval", "Adelaide Strikers"),
    ("bellerive oval", "Hobart Hurricanes"),
    ("ninja stadium", "Hobart Hurricanes"),
    ("launceston", "Hobart Hurricanes"),
    ("sydney cricket ground", "Sydney Sixers"),
    ("coffs harbour", "Sydney Sixers"),
    ("engie stadium", "Sydney Thunder"),
    ("sydney showground", "Sydney Thunder"),
    ("manuka oval", "Sydney Thunder"),
    ("brisbane cricket ground", "Brisbane Heat"),
    ("gabba", "Brisbane Heat"),
    ("carrara", "Brisbane Heat"),
    ("perth stadium", "Perth Scorchers"),
    ("optus stadium", "Perth Scorchers"),
    ("waca", "Perth Scorchers"),
    ("marvel stadium", "Melbourne Renegades"),
    ("etihad stadium", "Melbourne Renegades"),
    ("docklands", "Melbourne Renegades"),
    ("geelong", "Melbourne Renegades"),
    ("gmhba", "Melbourne Renegades"),
    ("melbourne cricket ground", "Melbourne Stars"),
)


def canon_bbl_venue(v: str) -> str:
    return BBL_VENUE_CANON.get(v, v)


def infer_bbl_home(venue: str, team_a: str, team_b: str) -> float:
    low = venue.lower()
    home_team = None
    for kw, t in BBL_HOME_MAP:
        if kw in low:
            home_team = t
            break
    if home_team is None:
        return 0.0
    if home_team == team_a:
        return 1.0
    if home_team == team_b:
        return -1.0
    return 0.0


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((y - p) ** 2))


def roc_auc(y: np.ndarray, p: np.ndarray) -> float:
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


def _compute_mov(info: dict[str, Any], inns: list[dict[str, Any]], fmt_balls: int) -> float:
    out = info.get("outcome") or {}
    if out.get("result") == "tie":
        return 0.55
    by = out.get("by") or {}
    if "runs" in by:
        r = float(by["runs"])
        return float(np.clip(0.75 + 0.35 * math.log1p(max(r, 0.0) / 35.0 * 3.0), 0.65, 1.75))
    if "wickets" in by:
        w = float(by["wickets"])
        balls_left = 0.0
        if len(inns) >= 2:
            bf = sum(
                1 for ov in inns[1].get("overs", []) for dl in ov.get("deliveries", [])
                if "wides" not in (dl.get("extras") or {}) and "noballs" not in (dl.get("extras") or {})
            )
            balls_left = max(0.0, fmt_balls - bf)
        return float(np.clip(0.70 + 0.06 * w + 0.85 * (balls_left / max(fmt_balls, 1)), 0.65, 1.75))
    return 1.0


def _innings_stats(inn: dict[str, Any], fmt_balls: int, all_out_full: bool = True) -> tuple[int, int, int, float | None]:
    runs = b = w = 0
    for ov in inn.get("overs", []):
        for dl in ov.get("deliveries", []):
            runs += int((dl.get("runs") or {}).get("total", 0))
            ext = dl.get("extras") or {}
            if "wides" not in ext and "noballs" not in ext:
                b += 1
            w += len(dl.get("wickets") or [])
    if b <= 0:
        return runs, b, w, None
    denom = fmt_balls if (all_out_full and w >= 10) else b
    return runs, b, w, runs / (denom / 6.0)


@dataclass
class MatchRow:
    comp_id: str
    match_id: str
    date_str: str
    dt: datetime
    season: str
    team_a: str
    team_b: str
    winner_is_a: int
    bat_first: str
    toss_winner: str
    toss_decision: str
    venue_raw: str
    venue: str
    home_a: float
    players_a: list[str]
    players_b: list[str]
    is_dls: bool
    is_clean_1st: bool
    runs_1st: float
    wkts_1st: int
    mov: float
    nrr_a: float | None
    bat_stats: dict[str, tuple[int, int]]
    bowl_stats: dict[str, tuple[int, int, int]]
    tot_r: int
    tot_b: int
    tot_w: int


def load_all_t20() -> list[MatchRow]:
    rows: list[MatchRow] = []
    for comp_id, zname, _qw in T20_FEEDS:
        zp = RAW_MEN / zname
        if not zp.exists():
            continue
        fmt_balls = 100 if comp_id == "m_hundred" else 120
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
                t0, t1 = str(ts[0]), str(ts[1])
                t_a, t_b = (t0, t1) if t0 <= t1 else (t1, t0)
                winner_is_a = 1 if str(winner) == t_a else 0
                inns = d.get("innings") or []
                is_dls = bool(out.get("method"))
                venue_raw = str(info.get("venue") or "").strip()
                venue = canon_bbl_venue(venue_raw) if comp_id == "m_bbl" else venue_raw
                home_a = infer_bbl_home(venue_raw, t_a, t_b) if comp_id == "m_bbl" else 0.0
                mov = _compute_mov(info, inns, fmt_balls)
                toss = info.get("toss") or {}
                bat_first = str(inns[0].get("team", "")) if inns else ""

                nrr_a = None
                runs_1st = 0.0
                wkts_1st = 0
                is_clean_1st = False
                if len(inns) >= 2 and not is_dls:
                    r0, b0, w0, rpo0 = _innings_stats(inns[0], fmt_balls, all_out_full=True)
                    r1, b1, w1, rpo1 = _innings_stats(inns[1], fmt_balls, all_out_full=(str(winner) != inns[1].get("team")))
                    if rpo0 is not None and rpo1 is not None:
                        nrr_a = float(np.clip((rpo0 - rpo1) if bat_first == t_a else (rpo1 - rpo0), -5.0, 5.0))
                    if b0 >= int(fmt_balls * 0.95) or w0 >= 10:
                        is_clean_1st = True
                        runs_1st = float(r0) * (120.0 / fmt_balls)
                        wkts_1st = w0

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
                                b_wkts = sum(
                                    1 for w in wkts
                                    if w.get("kind") not in ("run out", "retired hurt", "retired out", "obstructing the field")
                                )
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

                pm = info.get("players") or {}
                d_str = str(dates[0])
                rows.append(MatchRow(
                    comp_id=comp_id,
                    match_id=f"{comp_id}_{Path(fn).stem}",
                    date_str=d_str,
                    dt=datetime.strptime(d_str[:10], "%Y-%m-%d"),
                    season=str(info.get("season", d_str[:4])),
                    team_a=t_a,
                    team_b=t_b,
                    winner_is_a=winner_is_a,
                    bat_first=bat_first,
                    toss_winner=str(toss.get("winner", "")),
                    toss_decision=str(toss.get("decision", "")),
                    venue_raw=venue_raw,
                    venue=venue,
                    home_a=home_a,
                    players_a=list(pm.get(t_a, [])),
                    players_b=list(pm.get(t_b, [])),
                    is_dls=is_dls,
                    is_clean_1st=is_clean_1st,
                    runs_1st=runs_1st,
                    wkts_1st=wkts_1st,
                    mov=mov,
                    nrr_a=nrr_a,
                    bat_stats={k: (v[0], v[1]) for k, v in bat_s.items()},
                    bowl_stats={k: (v[0], v[1], v[2]) for k, v in bowl_s.items()},
                    tot_r=tot_r,
                    tot_b=tot_b,
                    tot_w=tot_w,
                ))
    rows.sort(key=lambda r: (r.date_str, r.match_id))
    return rows


def compute_player_gaps(all_t20: list[MatchRow], hl_days: float | None = None, prior_balls: float = 140.0, wkt_eq: float = 18.0) -> dict[str, float]:
    """Strictly causal cross-league player-XI gap (team_a - team_b).

    If hl_days is set, applies exponential decay on player rolling sums using exact day deltas.
    """
    qw_map = {c: w for c, _, w in T20_FEEDS}
    # Use cumulative decayed sums updated lazily per player
    bat_r: dict[str, float] = defaultdict(float)
    bat_b: dict[str, float] = defaultdict(float)
    bowl_r: dict[str, float] = defaultdict(float)
    bowl_b: dict[str, float] = defaultdict(float)
    bowl_w: dict[str, float] = defaultdict(float)
    p_last: dict[str, datetime] = {}
    last_xi: dict[tuple[str, str], list[str]] = {}
    lg_r = lg_b = lg_w = 0.0
    lg_last: datetime | None = None

    def _dec(dt_prev: datetime | None, dt_now: datetime) -> float:
        if hl_days is None or dt_prev is None:
            return 1.0
        d = max(0, (dt_now - dt_prev).days)
        return 0.5 ** (d / hl_days) if d > 0 else 1.0

    def _p_imp(p: str, now_dt: datetime, avg_rpb: float, avg_wpb: float) -> float:
        fac = _dec(p_last.get(p), now_dt)
        br, bb = bat_r[p] * fac, bat_b[p] * fac
        or_, ob, ow = bowl_r[p] * fac, bowl_b[p] * fac, bowl_w[p] * fac
        bat_imp = ((br + prior_balls * avg_rpb) / (bb + prior_balls) - avg_rpb) * 20.0
        econ_imp = (avg_rpb - (or_ + prior_balls * avg_rpb) / (ob + prior_balls)) * 15.0
        wkt_imp = (((ow + prior_balls * avg_wpb) / (ob + prior_balls)) - avg_wpb) * 15.0 * wkt_eq
        return bat_imp + econ_imp + wkt_imp

    gaps: dict[str, float] = {}
    for m in all_t20:
        lfac = _dec(lg_last, m.dt)
        avg_rpb = (lg_r * lfac) / (lg_b * lfac) if lg_b * lfac > 200 else 1.30
        avg_wpb = (lg_w * lfac) / (lg_b * lfac) if lg_b * lfac > 200 else 0.055
        if m.comp_id == "m_bbl":
            # Use *current* last XI (strictly pre-match)
            pa = last_xi.get((m.comp_id, m.team_a), m.players_a)
            pb = last_xi.get((m.comp_id, m.team_b), m.players_b)
            # Also save exact-XI gap? Keep strictly causal last_xi!
            ga = sum(_p_imp(p, m.dt, avg_rpb, avg_wpb) for p in pa) / max(len(pa), 1)
            gb = sum(_p_imp(p, m.dt, avg_rpb, avg_wpb) for p in pb) / max(len(pb), 1)
            gaps[m.match_id] = ga - gb

        qw = qw_map.get(m.comp_id, 0.75)
        if not m.is_dls and m.tot_b > 0:
            for p, (r, b) in m.bat_stats.items():
                fac = _dec(p_last.get(p), m.dt)
                bat_r[p] = bat_r[p] * fac + qw * r
                bat_b[p] = bat_b[p] * fac + qw * b
                bowl_r[p] *= fac
                bowl_b[p] *= fac
                bowl_w[p] *= fac
                p_last[p] = m.dt
            for p, (r, b, w) in m.bowl_stats.items():
                fac = _dec(p_last.get(p), m.dt)
                if p not in m.bat_stats:
                    bat_r[p] *= fac
                    bat_b[p] *= fac
                    bowl_r[p] = bowl_r[p] * fac + qw * r
                    bowl_b[p] = bowl_b[p] * fac + qw * b
                    bowl_w[p] = bowl_w[p] * fac + qw * w
                else:
                    bowl_r[p] += qw * r
                    bowl_b[p] += qw * b
                    bowl_w[p] += qw * w
                p_last[p] = m.dt
            lg_r = lg_r * lfac + qw * m.tot_r
            lg_b = lg_b * lfac + qw * m.tot_b
            lg_w = lg_w * lfac + qw * m.tot_w
            lg_last = m.dt

        if m.players_a:
            last_xi[(m.comp_id, m.team_a)] = m.players_a
        if m.players_b:
            last_xi[(m.comp_id, m.team_b)] = m.players_b

    return gaps


def eval_bbl_moneyline(
    bbl: list[MatchRow],
    pl_gaps: dict[str, float],
    k_val: float = 24.0,
    idle_hl: float | None = 240.0,
    season_reg: float | None = None,
    use_mov: bool = True,
    home_elo: float = 0.0,
    w_elo: float = 0.40,
    w_nrr: float = 0.25,
    w_pl: float = 0.35,
    glicko_blend: float = 0.0,
    burn_frac: float = 0.40,
) -> dict[str, Any]:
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

    def _dec_elo(t: str, now_dt: datetime) -> float:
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
        return min(180.0, math.sqrt(g_rd[t] ** 2 + (8.0 ** 2) * months))

    for i, r in enumerate(bbl):
        y[i] = float(r.winner_is_a)
        da = _dec_elo(r.team_a, r.dt)
        db = _dec_elo(r.team_b, r.dt)
        hshift = home_elo * r.home_a
        mov_d[i] = (da - db) + hshift
        nrr_d[i] = _nrr(r.team_a, r.dt) - _nrr(r.team_b, r.dt)

        if glicko_blend > 0:
            rda, rdb = _rd_now(r.team_a, r.dt), _rd_now(r.team_b, r.dt)
            g_pair = 1.0 / math.sqrt(1.0 + 3.0 * (ELO_SCALE ** 2) * (rda ** 2 + rdb ** 2) / (math.pi ** 2))
            g_pred[i] = float(sigmoid(ELO_SCALE * g_pair * (g_mu[r.team_a] - g_mu[r.team_b] + hshift)))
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
            g_rd[r.team_a] = max(55.0, 1.0 / math.sqrt(inva))
            g_rd[r.team_b] = max(55.0, 1.0 / math.sqrt(invb))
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

    burn = int(n * burn_frac)
    yt = y[burn:]
    logit = (
        w_elo * (ELO_SCALE * mov_d[burn:])
        + w_nrr * (0.45 * nrr_d[burn:])
        + w_pl * (0.14 * pl_d[burn:])
    )
    pt = np.asarray(sigmoid(logit), dtype=float)
    if glicko_blend > 0:
        pt = (1.0 - glicko_blend) * pt + glicko_blend * g_pred[burn:]
    return {
        "n": int(len(yt)),
        "ll": round(log_loss(yt, pt), 5),
        "brier": round(brier(yt, pt), 5),
        "auc": round(roc_auc(yt, pt), 4),
        "acc": round(100.0 * float(np.mean((pt >= 0.5).astype(int) == yt)), 1),
        "ece": round(ece(yt, pt), 4),
    }


def eval_bbl_totals(bbl: list[MatchRow], hl: float = 180.0, l2: float = 12.0, l2_ven: float = 15.0, use_canon_ven: bool = True, era_window: int | None = None, era_w: float = 0.0) -> dict[str, Any]:
    rows = [r for r in bbl if r.is_clean_1st]
    teams = sorted({r.team_a for r in rows} | {r.team_b for r in rows})
    venues = sorted({(r.venue if use_canon_ven else r.venue_raw) for r in rows if (r.venue if use_canon_ven else r.venue_raw)})
    ti = {t: k for k, t in enumerate(teams)}
    vi = {v: k for k, v in enumerate(venues)}
    nt, nv = len(teams), len(venues)
    pd = 2 * nt + nv
    split = int(0.60 * len(rows))
    ys, ps, ls = [], [], []
    for i in range(split, len(rows)):
        r = rows[i]
        hist = rows[:i]
        ws = np.array([0.5 ** (max(0, (r.dt - h.dt).days) / hl) for h in hist], dtype=float)
        hy = np.array([h.runs_1st for h in hist], dtype=float)
        lg = float(np.sum(ws * hy) / max(np.sum(ws), 1e-6))
        X = np.zeros((len(hist), pd), dtype=float)
        for j, h in enumerate(hist):
            bt = h.bat_first
            bo = h.team_b if bt == h.team_a else h.team_a
            if bt in ti and bo in ti:
                X[j, ti[bt]] = 1.0
                X[j, nt + ti[bo]] = 1.0
            hv = h.venue if use_canon_ven else h.venue_raw
            if hv in vi:
                X[j, 2 * nt + vi[hv]] = 1.0
        sw = np.sqrt(ws)
        reg = np.full(pd, l2, dtype=float)
        reg[2 * nt:] = l2_ven
        beta = np.linalg.solve((X * sw[:, None]).T @ (X * sw[:, None]) + np.diag(reg), (X * sw[:, None]).T @ ((hy - lg) * sw))
        bt = r.bat_first
        bo = r.team_b if bt == r.team_a else r.team_a
        pr = lg + (beta[ti[bt]] if bt in ti else 0.0) + (beta[nt + ti[bo]] if bo in ti else 0.0)
        rv = r.venue if use_canon_ven else r.venue_raw
        if rv in vi:
            pr += beta[2 * nt + vi[rv]]
        if era_window and era_w > 0:
            era_m = float(np.mean(hy[-era_window:]))
            pr = (1.0 - era_w) * pr + era_w * (pr + (era_m - lg))
        ys.append(r.runs_1st)
        ps.append(float(pr))
        ls.append(lg)
    y_arr = np.array(ys)
    p_arr = np.array(ps)
    l_arr = np.array(ls)
    res = y_arr - p_arr
    sig = float(np.std(res))
    y_ov = (y_arr > l_arr).astype(float)
    erf_v = np.vectorize(math.erf)
    p_n = 0.5 * (1.0 + erf_v((p_arr - l_arr) / max(sig * math.sqrt(2.0), 1.0)))
    dfs = {}
    for df in (5, 7, 10, 15, 30):
        ts = sig * math.sqrt((df - 2.0) / df)
        pt = student_t.cdf((p_arr - l_arr) / max(ts, 1.0), df=df)
        dfs[f"df{df}"] = round(log_loss(y_ov, pt), 5)
    return {
        "n": len(y_arr),
        "mae": round(float(np.mean(np.abs(res))), 2),
        "rmse": round(float(np.sqrt(np.mean(res ** 2))), 2),
        "bias": round(float(np.mean(res)), 2),
        "sigma": round(sig, 2),
        "norm_ll": round(log_loss(y_ov, p_n), 5),
        "t_lls": dfs,
    }


def main() -> None:
    print("Loading all 13 men's T20 feeds...")
    all_t20 = load_all_t20()
    bbl = [r for r in all_t20 if r.comp_id == "m_bbl"]
    print(f"Loaded {len(all_t20)} decisive T20 matches ({len(bbl)} BBL).")

    # Basic BBL diagnostics: home win rate & chase win rate
    home_games = [r for r in bbl if r.home_a != 0.0]
    home_wins = sum(1 for r in home_games if (r.home_a == 1.0 and r.winner_is_a == 1) or (r.home_a == -1.0 and r.winner_is_a == 0))
    chase_wins = sum(1 for r in bbl if (r.bat_first != (r.team_a if r.winner_is_a == 1 else r.team_b)))
    print(f"\nBBL Diagnostics:")
    print(f"  Home team win rate:  {home_wins}/{len(home_games)} = {100*home_wins/len(home_games):.1f}%")
    print(f"  Chasing team win %:  {chase_wins}/{len(bbl)} = {100*chase_wins/len(bbl):.1f}%")

    # Compute player-XI gaps for multiple decay half-lives
    print("\nComputing causal 13-feed cross-league player-XI ratings...")
    pl_nodecay = compute_player_gaps(all_t20, hl_days=None)
    pl_730 = compute_player_gaps(all_t20, hl_days=730.0)
    pl_540 = compute_player_gaps(all_t20, hl_days=540.0)
    pl_365 = compute_player_gaps(all_t20, hl_days=365.0)
    pl_240 = compute_player_gaps(all_t20, hl_days=240.0)

    print("\n=== MONEYLINE ABLATION (Men's BBL, last 60% = {} games) ===".format(len(bbl) - int(0.4 * len(bbl))))
    ml_results = {}
    experiments = [
        ("baseline_elo24",        pl_nodecay, dict(k_val=24, idle_hl=None, use_mov=False, home_elo=0,  w_elo=1.0,  w_nrr=0.0,  w_pl=0.0)),
        ("women_franchise_rec",   pl_nodecay, dict(k_val=24, idle_hl=240,  use_mov=True,  home_elo=0,  w_elo=0.40, w_nrr=0.25, w_pl=0.35)),
        ("+home_20",              pl_nodecay, dict(k_val=24, idle_hl=240,  use_mov=True,  home_elo=20, w_elo=0.40, w_nrr=0.25, w_pl=0.35)),
        ("+home_30",              pl_nodecay, dict(k_val=24, idle_hl=240,  use_mov=True,  home_elo=30, w_elo=0.40, w_nrr=0.25, w_pl=0.35)),
        ("+home_40",              pl_nodecay, dict(k_val=24, idle_hl=240,  use_mov=True,  home_elo=40, w_elo=0.40, w_nrr=0.25, w_pl=0.35)),
        ("+home_50",              pl_nodecay, dict(k_val=24, idle_hl=240,  use_mov=True,  home_elo=50, w_elo=0.40, w_nrr=0.25, w_pl=0.35)),
        ("pure_pl_nodecay",       pl_nodecay, dict(k_val=24, idle_hl=240,  use_mov=True,  home_elo=0,  w_elo=0.0,  w_nrr=0.0,  w_pl=1.0)),
        ("pure_pl_hl730",         pl_730,     dict(k_val=24, idle_hl=240,  use_mov=True,  home_elo=0,  w_elo=0.0,  w_nrr=0.0,  w_pl=1.0)),
        ("pure_pl_hl540",         pl_540,     dict(k_val=24, idle_hl=240,  use_mov=True,  home_elo=0,  w_elo=0.0,  w_nrr=0.0,  w_pl=1.0)),
        ("pure_pl_hl365",         pl_365,     dict(k_val=24, idle_hl=240,  use_mov=True,  home_elo=0,  w_elo=0.0,  w_nrr=0.0,  w_pl=1.0)),
        ("pure_pl_hl240",         pl_240,     dict(k_val=24, idle_hl=240,  use_mov=True,  home_elo=0,  w_elo=0.0,  w_nrr=0.0,  w_pl=1.0)),
        ("blend_pl540_h30",       pl_540,     dict(k_val=24, idle_hl=240,  use_mov=True,  home_elo=30, w_elo=0.40, w_nrr=0.25, w_pl=0.35)),
        ("blend_pl365_h30",       pl_365,     dict(k_val=24, idle_hl=240,  use_mov=True,  home_elo=30, w_elo=0.40, w_nrr=0.25, w_pl=0.35)),
        ("blend_pl365_h35_p50",   pl_365,     dict(k_val=24, idle_hl=240,  use_mov=True,  home_elo=35, w_elo=0.30, w_nrr=0.20, w_pl=0.50)),
        ("blend_pl365_h35_p60",   pl_365,     dict(k_val=24, idle_hl=240,  use_mov=True,  home_elo=35, w_elo=0.20, w_nrr=0.20, w_pl=0.60)),
        ("blend_pl365_h35_p70",   pl_365,     dict(k_val=24, idle_hl=240,  use_mov=True,  home_elo=35, w_elo=0.15, w_nrr=0.15, w_pl=0.70)),
        ("elo_sreg80_h35",        pl_365,     dict(k_val=24, idle_hl=None, season_reg=0.80, use_mov=True, home_elo=35, w_elo=0.40, w_nrr=0.25, w_pl=0.35)),
        ("elo_sreg70_h35",        pl_365,     dict(k_val=24, idle_hl=None, season_reg=0.70, use_mov=True, home_elo=35, w_elo=0.40, w_nrr=0.25, w_pl=0.35)),
        ("glicko50_h35_pl365",    pl_365,     dict(k_val=24, idle_hl=240,  use_mov=True, home_elo=35, w_elo=0.30, w_nrr=0.20, w_pl=0.50, glicko_blend=0.35)),
        ("mov_elo_h35_only",      pl_365,     dict(k_val=24, idle_hl=240,  use_mov=True, home_elo=35, w_elo=1.0,  w_nrr=0.0,  w_pl=0.0)),
    ]
    for name, pg, kw in experiments:
        res = eval_bbl_moneyline(bbl, pg, **kw)
        ml_results[name] = res
        print(f"  {name:24s}  LL={res['ll']:.5f}  Brier={res['brier']:.5f}  AUC={res['auc']:.4f}  Acc={res['acc']:4.1f}%  ECE={res['ece']:.4f}")

    print("\n=== 1ST-INNINGS TOTALS & O/U ABLATION (Men's BBL) ===")
    tot_results = {}
    tot_exps = [
        ("ridge_hl180_rawven",   dict(hl=180, l2=12, l2_ven=15, use_canon_ven=False)),
        ("ridge_hl180_canonven", dict(hl=180, l2=12, l2_ven=15, use_canon_ven=True)),
        ("ridge_hl120_canonven", dict(hl=120, l2=12, l2_ven=15, use_canon_ven=True)),
        ("ridge_hl240_canonven", dict(hl=240, l2=12, l2_ven=15, use_canon_ven=True)),
        ("ridge_hl365_canonven", dict(hl=365, l2=12, l2_ven=15, use_canon_ven=True)),
        ("ridge_hl540_canonven", dict(hl=540, l2=12, l2_ven=15, use_canon_ven=True)),
        ("ridge_hl365_l2_20",    dict(hl=365, l2=20, l2_ven=15, use_canon_ven=True)),
        ("ridge_hl365_l2_30",    dict(hl=365, l2=30, l2_ven=18, use_canon_ven=True)),
        ("ridge_hl365_era30_w3", dict(hl=365, l2=20, l2_ven=15, use_canon_ven=True, era_window=30, era_w=0.30)),
        ("ridge_hl365_era20_w5", dict(hl=365, l2=20, l2_ven=15, use_canon_ven=True, era_window=20, era_w=0.50)),
    ]
    for name, kw in tot_exps:
        res = eval_bbl_totals(bbl, **kw)
        tot_results[name] = res
        print(f"  {name:24s}  MAE={res['mae']:.2f}  RMSE={res['rmse']:.2f}  bias={res['bias']:+.2f}  normLL={res['norm_ll']:.5f}  t5={res['t_lls']['df5']:.5f}  t10={res['t_lls']['df10']:.5f}  t30={res['t_lls']['df30']:.5f}")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({
        "bbl_matches": len(bbl),
        "all_t20_matches": len(all_t20),
        "home_win_rate": round(home_wins / max(len(home_games), 1), 4),
        "chase_win_rate": round(chase_wins / max(len(bbl), 1), 4),
        "moneyline": ml_results,
        "totals": tot_results,
    }, indent=2))
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
