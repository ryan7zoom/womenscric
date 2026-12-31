"""Strictly causal, toss-free Moneyline (match-winner) model for Women's Cricket.

Supports all 8 active competitions without requiring the toss or knowing who bats first:
  - International (stable team cores):
      * t20i (Top-10-only history), odi (full ODI history)
      * Recipe: MOV-Elo (K=24, no decay)
  - Domestic / small leagues:
      * w_super_smash (NZ), wcpl (WI)
      * Recipe: 80% Decayed MOV-Elo (K=28, hl=730d) + 10% Shrunk NRR + 10% Cross-League Player-XI
  - High-turnover franchise leagues:
      * wbbl (AUS), wpl (IND), w_hundred (ENG), w_t20_blast (ENG)
      * Recipe: 40% Fast-Decay MOV-Elo (K=24, hl=240d) + 25% Shrunk NRR + 35% Cross-League Player-XI

Uses only Python stdlib + numpy so it runs cleanly in both local dev and minimal CI workflows.
"""

from __future__ import annotations

import json
import math
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

TOP10_TEAMS: frozenset[str] = frozenset({
    "Australia", "England", "India", "New Zealand", "South Africa",
    "West Indies", "Sri Lanka", "Pakistan", "Bangladesh", "Ireland",
})

# Internal continuity aliases for rebranded franchise teams (UI display names stay unchanged)
TEAM_ALIASES: dict[str, str] = {
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Oval Invincibles": "MI London",
    "Northern Superchargers": "Sunrisers Leeds",
    "Manchester Originals": "Manchester Super Giants",
}

T20_SOURCE_ZIPS: list[tuple[str, str]] = [
    ("t20i", "w_t20i.zip"),
    ("wbbl", "wbbl.zip"),
    ("wpl", "wpl.zip"),
    ("w_hundred", "w_hundred.zip"),
    ("w_super_smash", "w_super_smash.zip"),
    ("w_t20_blast", "w_t20_blast.zip"),
    ("wcpl", "wcpl.zip"),
]

# Relative strength weight when pooling ball-by-ball player stats across T20 competitions
COMP_QUALITY: dict[str, float] = {
    "t20i": 1.00,
    "wbbl": 0.90,
    "wpl": 0.90,
    "w_hundred": 0.90,
    "w_super_smash": 0.78,
    "w_t20_blast": 0.72,
    "wcpl": 0.78,
}

ELO_SCALE: float = math.log(10.0) / 400.0
NRR_LOGIT_SCALE: float = 0.45
PL_LOGIT_SCALE: float = 0.14
NRR_HALF_LIFE_DAYS: float = 200.0
NRR_PRIOR: float = 6.0
PLAYER_PRIOR_BALLS: float = 140.0
WICKET_RUN_EQUIV: float = 18.0


# Unambiguous international ground/city keywords -> home country (for ODI home bonus)
INTL_HOME_MAP: tuple[tuple[str, str], ...] = (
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
    ("newlands", "South Africa"), ("wanderers", "South Africa"), ("supersport", "South Africa"),
    ("centurion", "South Africa"), ("kingsmead", "South Africa"), ("st george", "South Africa"),
    ("boland park", "South Africa"), ("willowmoore", "South Africa"), ("buffalo park", "South Africa"),
    ("potchefstroom", "South Africa"), ("kimberley", "South Africa"),
    ("kensington oval", "West Indies"), ("brian lara", "West Indies"), ("providence", "West Indies"),
    ("queen's park oval", "West Indies"), ("sabina park", "West Indies"), ("sir vivian richards", "West Indies"),
    ("daren sammy", "West Indies"), ("warner park", "West Indies"), ("arnos vale", "West Indies"),
    ("premadasa", "Sri Lanka"), ("dambulla", "Sri Lanka"), ("pallekele", "Sri Lanka"),
    ("galle", "Sri Lanka"), ("colombo", "Sri Lanka"), ("hambantota", "Sri Lanka"),
    ("gaddafi", "Pakistan"), ("national stadium, karachi", "Pakistan"), ("rawalpindi", "Pakistan"),
    ("multan", "Pakistan"), ("iqbal stadium", "Pakistan"),
    ("shere bangla", "Bangladesh"), ("sylhet", "Bangladesh"), ("chattogram", "Bangladesh"),
    ("mirpur", "Bangladesh"), ("zahur ahmed", "Bangladesh"),
    ("malahide", "Ireland"), ("clontarf", "Ireland"), ("stormont", "Ireland"), ("bready", "Ireland"),
    # Additional unambiguous Top-10 grounds (fixes ~31% unmapped ODI venues)
    ("leicester", "England"), ("grace road", "England"),
    ("worcester", "England"), ("new road", "England"),
    ("chester-le-street", "England"), ("riverside ground", "England"),
    ("northampton", "England"), ("county ground, northampton", "England"),
    ("nottingham", "England"), ("bristol", "England"), ("cardiff", "England"),
    ("sophia gardens", "England"), ("cheltenham", "England"), ("loughborough", "England"),
    ("blackpool", "England"), ("uxbridge", "England"), ("beckenham", "England"),
    ("karachi", "Pakistan"), ("lahore", "Pakistan"), ("faisalabad", "Pakistan"),
    ("lincoln", "New Zealand"), ("bert sutcliffe", "New Zealand"),
    ("queenstown", "New Zealand"), ("pukekura park", "New Zealand"),
    ("fitzherbert", "New Zealand"), ("palmerston north", "New Zealand"),
    ("molyneux", "New Zealand"), ("cobham oval", "New Zealand"),
    ("owen delany", "New Zealand"), ("tauranga", "New Zealand"),
    ("hamilton", "New Zealand"), ("wellington", "New Zealand"),
    ("christchurch", "New Zealand"), ("dunedin", "New Zealand"),
    ("auckland", "New Zealand"), ("napier", "New Zealand"), ("nelson", "New Zealand"),
    ("antigua", "West Indies"), ("coolidge", "West Indies"),
    ("trinidad", "West Indies"), ("barbados", "West Indies"),
    ("guyana", "West Indies"), ("jamaica", "West Indies"),
    ("st lucia", "West Indies"), ("st kitts", "West Indies"),
    ("grenada", "West Indies"), ("national cricket stadium, st george's", "West Indies"),
    ("sinhalese sports club", "Sri Lanka"), ("saravanamuttu", "Sri Lanka"),
    ("rangiri", "Sri Lanka"), ("katunayake", "Sri Lanka"),
    ("welagedara", "Sri Lanka"), ("asgiriya", "Sri Lanka"), ("moratuwa", "Sri Lanka"),
    ("mackay", "Australia"), ("cairns", "Australia"), ("coffs harbour", "Australia"),
    ("alice springs", "Australia"), ("ballarat", "Australia"), ("geelong", "Australia"),
    ("drummoyne", "Australia"), ("karen rolton", "Australia"), ("allan border", "Australia"),
    ("bellerive", "Australia"), ("w.a.c.a", "Australia"), ("waca", "Australia"),
    ("optus stadium", "Australia"), ("gabba", "Australia"), ("mcg", "Australia"), ("scg", "Australia"),
    ("east london", "South Africa"), ("paarl", "South Africa"), ("benoni", "South Africa"),
    ("bloemfontein", "South Africa"), ("mangaung", "South Africa"), ("pietermaritzburg", "South Africa"),
    ("senwes park", "South Africa"), ("gqeberha", "South Africa"), ("port elizabeth", "South Africa"),
    ("c.a.b", "India"), ("mullanpur", "India"), ("ranchi", "India"), ("raipur", "India"),
    ("dharamsala", "India"), ("jaipur", "India"), ("kanpur", "India"), ("hyderabad", "India"),
    ("thiruvananthapuram", "India"), ("chennai", "India"), ("kolkata", "India"),
    ("mumbai", "India"), ("bengaluru", "India"), ("bangalore", "India"), ("delhi", "India"),
    ("arun jaitley", "India"), ("feroz shah kotla", "India"), ("pune", "India"),
    ("ahmedabad", "India"), ("baroda", "India"), ("mysore", "India"), ("vijayawada", "India"),
    ("cox's bazar", "Bangladesh"), ("fatullah", "Bangladesh"), ("bogra", "Bangladesh"),
    ("khulna", "Bangladesh"), ("dhaka", "Bangladesh"), ("chittagong", "Bangladesh"),
    ("dublin", "Ireland"), ("belfast", "Ireland"), ("eglinton", "Ireland"),
    ("the hills", "Ireland"), ("castle avenue", "Ireland"),
)


def infer_home_team(venue: str, city: str = "") -> str | None:
    """Return home country for an unambiguous international venue, else None."""
    text = f"{venue} {city}".lower()
    for kw, team in INTL_HOME_MAP:
        if kw in text:
            return team
    return None


@dataclass(frozen=True)
class MoneylineRecipe:
    category: str
    label: str
    k_val: float
    idle_hl_days: float | None
    use_mov: bool
    w_elo: float
    w_nrr: float
    w_pl: float
    confidence: str
    note: str
    season_reg: float | None = None
    home_elo_bonus: float = 0.0
    cross_fmt_weight: float = 0.0
    glicko_blend: float = 0.0


MONEYLINE_RECIPES: dict[str, MoneylineRecipe] = {
    "t20i": MoneylineRecipe(
        category="intl",
        label="MOV-Elo + Glicko-1 + ODI Form + Home (Top-10)",
        k_val=24.0,
        idle_hl_days=None,
        use_mov=True,
        w_elo=1.00,
        w_nrr=0.00,
        w_pl=0.00,
        confidence="High",
        note="50/50 MOV-Elo + Glicko-1 uncertainty blend with 15% causal ODI Elo & +15 home bonus — beats pure Elo in 6/7 years.",
        home_elo_bonus=15.0,
        cross_fmt_weight=0.15,
        glicko_blend=0.50,
    ),
    "odi": MoneylineRecipe(
        category="intl",
        label="MOV-Elo + Glicko-1 + T20I Form + Home (ODI)",
        k_val=24.0,
        idle_hl_days=None,
        use_mov=True,
        w_elo=1.00,
        w_nrr=0.00,
        w_pl=0.00,
        confidence="High",
        note="Strongest toss-free signal — 50/50 MOV-Elo + Glicko-1 uncertainty blend with 15% T20I Elo & +35 home bonus (p=0.041).",
        home_elo_bonus=35.0,
        cross_fmt_weight=0.15,
        glicko_blend=0.50,
    ),
    "w_super_smash": MoneylineRecipe(
        category="domestic",
        label="Off-Season MOV-Elo + NRR + XI",
        k_val=28.0,
        idle_hl_days=None,
        use_mov=True,
        w_elo=0.80,
        w_nrr=0.10,
        w_pl=0.10,
        confidence="Good",
        note="NZ domestic cores stay stable — 20% off-season reset (120d+ gap) improved LL, AUC & ECE.",
        season_reg=0.80,
    ),
    "wcpl": MoneylineRecipe(
        category="domestic",
        label="Decayed MOV-Elo + NRR + XI",
        k_val=28.0,
        idle_hl_days=730.0,
        use_mov=True,
        w_elo=0.80,
        w_nrr=0.10,
        w_pl=0.10,
        confidence="Low sample",
        note="Small history (20 test games) — use small stakes or pass.",
    ),
    "wbbl": MoneylineRecipe(
        category="franchise",
        label="Fast MOV-Elo + NRR + XI",
        k_val=24.0,
        idle_hl_days=240.0,
        use_mov=True,
        w_elo=0.40,
        w_nrr=0.25,
        w_pl=0.35,
        confidence="Moderate",
        note="Draft/player turnover makes WBBL tight; player-XI + fast decay beats Elo.",
    ),
    "w_hundred": MoneylineRecipe(
        category="franchise",
        label="Fast MOV-Elo + NRR + XI",
        k_val=24.0,
        idle_hl_days=240.0,
        use_mov=True,
        w_elo=0.40,
        w_nrr=0.25,
        w_pl=0.35,
        confidence="Moderate",
        note="100-ball franchise parity; combines fast-decay Elo, NRR, and player impact.",
    ),
    "w_t20_blast": MoneylineRecipe(
        category="franchise",
        label="Fast MOV-Elo + NRR + XI",
        k_val=24.0,
        idle_hl_days=240.0,
        use_mov=True,
        w_elo=0.40,
        w_nrr=0.25,
        w_pl=0.35,
        confidence="Moderate",
        note="2 seasons of Blast data; cross-league player ratings help significantly.",
    ),
    "wpl": MoneylineRecipe(
        category="franchise",
        label="Fast MOV-Elo + NRR + XI",
        k_val=24.0,
        idle_hl_days=240.0,
        use_mov=True,
        w_elo=0.40,
        w_nrr=0.25,
        w_pl=0.35,
        confidence="Low sample",
        note="Small, high-parity league (48 test games) — prefer XI adjustments or pass.",
    ),
}


@dataclass
class MoneylineMatch:
    comp_id: str
    match_id: str
    date_str: str
    dt: datetime
    team_a: str  # canonical, alphabetically sorted
    team_b: str
    winner_is_a: int
    players_a: list[str]
    players_b: list[str]
    is_top10_pair: bool
    is_dls: bool
    mov_score: float
    nrr_a: float | None
    bat_stats: dict[str, tuple[int, int]]
    bowl_stats: dict[str, tuple[int, int, int]]
    total_runs_game: int
    total_balls_game: int
    total_wkts_game: int
    venue: str = ""
    home_a: float = 0.0


def canon_team(name: str) -> str:
    return TEAM_ALIASES.get(name, name)


def sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def fair_decimal_odds(prob: float) -> float:
    p = max(1e-4, min(1.0 - 1e-4, float(prob)))
    return round(1.0 / p, 2)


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


def load_moneyline_matches(raw_dir: Path, comp_ids: list[str] | None = None) -> list[MoneylineMatch]:
    """Load decisive matches across selected competitions with ball-by-ball player stats."""
    sources = T20_SOURCE_ZIPS + [("odi", "w_odi.zip")]
    if comp_ids is not None:
        wanted = set(comp_ids)
        sources = [s for s in sources if s[0] in wanted]

    rows: list[MoneylineMatch] = []
    for comp_id, zname in sources:
        zp = raw_dir / zname
        if not zp.exists():
            continue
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
                c0, c1 = canon_team(raw_t0), canon_team(raw_t1)
                cw = canon_team(str(winner))
                if c0 <= c1:
                    t_a, t_b, raw_a, raw_b = c0, c1, raw_t0, raw_t1
                else:
                    t_a, t_b, raw_a, raw_b = c1, c0, raw_t1, raw_t0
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
                        in0_team = canon_team(str(inns[0].get("team", "")))
                        nrr_a = float(np.clip((r0 - r1) if in0_team == t_a else (r1 - r0), -5.0, 5.0))

                bat_s: dict[str, list[int]] = defaultdict(lambda: [0, 0])
                bowl_s: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
                tot_r = tot_b = tot_w = 0
                if not is_dls and comp_id != "odi":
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

                d_str = str(dates[0])
                venue = str(info.get("venue") or "").strip()
                city = str(info.get("city") or "").strip()
                home_a = 0.0
                if comp_id in ("odi", "t20i"):
                    ht = infer_home_team(venue, city)
                    if ht == t_a:
                        home_a = 1.0
                    elif ht == t_b:
                        home_a = -1.0
                rows.append(MoneylineMatch(
                    comp_id=comp_id,
                    match_id=f"{comp_id}_{Path(fn).stem}",
                    date_str=d_str,
                    dt=datetime.strptime(d_str[:10], "%Y-%m-%d"),
                    team_a=t_a,
                    team_b=t_b,
                    winner_is_a=winner_is_a,
                    players_a=pa,
                    players_b=pb,
                    is_top10_pair=(t_a in TOP10_TEAMS and t_b in TOP10_TEAMS),
                    is_dls=is_dls,
                    mov_score=mov,
                    nrr_a=nrr_a,
                    bat_stats={k: (v[0], v[1]) for k, v in bat_s.items()},
                    bowl_stats={k: (v[0], v[1], v[2]) for k, v in bowl_s.items()},
                    total_runs_game=tot_r,
                    total_balls_game=tot_b,
                    total_wkts_game=tot_w,
                    venue=venue,
                    home_a=home_a,
                ))
    rows.sort(key=lambda r: (r.date_str, r.match_id))
    return rows


def _log_loss(y: np.ndarray, p: np.ndarray) -> float:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def _brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((y - p) ** 2))


def _roc_auc(y: np.ndarray, p: np.ndarray) -> float:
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


def _ece(y: np.ndarray, p: np.ndarray, n_bins: int = 5) -> float:
    conf = np.where(p >= 0.5, p, 1.0 - p)
    hit = ((p >= 0.5).astype(int) == y).astype(float)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    out = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & (conf < hi if hi < 1.0 else conf <= hi)
        if np.any(m):
            out += (np.sum(m) / len(y)) * abs(float(np.mean(hit[m])) - float(np.mean(conf[m])))
    return float(out)


def _bootstrap_p(y: np.ndarray, p_new: np.ndarray, p_ref: np.ndarray, n_boot: int = 1200) -> float:
    rng = np.random.default_rng(7)
    pn = np.clip(p_new, 1e-6, 1.0 - 1e-6)
    pr = np.clip(p_ref, 1e-6, 1.0 - 1e-6)
    diff = -(y * np.log(pn) + (1.0 - y) * np.log(1.0 - pn)) + (y * np.log(pr) + (1.0 - y) * np.log(1.0 - pr))
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    return float(np.mean(diff[idx].mean(axis=1) >= 0.0))


def _run_t20_player_ratings(all_t20: list[MoneylineMatch]) -> tuple[
    dict[str, float],  # match_id -> causal last-XI gap (team_a - team_b)
    dict[str, float],  # player_name -> final net impact rating
    dict[tuple[str, str], float],  # (comp_id, canon_team) -> final last-XI avg rating
    dict[tuple[str, str], list[str]],  # (comp_id, canon_team) -> final last XI names
]:
    pl_bat_r: dict[str, float] = defaultdict(float)
    pl_bat_b: dict[str, float] = defaultdict(float)
    pl_bowl_r: dict[str, float] = defaultdict(float)
    pl_bowl_b: dict[str, float] = defaultdict(float)
    pl_bowl_w: dict[str, float] = defaultdict(float)
    last_xi: dict[tuple[str, str], list[str]] = {}
    lg_r = lg_b = lg_w = 0.0

    def _p_rating(p: str, avg_rpb: float, avg_wpb: float) -> float:
        br, bb = pl_bat_r[p], pl_bat_b[p]
        bat_imp = ((br + PLAYER_PRIOR_BALLS * avg_rpb) / (bb + PLAYER_PRIOR_BALLS) - avg_rpb) * 20.0
        or_, ob, ow = pl_bowl_r[p], pl_bowl_b[p], pl_bowl_w[p]
        econ_saved = (avg_rpb - (or_ + PLAYER_PRIOR_BALLS * avg_rpb) / (ob + PLAYER_PRIOR_BALLS)) * 15.0
        wkt_imp = (((ow + PLAYER_PRIOR_BALLS * avg_wpb) / (ob + PLAYER_PRIOR_BALLS)) - avg_wpb) * 15.0 * WICKET_RUN_EQUIV
        return bat_imp + econ_saved + wkt_imp

    def _team_avg(players: list[str], avg_rpb: float, avg_wpb: float) -> float:
        if not players:
            return 0.0
        return sum(_p_rating(p, avg_rpb, avg_wpb) for p in players) / len(players)

    match_gaps: dict[str, float] = {}
    for m in all_t20:
        avg_rpb = lg_r / lg_b if lg_b > 200 else 1.05
        avg_wpb = lg_w / lg_b if lg_b > 200 else 0.055
        pa = last_xi.get((m.comp_id, m.team_a), m.players_a)
        pb = last_xi.get((m.comp_id, m.team_b), m.players_b)
        match_gaps[m.match_id] = _team_avg(pa, avg_rpb, avg_wpb) - _team_avg(pb, avg_rpb, avg_wpb)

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

    final_rpb = lg_r / lg_b if lg_b > 200 else 1.05
    final_wpb = lg_w / lg_b if lg_b > 200 else 0.055
    all_players = set(pl_bat_b) | set(pl_bowl_b)
    player_ratings = {p: round(_p_rating(p, final_rpb, final_wpb), 2) for p in all_players}
    team_xi_avg = {k: round(_team_avg(ps, final_rpb, final_wpb), 2) for k, ps in last_xi.items()}
    return match_gaps, player_ratings, team_xi_avg, last_xi


def build_all_moneylines(
    raw_dir: Path,
    comp_teams: dict[str, list[str]],
    today_dt: datetime | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, float]]:
    """Build precomputed moneyline payloads + validation metrics for all competitions.

    Returns:
      - `payloads`: `{comp_id: moneyline_dict}` ready to embed inside `docs/data.json`
      - `player_net_imp`: `{player_name: net_impact_rating}` for live Playing XI updates
    """
    if today_dt is None:
        today_dt = datetime.now(timezone.utc).replace(tzinfo=None)

    all_rows = load_moneyline_matches(raw_dir)
    all_t20 = [r for r in all_rows if r.comp_id != "odi"]
    pl_gaps, player_ratings, team_xi_avg, _ = _run_t20_player_ratings(all_t20)

    def _build_mov_elo_history(src: list[MoneylineMatch]) -> tuple[dict[str, list[tuple[datetime, float]]], dict[str, float]]:
        elo: dict[str, float] = defaultdict(lambda: 1500.0)
        hist: dict[str, list[tuple[datetime, float]]] = defaultdict(list)
        for r in src:
            ra, rb = elo[r.team_a], elo[r.team_b]
            pa = 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))
            ya = float(r.winner_is_a)
            ke = 24.0 * r.mov_score
            elo[r.team_a] = ra + ke * (ya - pa)
            elo[r.team_b] = rb + ke * ((1.0 - ya) - (1.0 - pa))
            hist[r.team_a].append((r.dt, elo[r.team_a]))
            hist[r.team_b].append((r.dt, elo[r.team_b]))
        return hist, dict(elo)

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

    t20i_t10_all = [r for r in all_rows if r.comp_id == "t20i" and r.is_top10_pair]
    odi_all = [r for r in all_rows if r.comp_id == "odi"]
    t20i_hist, t20i_final = _build_mov_elo_history(t20i_t10_all)
    odi_hist, odi_final = _build_mov_elo_history(odi_all)
    cross_hist_map = {"t20i": odi_hist, "odi": t20i_hist}
    cross_final_map = {"t20i": odi_final, "odi": t20i_final}

    payloads: dict[str, dict[str, Any]] = {}
    for comp_id, recipe in MONEYLINE_RECIPES.items():
        if comp_id not in comp_teams:
            continue
        if comp_id == "t20i":
            rows = t20i_t10_all
        elif comp_id == "odi":
            rows = odi_all
        else:
            rows = [r for r in all_rows if r.comp_id == comp_id]

        if not rows:
            continue

        # Run strictly causal walk-forward pass to compute both metrics AND final ratings
        n = len(rows)
        y_arr = np.zeros(n)
        elo24_d = np.zeros(n)
        mov_d = np.zeros(n)
        nrr_d = np.zeros(n)
        pl_d = np.array([pl_gaps.get(r.match_id, 0.0) if comp_id != "odi" else 0.0 for r in rows])

        elo24: dict[str, float] = defaultdict(lambda: 1500.0)
        elo_m: dict[str, float] = defaultdict(lambda: 1500.0)
        last_dt: dict[str, datetime] = {}
        nrr_h: dict[str, list[tuple[datetime, float]]] = defaultdict(list)
        match_cnt: dict[str, int] = defaultdict(int)

        def _decay(t: str, now_dt: datetime) -> float:
            r = elo_m[t]
            if t not in last_dt:
                return r
            days = max(0, (now_dt - last_dt[t]).days)
            if recipe.season_reg is not None and days > 120:
                return 1500.0 + (r - 1500.0) * recipe.season_reg
            if recipe.idle_hl_days is None or days <= 0:
                return r
            return 1500.0 + (r - 1500.0) * (0.5 ** (days / recipe.idle_hl_days))

        def _nrr(t: str, now_dt: datetime) -> float:
            sw = sv = 0.0
            for dth, v in nrr_h[t][-40:]:
                w = 0.5 ** (max(0, (now_dt - dth).days) / NRR_HALF_LIFE_DAYS)
                sw += w
                sv += w * v
            return sv / (sw + NRR_PRIOR)

        # Glicko-1 state (used when recipe.glicko_blend > 0)
        g_mu: dict[str, float] = defaultdict(lambda: 1500.0)
        g_rd: dict[str, float] = defaultdict(lambda: 180.0)
        g_last: dict[str, datetime] = {}
        g_pred = np.zeros(n)
        c_rd = 8.0
        rd_init = 180.0
        rd_min = 55.0

        def _g_rd_now(t: str, now_dt: datetime) -> float:
            if t not in g_last:
                return rd_init
            months = max(0.0, (now_dt - g_last[t]).days / 30.0)
            return min(rd_init, math.sqrt(g_rd[t] ** 2 + (c_rd ** 2) * months))

        for i, r in enumerate(rows):
            y_arr[i] = float(r.winner_is_a)
            elo24_d[i] = elo24[r.team_a] - elo24[r.team_b]
            da = _decay(r.team_a, r.dt)
            db = _decay(r.team_b, r.dt)
            home_shift = recipe.home_elo_bonus * r.home_a
            x_hist = cross_hist_map.get(comp_id) if recipe.cross_fmt_weight > 0 else None
            xd = (_lookup_elo_before(x_hist, r.team_a, r.dt) - _lookup_elo_before(x_hist, r.team_b, r.dt)) if x_hist is not None else 0.0
            if x_hist is not None:
                mov_d[i] = (1.0 - recipe.cross_fmt_weight) * (da - db) + recipe.cross_fmt_weight * xd + home_shift
            else:
                mov_d[i] = (da - db) + home_shift
            nrr_d[i] = _nrr(r.team_a, r.dt) - _nrr(r.team_b, r.dt)

            if recipe.glicko_blend > 0:
                rda = _g_rd_now(r.team_a, r.dt)
                rdb = _g_rd_now(r.team_b, r.dt)
                g_pair = 1.0 / math.sqrt(1.0 + 3.0 * (ELO_SCALE ** 2) * (rda ** 2 + rdb ** 2) / (math.pi ** 2))
                g_diff = (1.0 - recipe.cross_fmt_weight) * (g_mu[r.team_a] - g_mu[r.team_b]) + recipe.cross_fmt_weight * xd + home_shift
                g_pred[i] = float(sigmoid(ELO_SCALE * g_pair * g_diff))

                g_b = 1.0 / math.sqrt(1.0 + 3.0 * (ELO_SCALE ** 2) * (rdb ** 2) / (math.pi ** 2))
                g_a = 1.0 / math.sqrt(1.0 + 3.0 * (ELO_SCALE ** 2) * (rda ** 2) / (math.pi ** 2))
                ea = float(sigmoid(ELO_SCALE * g_b * (g_mu[r.team_a] - g_mu[r.team_b] + home_shift)))
                eb = 1.0 - ea
                mv = r.mov_score if recipe.use_mov else 1.0
                d2_a = 1.0 / max((ELO_SCALE ** 2) * (g_b ** 2) * ea * (1.0 - ea), 1e-8)
                d2_b = 1.0 / max((ELO_SCALE ** 2) * (g_a ** 2) * eb * (1.0 - eb), 1e-8)
                inv_a = 1.0 / (rda ** 2) + 1.0 / d2_a
                inv_b = 1.0 / (rdb ** 2) + 1.0 / d2_b
                g_mu[r.team_a] += (ELO_SCALE / inv_a) * g_b * (y_arr[i] - ea) * mv
                g_mu[r.team_b] += (ELO_SCALE / inv_b) * g_a * ((1.0 - y_arr[i]) - eb) * mv
                g_rd[r.team_a] = max(rd_min, 1.0 / math.sqrt(inv_a))
                g_rd[r.team_b] = max(rd_min, 1.0 / math.sqrt(inv_b))
                g_last[r.team_a] = r.dt
                g_last[r.team_b] = r.dt

            pa24 = 1.0 / (1.0 + 10.0 ** ((elo24[r.team_b] - elo24[r.team_a]) / 400.0))
            elo24[r.team_a] += 24.0 * (y_arr[i] - pa24)
            elo24[r.team_b] += 24.0 * ((1.0 - y_arr[i]) - (1.0 - pa24))

            pa_m = 1.0 / (1.0 + 10.0 ** ((db - da - home_shift) / 400.0))
            ke = recipe.k_val * (r.mov_score if recipe.use_mov else 1.0)
            elo_m[r.team_a] = da + ke * (y_arr[i] - pa_m)
            elo_m[r.team_b] = db + ke * ((1.0 - y_arr[i]) - (1.0 - pa_m))
            last_dt[r.team_a] = r.dt
            last_dt[r.team_b] = r.dt
            match_cnt[r.team_a] += 1
            match_cnt[r.team_b] += 1
            if r.nrr_a is not None:
                nrr_h[r.team_a].append((r.dt, r.nrr_a))
                nrr_h[r.team_b].append((r.dt, -r.nrr_a))

        # Walk-forward metrics on last 40% (Top-10 pairs for ODI)
        burn = max(12, n // 3) if n < 60 else max(40, int(n * 0.40))
        if comp_id == "odi":
            t10_idx = np.where([r.is_top10_pair for r in rows])[0]
            te_idx = t10_idx[max(40, int(len(t10_idx) * 0.40)):]
        else:
            te_idx = np.arange(burn, n)

        yt = y_arr[te_idx]
        p_old = np.asarray(sigmoid(ELO_SCALE * elo24_d[te_idx]), dtype=float)
        logit_new = (
            recipe.w_elo * (ELO_SCALE * mov_d[te_idx])
            + recipe.w_nrr * (NRR_LOGIT_SCALE * nrr_d[te_idx])
            + recipe.w_pl * (PL_LOGIT_SCALE * pl_d[te_idx])
        )
        p_new = np.asarray(sigmoid(logit_new), dtype=float)
        if recipe.glicko_blend > 0:
            p_new = (1.0 - recipe.glicko_blend) * p_new + recipe.glicko_blend * g_pred[te_idx]
        p_coin = np.full(len(te_idx), 0.5)

        metrics = {
            "log_loss": round(_log_loss(yt, p_new), 4),
            "elo24_log_loss": round(_log_loss(yt, p_old), 4),
            "brier": round(_brier(yt, p_new), 4),
            "acc": round(100.0 * float(np.mean((p_new >= 0.5).astype(int) == yt)), 1),
            "auc": round(_roc_auc(yt, p_new), 4),
            "ece": round(_ece(yt, p_new), 4),
            "test_n": int(len(te_idx)),
            "p_vs_coin": round(_bootstrap_p(yt, p_new, p_coin), 4),
        }

        # Current pre-match ratings as of today_dt for every UI team
        teams = comp_teams[comp_id]
        ratings: dict[str, dict[str, float]] = {}
        for t in teams:
            ct = canon_team(t)
            entry: dict[str, float] = {
                "mov_elo": round(_decay(ct, today_dt), 1),
                "nrr": round(_nrr(ct, today_dt), 3),
                "xi_rating": round(team_xi_avg.get((comp_id, ct), 0.0) if comp_id != "odi" else 0.0, 2),
                "matches": int(match_cnt.get(ct, 0)),
            }
            if recipe.glicko_blend > 0:
                entry["glicko_mu"] = round(g_mu[ct], 1)
                entry["glicko_rd"] = round(_g_rd_now(ct, today_dt), 1)
            ratings[t] = entry

        x_final = cross_final_map.get(comp_id) if recipe.cross_fmt_weight > 0 else None
        matchups: dict[str, dict[str, float]] = {}
        for ta in teams:
            for tb in teams:
                if ta == tb:
                    continue
                ra, rb = ratings[ta], ratings[tb]
                cta, ctb = canon_team(ta), canon_team(tb)
                xd = (x_final.get(cta, 1500.0) - x_final.get(ctb, 1500.0)) if x_final is not None else 0.0
                if x_final is not None:
                    elo_diff = (1.0 - recipe.cross_fmt_weight) * (ra["mov_elo"] - rb["mov_elo"]) + recipe.cross_fmt_weight * xd
                else:
                    elo_diff = ra["mov_elo"] - rb["mov_elo"]
                e_l = recipe.w_elo * ELO_SCALE * elo_diff
                n_l = recipe.w_nrr * NRR_LOGIT_SCALE * (ra["nrr"] - rb["nrr"])
                p_l = recipe.w_pl * PL_LOGIT_SCALE * (ra["xi_rating"] - rb["xi_rating"])
                p_a = float(sigmoid(e_l + n_l + p_l))
                if recipe.glicko_blend > 0:
                    rda = _g_rd_now(cta, today_dt)
                    rdb = _g_rd_now(ctb, today_dt)
                    g_pair = 1.0 / math.sqrt(1.0 + 3.0 * (ELO_SCALE ** 2) * (rda ** 2 + rdb ** 2) / (math.pi ** 2))
                    g_diff = (1.0 - recipe.cross_fmt_weight) * (g_mu[cta] - g_mu[ctb]) + recipe.cross_fmt_weight * xd
                    p_g = float(sigmoid(ELO_SCALE * g_pair * g_diff))
                    p_a = (1.0 - recipe.glicko_blend) * p_a + recipe.glicko_blend * p_g
                    p_clip = min(max(p_a, 1e-4), 1.0 - 1e-4)
                    e_l = math.log(p_clip / (1.0 - p_clip))
                matchups[f"{ta}||{tb}"] = {
                    "p_a": round(p_a, 4),
                    "fair_a": fair_decimal_odds(p_a),
                    "fair_b": fair_decimal_odds(1.0 - p_a),
                    "elo_l": round(e_l, 4),
                    "nrr_l": round(n_l, 4),
                    "pl_l": round(p_l, 4),
                }

        venue_home: dict[str, str] = {}
        if recipe.home_elo_bonus > 0:
            for r in rows:
                if r.venue and r.venue not in venue_home:
                    ht = infer_home_team(r.venue)
                    if ht:
                        venue_home[r.venue] = ht

        payloads[comp_id] = {
            "category": recipe.category,
            "recipe": recipe.label,
            "confidence": recipe.confidence,
            "note": recipe.note,
            "w_elo": recipe.w_elo,
            "w_nrr": recipe.w_nrr,
            "w_pl": recipe.w_pl,
            "pl_scale": PL_LOGIT_SCALE,
            "home_bonus_elo": recipe.home_elo_bonus,
            "cross_fmt_weight": recipe.cross_fmt_weight,
            "glicko_blend": recipe.glicko_blend,
            "venue_home": venue_home,
            "metrics": metrics,
            "ratings": ratings,
            "matchups": matchups,
        }

    return payloads, player_ratings
