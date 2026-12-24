"""Module 2 Feature Aggregator & Parquet Cache.

Key design guarantees:
1. T20 and ODI data are ALWAYS partitioned and saved separately
   (`data/processed/t20/` vs `data/processed/odi/`).
2. 1st-innings totals are modeled strictly separately from 2nd-innings chase caps.
   (2nd-innings average is saved for reference only on `venue_profiles.parquet`.)
3. Exponential recency decay gives recent matches higher weight:
   Example with `half_life_days = 180`:
     - Match played today (age = 0d)   -> weight = 1.00
     - Match played 6 months ago (180d) -> weight = 0.50
     - Match played 1 year ago (360d)   -> weight = 0.25
   Total row weight = `league_weight * exp(-ln(2) * age_days / half_life_days)`.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wcm.ingestion.cricsheet import InningsSummary


# Opponent tier classification for Top 10 Women's teams (used for tier splits)
TEAM_TIER_MAP: dict[str, str] = {
    "Australia": "top",
    "England": "top",
    "India": "top",
    "South Africa": "similar",
    "New Zealand": "similar",
    "West Indies": "similar",
    "Sri Lanka": "bottom",
    "Pakistan": "bottom",
    "Bangladesh": "bottom",
    "Ireland": "bottom",
}

T20_PHASES: list[tuple[str, int, int]] = [
    ("1-6", 1, 6),
    ("7-15", 7, 15),
    ("16-20", 16, 20),
]

ODI_PHASES: list[tuple[str, int, int]] = [
    ("1-10", 1, 10),
    ("11-40", 11, 40),
    ("41-50", 41, 50),
]


def _normalize_format(match_format: str) -> str:
    return "t20" if match_format.lower().startswith("t20") else "odi"


def _phase_for_over(over_number_1_indexed: int, match_format: str) -> str:
    phases = T20_PHASES if _normalize_format(match_format) == "t20" else ODI_PHASES
    for label, start_ov, end_ov in phases:
        if start_ov <= over_number_1_indexed <= end_ov:
            return label
    return phases[-1][0]


def _recency_weight(match_date: str, ref_date: datetime, half_life_days: float) -> float:
    if half_life_days <= 0:
        return 1.0
    try:
        dt = datetime.fromisoformat(str(match_date)[:10])
    except ValueError:
        return 0.5
    age_days = max(0.0, (ref_date - dt).total_seconds() / 86_400.0)
    return math.exp(-math.log(2.0) * age_days / half_life_days)


def opponent_tier(team_name: str) -> str:
    return TEAM_TIER_MAP.get(team_name, "bottom")


def extract_delivery_records(
    match_data: dict[str, Any],
    match_id: str,
    source_id: str,
    match_format: str,
    league_weight: float,
) -> list[dict[str, Any]]:
    """Flatten one Cricsheet match JSON into ball-level dicts for feature aggregation."""
    fmt = _normalize_format(match_format)
    info = match_data.get("info") or {}
    teams = info.get("teams") or []
    if len(teams) != 2:
        return []

    match_date = str((info.get("dates") or [""])[0])
    venue = str(info.get("venue") or "Unknown Venue")

    rows: list[dict[str, Any]] = []
    for inn_idx, inn in enumerate(match_data.get("innings") or [], start=1):
        if inn_idx > 2:
            break
        batting_team = str(inn.get("team") or "")
        bowling_team = teams[1] if teams[0] == batting_team else teams[0]
        opp_tier = opponent_tier(bowling_team)
        batting_order: dict[str, int] = {}

        for over_obj in inn.get("overs") or []:
            over_num = int(over_obj.get("over", 0)) + 1
            phase = _phase_for_over(over_num, fmt)
            for delivery in over_obj.get("deliveries") or []:
                batter = str(delivery.get("batter") or "")
                bowler = str(delivery.get("bowler") or "")
                if batter and batter not in batting_order:
                    batting_order[batter] = len(batting_order) + 1
                pos = batting_order.get(batter, 99)
                depth_group = "1-5" if 1 <= pos <= 5 else ("6-8" if 6 <= pos <= 8 else "9-11")

                runs_obj = delivery.get("runs") or {}
                batter_runs = int(runs_obj.get("batter", 0))
                total_runs = int(runs_obj.get("total", 0))
                extras = delivery.get("extras") or {}
                wides = int(extras.get("wides", 0))
                noballs = int(extras.get("noballs", 0))
                byes = int(extras.get("byes", 0))
                legbyes = int(extras.get("legbyes", 0))
                is_legal = 1 if (wides == 0 and noballs == 0) else 0
                is_four = 1 if batter_runs == 4 else 0
                is_six = 1 if batter_runs == 6 else 0
                wickets = len(delivery.get("wickets") or [])

                rows.append(
                    {
                        "match_id": match_id,
                        "match_date": match_date,
                        "match_format": fmt,
                        "source_id": source_id,
                        "league_weight": float(league_weight),
                        "innings_number": inn_idx,
                        "batting_team": batting_team,
                        "bowling_team": bowling_team,
                        "opponent_tier": opp_tier,
                        "venue": venue,
                        "over_number": over_num,
                        "phase": phase,
                        "batter": batter,
                        "bowler": bowler,
                        "batting_position": pos,
                        "depth_group": depth_group,
                        "batter_runs": batter_runs,
                        "total_runs": total_runs,
                        "wides": wides,
                        "noballs": noballs,
                        "byes": byes,
                        "legbyes": legbyes,
                        "is_legal": is_legal,
                        "is_four": is_four,
                        "is_six": is_six,
                        "wickets": wickets,
                    }
                )
    return rows


@dataclass(frozen=True)
class AggregatedFeatures:
    """In-memory bundle of aggregated feature tables for one format."""

    match_format: str
    player_batting: pd.DataFrame
    player_bowling: pd.DataFrame
    batting_depth: pd.DataFrame
    team_extras: pd.DataFrame
    bowler_extras: pd.DataFrame
    phase_rates: pd.DataFrame
    venue_profiles: pd.DataFrame
    global_summary: dict[str, Any]


def _weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    w_sum = float(weights.sum())
    if w_sum <= 0:
        return 0.0
    return float((values * weights).sum() / w_sum)


def aggregate_features(
    innings_summaries: list[InningsSummary],
    delivery_records: list[dict[str, Any]],
    match_format: str,
    half_life_days: float = 180.0,
    reference_date: datetime | None = None,
) -> AggregatedFeatures:
    """Compute all cached Module 2 feature tables strictly for one format."""
    fmt = _normalize_format(match_format)
    ref_dt = reference_date or datetime(2026, 12, 24)

    # Filter strictly by format
    fmt_innings = [s.to_dict() for s in innings_summaries if _normalize_format(s.match_format) == fmt]
    inn_df = pd.DataFrame(fmt_innings)
    if inn_df.empty:
        empty = pd.DataFrame()
        return AggregatedFeatures(
            match_format=fmt,
            player_batting=empty,
            player_bowling=empty,
            batting_depth=empty,
            team_extras=empty,
            bowler_extras=empty,
            phase_rates=empty,
            venue_profiles=empty,
            global_summary={"match_format": fmt, "innings_1_count": 0},
        )

    inn_df["recency_w"] = inn_df["match_date"].apply(lambda d: _recency_weight(d, ref_dt, half_life_days))
    inn_df["eff_w"] = inn_df["league_weight"].astype(float) * inn_df["recency_w"]
    inn_df["total_extras"] = inn_df["wides"] + inn_df["noballs"] + inn_df["byes"] + inn_df["legbyes"]

    # Partition strictly: 1st innings vs 2nd innings chase caps
    inn1 = inn_df[inn_df["innings_number"] == 1].copy()
    inn2 = inn_df[inn_df["innings_number"] == 2].copy()

    global_mean_1st = _weighted_mean(inn1["total_runs"], inn1["eff_w"]) if not inn1.empty else (136.0 if fmt == "t20" else 228.0)
    global_sd_1st = float(inn1["total_runs"].std(ddof=0)) if len(inn1) >= 2 else (24.0 if fmt == "t20" else 42.0)
    if global_sd_1st <= 0:
        global_sd_1st = 20.0 if fmt == "t20" else 35.0

    # Opponent-strength baseline using 1st-innings bowling economy proxy (runs conceded relative to global mean)
    opp_conceded_map: dict[str, float] = {}
    if not inn1.empty:
        for team, grp in inn1.groupby("bowling_team"):
            opp_conceded_map[str(team)] = _weighted_mean(grp["total_runs"], grp["eff_w"]) - global_mean_1st

    # Venue profiles (opponent-adjusted 1st-innings par, separate 2nd-inn avg, trend, Boundary%)
    venue_rows: list[dict[str, Any]] = []
    if not inn1.empty:
        for venue, grp in inn1.groupby("venue"):
            grp = grp.copy()
            grp["opp_adj_runs"] = grp["total_runs"] - grp["bowling_team"].map(opp_conceded_map).fillna(0.0)
            opp_adj_par = _weighted_mean(grp["opp_adj_runs"], grp["eff_w"])
            raw_mean_1st = _weighted_mean(grp["total_runs"], grp["eff_w"])
            sd_1st = float(grp["total_runs"].std(ddof=0)) if len(grp) >= 2 else global_sd_1st
            boundary_pct = _weighted_mean(grp["boundary_pct"], grp["eff_w"])

            # Trend: compare newer half vs older half of matches at this venue
            grp_sorted = grp.sort_values("match_date")
            mid = max(1, len(grp_sorted) // 2)
            old_avg = float(grp_sorted.iloc[:mid]["total_runs"].mean())
            new_avg = float(grp_sorted.iloc[-mid:]["total_runs"].mean())
            trend = new_avg - old_avg

            v2 = inn2[inn2["venue"] == venue] if not inn2.empty else pd.DataFrame()
            avg_2nd = _weighted_mean(v2["total_runs"], v2["eff_w"]) if not v2.empty else None

            venue_rows.append(
                {
                    "venue": str(venue),
                    "match_format": fmt,
                    "matches_1st": int(len(grp)),
                    "effective_matches_1st": round(float(grp["eff_w"].sum()), 3),
                    "raw_mean_1st": round(raw_mean_1st, 2),
                    "opp_adj_par_1st": round(opp_adj_par, 2),
                    "sd_1st": round(sd_1st, 2),
                    "scoring_trend_1st": round(trend, 2),
                    "avg_2nd_innings_ref": round(avg_2nd, 2) if avg_2nd is not None else np.nan,
                    "boundary_pct": round(boundary_pct, 5),
                }
            )
    venue_profiles = pd.DataFrame(venue_rows)

    # Team extras per 1st innings
    team_extras_rows: list[dict[str, Any]] = []
    if not inn1.empty:
        for team, grp in inn1.groupby("bowling_team"):
            team_extras_rows.append(
                {
                    "bowling_team": str(team),
                    "match_format": fmt,
                    "innings_count": int(len(grp)),
                    "wides_per_inn": round(_weighted_mean(grp["wides"], grp["eff_w"]), 3),
                    "noballs_per_inn": round(_weighted_mean(grp["noballs"], grp["eff_w"]), 3),
                    "byes_per_inn": round(_weighted_mean(grp["byes"], grp["eff_w"]), 3),
                    "legbyes_per_inn": round(_weighted_mean(grp["legbyes"], grp["eff_w"]), 3),
                    "total_extras_per_inn": round(_weighted_mean(grp["total_extras"], grp["eff_w"]), 3),
                }
            )
    team_extras = pd.DataFrame(team_extras_rows)

    # Ball-level aggregations (strictly 1st innings for model ratings)
    del_df = pd.DataFrame([r for r in delivery_records if _normalize_format(r["match_format"]) == fmt and r["innings_number"] == 1])
    if del_df.empty:
        empty = pd.DataFrame()
        return AggregatedFeatures(
            match_format=fmt,
            player_batting=empty,
            player_bowling=empty,
            batting_depth=empty,
            team_extras=team_extras,
            bowler_extras=empty,
            phase_rates=empty,
            venue_profiles=venue_profiles,
            global_summary={
                "match_format": fmt,
                "innings_1_count": int(len(inn1)),
                "global_mean_1st": round(global_mean_1st, 2),
                "global_sd_1st": round(global_sd_1st, 2),
                "global_avg_2nd_ref": round(_weighted_mean(inn2["total_runs"], inn2["eff_w"]), 2) if not inn2.empty else None,
            },
        )

    del_df["recency_w"] = del_df["match_date"].apply(lambda d: _recency_weight(d, ref_dt, half_life_days))
    del_df["eff_w"] = del_df["league_weight"].astype(float) * del_df["recency_w"]
    del_df["w_runs"] = del_df["batter_runs"] * del_df["eff_w"]
    del_df["w_balls"] = del_df["is_legal"] * del_df["eff_w"]
    del_df["w_outs"] = del_df["wickets"] * del_df["eff_w"]
    del_df["w_total_runs"] = del_df["total_runs"] * del_df["eff_w"]
    del_df["w_boundaries"] = (del_df["is_four"] + del_df["is_six"]) * del_df["eff_w"]

    # 1) Player batting ratings + opponent-tier splits (top / similar / bottom)
    bat_rows: list[dict[str, Any]] = []
    for batter, grp in del_df.groupby("batter"):
        w_balls = float(grp["w_balls"].sum())
        w_runs = float(grp["w_runs"].sum())
        w_outs = float(grp["w_outs"].sum())
        sr = (w_runs / w_balls) * 100.0 if w_balls > 0 else 0.0
        avg = (w_runs / w_outs) if w_outs > 0 else w_runs
        boundary_pct = float(grp["w_boundaries"].sum() / w_balls) if w_balls > 0 else 0.0

        row: dict[str, Any] = {
            "player": str(batter),
            "match_format": fmt,
            "balls_faced": int(grp["is_legal"].sum()),
            "runs_scored": int(grp["batter_runs"].sum()),
            "weighted_strike_rate": round(sr, 2),
            "weighted_average": round(avg, 2),
            "boundary_pct": round(boundary_pct, 5),
        }
        for tier in ("top", "similar", "bottom"):
            tg = grp[grp["opponent_tier"] == tier]
            tw_balls = float(tg["w_balls"].sum())
            tw_runs = float(tg["w_runs"].sum())
            row[f"sr_vs_{tier}"] = round((tw_runs / tw_balls) * 100.0, 2) if tw_balls > 0 else np.nan
        bat_rows.append(row)
    player_batting = pd.DataFrame(bat_rows)

    # 2) Player bowling ratings + bowler extras
    bowl_rows: list[dict[str, Any]] = []
    bowler_extras_rows: list[dict[str, Any]] = []
    for bowler, grp in del_df.groupby("bowler"):
        w_balls = float(grp["w_balls"].sum())
        w_runs = float(grp["w_total_runs"].sum())
        w_wkts = float(grp["w_outs"].sum())
        econ = (w_runs / w_balls) * 6.0 if w_balls > 0 else 0.0
        wkts_per_over = (w_wkts / w_balls) * 6.0 if w_balls > 0 else 0.0
        bowl_rows.append(
            {
                "player": str(bowler),
                "match_format": fmt,
                "legal_balls": int(grp["is_legal"].sum()),
                "runs_conceded": int(grp["total_runs"].sum()),
                "wickets": int(grp["wickets"].sum()),
                "weighted_economy": round(econ, 3),
                "wickets_per_over": round(wkts_per_over, 3),
            }
        )
        n_inn = max(1, int(grp["match_id"].nunique()))
        bowler_extras_rows.append(
            {
                "bowler": str(bowler),
                "match_format": fmt,
                "innings_bowled": n_inn,
                "wides_per_inn": round(float(grp["wides"].sum()) / n_inn, 3),
                "noballs_per_inn": round(float(grp["noballs"].sum()) / n_inn, 3),
                "byes_per_inn": round(float(grp["byes"].sum()) / n_inn, 3),
                "legbyes_per_inn": round(float(grp["legbyes"].sum()) / n_inn, 3),
            }
        )
    player_bowling = pd.DataFrame(bowl_rows)
    bowler_extras = pd.DataFrame(bowler_extras_rows)

    # 3) Batting depth ratings split by #1-#5 vs #6-#8
    depth_rows: list[dict[str, Any]] = []
    for (team, depth_grp), grp in del_df[del_df["depth_group"].isin(["1-5", "6-8"])].groupby(["batting_team", "depth_group"]):
        w_balls = float(grp["w_balls"].sum())
        w_runs = float(grp["w_runs"].sum())
        w_outs = float(grp["w_outs"].sum())
        depth_rows.append(
            {
                "batting_team": str(team),
                "depth_group": str(depth_grp),
                "match_format": fmt,
                "strike_rate": round((w_runs / w_balls) * 100.0, 2) if w_balls > 0 else 0.0,
                "runs_per_wicket": round((w_runs / w_outs), 2) if w_outs > 0 else round(w_runs, 2),
                "boundary_pct": round(float(grp["w_boundaries"].sum() / w_balls), 5) if w_balls > 0 else 0.0,
            }
        )
    batting_depth = pd.DataFrame(depth_rows)

    # 4) Phase scoring and wicket rates
    phase_rows: list[dict[str, Any]] = []
    for (team, phase), grp in del_df.groupby(["batting_team", "phase"]):
        w_balls = float(grp["w_balls"].sum())
        w_runs = float(grp["w_total_runs"].sum())
        w_wkts = float(grp["w_outs"].sum())
        phase_rows.append(
            {
                "batting_team": str(team),
                "phase": str(phase),
                "match_format": fmt,
                "run_rate_per_over": round((w_runs / w_balls) * 6.0, 3) if w_balls > 0 else 0.0,
                "wicket_rate_per_over": round((w_wkts / w_balls) * 6.0, 3) if w_balls > 0 else 0.0,
                "boundary_pct": round(float(grp["w_boundaries"].sum() / w_balls), 5) if w_balls > 0 else 0.0,
            }
        )
    phase_rates = pd.DataFrame(phase_rows)

    global_summary: dict[str, Any] = {
        "match_format": fmt,
        "half_life_days": half_life_days,
        "innings_1_count": int(len(inn1)),
        "innings_2_count_ref": int(len(inn2)),
        "global_mean_1st": round(global_mean_1st, 2),
        "global_sd_1st": round(global_sd_1st, 2),
        "global_avg_2nd_ref": round(_weighted_mean(inn2["total_runs"], inn2["eff_w"]), 2) if not inn2.empty else None,
        "global_run_rate_per_over": round(float(del_df["w_total_runs"].sum() / max(del_df["w_balls"].sum(), 1.0)) * 6.0, 3),
    }

    return AggregatedFeatures(
        match_format=fmt,
        player_batting=player_batting,
        player_bowling=player_bowling,
        batting_depth=batting_depth,
        team_extras=team_extras,
        bowler_extras=bowler_extras,
        phase_rates=phase_rates,
        venue_profiles=venue_profiles,
        global_summary=global_summary,
    )


def save_features_parquet(features: AggregatedFeatures, processed_dir: Path | str) -> dict[str, Path]:
    """Persist aggregated feature tables to compressed Parquet + summary JSON."""
    out_dir = Path(processed_dir) / features.match_format
    out_dir.mkdir(parents=True, exist_ok=True)

    tables = {
        "player_batting_ratings": features.player_batting,
        "player_bowling_ratings": features.player_bowling,
        "batting_depth_ratings": features.batting_depth,
        "team_extras": features.team_extras,
        "bowler_extras": features.bowler_extras,
        "phase_rates": features.phase_rates,
        "venue_profiles": features.venue_profiles,
    }
    written: dict[str, Path] = {}
    for name, df in tables.items():
        path = out_dir / f"{name}.parquet"
        df.to_parquet(path, index=False, compression="snappy")
        written[name] = path

    summary_path = out_dir / "global_summary.json"
    summary_path.write_text(json.dumps(features.global_summary, indent=2), encoding="utf-8")
    written["global_summary"] = summary_path
    return written


def load_features_parquet(processed_dir: Path | str, match_format: str) -> AggregatedFeatures:
    """Load cached compressed Parquet feature tables for fast Stage 2 (< 2s) inference."""
    fmt = _normalize_format(match_format)
    in_dir = Path(processed_dir) / fmt

    def _read(name: str) -> pd.DataFrame:
        path = in_dir / f"{name}.parquet"
        return pd.read_parquet(path) if path.exists() else pd.DataFrame()

    summary_path = in_dir / "global_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {"match_format": fmt}

    return AggregatedFeatures(
        match_format=fmt,
        player_batting=_read("player_batting_ratings"),
        player_bowling=_read("player_bowling_ratings"),
        batting_depth=_read("batting_depth_ratings"),
        team_extras=_read("team_extras"),
        bowler_extras=_read("bowler_extras"),
        phase_rates=_read("phase_rates"),
        venue_profiles=_read("venue_profiles"),
        global_summary=summary,
    )
