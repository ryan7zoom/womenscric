"""Out-of-sample MAE validation harness for 1st-innings totals.

Strict rules:
- T20I and ODI are backtested COMPLETELY separately.
- Hold back the most recent `120` T20I matches and `100` ODI matches (from settings.yaml).
- Zero data leakage: predictions for each holdout match use ONLY historical
  1st-innings matches played strictly BEFORE the holdout window.
- Writes a plain-English JSON report to `data/processed/backtest_report.json`.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from wcm.config import ModelConfig, load_config
from wcm.enrichment.weather import VenueGeo, load_venues_geo
from wcm.features.team_scope import TeamScopeConfig, filter_innings_by_scope
from wcm.features.venue_fallback import FallbackConfig, resolve_venue_baseline
from wcm.ingestion.cricsheet import InningsSummary


@dataclass(frozen=True)
class FormatBacktestResult:
    """Out-of-sample metrics for one format (T20I or ODI)."""

    match_format: str
    holdout_requested: int
    holdout_actual: int
    train_match_count: int
    mae_model: float
    mae_naive_baseline: float
    rmse_model: float
    mean_bias: float          # projected - actual (positive = over-predicting)
    mae_improvement_runs: float
    plain_english_summary: str


DEFAULT_RECENCY_HALF_LIFE_DAYS = 450.0


def _compute_recency_weights(
    train_rows: list[InningsSummary],
    half_life_days: float | None,
) -> np.ndarray:
    """Compute exponential recency weights anchored strictly at `max(train_date)` (zero leakage).

    Example (`half_life_days = 365`):
      - Match on training cutoff date (age = 0d)   -> weight = 1.000
      - Match 1 year earlier (age = 365d)          -> weight = 0.500
      - Match 3 years earlier (age = 1095d)        -> weight = 0.125
    """
    if not train_rows:
        return np.array([], dtype=float)
    if half_life_days is None or half_life_days <= 0:
        return np.ones(len(train_rows), dtype=float)

    dates: list[datetime | None] = []
    for r in train_rows:
        try:
            dates.append(datetime.fromisoformat(str(r.match_date)[:10]))
        except ValueError:
            dates.append(None)

    valid_dates = [d for d in dates if d is not None]
    if not valid_dates:
        return np.ones(len(train_rows), dtype=float)
    ref_date = max(valid_dates)

    weights = []
    for dt in dates:
        if dt is None:
            weights.append(0.5)
        else:
            age_days = max(0.0, (ref_date - dt).total_seconds() / 86_400.0)
            weights.append(math.exp(-math.log(2.0) * age_days / half_life_days))
    return np.array(weights, dtype=float)


def _weighted_avg(values: list[float], weights: list[float]) -> float:
    w_sum = sum(weights)
    if w_sum <= 0:
        return float(np.mean(values)) if values else 0.0
    return float(sum(v * w for v, w in zip(values, weights)) / w_sum)


def _compute_country_region_avgs(
    train_rows: list[InningsSummary],
    venues_geo: dict[str, VenueGeo],
    row_weights: np.ndarray | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    country_vals: dict[str, list[float]] = {}
    country_wts: dict[str, list[float]] = {}
    region_vals: dict[str, list[float]] = {}
    region_wts: dict[str, list[float]] = {}
    weights = row_weights if row_weights is not None else np.ones(len(train_rows), dtype=float)
    for row, w in zip(train_rows, weights):
        geo = venues_geo.get(row.venue.strip().lower())
        if geo is None:
            continue
        ck = geo.country.strip().lower()
        rk = geo.region.strip().lower()
        country_vals.setdefault(ck, []).append(float(row.total_runs))
        country_wts.setdefault(ck, []).append(float(w))
        region_vals.setdefault(rk, []).append(float(row.total_runs))
        region_wts.setdefault(rk, []).append(float(w))
    country_avgs = {k: _weighted_avg(v, country_wts[k]) for k, v in country_vals.items() if v}
    region_avgs = {k: _weighted_avg(v, region_wts[k]) for k, v in region_vals.items() if v}
    return country_avgs, region_avgs


def _build_training_lookup(
    train_rows: list[InningsSummary],
    recency_half_life_days: float | None = None,
) -> tuple[float, float, dict[str, dict[str, Any]], dict[str, float], dict[str, float]]:
    weights = _compute_recency_weights(train_rows, recency_half_life_days)
    totals = np.array([float(r.total_runs) for r in train_rows], dtype=float)
    w_sum = float(weights.sum()) or 1.0
    global_mean = float(np.sum(totals * weights) / w_sum)
    global_var = float(np.sum(weights * np.square(totals - global_mean)) / w_sum)
    global_sd = float(math.sqrt(max(global_var, 0.0))) or 20.0

    # Team batting & bowling offsets (relative to weighted global mean)
    bat_vals: dict[str, list[float]] = {}
    bat_wts: dict[str, list[float]] = {}
    bowl_vals: dict[str, list[float]] = {}
    bowl_wts: dict[str, list[float]] = {}
    venue_vals: dict[str, list[float]] = {}
    venue_wts: dict[str, list[float]] = {}

    for r, w in zip(train_rows, weights):
        wf = float(w)
        rf = float(r.total_runs)
        bat_vals.setdefault(r.batting_team, []).append(rf)
        bat_wts.setdefault(r.batting_team, []).append(wf)
        bowl_vals.setdefault(r.bowling_team, []).append(rf)
        bowl_wts.setdefault(r.bowling_team, []).append(wf)
        vkey = r.venue.strip().lower()
        venue_vals.setdefault(vkey, []).append(rf)
        venue_wts.setdefault(vkey, []).append(wf)

    bat_offsets = {
        team: (_weighted_avg(vals, bat_wts[team]) - global_mean)
        * (sum(bat_wts[team]) / (sum(bat_wts[team]) + 4.0))
        for team, vals in bat_vals.items()
    }
    bowl_offsets = {
        team: (_weighted_avg(vals, bowl_wts[team]) - global_mean)
        * (sum(bowl_wts[team]) / (sum(bowl_wts[team]) + 4.0))
        for team, vals in bowl_vals.items()
    }

    venue_stats: dict[str, dict[str, Any]] = {}
    for vkey, vals in venue_vals.items():
        vw = venue_wts[vkey]
        eff_n = float(sum(vw))
        v_mean = _weighted_avg(vals, vw)
        if len(vals) >= 2 and eff_n > 0:
            v_var = float(sum(w * ((v - v_mean) ** 2) for v, w in zip(vals, vw)) / eff_n)
            v_sd = math.sqrt(max(v_var, 0.0)) or global_sd
        else:
            v_sd = global_sd
        venue_stats[vkey] = {
            "effective_matches_1st": eff_n,
            "opp_adj_par_1st": v_mean,
            "sd_1st": v_sd,
        }
    return global_mean, global_sd, venue_stats, bat_offsets, bowl_offsets


def run_format_backtest(
    innings_summaries: list[InningsSummary],
    match_format: str,
    holdout_matches: int,
    venues_geo: dict[str, VenueGeo] | None = None,
    fallback_cfg: FallbackConfig | None = None,
    top_teams_only: bool = False,
    team_scope: TeamScopeConfig | None = None,
    recency_half_life_days: float | None = None,
) -> FormatBacktestResult:
    """Chronologically validate 1st-innings total MAE for a single format."""
    fmt = "t20" if match_format.lower().startswith("t20") else "odi"
    label = "T20I" if fmt == "t20" else "ODI"
    geo_map = venues_geo or {}
    fb_cfg = fallback_cfg or FallbackConfig()

    scoped = filter_innings_by_scope(innings_summaries, top_teams_only=top_teams_only, scope=team_scope)

    # Keep strictly 1st-innings matches for this format, sorted oldest -> newest
    inn1 = sorted(
        [
            s
            for s in scoped
            if s.innings_number == 1 and ("t20" if s.match_format.lower().startswith("t20") else "odi") == fmt
        ],
        key=lambda r: (r.match_date, r.match_id),
    )

    if len(inn1) < 2:
        return FormatBacktestResult(
            match_format=fmt,
            holdout_requested=holdout_matches,
            holdout_actual=0,
            train_match_count=len(inn1),
            mae_model=0.0,
            mae_naive_baseline=0.0,
            rmse_model=0.0,
            mean_bias=0.0,
            mae_improvement_runs=0.0,
            plain_english_summary=f"Insufficient {label} 1st-innings matches ({len(inn1)}) to run backtest.",
        )

    # Cap holdout cleanly when running on smaller local/test datasets
    actual_holdout = min(holdout_matches, max(1, len(inn1) // 3))
    train_rows = inn1[:-actual_holdout]
    test_rows = inn1[-actual_holdout:]

    row_weights = _compute_recency_weights(train_rows, recency_half_life_days)
    global_mean, global_sd, venue_stats, bat_offsets, bowl_offsets = _build_training_lookup(
        train_rows, recency_half_life_days=recency_half_life_days
    )
    country_avgs, region_avgs = _compute_country_region_avgs(train_rows, geo_map, row_weights=row_weights)

    errors: list[float] = []
    abs_errors: list[float] = []
    naive_abs_errors: list[float] = []

    for row in test_rows:
        resolved = resolve_venue_baseline(
            venue_name=row.venue,
            match_format=fmt,
            venue_stats=venue_stats,
            country_averages=country_avgs,
            region_averages=region_avgs,
            global_avg=global_mean,
            global_sd=global_sd,
            venue_geo=geo_map.get(row.venue.strip().lower()),
            fallback_cfg=fb_cfg,
        )
        proj = (
            resolved.par_score_1st_innings
            + bat_offsets.get(row.batting_team, 0.0)
            + bowl_offsets.get(row.bowling_team, 0.0)
        )
        actual = float(row.total_runs)
        err = proj - actual
        errors.append(err)
        abs_errors.append(abs(err))
        naive_abs_errors.append(abs(global_mean - actual))

    mae_model = float(np.mean(abs_errors))
    mae_naive = float(np.mean(naive_abs_errors))
    rmse_model = float(np.sqrt(np.mean(np.square(errors))))
    bias = float(np.mean(errors))
    improvement = mae_naive - mae_model

    direction = "over-predicts" if bias > 0 else "under-predicts"
    summary = (
        f"{label} out-of-sample backtest evaluated {actual_holdout} recent matches "
        f"(requested {holdout_matches}, trained on {len(train_rows)} earlier matches). "
        f"Model MAE was {mae_model:.2f} runs vs {mae_naive:.2f} runs for a naive global average "
        f"({'improvement' if improvement >= 0 else 'change'} of {improvement:+.2f} runs). "
        f"On average the model {direction} by {abs(bias):.2f} runs (RMSE {rmse_model:.2f})."
    )
    return FormatBacktestResult(
        match_format=fmt,
        holdout_requested=holdout_matches,
        holdout_actual=actual_holdout,
        train_match_count=len(train_rows),
        mae_model=round(mae_model, 3),
        mae_naive_baseline=round(mae_naive, 3),
        rmse_model=round(rmse_model, 3),
        mean_bias=round(bias, 3),
        mae_improvement_runs=round(improvement, 3),
        plain_english_summary=summary,
    )


def run_and_save_backtest_report(
    innings_summaries: list[InningsSummary],
    cfg: ModelConfig | None = None,
    output_path: Path | str | None = None,
    top_teams_only: bool = False,
) -> dict[str, Any]:
    """Run separate T20I & ODI backtests and save `backtest_report.json`."""
    config = cfg or load_config()
    venues_geo = load_venues_geo(config.resolve_path("venues_geo_csv"))
    fb_cfg = FallbackConfig.from_settings(config.settings)
    scope = TeamScopeConfig.from_config(config)
    holdout_t20 = int(config.settings["validation"]["holdout_matches_t20i"])
    holdout_odi = int(config.settings["validation"]["holdout_matches_odi"])

    t20_res = run_format_backtest(
        innings_summaries, "t20", holdout_t20, venues_geo, fb_cfg, top_teams_only=top_teams_only, team_scope=scope
    )
    odi_res = run_format_backtest(
        innings_summaries, "odi", holdout_odi, venues_geo, fb_cfg, top_teams_only=top_teams_only, team_scope=scope
    )

    report: dict[str, Any] = {
        "metric": config.settings["validation"].get("primary_metric", "mae_1st_innings_total"),
        "scope": "top_10_only" if top_teams_only else "all_teams",
        "t20": asdict(t20_res),
        "odi": asdict(odi_res),
    }
    dest = Path(output_path) if output_path else config.resolve_path("processed_dir") / "backtest_report.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
