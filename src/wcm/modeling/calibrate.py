"""Module 3: Real-data backtest calibration & post-cutoff leakage audit.

Strict guarantees:
- T20I and ODI are calibrated COMPLETELY separately.
- Verifies ZERO post-cutoff leakage before reporting any accuracy numbers:
    1. `max(train_date) <= min(test_date)`
    2. `set(train_match_ids).isdisjoint(set(test_match_ids))`
- Evaluates:
    - Model MAE vs Naive Global-Average MAE
    - RMSE & Mean Bias (projected - actual)
    - Over/Under calibration (observed rate of `actual > projected` vs 50.0%)
    - 1-sigma interval coverage (`|actual - projected| <= projected_sd` vs ~68.3%)
- Saves recommended shrinkage/variance adjustments to
  `data/processed/calibration_report.json` WITHOUT mutating YAML config files.

Example interpretation:
    If 1-sigma coverage is 58% (below 68.3%), the model is slightly overconfident
    and the report recommends widening the SD multiplier (e.g., 1.15x).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from wcm.config import ModelConfig, load_config
from wcm.enrichment.weather import VenueGeo, load_venues_geo
from wcm.features.team_scope import TeamScopeConfig, filter_innings_by_scope
from wcm.features.venue_fallback import FallbackConfig, resolve_venue_baseline
from wcm.ingestion.cricsheet import InningsSummary
from wcm.modeling.backtest import (
    DEFAULT_RECENCY_HALF_LIFE_DAYS,
    _build_training_lookup,
    _compute_country_region_avgs,
    _compute_recency_weights,
)


@dataclass(frozen=True)
class LeakageAudit:
    """Explicit verification that no holdout match leaked into training data."""

    passed: bool
    train_max_date: str | None
    test_min_date: str | None
    overlapping_match_ids: int
    note: str


@dataclass(frozen=True)
class FormatCalibrationResult:
    """Calibration metrics and non-mutating tuning recommendations for one format."""

    match_format: str
    holdout_requested: int
    holdout_actual: int
    train_match_count: int
    leakage_audit: LeakageAudit
    mae_model: float
    mae_naive_baseline: float
    rmse_model: float
    mean_bias: float
    over_hit_rate: float              # fraction of matches where actual > projected (ideal ~0.50)
    one_sigma_coverage: float         # fraction where |actual - projected| <= sd (ideal ~0.683)
    recommended_bias_offset: float    # -mean_bias (suggested correction only, not applied)
    recommended_sd_scale: float       # >1.0 if under-covering 1-sigma band, <1.0 if over-covering
    recommended_shrinkage_prior: float
    plain_english_summary: str


def audit_temporal_split(
    train_rows: list[InningsSummary],
    test_rows: list[InningsSummary],
) -> LeakageAudit:
    """Confirm chronological separation and zero match_id overlap between train and test."""
    if not train_rows or not test_rows:
        return LeakageAudit(
            passed=False,
            train_max_date=None,
            test_min_date=None,
            overlapping_match_ids=0,
            note="Empty train or test split.",
        )

    train_max_date = max(r.match_date for r in train_rows)
    test_min_date = min(r.match_date for r in test_rows)
    train_ids = {r.match_id for r in train_rows}
    test_ids = {r.match_id for r in test_rows}
    overlap = len(train_ids & test_ids)

    date_ok = train_max_date <= test_min_date
    passed = date_ok and (overlap == 0)
    note = (
        "Zero leakage verified: train dates <= test dates and no overlapping match IDs."
        if passed
        else f"LEAKAGE DETECTED: date_ok={date_ok} (train_max={train_max_date}, test_min={test_min_date}), overlap={overlap}."
    )
    return LeakageAudit(
        passed=passed,
        train_max_date=train_max_date,
        test_min_date=test_min_date,
        overlapping_match_ids=overlap,
        note=note,
    )


def calibrate_format(
    innings_summaries: list[InningsSummary],
    match_format: str,
    holdout_matches: int,
    venues_geo: dict[str, VenueGeo] | None = None,
    fallback_cfg: FallbackConfig | None = None,
    top_teams_only: bool = False,
    team_scope: TeamScopeConfig | None = None,
    recency_half_life_days: float | None = None,
) -> FormatCalibrationResult:
    """Evaluate real holdout calibration & leakage audit for one format without mutating config."""
    fmt = "t20" if match_format.lower().startswith("t20") else "odi"
    label = "T20I" if fmt == "t20" else "ODI"
    geo_map = venues_geo or {}
    fb_cfg = fallback_cfg or FallbackConfig()

    scoped = filter_innings_by_scope(innings_summaries, top_teams_only=top_teams_only, scope=team_scope)

    inn1 = sorted(
        [
            s
            for s in scoped
            if s.innings_number == 1 and ("t20" if s.match_format.lower().startswith("t20") else "odi") == fmt
        ],
        key=lambda r: (r.match_date, r.match_id),
    )

    if len(inn1) < 2:
        audit = LeakageAudit(False, None, None, 0, f"Insufficient {label} matches ({len(inn1)}).")
        return FormatCalibrationResult(
            match_format=fmt,
            holdout_requested=holdout_matches,
            holdout_actual=0,
            train_match_count=len(inn1),
            leakage_audit=audit,
            mae_model=0.0,
            mae_naive_baseline=0.0,
            rmse_model=0.0,
            mean_bias=0.0,
            over_hit_rate=0.0,
            one_sigma_coverage=0.0,
            recommended_bias_offset=0.0,
            recommended_sd_scale=1.0,
            recommended_shrinkage_prior=fb_cfg.shrinkage_prior_matches,
            plain_english_summary=f"Insufficient {label} 1st-innings matches ({len(inn1)}) for calibration.",
        )

    actual_holdout = min(holdout_matches, max(1, len(inn1) // 3))
    train_rows = inn1[:-actual_holdout]
    test_rows = inn1[-actual_holdout:]
    audit = audit_temporal_split(train_rows, test_rows)

    row_weights = _compute_recency_weights(train_rows, recency_half_life_days)
    global_mean, global_sd, venue_stats, bat_offsets, bowl_offsets = _build_training_lookup(
        train_rows, recency_half_life_days=recency_half_life_days
    )
    country_avgs, region_avgs = _compute_country_region_avgs(train_rows, geo_map, row_weights=row_weights)

    errors: list[float] = []
    abs_errors: list[float] = []
    naive_abs_errors: list[float] = []
    over_hits = 0
    in_one_sigma = 0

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
        if actual > proj:
            over_hits += 1
        if abs(err) <= max(resolved.adjusted_sd, 1e-6):
            in_one_sigma += 1

    mae_model = float(np.mean(abs_errors))
    mae_naive = float(np.mean(naive_abs_errors))
    rmse_model = float(np.sqrt(np.mean(np.square(errors))))
    bias = float(np.mean(errors))
    over_rate = over_hits / len(test_rows)
    coverage = in_one_sigma / len(test_rows)

    # Non-mutating tuning recommendations
    sd_scale = 1.0
    if coverage < 0.62:
        sd_scale = round(min(1.25, 0.683 / max(coverage, 0.35)), 3)
    elif coverage > 0.76:
        sd_scale = round(max(0.85, 0.683 / coverage), 3)

    rec_prior = fb_cfg.shrinkage_prior_matches
    if mae_model > mae_naive:
        # Model is overfitting venues/teams on this sample -> recommend stronger shrinkage
        rec_prior = round(fb_cfg.shrinkage_prior_matches + 4.0, 1)

    summary = (
        f"{label} calibration ({actual_holdout}/{holdout_matches} holdout, leakage_ok={audit.passed}): "
        f"MAE {mae_model:.2f} vs naive {mae_naive:.2f}, bias {bias:+.2f}, "
        f"Over rate {over_rate:.1%} (ideal 50%), 1-sigma coverage {coverage:.1%} (ideal 68.3%). "
        f"Suggested (not applied): bias_offset={-bias:+.2f}, sd_scale={sd_scale:.2f}x, "
        f"shrinkage_prior={rec_prior:.1f}."
    )

    return FormatCalibrationResult(
        match_format=fmt,
        holdout_requested=holdout_matches,
        holdout_actual=actual_holdout,
        train_match_count=len(train_rows),
        leakage_audit=audit,
        mae_model=round(mae_model, 3),
        mae_naive_baseline=round(mae_naive, 3),
        rmse_model=round(rmse_model, 3),
        mean_bias=round(bias, 3),
        over_hit_rate=round(over_rate, 4),
        one_sigma_coverage=round(coverage, 4),
        recommended_bias_offset=round(-bias, 2),
        recommended_sd_scale=sd_scale,
        recommended_shrinkage_prior=rec_prior,
        plain_english_summary=summary,
    )


def run_and_save_calibration_report(
    innings_summaries: list[InningsSummary],
    cfg: ModelConfig | None = None,
    output_path: Path | str | None = None,
    top_teams_only: bool = False,
    recency_half_life_days: float | None = None,
) -> dict[str, Any]:
    """Run separate T20I & ODI leakage audits and calibration; write JSON without touching YAML."""
    config = cfg or load_config()
    venues_geo = load_venues_geo(config.resolve_path("venues_geo_csv"))
    fb_cfg = FallbackConfig.from_settings(config.settings)
    scope = TeamScopeConfig.from_config(config)
    holdout_t20 = int(config.settings["validation"]["holdout_matches_t20i"])
    holdout_odi = int(config.settings["validation"]["holdout_matches_odi"])

    report: dict[str, Any] = {
        "note": "Recommendations only — YAML config files are NOT mutated automatically.",
        "scope": "top_10_only" if top_teams_only else "all_teams",
        "recency_half_life_days": recency_half_life_days,
        "t20": asdict(
            calibrate_format(
                innings_summaries,
                "t20",
                holdout_t20,
                venues_geo,
                fb_cfg,
                top_teams_only=top_teams_only,
                team_scope=scope,
                recency_half_life_days=recency_half_life_days,
            )
        ),
        "odi": asdict(
            calibrate_format(
                innings_summaries,
                "odi",
                holdout_odi,
                venues_geo,
                fb_cfg,
                top_teams_only=top_teams_only,
                team_scope=scope,
                recency_half_life_days=recency_half_life_days,
            )
        ),
    }

    if recency_half_life_days is not None and recency_half_life_days > 0:
        # Include unweighted before-decay comparison side-by-side
        report["baseline_unweighted"] = {
            "t20": asdict(
                calibrate_format(
                    innings_summaries,
                    "t20",
                    holdout_t20,
                    venues_geo,
                    fb_cfg,
                    top_teams_only=top_teams_only,
                    team_scope=scope,
                    recency_half_life_days=None,
                )
            ),
            "odi": asdict(
                calibrate_format(
                    innings_summaries,
                    "odi",
                    holdout_odi,
                    venues_geo,
                    fb_cfg,
                    top_teams_only=top_teams_only,
                    team_scope=scope,
                    recency_half_life_days=None,
                )
            ),
        }

    default_name = "calibration_report_top10.json" if top_teams_only else "calibration_report.json"
    dest = Path(output_path) if output_path else config.resolve_path("processed_dir") / default_name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    """CLI entry point: load cached Cricsheet ZIPs, run leakage audit & calibration."""
    import argparse
    from wcm.ingestion.cricsheet import load_source_feeds, parse_archive_zip

    parser = argparse.ArgumentParser(description="Out-of-sample calibration & leakage audit CLI")
    parser.add_argument(
        "--top-teams-only",
        action="store_true",
        help="Restrict evaluation to top-10 vs top-10 national team matches (writes calibration_report_top10.json)",
    )
    parser.add_argument(
        "--recency-half-life-days",
        type=float,
        default=None,
        help=(
            f"Optional exponential recency decay half-life in days (e.g., {int(DEFAULT_RECENCY_HALF_LIFE_DAYS)}). "
            "Includes unweighted before-decay comparison in the JSON report."
        ),
    )
    args = parser.parse_args()

    cfg = load_config()
    raw_dir = cfg.resolve_path("raw_dir")
    all_summaries: list[InningsSummary] = []

    for feed in load_source_feeds(cfg.league_weights):
        zip_path = raw_dir / f"{feed.source_id}.zip"
        if zip_path.exists():
            all_summaries.extend(parse_archive_zip(feed, zip_path))

    report = run_and_save_calibration_report(
        all_summaries,
        cfg=cfg,
        top_teams_only=args.top_teams_only,
        recency_half_life_days=args.recency_half_life_days,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
