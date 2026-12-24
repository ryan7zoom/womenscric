"""Stage 2 Post-Toss 1st-Innings Projection Engine (< 2 seconds runtime).

Combines cached Parquet feature tables (strictly separated by format: T20 vs ODI),
hierarchical new-ground fallback, fielding tier penalties, Open-Meteo weather regime
(+ automatic dew flag), optional clamped pitch archetype override ([0.92, 1.08]),
and optional dead-rubber flag.

Outputs:
- Projected 1st-innings total & standard deviation
- Fair Over/Under probability curve (Gaussian continuity approximation)
- 5 / 10 / 15-over phase projections (plus 6-over PP for T20)
- Vig-removed fair decimal odds & flat / quarter-Kelly stake sizing via `wcm.odds`
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from wcm.cache import MultiTierCache
from wcm.config import ModelConfig, load_config
from wcm.enrichment.weather import WeatherAdjustment, classify_weather, fetch_venue_forecast, load_venues_geo
from wcm.features.aggregator import AggregatedFeatures, load_features_parquet
from wcm.features.venue_fallback import FallbackConfig, resolve_venue_baseline
from wcm.odds import NoVigMarket, recommended_stake_pct, remove_vig_two_way


def _normal_cdf(x: float, mean: float, sd: float) -> float:
    z = (x - mean) / max(sd, 1e-6)
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _normalize_format(fmt: str) -> str:
    return "t20" if fmt.lower().startswith("t20") else "odi"


@dataclass(frozen=True)
class ProjectionRequest:
    """Inputs provided post-toss for a single Stage 2 projection."""

    match_format: str                  # "t20" / "t20i" | "odi"
    batting_team: str
    bowling_team: str
    batting_xi: list[str]
    bowling_xi: list[str]
    venue: str
    pitch_archetype: str = "neutral"
    pitch_multiplier_override: float | None = None
    dead_rubber: bool = False
    is_day_night_or_night: bool = False
    crex_fallback_used: bool = False
    apply_calibration_bias: bool = False  # explicit opt-in only!
    bookmaker_line: float | None = None
    bookmaker_over_odds: float | None = None
    bookmaker_under_odds: float | None = None
    staking_method: str | None = None  # "flat" | "quarter_kelly" (defaults to settings.yaml)


@dataclass(frozen=True)
class LineProbability:
    line: float
    over_prob: float
    under_prob: float
    over_fair_odds: float
    under_fair_odds: float


@dataclass(frozen=True)
class MarketEvaluation:
    line: float
    market_over_odds: float
    market_under_odds: float
    novig_over_prob: float
    novig_under_prob: float
    novig_over_odds: float
    novig_under_odds: float
    overround: float
    model_over_prob: float
    model_under_prob: float
    recommended_side: str        # "over" | "under" | "pass"
    edge_pct: float
    staking_method: str
    recommended_stake_pct: float


@dataclass(frozen=True)
class ProjectionResult:
    match_label: str
    match_format: str
    venue: str
    weather_label: str
    weather_overall_mult: float
    weather_powerplay_mult: float
    rain_delay_warning: bool
    dew_flag: bool
    pitch_archetype: str
    pitch_multiplier_applied: float
    fielding_penalty_runs: float
    dead_rubber: bool
    innings1_mean: float
    innings1_sd: float
    venue_fallback_note: str
    phase_projections: dict[str, float]
    ou_curve: list[LineProbability]
    market_eval: MarketEvaluation | None = None
    confidence_level: str = "high"     # "high" | "medium" | "low"
    confidence_flags: list[str] = field(default_factory=list)
    missing_players_meta: list[str] = field(default_factory=list)
    calibration_bias_applied: float = 0.0
    elapsed_ms: float = 0.0
    notes: list[str] = field(default_factory=list)

    def to_payload(self) -> dict[str, Any]:
        """Convert to JSON-serializable payload consumed by `wcm.output.publisher`."""
        return asdict(self)


def _load_calibration_bias_offset(processed_dir: Path, fmt: str) -> float:
    """Read `recommended_bias_offset` from `calibration_report.json` (only used on explicit opt-in)."""
    report_path = processed_dir / "calibration_report.json"
    if not report_path.exists():
        return 0.0
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
        return float((data.get(fmt) or {}).get("recommended_bias_offset", 0.0))
    except Exception:  # noqa: BLE001
        return 0.0


def _find_missing_players_meta(players_meta_csv: Path, xi_players: list[str]) -> list[str]:
    """Return confirmed XI players missing from `players_meta.csv` or lacking hand/style tags."""
    if not xi_players:
        return []
    known: set[str] = set()
    if players_meta_csv.exists():
        lines = [ln for ln in players_meta_csv.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        if lines:
            for row in csv.DictReader(lines):
                name = (row.get("player_name") or "").strip().lower()
                hand = (row.get("batting_hand") or "").strip()
                style = (row.get("bowling_style") or "").strip()
                if name and (hand or style):
                    known.add(name)
    return [p for p in xi_players if p.strip().lower() not in known]


def _lookup_player_batting_offset(features: AggregatedFeatures, batting_xi: list[str], fmt: str) -> float:
    """Estimate runs adjustment from confirmed batting XI relative to format average SR."""
    df = features.player_batting
    if df.empty or not batting_xi:
        return 0.0
    matched = df[df["player"].isin(batting_xi)]
    if matched.empty:
        return 0.0
    baseline_sr = float(df["weighted_strike_rate"].mean())
    xi_sr = float(matched["weighted_strike_rate"].mean())
    # Conservative shrinkage: 1 SR point difference ~ 0.15 runs in T20, 0.28 runs in ODI
    coef = 0.15 if fmt == "t20" else 0.28
    return max(-18.0 if fmt == "t20" else -35.0, min(18.0 if fmt == "t20" else 35.0, (xi_sr - baseline_sr) * coef))


def _lookup_player_bowling_offset(features: AggregatedFeatures, bowling_xi: list[str], fmt: str) -> float:
    """Estimate runs allowed adjustment from confirmed bowling XI relative to format economy."""
    df = features.player_bowling
    if df.empty or not bowling_xi:
        return 0.0
    matched = df[df["player"].isin(bowling_xi)]
    if matched.empty:
        return 0.0
    baseline_econ = float(df["weighted_economy"].mean())
    xi_econ = float(matched["weighted_economy"].mean())
    overs = 20.0 if fmt == "t20" else 50.0
    # Shrinkage factor 0.35 prevents extreme small-sample XI swings
    raw = (xi_econ - baseline_econ) * overs * 0.35
    return max(-16.0 if fmt == "t20" else -30.0, min(16.0 if fmt == "t20" else 30.0, raw))


def _lookup_depth_adjustment(features: AggregatedFeatures, batting_team: str, fmt: str) -> float:
    """Reward/penalize #6-#8 batting depth vs format median."""
    df = features.batting_depth
    if df.empty:
        return 0.0
    lower = df[df["depth_group"] == "6-8"]
    if lower.empty:
        return 0.0
    team_row = lower[lower["batting_team"] == batting_team]
    if team_row.empty:
        return 0.0
    team_sr = float(team_row.iloc[0]["strike_rate"])
    avg_sr = float(lower["strike_rate"].mean())
    coef = 0.08 if fmt == "t20" else 0.12
    return max(-6.0 if fmt == "t20" else -12.0, min(6.0 if fmt == "t20" else 12.0, (team_sr - avg_sr) * coef))


def _lookup_extras_delta(features: AggregatedFeatures, bowling_team: str) -> float:
    df = features.team_extras
    if df.empty:
        return 0.0
    row = df[df["bowling_team"] == bowling_team]
    if row.empty:
        return 0.0
    return float(row.iloc[0]["total_extras_per_inn"]) - float(df["total_extras_per_inn"].mean())


def _build_ou_curve(mean: float, sd: float, step: float = 5.0) -> list[LineProbability]:
    center = round((mean / step)) * step - 0.5
    lines = [center + i * step for i in (-2, -1, 0, 1, 2)]
    curve: list[LineProbability] = []
    for line in lines:
        under_p = min(0.995, max(0.005, _normal_cdf(line, mean, sd)))
        over_p = 1.0 - under_p
        curve.append(
            LineProbability(
                line=round(line, 1),
                over_prob=round(over_p, 4),
                under_prob=round(under_p, 4),
                over_fair_odds=round(1.0 / over_p, 3),
                under_fair_odds=round(1.0 / under_p, 3),
            )
        )
    return curve


def _project_phases(mean_total: float, fmt: str, pp_weather_mult: float, pitch_pp_mult: float) -> dict[str, float]:
    """Return 5 / 10 / 15-over phase projections (plus 6-over PP for T20)."""
    if fmt == "t20":
        # Empirical Women's T20I cumulative run shares
        shares = {"5 overs": 0.23, "6 overs (PP)": 0.285, "10 overs": 0.46, "15 overs": 0.71}
    else:
        # Empirical Women's ODI cumulative run shares
        shares = {"5 overs": 0.085, "10 overs (PP)": 0.185, "15 overs": 0.285}

    pp_adj = pp_weather_mult * pitch_pp_mult
    projections: dict[str, float] = {}
    for label, share in shares.items():
        # Apply powerplay multiplier strongest in first 6/10 overs, tapering by 15 overs
        weight = 1.0 if ("5" in label or "6" in label or "10" in label) else 0.6
        mult = 1.0 + weight * (pp_adj - 1.0)
        projections[label] = round(mean_total * share * mult, 1)
    return projections


def predict_innings1(
    req: ProjectionRequest,
    cfg: ModelConfig | None = None,
    features: AggregatedFeatures | None = None,
    weather_override: WeatherAdjustment | None = None,
    fetch_live_weather: bool = True,
) -> ProjectionResult:
    """Run Stage 2 post-toss 1st-innings projection (< 2s typical CPU runtime)."""
    t0 = time.perf_counter()
    config = cfg or load_config()
    fmt = _normalize_format(req.match_format)
    fmt_label = "t20i" if fmt == "t20" else "odi"

    feats = features or load_features_parquet(config.resolve_path("processed_dir"), fmt)
    venues_geo = load_venues_geo(config.resolve_path("venues_geo_csv"))
    venue_geo = venues_geo.get(req.venue.strip().lower())
    fb_cfg = FallbackConfig.from_settings(config.settings)

    # Build venue lookup dictionary from cached Parquet table
    venue_stats: dict[str, dict[str, Any]] = {}
    if not feats.venue_profiles.empty:
        for _, row in feats.venue_profiles.iterrows():
            venue_stats[str(row["venue"]).strip().lower()] = row.to_dict()

    # Country & region priors derived from venue_profiles joined to venues_geo
    country_buckets: dict[str, list[float]] = {}
    region_buckets: dict[str, list[float]] = {}
    for vkey, stats in venue_stats.items():
        g = venues_geo.get(vkey)
        if g is not None:
            country_buckets.setdefault(g.country.lower(), []).append(float(stats["opp_adj_par_1st"]))
            region_buckets.setdefault(g.region.lower(), []).append(float(stats["opp_adj_par_1st"]))
    country_avgs = {k: sum(v) / len(v) for k, v in country_buckets.items() if v}
    region_avgs = {k: sum(v) / len(v) for k, v in region_buckets.items() if v}

    resolved_venue = resolve_venue_baseline(
        venue_name=req.venue,
        match_format=fmt,
        venue_stats=venue_stats,
        country_averages=country_avgs,
        region_averages=region_avgs,
        global_avg=feats.global_summary.get("global_mean_1st"),
        global_sd=feats.global_summary.get("global_sd_1st"),
        venue_geo=venue_geo,
        fallback_cfg=fb_cfg,
    )

    # Weather enrichment (uses short-TTL cache; safe non-fatal fallback)
    if weather_override is not None:
        wx = weather_override
    elif fetch_live_weather and venue_geo is not None:
        cache = MultiTierCache(config.resolve_path("cache_dir"), config.resolve_path("sqlite_db"))
        wx = fetch_venue_forecast(venue_geo, cache, is_day_night_or_night=req.is_day_night_or_night)
    else:
        wx = classify_weather(req.venue, None, None, None, None, is_day_night_or_night=req.is_day_night_or_night)

    # Pitch archetype override (clamped to [0.92, 1.08])
    archetypes = config.pitch_archetypes.get("archetypes", {})
    arch_cfg = archetypes.get(req.pitch_archetype, archetypes.get("neutral", {"multiplier": 1.0, "powerplay_multiplier": 1.0}))
    raw_pitch_mult = req.pitch_multiplier_override if req.pitch_multiplier_override is not None else float(arch_cfg.get("multiplier", 1.0))
    pitch_mult = config.clamp_pitch_multiplier(raw_pitch_mult)
    pitch_pp_mult = config.clamp_pitch_multiplier(float(arch_cfg.get("powerplay_multiplier", 1.0)))

    # Add player XI, depth, extras, and fielding tier penalty
    bat_adj = _lookup_player_batting_offset(feats, req.batting_xi, fmt)
    bowl_adj = _lookup_player_bowling_offset(feats, req.bowling_xi, fmt)
    depth_adj = _lookup_depth_adjustment(feats, req.batting_team, fmt)
    extras_adj = _lookup_extras_delta(feats, req.bowling_team)
    fielding_penalty = config.get_fielding_penalty(req.bowling_team, fmt_label)

    base_total = resolved_venue.par_score_1st_innings + bat_adj + bowl_adj + depth_adj + extras_adj + fielding_penalty
    bias_applied = 0.0
    if req.apply_calibration_bias:
        bias_applied = _load_calibration_bias_offset(config.resolve_path("processed_dir"), fmt)
        base_total += bias_applied
    adjusted_total = base_total * wx.overall_mult * pitch_mult

    # Dead-rubber flag slightly widens variance (rotation/experimental intent)
    sd = resolved_venue.adjusted_sd * (1.05 if req.dead_rubber else 1.00)
    adjusted_total = round(max(60.0 if fmt == "t20" else 110.0, adjusted_total), 1)
    sd = round(sd, 1)

    notes: list[str] = []
    confidence_flags: list[str] = []

    if resolved_venue.venue_weight < 0.70:
        confidence_flags.append("venue_fallback")
    missing_meta = _find_missing_players_meta(
        config.resolve_path("players_meta_csv"),
        list(dict.fromkeys(req.batting_xi + req.bowling_xi)),
    )
    if missing_meta:
        confidence_flags.append("missing_players_meta")
        notes.append(f"Missing players_meta.csv tags for {len(missing_meta)} XI player(s).")
    if req.crex_fallback_used:
        confidence_flags.append("crex_fallback")
        notes.append("Crex unavailable (401/403/timeout): using Cricsheet + Open-Meteo + manual XI.")

    if len(confidence_flags) >= 2:
        confidence_level = "low"
    elif len(confidence_flags) == 1:
        confidence_level = "medium"
    else:
        confidence_level = "high"

    if req.apply_calibration_bias and bias_applied != 0.0:
        notes.append(f"Opt-in calibration bias offset applied: {bias_applied:+.2f} runs.")
    if wx.rain_delay_warning:
        notes.append("Rain/damp warning: possible shortened match — monitor DLS/overs.")
    if wx.dew_flag:
        notes.append("Night/D-N dew flag active: dew tends to favor chasing side in Innings 2.")
    if req.dead_rubber:
        notes.append("Dead-rubber flag active: +5% variance band for squad rotation.")
    if raw_pitch_mult != pitch_mult:
        notes.append(f"Pitch override {raw_pitch_mult:.3f} clamped to {pitch_mult:.3f}.")

    phase_proj = _project_phases(adjusted_total, fmt, wx.powerplay_mult, pitch_pp_mult)
    ou_curve = _build_ou_curve(adjusted_total, sd, step=5.0 if fmt == "t20" else 10.0)

    # Optional market evaluation (vig removal + staking rule via wcm.odds)
    market_eval: MarketEvaluation | None = None
    if (
        req.bookmaker_line is not None
        and req.bookmaker_over_odds is not None
        and req.bookmaker_under_odds is not None
    ):
        novig: NoVigMarket = remove_vig_two_way(req.bookmaker_over_odds, req.bookmaker_under_odds)
        model_under_p = min(0.995, max(0.005, _normal_cdf(req.bookmaker_line, adjusted_total, sd)))
        model_over_p = 1.0 - model_under_p

        over_edge = model_over_p - novig.over_fair_prob
        under_edge = model_under_p - novig.under_fair_prob

        staking_cfg = config.settings["staking"]
        method = req.staking_method or staking_cfg.get("method", "quarter_kelly")
        if over_edge >= under_edge:
            side, chosen_prob, chosen_odds, chosen_edge = "over", model_over_p, req.bookmaker_over_odds, over_edge
        else:
            side, chosen_prob, chosen_odds, chosen_edge = "under", model_under_p, req.bookmaker_under_odds, under_edge

        stake = recommended_stake_pct(
            model_prob=chosen_prob,
            offered_decimal_odds=chosen_odds,
            method=method,
            flat_unit_pct=float(staking_cfg.get("flat_unit_pct", 0.015)),
            kelly_fraction=float(staking_cfg.get("kelly_fraction", 0.25)),
            max_stake_pct=float(staking_cfg.get("max_stake_pct", 0.03)),
            min_edge_pct=float(staking_cfg.get("min_edge_pct", 0.02)),
        )
        market_eval = MarketEvaluation(
            line=req.bookmaker_line,
            market_over_odds=req.bookmaker_over_odds,
            market_under_odds=req.bookmaker_under_odds,
            novig_over_prob=round(novig.over_fair_prob, 4),
            novig_under_prob=round(novig.under_fair_prob, 4),
            novig_over_odds=round(novig.over_fair_odds, 3),
            novig_under_odds=round(novig.under_fair_odds, 3),
            overround=round(novig.overround, 4),
            model_over_prob=round(model_over_p, 4),
            model_under_prob=round(model_under_p, 4),
            recommended_side=side if stake > 0 else "pass",
            edge_pct=round(chosen_edge, 4),
            staking_method=method,
            recommended_stake_pct=round(stake, 4),
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return ProjectionResult(
        match_label=f"{req.batting_team} vs {req.bowling_team}",
        match_format=fmt_label,
        venue=req.venue,
        weather_label=wx.label,
        weather_overall_mult=wx.overall_mult,
        weather_powerplay_mult=wx.powerplay_mult,
        rain_delay_warning=wx.rain_delay_warning,
        dew_flag=wx.dew_flag,
        pitch_archetype=req.pitch_archetype,
        pitch_multiplier_applied=round(pitch_mult, 4),
        fielding_penalty_runs=fielding_penalty,
        dead_rubber=req.dead_rubber,
        innings1_mean=adjusted_total,
        innings1_sd=sd,
        venue_fallback_note=resolved_venue.fallback_note,
        phase_projections=phase_proj,
        ou_curve=ou_curve,
        market_eval=market_eval,
        confidence_level=confidence_level,
        confidence_flags=confidence_flags,
        missing_players_meta=missing_meta,
        calibration_bias_applied=round(bias_applied, 2),
        elapsed_ms=elapsed_ms,
        notes=notes,
    )


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 2 Post-Toss 1st-Innings Projection CLI")
    p.add_argument("--format", dest="match_format", choices=["t20", "t20i", "odi"], required=True)
    p.add_argument("--batting-team", required=True)
    p.add_argument("--bowling-team", required=True)
    p.add_argument("--venue", required=True)
    p.add_argument("--batting-xi", default="", help="Comma-separated confirmed batting XI")
    p.add_argument("--bowling-xi", default="", help="Comma-separated confirmed bowling XI")
    p.add_argument("--pitch-archetype", default="neutral")
    p.add_argument("--dead-rubber", action="store_true")
    p.add_argument("--day-night", action="store_true")
    p.add_argument("--crex-fallback", action="store_true", help="Mark that Crex fell back (401/403/timeout)")
    p.add_argument("--apply-calibration-bias", action="store_true", help="Opt in to recommended_bias_offset from calibration_report.json")
    p.add_argument("--line", type=float, default=None)
    p.add_argument("--over-odds", type=float, default=None)
    p.add_argument("--under-odds", type=float, default=None)
    p.add_argument("--staking-method", choices=["flat", "quarter_kelly"], default=None)
    p.add_argument("--publish", action="store_true", help="Write dist/index.html & dist/latest.json")
    p.add_argument("--dist-dir", default="dist")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    bat_xi = [s.strip() for s in args.batting_xi.split(",") if s.strip()]
    bowl_xi = [s.strip() for s in args.bowling_xi.split(",") if s.strip()]
    req = ProjectionRequest(
        match_format=args.match_format,
        batting_team=args.batting_team,
        bowling_team=args.bowling_team,
        batting_xi=bat_xi,
        bowling_xi=bowl_xi,
        venue=args.venue,
        pitch_archetype=args.pitch_archetype,
        dead_rubber=args.dead_rubber,
        is_day_night_or_night=args.day_night,
        crex_fallback_used=args.crex_fallback,
        apply_calibration_bias=args.apply_calibration_bias,
        bookmaker_line=args.line,
        bookmaker_over_odds=args.over_odds,
        bookmaker_under_odds=args.under_odds,
        staking_method=args.staking_method,
    )
    res = predict_innings1(req)
    payload = res.to_payload()
    print(json.dumps(payload, indent=2))
    if args.publish:
        from wcm.output.publisher import write_static_bundle

        write_static_bundle(payload, args.dist_dir)


if __name__ == "__main__":
    main()
