"""New-ground hierarchical fallback and variance-band inflation.

Fallback hierarchy (strictly per format — T20 and ODI never share averages):
    Tier 0: Venue's own opponent-adjusted 1st-innings par score
    Tier 1: Country average -> Region average (from `venues_geo.csv`)
    Tier 2: Global format average (all 1st innings in that format)

Shrinkage example (with `shrinkage_prior_matches = 6`):
    - Global T20I average = 135.0, Australia average = 142.0, New Venue (n = 2) avg = 154.0.
    - Shrinkage weight w = 2 / (2 + 6) = 0.25.
    - Blended par = 0.25 * 154.0 + 0.75 * 142.0 = 145.0 runs.
    - Because n = 2 < 12, standard deviation is inflated toward the 1.10-1.15x band
      to reflect higher uncertainty on a low-sample ground.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from wcm.enrichment.weather import VenueGeo


@dataclass(frozen=True)
class FallbackConfig:
    """Parameters loaded from `config/settings.yaml -> new_ground_fallback`."""

    min_matches_full_weight: int = 12
    shrinkage_prior_matches: float = 6.0
    variance_inflation_min: float = 1.10
    variance_inflation_max: float = 1.15

    @classmethod
    def from_settings(cls, settings: dict[str, Any]) -> "FallbackConfig":
        cfg = settings.get("new_ground_fallback") or {}
        return cls(
            min_matches_full_weight=int(cfg.get("min_matches_full_weight", 12)),
            shrinkage_prior_matches=float(cfg.get("shrinkage_prior_matches", 6.0)),
            variance_inflation_min=float(cfg.get("variance_inflation_min", 1.10)),
            variance_inflation_max=float(cfg.get("variance_inflation_max", 1.15)),
        )


@dataclass(frozen=True)
class ResolvedVenueBaseline:
    """Final shrunken venue 1st-innings baseline plus uncertainty band metadata."""

    venue_name: str
    match_format: str
    par_score_1st_innings: float
    base_sd: float
    adjusted_sd: float
    variance_multiplier: float
    venue_sample_size: float
    venue_weight: float
    prior_source: str         # "country" | "region" | "global_format"
    prior_score: float
    fallback_note: str


DEFAULT_GLOBAL_PAR: dict[str, tuple[float, float]] = {
    "t20": (136.0, 24.0),
    "odi": (228.0, 42.0),
}


def compute_variance_multiplier(
    effective_sample_size: float,
    cfg: FallbackConfig,
) -> float:
    """Compute SD inflation factor for low-sample or unseen grounds.

    Example (`min_matches_full_weight=12`, `min=1.10`, `max=1.15`):
      - n = 0  -> 1.15 (+15% wider SD for a brand-new venue)
      - n = 3  -> 1.1375 (still low-sample, inside 10-15% band)
      - n = 12+ -> 1.00 (no extra uncertainty penalty)
    """
    n = max(0.0, float(effective_sample_size))
    full_n = max(1, cfg.min_matches_full_weight)
    if n >= full_n:
        return 1.00

    # Smoothly decay from `variance_inflation_max` (at n=0) down to 1.00 at n=full_n,
    # keeping unseen / very low sample grounds (n <= 3) inside [min, max].
    if n <= 3.0:
        frac = n / 3.0
        return round(cfg.variance_inflation_max - frac * (cfg.variance_inflation_max - cfg.variance_inflation_min), 4)

    remaining_frac = (full_n - n) / (full_n - 3.0)
    return round(1.00 + remaining_frac * (cfg.variance_inflation_min - 1.00), 4)


def resolve_venue_baseline(
    venue_name: str,
    match_format: str,
    venue_stats: dict[str, dict[str, Any]],
    country_averages: dict[str, float],
    region_averages: dict[str, float],
    global_avg: float | None = None,
    global_sd: float | None = None,
    venue_geo: VenueGeo | None = None,
    fallback_cfg: FallbackConfig | None = None,
) -> ResolvedVenueBaseline:
    """Resolve a venue's 1st-innings par score via hierarchical shrinkage fallback."""
    fmt = "t20" if match_format.lower().startswith("t20") else "odi"
    cfg = fallback_cfg or FallbackConfig()
    default_par, default_sd = DEFAULT_GLOBAL_PAR[fmt]
    g_avg = float(global_avg) if global_avg is not None else default_par
    g_sd = float(global_sd) if global_sd is not None else default_sd

    # Tier 1: Country average -> Region average -> Tier 2: Global format average
    prior_source = "global_format"
    prior_score = g_avg
    if venue_geo is not None:
        country_key = venue_geo.country.strip().lower()
        region_key = venue_geo.region.strip().lower()
        if country_key in country_averages:
            prior_source = "country"
            prior_score = float(country_averages[country_key])
        elif region_key in region_averages:
            prior_source = "region"
            prior_score = float(region_averages[region_key])

    # Tier 0: Venue's own opponent-adjusted 1st-innings par score
    row = venue_stats.get(venue_name.strip().lower())
    if row is None:
        n_eff = 0.0
        venue_weight = 0.0
        par = prior_score
        base_sd = g_sd
        var_mult = compute_variance_multiplier(n_eff, cfg)
        return ResolvedVenueBaseline(
            venue_name=venue_name,
            match_format=fmt,
            par_score_1st_innings=round(par, 2),
            base_sd=round(base_sd, 2),
            adjusted_sd=round(base_sd * var_mult, 2),
            variance_multiplier=var_mult,
            venue_sample_size=0.0,
            venue_weight=0.0,
            prior_source=prior_source,
            prior_score=round(prior_score, 2),
            fallback_note=(
                f"Unseen venue: using {prior_source} prior ({prior_score:.1f}) "
                f"with {var_mult:.2f}x SD band."
            ),
        )

    n_eff = float(row.get("effective_matches_1st", 0.0))
    venue_par = float(row.get("opp_adj_par_1st", prior_score))
    venue_sd = float(row.get("sd_1st", g_sd)) or g_sd

    prior_n = max(0.0, cfg.shrinkage_prior_matches)
    venue_weight = n_eff / (n_eff + prior_n) if (n_eff + prior_n) > 0 else 0.0
    blended_par = venue_weight * venue_par + (1.0 - venue_weight) * prior_score
    blended_sd = venue_weight * venue_sd + (1.0 - venue_weight) * g_sd
    var_mult = compute_variance_multiplier(n_eff, cfg)

    note = (
        f"Blended {venue_weight:.0%} venue ({venue_par:.1f}, n={n_eff:.1f}) "
        f"with {1.0 - venue_weight:.0%} {prior_source} prior ({prior_score:.1f}); "
        f"SD band={var_mult:.2f}x."
    )
    return ResolvedVenueBaseline(
        venue_name=venue_name,
        match_format=fmt,
        par_score_1st_innings=round(blended_par, 2),
        base_sd=round(blended_sd, 2),
        adjusted_sd=round(blended_sd * var_mult, 2),
        variance_multiplier=var_mult,
        venue_sample_size=round(n_eff, 2),
        venue_weight=round(venue_weight, 4),
        prior_source=prior_source,
        prior_score=round(prior_score, 2),
        fallback_note=note,
    )
