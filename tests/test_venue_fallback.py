"""Tests for new-ground hierarchical fallback and variance-band inflation."""

import pytest

from wcm.enrichment.weather import VenueGeo
from wcm.features.venue_fallback import FallbackConfig, compute_variance_multiplier, resolve_venue_baseline


def _sample_geo(country: str = "Australia", region: str = "Oceania") -> VenueGeo:
    return VenueGeo(
        venue_name="New Ground",
        country=country,
        region=region,
        city="Canberra",
        latitude=-35.3,
        longitude=149.1,
        elevation_m=580.0,
        timezone="Australia/Sydney",
        is_day_night_common=True,
    )


def test_variance_inflation_band_for_low_sample_grounds() -> None:
    cfg = FallbackConfig(min_matches_full_weight=12, shrinkage_prior_matches=6.0, variance_inflation_min=1.10, variance_inflation_max=1.15)
    assert compute_variance_multiplier(0, cfg) == 1.15
    assert 1.10 <= compute_variance_multiplier(2, cfg) <= 1.15
    assert 1.00 < compute_variance_multiplier(8, cfg) < 1.10
    assert compute_variance_multiplier(12, cfg) == 1.00


def test_hierarchical_fallback_country_region_global() -> None:
    cfg = FallbackConfig(min_matches_full_weight=12, shrinkage_prior_matches=6.0, variance_inflation_min=1.10, variance_inflation_max=1.15)
    # Country hit
    r_country = resolve_venue_baseline(
        "Unseen Stadium", "t20", {}, {"australia": 144.0}, {"oceania": 140.0}, 135.0, 22.0, _sample_geo("Australia", "Oceania"), cfg
    )
    assert r_country.prior_source == "country"
    assert r_country.par_score_1st_innings == 144.0
    assert r_country.variance_multiplier == 1.15

    # Region fallback when country missing
    r_region = resolve_venue_baseline(
        "Unseen Stadium", "t20", {}, {}, {"oceania": 140.0}, 135.0, 22.0, _sample_geo("Fiji", "Oceania"), cfg
    )
    assert r_region.prior_source == "region"
    assert r_region.par_score_1st_innings == 140.0

    # Global fallback when both missing
    r_global = resolve_venue_baseline(
        "Unseen Stadium", "odi", {}, {}, {}, 230.0, 40.0, None, cfg
    )
    assert r_global.prior_source == "global_format"
    assert r_global.par_score_1st_innings == 230.0


def test_shrinkage_blend_matches_expected_math() -> None:
    cfg = FallbackConfig(min_matches_full_weight=12, shrinkage_prior_matches=6.0)
    # n=6, prior=6 -> 50/50 blend between venue (160) and country (140) = 150
    res = resolve_venue_baseline(
        "Junction Oval",
        "t20",
        {"junction oval": {"effective_matches_1st": 6.0, "opp_adj_par_1st": 160.0, "sd_1st": 20.0}},
        {"australia": 140.0},
        {},
        135.0,
        22.0,
        _sample_geo("Australia", "Oceania"),
        cfg,
    )
    assert res.venue_weight == pytest.approx(0.5, abs=1e-4)
    assert res.par_score_1st_innings == pytest.approx(150.0, abs=1e-2)
