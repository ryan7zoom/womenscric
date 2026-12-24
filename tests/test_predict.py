"""Tests for Stage 2 post-toss 1st-innings projection engine (< 2s)."""

from wcm.config import load_config
from wcm.enrichment.weather import classify_weather
from wcm.features.aggregator import AggregatedFeatures
from wcm.modeling.predict import ProjectionRequest, predict_innings1
from wcm.output.publisher import write_static_bundle
import pandas as pd


def _mock_features(fmt: str = "t20") -> AggregatedFeatures:
    return AggregatedFeatures(
        match_format=fmt,
        player_batting=pd.DataFrame(
            [
                {"player": "Alyssa Healy", "weighted_strike_rate": 132.0},
                {"player": "Ellyse Perry", "weighted_strike_rate": 118.0},
            ]
        ),
        player_bowling=pd.DataFrame(
            [
                {"player": "Sophie Ecclestone", "weighted_economy": 6.1},
                {"player": "Nat Sciver-Brunt", "weighted_economy": 7.2},
            ]
        ),
        batting_depth=pd.DataFrame(
            [
                {"batting_team": "Australia", "depth_group": "6-8", "strike_rate": 122.0},
                {"batting_team": "England", "depth_group": "6-8", "strike_rate": 115.0},
            ]
        ),
        team_extras=pd.DataFrame(
            [
                {"bowling_team": "England", "total_extras_per_inn": 7.5},
                {"bowling_team": "Australia", "total_extras_per_inn": 6.5},
            ]
        ),
        bowler_extras=pd.DataFrame(),
        phase_rates=pd.DataFrame(),
        venue_profiles=pd.DataFrame(
            [
                {
                    "venue": "North Sydney Oval",
                    "effective_matches_1st": 14.0,
                    "opp_adj_par_1st": 152.0,
                    "sd_1st": 21.0,
                }
            ]
        ),
        global_summary={"match_format": fmt, "global_mean_1st": 138.0, "global_sd_1st": 23.0},
    )


def test_predict_innings1_fast_and_clamps_pitch_override(tmp_path) -> None:
    cfg = load_config()
    wx = classify_weather("North Sydney Oval", 21.0, 75.0, 78.0, 15.0, is_day_night_or_night=True)
    req = ProjectionRequest(
        match_format="t20i",
        batting_team="Australia",
        bowling_team="England",
        batting_xi=["Alyssa Healy", "Ellyse Perry"],
        bowling_xi=["Sophie Ecclestone", "Nat Sciver-Brunt"],
        venue="North Sydney Oval",
        pitch_archetype="flat_road",
        pitch_multiplier_override=1.25,  # should be clamped to 1.08
        dead_rubber=True,
        is_day_night_or_night=True,
        crex_fallback_used=True,
        bookmaker_line=154.5,
        bookmaker_over_odds=1.91,
        bookmaker_under_odds=1.91,
    )
    res = predict_innings1(req, cfg=cfg, features=_mock_features("t20"), weather_override=wx, fetch_live_weather=False)

    assert res.elapsed_ms < 2000.0
    assert res.pitch_multiplier_applied == 1.08
    assert res.dew_flag is True
    assert res.dead_rubber is True
    assert "crex_fallback" in res.confidence_flags
    assert res.confidence_level in {"high", "medium", "low"}
    assert "5 overs" in res.phase_projections
    assert "10 overs" in res.phase_projections
    assert "15 overs" in res.phase_projections
    assert len(res.ou_curve) == 5
    assert res.market_eval is not None
    assert res.market_eval.overround > 0.04

    json_path, html_path = write_static_bundle(res.to_payload(), tmp_path / "dist")
    assert json_path.exists() and html_path.exists()
    html_text = html_path.read_text(encoding="utf-8")
    assert "Over / Under Fair Odds" in html_text
    assert "Market Check" in html_text
    assert "CONF:" in html_text
