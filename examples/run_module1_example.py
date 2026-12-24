"""Concrete runnable example demonstrating Module 1 components."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from wcm.cache import CacheTier, MultiTierCache
from wcm.config import load_config
from wcm.enrichment.weather import classify_weather
from wcm.ingestion.cricsheet import parse_match_json
from wcm.odds import append_clv_entry, recommended_stake_pct, remove_vig_two_way
from wcm.output.publisher import write_static_bundle


def main() -> None:
    cfg = load_config()
    print("Loaded config for formats:", cfg.settings["project"]["formats"])
    print("Fielding penalty (England T20I):", cfg.get_fielding_penalty("England", "t20i"))
    print("Fielding penalty (Sri Lanka T20I):", cfg.get_fielding_penalty("Sri Lanka", "t20i"))

    # 1. Vig removal & quarter-Kelly staking example
    market = remove_vig_two_way(over_odds=1.91, under_odds=1.91)
    stake = recommended_stake_pct(model_prob=0.555, offered_decimal_odds=1.91, method="quarter_kelly")
    print(f"No-vig fair odds: {market.over_fair_odds:.3f} / {market.under_fair_odds:.3f} (vig={market.overround:.2%})")
    print(f"Recommended quarter-Kelly stake at 55.5% model prob: {stake:.2%}")

    # 2. Weather regime classification example
    wx = classify_weather(
        venue_name="County Ground, Bristol",
        temperature_c=16.5,
        cloud_cover_pct=82.0,
        humidity_pct=78.0,
        precip_prob_pct=20.0,
        is_day_night_or_night=True,
    )
    print(f"Weather @ {wx.venue_name}: {wx.label} | overall={wx.overall_mult} | pp={wx.powerplay_mult} | dew={wx.dew_flag}")

    # 3. Parse a minimal synthetic Cricsheet JSON match
    sample_match = {
        "info": {
            "dates": ["2026-09-10"],
            "teams": ["Australia", "England"],
            "venue": "North Sydney Oval",
            "city": "Sydney",
            "toss": {"winner": "Australia", "decision": "bat"},
        },
        "innings": [
            {
                "team": "Australia",
                "overs": [
                    {
                        "over": 0,
                        "deliveries": [
                            {"batter": "A Healy", "runs": {"batter": 4, "extras": 0, "total": 4}},
                            {"batter": "A Healy", "runs": {"batter": 0, "extras": 1, "total": 1}, "extras": {"wides": 1}},
                            {"batter": "A Healy", "runs": {"batter": 6, "extras": 0, "total": 6}},
                        ],
                    }
                ],
            }
        ],
    }
    summaries = parse_match_json(sample_match, "example_001", "w_t20i", "t20", 1.0)
    inn1 = summaries[0]
    print(
        f"Parsed 1st Inn: {inn1.batting_team} {inn1.total_runs}/{inn1.wickets_lost} "
        f"in {inn1.legal_balls} legal balls | Boundary%={inn1.boundary_pct:.2%}"
    )

    with TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        cache = MultiTierCache(tmp_path / "cache")
        cache.set_json("demo_key", inn1.to_dict(), CacheTier.MEDIUM)
        print("Cache round-trip ok:", cache.get_json("demo_key", CacheTier.MEDIUM)["match_id"])

        clv_csv = tmp_path / "clv_log.csv"
        append_clv_entry(
            clv_csv, "example_001", "t20i", "innings_1_total", "over", 154.5,
            opening_odds=1.91, bet_odds=1.95, closing_odds=1.85, model_prob=0.555, stake_pct=stake,
        )
        json_out, html_out = write_static_bundle(
            {
                "match_label": "Australia vs England",
                "match_format": "t20i",
                "venue": wx.venue_name,
                "weather_label": wx.label,
                "innings1_mean": 156.4,
                "innings1_sd": 21.8,
                "phase_projections": {"5 overs": 38.2, "10 overs": 74.5, "15 overs": 113.1},
            },
            tmp_path / "dist",
        )
        print("Generated private outputs:", json_out.name, html_out.name)


if __name__ == "__main__":
    main()
