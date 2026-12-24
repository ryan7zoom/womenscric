"""Tests for Module 2 feature aggregator and compressed Parquet cache round-trip."""

from pathlib import Path

from wcm.features.aggregator import (
    aggregate_features,
    extract_delivery_records,
    load_features_parquet,
    save_features_parquet,
)
from wcm.ingestion.cricsheet import parse_match_json


def _make_sample_match(date: str, venue: str, bat_team: str, bowl_team: str, batter_runs_list: list[int]) -> dict:
    deliveries = [
        {"batter": f"Bat_{i % 6}", "bowler": "Bowl_1", "runs": {"batter": r, "extras": 0, "total": r}}
        for i, r in enumerate(batter_runs_list)
    ]
    # Add one wide to test extras tracking
    deliveries.append(
        {"batter": "Bat_0", "bowler": "Bowl_1", "runs": {"batter": 0, "extras": 1, "total": 1}, "extras": {"wides": 1}}
    )
    return {
        "info": {
            "dates": [date],
            "teams": [bat_team, bowl_team],
            "venue": venue,
            "city": "Sydney",
            "toss": {"winner": bat_team, "decision": "bat"},
        },
        "innings": [
            {"team": bat_team, "overs": [{"over": 0, "deliveries": deliveries}]},
            {"team": bowl_team, "overs": [{"over": 0, "deliveries": [{"batter": "Opp_1", "bowler": "Home_1", "runs": {"batter": 2, "extras": 0, "total": 2}}]}]},
        ],
    }


def test_aggregate_and_parquet_roundtrip_separates_formats(tmp_path: Path) -> None:
    t20_match = _make_sample_match("2026-10-01", "North Sydney Oval", "Australia", "England", [4, 1, 6, 0, 2, 4, 1])
    odi_match = _make_sample_match("2026-10-02", "Lord's", "England", "Sri Lanka", [1, 1, 2, 4, 0, 1])

    innings = parse_match_json(t20_match, "t20_1", "w_t20i", "t20", 1.0)
    innings.extend(parse_match_json(odi_match, "odi_1", "w_odi", "odi", 1.0))

    deliveries = extract_delivery_records(t20_match, "t20_1", "w_t20i", "t20", 1.0)
    deliveries.extend(extract_delivery_records(odi_match, "odi_1", "w_odi", "odi", 1.0))

    t20_feats = aggregate_features(innings, deliveries, "t20")
    odi_feats = aggregate_features(innings, deliveries, "odi")

    assert t20_feats.global_summary["innings_1_count"] == 1
    assert odi_feats.global_summary["innings_1_count"] == 1
    assert set(t20_feats.venue_profiles["venue"]) == {"North Sydney Oval"}
    assert set(odi_feats.venue_profiles["venue"]) == {"Lord's"}
    # Depth split includes 1-5 and 6-8
    assert set(t20_feats.batting_depth["depth_group"]).issubset({"1-5", "6-8"})
    assert "sr_vs_top" in t20_feats.player_batting.columns
    assert "wides_per_inn" in t20_feats.team_extras.columns
    assert "avg_2nd_innings_ref" in t20_feats.venue_profiles.columns

    written = save_features_parquet(t20_feats, tmp_path / "processed")
    assert all(p.exists() for p in written.values())

    reloaded = load_features_parquet(tmp_path / "processed", "t20")
    assert len(reloaded.player_batting) == len(t20_feats.player_batting)
    assert reloaded.venue_profiles.iloc[0]["venue"] == "North Sydney Oval"
