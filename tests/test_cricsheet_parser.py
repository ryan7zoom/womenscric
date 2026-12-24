"""Tests for Cricsheet JSON match parser."""

from wcm.ingestion.cricsheet import parse_match_json


def test_parse_match_separates_innings_and_tracks_extras() -> None:
    sample = {
        "info": {
            "dates": ["2026-06-15"],
            "teams": ["Australia", "England"],
            "venue": "Lord's",
            "city": "London",
            "toss": {"winner": "Australia", "decision": "bat"},
        },
        "innings": [
            {
                "team": "Australia",
                "overs": [
                    {
                        "over": 0,
                        "deliveries": [
                            {"batter": "B1", "runs": {"batter": 4, "extras": 0, "total": 4}},
                            {"batter": "B1", "runs": {"batter": 0, "extras": 1, "total": 1}, "extras": {"wides": 1}},
                            {"batter": "B1", "runs": {"batter": 6, "extras": 0, "total": 6}},
                            {
                                "batter": "B1",
                                "runs": {"batter": 0, "extras": 0, "total": 0},
                                "wickets": [{"kind": "bowled", "player_out": "B1"}],
                            },
                        ],
                    }
                ],
            },
            {
                "team": "England",
                "overs": [
                    {
                        "over": 0,
                        "deliveries": [
                            {"batter": "E1", "runs": {"batter": 2, "extras": 0, "total": 2}},
                        ],
                    }
                ],
            },
        ],
    }

    summaries = parse_match_json(sample, "test_match", "w_t20i", "t20", 1.0)
    assert len(summaries) == 2
    inn1, inn2 = summaries
    assert inn1.innings_number == 1
    assert inn1.batting_team == "Australia"
    assert inn1.bowling_team == "England"
    assert inn1.total_runs == 11
    assert inn1.legal_balls == 3  # wide excluded from legal balls
    assert inn1.wides == 1
    assert inn1.fours == 1
    assert inn1.sixes == 1
    assert inn1.wickets_lost == 1
    assert inn1.boundary_pct == round(2 / 3, 5)
    assert inn1.top_order_runs == 10
    assert inn2.innings_number == 2
    assert inn2.batting_team == "England"
    assert inn2.total_runs == 2
