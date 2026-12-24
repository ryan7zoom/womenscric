"""Tests for Module 4 top-10 scoping, player ID mapping, and opt-in bias tuning."""

import csv
from collections import Counter
from pathlib import Path

from wcm.config import load_config
from wcm.enrichment.weather import classify_weather
from wcm.features.team_scope import (
    build_top_team_unmatched_queue,
    enrich_players_meta_from_people,
    filter_innings_by_scope,
    is_associate_nation,
    match_scope_weight,
)
from wcm.ingestion.cricsheet import InningsSummary
from wcm.modeling.calibrate import calibrate_format
from wcm.modeling.predict import ProjectionRequest, predict_innings1


def _summary(idx: int, bat: str, bowl: str, runs: int, fmt: str = "t20") -> InningsSummary:
    return InningsSummary(
        match_id=f"{fmt}_{idx}",
        match_date=f"2026-02-{(idx % 28) + 1:02d}",
        match_format=fmt,
        source_id="w_t20i",
        league_weight=1.0,
        innings_number=1,
        batting_team=bat,
        bowling_team=bowl,
        venue="North Sydney Oval",
        city=None,
        toss_winner=bat,
        toss_decision="bat",
        total_runs=runs,
        wickets_lost=6,
        legal_balls=120,
        wides=3,
        noballs=0,
        byes=0,
        legbyes=2,
        fours=12,
        sixes=2,
        boundary_pct=0.12,
        runs_5_overs=35,
        runs_10_overs=70,
        runs_15_overs=110,
        wickets_6_overs=1,
        runs_6_overs=42,
        top_order_runs=runs - 20,
        middle_lower_runs=15,
    )


def test_top_team_filtering_and_associate_flag() -> None:
    assert is_associate_nation("Australia") is False
    assert is_associate_nation("Thailand") is True
    assert match_scope_weight("Australia", "England") == 1.0
    assert match_scope_weight("Australia", "Thailand") == 0.0

    rows = [
        _summary(1, "Australia", "England", 155),
        _summary(2, "Germany", "Austria", 92),
    ]
    scoped = filter_innings_by_scope(rows, top_teams_only=True)
    assert len(scoped) == 1
    assert scoped[0].batting_team == "Australia"


def test_enrich_players_meta_preserves_manual_tags_and_queues_unmatched(tmp_path: Path) -> None:
    people_csv = tmp_path / "people.csv"
    people_csv.write_text(
        "identifier,name,unique_name,key_cricinfo\n"
        "321644de,AJ Healy,AJ Healy,275486\n"
        "be150fc8,EA Perry,EA Perry,275487\n",
        encoding="utf-8",
    )
    meta_csv = tmp_path / "players_meta.csv"
    meta_csv.write_text(
        "player_id,key_cricinfo,player_name,full_name,country,batting_hand,bowling_style,primary_role\n"
        "example_001,,AJ Healy,Alyssa Healy,Australia,RHB,none,WK_BAT\n",
        encoding="utf-8",
    )

    stats = enrich_players_meta_from_people(people_csv, meta_csv, write_back=True)
    assert stats["matched"] == 1
    assert stats["enriched"] == 1

    with meta_csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert rows[0]["player_id"] == "321644de"
    assert rows[0]["key_cricinfo"] == "275486"
    assert rows[0]["batting_hand"] == "RHB"
    assert rows[0]["primary_role"] == "WK_BAT"

    queue = build_top_team_unmatched_queue(Counter({"AJ Healy": 120, "BL Mooney": 95, "TM McGrath": 80}), meta_csv)
    assert [q["player_name"] for q in queue] == ["BL Mooney", "TM McGrath"]


def test_calibrate_top_teams_only_excludes_associates() -> None:
    rows = [_summary(i, "Australia", "England", 150 + (i % 4) * 3) for i in range(12)]
    rows += [_summary(100 + i, "Germany", "Austria", 65 + (i % 3) * 10) for i in range(6)]
    res_global = calibrate_format(rows, "t20", holdout_matches=4, top_teams_only=False)
    res_top10 = calibrate_format(rows, "t20", holdout_matches=4, top_teams_only=True)
    assert res_top10.train_match_count + res_top10.holdout_actual == 12
    assert res_global.train_match_count + res_global.holdout_actual == 18


def test_predict_opt_in_calibration_bias() -> None:
    cfg = load_config()
    wx = classify_weather("North Sydney Oval", 22.0, 20.0, 50.0, 5.0)
    req_default = ProjectionRequest(
        match_format="t20i",
        batting_team="Australia",
        bowling_team="England",
        batting_xi=["AJ Healy", "EA Perry"],
        bowling_xi=["S Ecclestone", "NR Sciver"],
        venue="North Sydney Oval",
        apply_calibration_bias=False,
    )
    req_opt_in = ProjectionRequest(
        match_format="t20i",
        batting_team="Australia",
        bowling_team="England",
        batting_xi=["AJ Healy", "EA Perry"],
        bowling_xi=["S Ecclestone", "NR Sciver"],
        venue="North Sydney Oval",
        apply_calibration_bias=True,
    )
    res_default = predict_innings1(req_default, cfg=cfg, weather_override=wx, fetch_live_weather=False)
    res_opt_in = predict_innings1(req_opt_in, cfg=cfg, weather_override=wx, fetch_live_weather=False)
    assert res_default.calibration_bias_applied == 0.0
    assert res_opt_in.calibration_bias_applied == 3.29
    assert res_opt_in.innings1_mean > res_default.innings1_mean
    # Verify our updated seed CSV matches all 4 abbreviated players with zero missing meta!
    assert res_default.missing_players_meta == []
