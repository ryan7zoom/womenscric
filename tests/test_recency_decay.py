"""Tests for Module 5 exponential recency decay and unmatched stub seeding."""

import csv
import json
from pathlib import Path

import pytest

from wcm.features.team_scope import seed_unmatched_player_stubs
from wcm.ingestion.cricsheet import InningsSummary
from wcm.modeling.backtest import _compute_recency_weights
from wcm.modeling.calibrate import calibrate_format, run_and_save_calibration_report


def _row(idx: int, date: str, runs: int, fmt: str = "t20") -> InningsSummary:
    return InningsSummary(
        match_id=f"{fmt}_{idx:03d}",
        match_date=date,
        match_format=fmt,
        source_id="w_t20i",
        league_weight=1.0,
        innings_number=1,
        batting_team="Australia",
        bowling_team="England",
        venue="North Sydney Oval",
        city=None,
        toss_winner="Australia",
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


def test_recency_weights_follow_half_life_math() -> None:
    rows = [
        _row(1, "2023-01-01", 110),
        _row(2, "2025-01-01", 140),
        _row(3, "2026-01-01", 160),
    ]
    w = _compute_recency_weights(rows, half_life_days=365.0)
    assert w[2] == pytest.approx(1.0, abs=1e-4)
    assert w[1] == pytest.approx(0.5, abs=0.01)
    assert w[0] == pytest.approx(0.125, abs=0.01)


def test_recency_decay_reduces_era_inflation_bias(tmp_path: Path) -> None:
    # Old low-scoring era (2020-2021) + modern high-scoring era (2025-2026)
    old = [_row(i, f"2020-06-{(i % 20) + 1:02d}", 115) for i in range(10)]
    modern = [_row(100 + i, f"2025-06-{(i % 20) + 1:02d}", 165) for i in range(10)]
    holdout = [_row(200 + i, f"2026-01-{(i % 10) + 1:02d}", 168) for i in range(4)]
    all_rows = old + modern + holdout

    unweighted = calibrate_format(all_rows, "t20", holdout_matches=4, top_teams_only=True, recency_half_life_days=None)
    decayed = calibrate_format(all_rows, "t20", holdout_matches=4, top_teams_only=True, recency_half_life_days=365.0)

    assert abs(decayed.mean_bias) < abs(unweighted.mean_bias)
    assert decayed.mae_model < unweighted.mae_model

    out_path = tmp_path / "calibration_report_top10.json"
    run_and_save_calibration_report(all_rows, output_path=out_path, top_teams_only=True, recency_half_life_days=365.0)
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert "baseline_unweighted" in loaded
    assert loaded["recency_half_life_days"] == 365.0


def test_seed_unmatched_player_stubs_never_overwrites_manual_tags(tmp_path: Path) -> None:
    people_csv = tmp_path / "people.csv"
    people_csv.write_text(
        "identifier,name,unique_name,key_cricinfo\n"
        "321644de,AJ Healy,AJ Healy,275486\n"
        "aaa11111,BL Mooney,BL Mooney,381254\n",
        encoding="utf-8",
    )
    meta_csv = tmp_path / "players_meta.csv"
    meta_csv.write_text(
        "player_id,key_cricinfo,player_name,full_name,country,batting_hand,bowling_style,primary_role\n"
        "321644de,275486,AJ Healy,Alyssa Healy,Australia,RHB,none,WK_BAT\n",
        encoding="utf-8",
    )

    queue = [
        {"player_name": "AJ Healy", "appearances": 150},
        {"player_name": "BL Mooney", "appearances": 120},
    ]
    res = seed_unmatched_player_stubs(queue, people_csv, meta_csv, limit=10, write_back=True)
    assert res["stubs_added"] == 1

    with meta_csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert rows[0]["batting_hand"] == "RHB"  # untouched!
    assert rows[1]["player_name"] == "BL Mooney"
    assert rows[1]["player_id"] == "aaa11111"
    assert rows[1]["key_cricinfo"] == "381254"
    assert rows[1]["batting_hand"] == ""
