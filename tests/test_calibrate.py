"""Tests for Module 3 calibration report & zero-leakage audit."""

import json
from pathlib import Path

from wcm.ingestion.cricsheet import InningsSummary
from wcm.modeling.calibrate import audit_temporal_split, calibrate_format, run_and_save_calibration_report


def _row(idx: int, fmt: str, date: str, runs: int) -> InningsSummary:
    return InningsSummary(
        match_id=f"{fmt}_{idx:03d}",
        match_date=date,
        match_format=fmt,
        source_id="w_t20i" if fmt == "t20" else "w_odi",
        league_weight=1.0,
        innings_number=1,
        batting_team="Australia",
        bowling_team="England",
        venue="North Sydney Oval" if fmt == "t20" else "Lord's",
        city=None,
        toss_winner="Australia",
        toss_decision="bat",
        total_runs=runs,
        wickets_lost=6,
        legal_balls=120 if fmt == "t20" else 300,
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
        top_order_runs=runs - 25,
        middle_lower_runs=20,
    )


def test_leakage_audit_detects_overlap_and_bad_dates() -> None:
    train = [_row(1, "t20", "2026-01-01", 145), _row(2, "t20", "2026-01-02", 150)]
    clean_test = [_row(3, "t20", "2026-01-05", 152)]
    assert audit_temporal_split(train, clean_test).passed is True

    leaky_date = [_row(4, "t20", "2025-12-31", 140)]
    assert audit_temporal_split(train, leaky_date).passed is False

    leaky_id = [_row(2, "t20", "2026-01-06", 150)]
    assert audit_temporal_split(train, leaky_id).passed is False


def test_calibration_report_writes_non_mutating_recommendations(tmp_path: Path) -> None:
    summaries = []
    for i in range(18):
        day = f"2026-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}"
        summaries.append(_row(i, "t20", day, 140 + (i % 5) * 6))
        summaries.append(_row(i, "odi", day, 230 + (i % 4) * 10))

    res = calibrate_format(summaries, "t20", holdout_matches=120)
    assert res.leakage_audit.passed is True
    assert 0.0 <= res.over_hit_rate <= 1.0
    assert 0.0 <= res.one_sigma_coverage <= 1.0

    report_path = tmp_path / "calibration_report.json"
    run_and_save_calibration_report(summaries, output_path=report_path)
    loaded = json.loads(report_path.read_text(encoding="utf-8"))
    assert "t20" in loaded and "odi" in loaded
    assert "NOT mutated" in loaded["note"]
