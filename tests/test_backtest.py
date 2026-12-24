"""Tests for out-of-sample MAE backtest harness."""

import json
from pathlib import Path

from wcm.ingestion.cricsheet import InningsSummary
from wcm.modeling.backtest import run_and_save_backtest_report, run_format_backtest


def _make_summary(idx: int, fmt: str, venue: str, bat: str, bowl: str, runs: int) -> InningsSummary:
    return InningsSummary(
        match_id=f"{fmt}_{idx:03d}",
        match_date=f"2026-01-{(idx % 28) + 1:02d}",
        match_format=fmt,
        source_id="w_t20i" if fmt == "t20" else "w_odi",
        league_weight=1.0,
        innings_number=1,
        batting_team=bat,
        bowling_team=bowl,
        venue=venue,
        city=None,
        toss_winner=bat,
        toss_decision="bat",
        total_runs=runs,
        wickets_lost=6,
        legal_balls=120 if fmt == "t20" else 300,
        wides=4,
        noballs=0,
        byes=0,
        legbyes=2,
        fours=14,
        sixes=2,
        boundary_pct=0.13,
        runs_5_overs=36,
        runs_10_overs=72,
        runs_15_overs=110,
        wickets_6_overs=1,
        runs_6_overs=44,
        top_order_runs=runs - 30,
        middle_lower_runs=24,
    )


def test_backtest_separates_formats_and_writes_report(tmp_path: Path) -> None:
    summaries = []
    for i in range(18):
        summaries.append(_make_summary(i, "t20", "North Sydney Oval", "Australia", "England", 150 + (i % 5) * 4))
        summaries.append(_make_summary(i, "odi", "Lord's", "England", "India", 240 + (i % 4) * 6))

    t20_res = run_format_backtest(summaries, "t20", holdout_matches=120)
    assert t20_res.match_format == "t20"
    assert t20_res.holdout_requested == 120
    assert t20_res.holdout_actual > 0
    assert t20_res.mae_model >= 0.0
    assert "MAE" in t20_res.plain_english_summary

    report_path = tmp_path / "backtest_report.json"
    report = run_and_save_backtest_report(summaries, output_path=report_path)
    assert report_path.exists()
    loaded = json.loads(report_path.read_text(encoding="utf-8"))
    assert "t20" in loaded and "odi" in loaded
    assert loaded["odi"]["holdout_requested"] == 100
