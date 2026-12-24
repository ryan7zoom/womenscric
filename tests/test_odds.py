"""Tests for vig removal, staking rules, and CLV logging."""

import csv
from pathlib import Path

import pytest

from wcm.odds import append_clv_entry, recommended_stake_pct, remove_vig_two_way


def test_remove_vig_symmetric_market() -> None:
    res = remove_vig_two_way(1.91, 1.91)
    assert res.over_fair_prob == pytest.approx(0.5, abs=1e-4)
    assert res.under_fair_prob == pytest.approx(0.5, abs=1e-4)
    assert res.over_fair_odds == pytest.approx(2.0, abs=1e-3)
    assert res.overround > 0.04


def test_staking_rules_and_edge_gate() -> None:
    # Edge below min_edge_pct -> 0 stake
    assert recommended_stake_pct(model_prob=0.52, offered_decimal_odds=1.91, min_edge_pct=0.02) == 0.0
    # Flat staking when edge is sufficient
    assert recommended_stake_pct(model_prob=0.56, offered_decimal_odds=1.91, method="flat", flat_unit_pct=0.015) == 0.015
    # Quarter-Kelly bounded by max_stake_pct
    stake = recommended_stake_pct(model_prob=0.60, offered_decimal_odds=2.00, method="quarter_kelly", max_stake_pct=0.03)
    assert 0.0 < stake <= 0.03


def test_append_clv_entry(tmp_path: Path) -> None:
    csv_path = tmp_path / "clv_log.csv"
    append_clv_entry(
        csv_path,
        match_id="m_001",
        match_format="t20i",
        market="innings_1_total",
        side="over",
        line=152.5,
        opening_odds=1.90,
        bet_odds=1.95,
        closing_odds=1.85,
        model_prob=0.56,
        stake_pct=0.015,
    )
    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["match_id"] == "m_001"
    assert float(rows[0]["clv_pct"]) > 0.0
