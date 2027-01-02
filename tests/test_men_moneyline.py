"""Unit and integration tests for the strictly causal Men's Cricket model & exported data."""

from __future__ import annotations

import json
from pathlib import Path

from mcm.config import (
    EXPORT_ORDER,
    canon_team,
    canon_venue,
    infer_home_team,
)
from mcm.moneyline import fair_decimal_odds, sigmoid

ROOT_DIR = Path(__file__).resolve().parents[1]
MEN_DATA_JSON = ROOT_DIR / "docs" / "men" / "data.json"


def test_men_team_and_venue_canonicalization() -> None:
    assert canon_team("Kings XI Punjab") == "Punjab Kings"
    assert canon_team("Delhi Daredevils") == "Delhi Capitals"
    assert canon_team("Royal Challengers Bangalore") == "Royal Challengers Bengaluru"
    assert canon_venue("Etihad Stadium, Melbourne") == "Marvel Stadium, Melbourne"
    assert canon_venue("Sydney Showground Stadium") == "ENGIE Stadium, Sydney"


def test_men_home_venue_detection() -> None:
    assert infer_home_team("m_bbl", "Perth Stadium") == "Perth Scorchers"
    assert infer_home_team("m_bbl", "Sydney Cricket Ground") == "Sydney Sixers"
    assert infer_home_team("m_bbl", "Adelaide Oval") == "Adelaide Strikers"
    assert infer_home_team("m_bbl", "Bellerive Oval, Hobart") == "Hobart Hurricanes"
    assert infer_home_team("m_bbl", "ENGIE Stadium, Sydney") == "Sydney Thunder"
    assert infer_home_team("m_bbl", "Etihad Stadium, Melbourne") == "Melbourne Renegades"
    assert infer_home_team("m_bbl", "Brisbane Cricket Ground") == "Brisbane Heat"
    assert infer_home_team("m_bbl", "Melbourne Cricket Ground") == "Melbourne Stars"
    assert infer_home_team("m_ipl", "Wankhede Stadium, Mumbai") == "Mumbai Indians"
    assert infer_home_team("m_t20i", "Lord's, London") == "England"
    assert infer_home_team("m_odi", "Mystery Neutral Ground") is None


def test_men_odds_and_sigmoid() -> None:
    assert fair_decimal_odds(0.5) == 2.0
    assert fair_decimal_odds(0.6) == 1.67
    assert abs(float(sigmoid(0.0)) - 0.5) < 1e-9


def test_men_exported_data_schema_and_symmetry() -> None:
    assert MEN_DATA_JSON.exists(), "docs/men/data.json must exist"
    data = json.loads(MEN_DATA_JSON.read_text(encoding="utf-8"))
    assert data["order"] == EXPORT_ORDER
    assert data["order"][0] == "m_bbl"

    comps = data["competitions"]
    for cid in EXPORT_ORDER:
        comp = comps[cid]
        assert comp["clean_matches"] > 50
        assert comp["ou"]["df"] == 5
        assert comp["ou"]["sigma"] > 0

        ml = comp["moneyline"]
        m = ml["metrics"]
        assert 0.0 < m["log_loss"] < 0.75
        assert 0.5 <= m["auc"] <= 1.0 or cid == "m_ilt20"

        # Strict symmetry: P(A beats B) + P(B beats A) == 1.0
        teams = comp["teams"][:5]
        for ta in teams:
            for tb in teams:
                if ta == tb:
                    continue
                ab = ml["matchups"][f"{ta}||{tb}"]
                ba = ml["matchups"][f"{tb}||{ta}"]
                assert 0.01 < ab["p_a"] < 0.99
                assert abs((ab["p_a"] + ba["p_a"]) - 1.0) < 0.002

    # Key validated BBL & international checks
    bbl = comps["m_bbl"]
    assert bbl["moneyline"]["home_bonus_elo"] == 40.0
    assert bbl["moneyline"]["metrics"]["log_loss"] < bbl["moneyline"]["metrics"]["elo24_log_loss"]
    assert bbl["moneyline"]["metrics"]["p_vs_coin"] < 0.05
    assert bbl["moneyline"]["metrics"]["p_vs_elo24"] < 0.05
    assert len(bbl["moneyline"]["venue_home"]) >= 8

    # T20I & ODI beat coin flip & Elo-24 significantly
    assert comps["m_t20i"]["moneyline"]["metrics"]["p_vs_coin"] < 0.01
    assert comps["m_odi"]["moneyline"]["metrics"]["p_vs_coin"] < 0.01
    assert comps["m_odi"]["moneyline"]["metrics"]["p_vs_elo24"] < 0.01
