"""Unit and integration tests for the strictly causal Moneyline model."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from wcm.modeling.moneyline import (
    TEAM_ALIASES,
    build_all_moneylines,
    canon_team,
    fair_decimal_odds,
    infer_home_team,
    sigmoid,
)

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def test_canon_team_aliases() -> None:
    assert canon_team("Royal Challengers Bangalore") == "Royal Challengers Bengaluru"
    assert canon_team("Oval Invincibles") == "MI London"
    assert canon_team("Wellington") == "Wellington"
    assert "Royal Challengers Bangalore" in TEAM_ALIASES


def test_infer_home_team() -> None:
    assert infer_home_team("North Sydney Oval") == "Australia"
    assert infer_home_team("Wankhede Stadium, Mumbai") == "India"
    assert infer_home_team("Basin Reserve, Wellington") == "New Zealand"
    assert infer_home_team("Grace Road, Leicester") == "England"
    assert infer_home_team("National Bank Cricket Arena, Karachi") == "Pakistan"
    assert infer_home_team("Bert Sutcliffe Oval, Lincoln") == "New Zealand"
    assert infer_home_team("Coolidge Cricket Ground, Antigua") == "West Indies"
    assert infer_home_team("Mystery Neutral Ground") is None


def test_fair_decimal_odds_and_sigmoid() -> None:
    assert fair_decimal_odds(0.5) == 2.0
    assert fair_decimal_odds(0.8) == 1.25
    assert abs(float(sigmoid(0.0)) - 0.5) < 1e-9
    assert abs(float(sigmoid(2.0)) + float(sigmoid(-2.0)) - 1.0) < 1e-9


def test_build_all_moneylines_symmetry_and_metrics() -> None:
    comp_teams = {
        "w_super_smash": ["Wellington", "Otago", "Auckland", "Canterbury", "Northern Districts", "Central Districts"],
        "t20i": ["Australia", "England", "India", "New Zealand", "South Africa"],
        "odi": ["Australia", "England", "India", "New Zealand", "South Africa"],
        "wbbl": ["Brisbane Heat", "Perth Scorchers", "Adelaide Strikers", "Sydney Sixers"],
    }
    payloads, player_ratings = build_all_moneylines(RAW_DIR, comp_teams, datetime(2026, 12, 31))

    assert set(payloads.keys()) == {"w_super_smash", "t20i", "odi", "wbbl"}
    assert len(player_ratings) > 100

    for cid, pl in payloads.items():
        m = pl["metrics"]
        assert 0.0 < m["log_loss"] < 0.72, f"{cid} log_loss out of range: {m['log_loss']}"
        assert 0.0 < m["brier"] < 0.26
        assert 0.5 <= m["auc"] <= 1.0
        assert 0.0 <= m["ece"] <= 0.25

        # Verify strict symmetry: P(A beats B) + P(B beats A) == 1.0
        teams = comp_teams[cid]
        for ta in teams:
            for tb in teams:
                if ta == tb:
                    continue
                ab = pl["matchups"][f"{ta}||{tb}"]
                ba = pl["matchups"][f"{tb}||{ta}"]
                assert 0.01 < ab["p_a"] < 0.99
                assert abs((ab["p_a"] + ba["p_a"]) - 1.0) < 0.002, (
                    f"Asymmetry in {cid} {ta} vs {tb}: {ab['p_a']} + {ba['p_a']}"
                )
                assert abs(ab["fair_a"] - round(1.0 / ab["p_a"], 2)) <= 0.02

    # Confirm Super Smash, T20I, and ODI beat coin flip significantly
    assert payloads["w_super_smash"]["metrics"]["p_vs_coin"] < 0.05
    assert payloads["t20i"]["metrics"]["p_vs_coin"] < 0.01
    assert payloads["t20i"]["home_bonus_elo"] == 15.0
    assert payloads["t20i"]["cross_fmt_weight"] == 0.15
    assert payloads["t20i"]["glicko_blend"] == 0.50
    assert payloads["t20i"]["metrics"]["auc"] > 0.78
    assert len(payloads["t20i"]["venue_home"]) > 40
    assert payloads["odi"]["metrics"]["auc"] > 0.81
    assert payloads["odi"]["home_bonus_elo"] == 35.0
    assert payloads["odi"]["cross_fmt_weight"] == 0.15
    assert payloads["odi"]["glicko_blend"] == 0.50
    assert len(payloads["odi"]["venue_home"]) > 80
    assert payloads["wbbl"]["metrics"]["log_loss"] < payloads["wbbl"]["metrics"]["elo24_log_loss"]
