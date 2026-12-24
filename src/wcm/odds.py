"""Odds math, vig removal, staking rules (flat / quarter-Kelly), and CLV logging."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass(frozen=True)
class NoVigMarket:
    """Fair probabilities and decimal odds after proportional margin removal."""

    over_fair_prob: float
    under_fair_prob: float
    over_fair_odds: float
    under_fair_odds: float
    overround: float


def decimal_to_implied_prob(decimal_odds: float) -> float:
    """Convert decimal odds (> 1.0) to raw implied probability."""
    if decimal_odds <= 1.0:
        raise ValueError(f"Decimal odds must be > 1.0, got {decimal_odds}")
    return 1.0 / decimal_odds


def remove_vig_two_way(over_odds: float, under_odds: float) -> NoVigMarket:
    """Remove bookmaker margin (vig) proportionally from a 2-way Over/Under market.

    Example:
        1.91 / 1.91 -> raw probs 0.5236 each (sum = 1.0471, 4.71% vig)
        -> fair probs 0.5000 / 0.5000 -> fair decimal odds 2.00 / 2.00.
    """
    raw_over = decimal_to_implied_prob(over_odds)
    raw_under = decimal_to_implied_prob(under_odds)
    total = raw_over + raw_under
    fair_over = raw_over / total
    fair_under = raw_under / total
    return NoVigMarket(
        over_fair_prob=fair_over,
        under_fair_prob=fair_under,
        over_fair_odds=1.0 / fair_over,
        under_fair_odds=1.0 / fair_under,
        overround=total - 1.0,
    )


def recommended_stake_pct(
    model_prob: float,
    offered_decimal_odds: float,
    method: str = "quarter_kelly",
    flat_unit_pct: float = 0.015,
    kelly_fraction: float = 0.25,
    max_stake_pct: float = 0.03,
    min_edge_pct: float = 0.02,
) -> float:
    """Compute recommended bankroll percentage stake for a single wager.

    Returns 0.0 when edge < `min_edge_pct` or EV is non-positive.
    """
    implied_prob = decimal_to_implied_prob(offered_decimal_odds)
    edge = model_prob - implied_prob
    if edge < min_edge_pct:
        return 0.0

    if method == "flat":
        return min(flat_unit_pct, max_stake_pct)

    # Full Kelly f* = (b*p - q) / b, where b = odds - 1, q = 1 - p
    b = offered_decimal_odds - 1.0
    q = 1.0 - model_prob
    full_kelly = (b * model_prob - q) / b
    if full_kelly <= 0.0:
        return 0.0
    return min(full_kelly * kelly_fraction, max_stake_pct)


CLV_COLUMNS = [
    "timestamp_utc",
    "match_id",
    "match_format",
    "market",
    "side",
    "line",
    "opening_odds",
    "bet_odds",
    "closing_odds",
    "model_prob",
    "bet_implied_prob",
    "closing_implied_prob",
    "clv_pct",
    "stake_pct",
    "result",
]


def append_clv_entry(
    csv_path: Path | str,
    match_id: str,
    match_format: str,
    market: str,
    side: str,
    line: float,
    opening_odds: float,
    bet_odds: float,
    closing_odds: float | None,
    model_prob: float,
    stake_pct: float,
    result: str = "pending",
) -> None:
    """Append a bet row with Closing Line Value (CLV) metrics to `clv_log.csv`."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists() and path.stat().st_size > 0

    bet_implied = decimal_to_implied_prob(bet_odds)
    closing_implied = decimal_to_implied_prob(closing_odds) if closing_odds else None
    clv_pct = ((bet_odds / closing_odds) - 1.0) if closing_odds else None

    row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "match_id": match_id,
        "match_format": match_format,
        "market": market,
        "side": side,
        "line": line,
        "opening_odds": round(opening_odds, 4),
        "bet_odds": round(bet_odds, 4),
        "closing_odds": round(closing_odds, 4) if closing_odds else "",
        "model_prob": round(model_prob, 4),
        "bet_implied_prob": round(bet_implied, 4),
        "closing_implied_prob": round(closing_implied, 4) if closing_implied else "",
        "clv_pct": round(clv_pct, 4) if clv_pct is not None else "",
        "stake_pct": round(stake_pct, 4),
        "result": result,
    }

    with path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CLV_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
