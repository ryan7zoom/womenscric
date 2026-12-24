"""Interfaces only for future paid feeds:
- Live lineup / toss APIs (CricketData.org, Sportmonks, Roanuz)
- Historical / live odds feeds (Sportmonks add-on, EntitySport)
- Ball/player tracking metrics (Opta / Hawk-Eye)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class LiveMatchLineup:
    match_id: str
    toss_winner: str | None
    toss_decision: str | None
    batting_first_team: str | None
    team_a_xi: list[str]
    team_b_xi: list[str]


@dataclass(frozen=True)
class MarketOddsSnapshot:
    match_id: str
    bookmaker: str
    market: str              # e.g., "innings_1_total", "powerplay_6_overs"
    line: float
    over_odds: float
    under_odds: float
    captured_at_utc: str


@dataclass(frozen=True)
class TrackingMetrics:
    player_id: str
    avg_release_speed_kph: float | None
    avg_swing_degrees: float | None
    false_shot_pct: float | None
    control_pct: float | None


class LiveLineupProvider(Protocol):
    """Protocol for CricketData.org / Sportmonks / Roanuz live toss & XI feeds."""

    def fetch_toss_and_xi(self, match_id: str) -> LiveMatchLineup | None: ...


class OddsFeedProvider(Protocol):
    """Protocol for Sportmonks odds add-on / EntitySport live & historical odds."""

    def fetch_totals_odds(self, match_id: str) -> list[MarketOddsSnapshot]: ...


class TrackingMetricsProvider(Protocol):
    """Protocol for Opta / Hawk-Eye tracking metrics."""

    def fetch_player_tracking(self, player_id: str, match_format: str) -> TrackingMetrics | None: ...
