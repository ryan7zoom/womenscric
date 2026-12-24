"""Module 4: Top-10 national team tiering, associate-nation flagging, and Cricsheet ID mapping.

Why this matters (concrete example from baseline run `6e4b57f`):
    - Pooling associate-nation T20Is (e.g., 210/2 vs 45/10) with top-10 bilateral T20Is
      widened the global T20I baseline standard deviation to ~43 runs and pulled venue
      priors down.
    - Filtering or down-weighting associate fixtures keeps the top-10 baseline tight
      and prevents blowout games from distorting 1st-innings Over/Under probabilities.
"""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from wcm.config import ModelConfig, load_config
from wcm.ingestion.cricsheet import InningsSummary


DEFAULT_TOP_10_TEAMS: tuple[str, ...] = (
    "Australia",
    "England",
    "India",
    "South Africa",
    "New Zealand",
    "Sri Lanka",
    "West Indies",
    "Pakistan",
    "Bangladesh",
    "Ireland",
)

EXTENDED_META_COLUMNS = [
    "player_id",
    "key_cricinfo",
    "player_name",
    "full_name",
    "country",
    "batting_hand",
    "bowling_style",
    "primary_role",
]


@dataclass(frozen=True)
class TeamScopeConfig:
    """Configurable top-10 international team filter and associate-nation weight."""

    top_teams: frozenset[str]
    associate_weight: float = 0.0   # 0.0 excludes associates; e.g. 0.25 down-weights them

    @classmethod
    def from_config(cls, cfg: ModelConfig | None = None, associate_weight: float = 0.0) -> "TeamScopeConfig":
        if cfg is None:
            return cls(top_teams=frozenset(DEFAULT_TOP_10_TEAMS), associate_weight=associate_weight)
        configured = cfg.settings.get("project", {}).get("top_teams") or DEFAULT_TOP_10_TEAMS
        return cls(top_teams=frozenset(configured), associate_weight=associate_weight)


def is_top_team(team_name: str, scope: TeamScopeConfig | None = None) -> bool:
    s = scope or TeamScopeConfig(frozenset(DEFAULT_TOP_10_TEAMS))
    return team_name.strip() in s.top_teams


def is_associate_nation(team_name: str, scope: TeamScopeConfig | None = None) -> bool:
    """Return True if `team_name` is outside the configured top-10 national teams."""
    return not is_top_team(team_name, scope)


def is_top_team_match(batting_team: str, bowling_team: str, scope: TeamScopeConfig | None = None) -> bool:
    """Return True only when BOTH sides are in the configured top-10 national teams."""
    s = scope or TeamScopeConfig(frozenset(DEFAULT_TOP_10_TEAMS))
    return (batting_team.strip() in s.top_teams) and (bowling_team.strip() in s.top_teams)


def match_scope_weight(batting_team: str, bowling_team: str, scope: TeamScopeConfig | None = None) -> float:
    """Return `1.0` for top-10 vs top-10 matches, or `associate_weight` otherwise."""
    s = scope or TeamScopeConfig(frozenset(DEFAULT_TOP_10_TEAMS))
    if is_top_team_match(batting_team, bowling_team, s):
        return 1.0
    return float(s.associate_weight)


def filter_innings_by_scope(
    innings: Iterable[InningsSummary],
    top_teams_only: bool = True,
    scope: TeamScopeConfig | None = None,
) -> list[InningsSummary]:
    """Optionally keep only matches where both batting and bowling teams are top-10 nations."""
    if not top_teams_only:
        return list(innings)
    s = scope or TeamScopeConfig(frozenset(DEFAULT_TOP_10_TEAMS))
    return [row for row in innings if is_top_team_match(row.batting_team, row.bowling_team, s)]


def enrich_players_meta_from_people(
    people_csv_path: Path | str,
    players_meta_path: Path | str,
    write_back: bool = False,
) -> dict[str, int]:
    """Map Cricsheet `identifier`, `key_cricinfo`, and abbreviated `name` into `players_meta.csv`.

    Guarantees:
    - Manual `batting_hand`, `bowling_style`, and `primary_role` values are NEVER overwritten.
    - Matches by existing `player_id`, `key_cricinfo`, abbreviated `player_name`, or `full_name`.
    """
    people_path = Path(people_csv_path)
    meta_path = Path(players_meta_path)
    if not people_path.exists() or not meta_path.exists():
        return {"existing_rows": 0, "matched": 0, "enriched": 0}

    by_id: dict[str, dict[str, str]] = {}
    by_cricinfo: dict[str, dict[str, str]] = {}
    by_name: dict[str, dict[str, str]] = {}

    with people_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            pid = (row.get("identifier") or "").strip()
            ci = (row.get("key_cricinfo") or "").strip()
            name = (row.get("name") or "").strip()
            if pid:
                by_id[pid] = row
            if ci:
                by_cricinfo[ci] = row
            if name:
                by_name[name.lower()] = row

    lines = meta_path.read_text(encoding="utf-8").splitlines()
    comments = [ln for ln in lines if ln.lstrip().startswith("#")]
    data_lines = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]
    if not data_lines:
        return {"existing_rows": 0, "matched": 0, "enriched": 0}

    rows = [
        {col: (r.get(col) or "").strip() for col in EXTENDED_META_COLUMNS}
        for r in csv.DictReader(data_lines)
    ]

    matched = 0
    enriched = 0
    for row in rows:
        reg = (
            by_id.get(row["player_id"])
            or by_cricinfo.get(row["key_cricinfo"])
            or by_name.get(row["player_name"].lower())
            or by_name.get(row["full_name"].lower())
        )
        if reg is None:
            continue
        matched += 1
        changed = False
        reg_id = (reg.get("identifier") or "").strip()
        reg_ci = (reg.get("key_cricinfo") or "").strip()
        reg_name = (reg.get("name") or "").strip()
        if reg_id and (not row["player_id"] or row["player_id"].startswith("example_")):
            row["player_id"] = reg_id
            changed = True
        if reg_ci and not row["key_cricinfo"]:
            row["key_cricinfo"] = reg_ci
            changed = True
        if reg_name and row["player_name"] != reg_name:
            if not row["full_name"]:
                row["full_name"] = row["player_name"]
            row["player_name"] = reg_name
            changed = True
        if changed:
            enriched += 1

    if write_back:
        with meta_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=EXTENDED_META_COLUMNS)
            writer.writeheader()
            for comment in comments:
                fh.write(f"{comment}\n")
            writer.writerows(rows)

    return {"existing_rows": len(rows), "matched": matched, "enriched": enriched}


def build_top_team_unmatched_queue(
    player_appearances: Counter[str],
    players_meta_path: Path | str,
    limit: int = 50,
) -> list[dict[str, object]]:
    """Rank unmatched top-10 squad players by appearance count so manual tagging is prioritized."""
    meta_path = Path(players_meta_path)
    tagged: set[str] = set()
    if meta_path.exists():
        lines = [ln for ln in meta_path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        if lines:
            for row in csv.DictReader(lines):
                name = (row.get("player_name") or "").strip().lower()
                hand = (row.get("batting_hand") or "").strip()
                style = (row.get("bowling_style") or "").strip()
                if name and (hand or style):
                    tagged.add(name)

    queue: list[dict[str, object]] = []
    for player_name, count in player_appearances.most_common():
        if player_name.strip().lower() not in tagged:
            queue.append({"player_name": player_name, "appearances": int(count)})
        if len(queue) >= limit:
            break
    return queue


def seed_unmatched_player_stubs(
    queue: list[dict[str, object]],
    people_csv_path: Path | str,
    players_meta_path: Path | str,
    limit: int = 25,
    write_back: bool = False,
) -> dict[str, int]:
    """Safely append blank stub rows for top unmatched players WITHOUT overwriting manual tags.

    Rules:
    - If a `player_name` already exists in `players_meta.csv`, it is completely untouched.
    - New stub rows populate `player_id` and `key_cricinfo` from `people.csv` (when found)
      and leave `batting_hand`, `bowling_style`, and `primary_role` empty for manual tagging.
    """
    people_by_name: dict[str, dict[str, str]] = {}
    p_path = Path(people_csv_path)
    if p_path.exists():
        with p_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                name = (row.get("name") or "").strip().lower()
                if name:
                    people_by_name[name] = row

    meta_path = Path(players_meta_path)
    comments: list[str] = []
    existing_rows: list[dict[str, str]] = []
    if meta_path.exists():
        lines = meta_path.read_text(encoding="utf-8").splitlines()
        comments = [ln for ln in lines if ln.lstrip().startswith("#")]
        data_lines = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]
        if data_lines:
            existing_rows = [
                {col: (r.get(col) or "").strip() for col in EXTENDED_META_COLUMNS}
                for r in csv.DictReader(data_lines)
            ]

    existing_names = {r["player_name"].strip().lower() for r in existing_rows if r.get("player_name")}
    added = 0
    for item in queue[:limit]:
        name = str(item.get("player_name") or "").strip()
        if not name or name.lower() in existing_names:
            continue
        reg = people_by_name.get(name.lower()) or {}
        existing_rows.append(
            {
                "player_id": (reg.get("identifier") or "").strip(),
                "key_cricinfo": (reg.get("key_cricinfo") or "").strip(),
                "player_name": name,
                "full_name": "",
                "country": "",
                "batting_hand": "",
                "bowling_style": "",
                "primary_role": "",
            }
        )
        existing_names.add(name.lower())
        added += 1

    if write_back and added > 0:
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        with meta_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=EXTENDED_META_COLUMNS)
            writer.writeheader()
            for comment in comments:
                fh.write(f"{comment}\n")
            writer.writerows(existing_rows)

    return {"existing_before": len(existing_rows) - added, "stubs_added": added, "total_after": len(existing_rows)}
