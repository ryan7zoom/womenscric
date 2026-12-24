"""Module 1: ETag-aware Cricsheet downloader and 1st-innings feature parser.

Design rules:
- Strictly separate T20 and ODI match tables (`match_format` partition).
- Strictly separate 1st-innings totals from 2nd-innings chase-cap totals.
- Use `ETag` and `Last-Modified` headers so unchanged archives cost zero bandwidth/CPU.
- Support The Hundred (100 balls) by normalizing rates per legal ball / per 6 balls.
"""

from __future__ import annotations

import json
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import requests

from wcm.cache import MultiTierCache


@dataclass(frozen=True)
class SourceFeed:
    """Single Cricsheet ZIP feed definition."""

    source_id: str
    label: str
    url: str
    weight: float
    tier: str
    match_format: str  # "t20" or "odi"


@dataclass(frozen=True)
class DownloadResult:
    """Outcome of a conditional Cricsheet archive fetch."""

    source_id: str
    url: str
    local_path: Path
    status_code: int
    updated: bool


@dataclass(frozen=True)
class InningsSummary:
    """Compact summary extracted from a single Cricsheet innings object."""

    match_id: str
    match_date: str
    match_format: str          # "t20" | "odi"
    source_id: str
    league_weight: float
    innings_number: int        # 1 = batting first, 2 = chasing
    batting_team: str
    bowling_team: str
    venue: str
    city: str | None
    toss_winner: str | None
    toss_decision: str | None
    total_runs: int
    wickets_lost: int
    legal_balls: int
    wides: int
    noballs: int
    byes: int
    legbyes: int
    fours: int
    sixes: int
    boundary_pct: float        # (fours + sixes) / max(legal_balls, 1)
    runs_5_overs: int | None
    runs_10_overs: int | None
    runs_15_overs: int | None
    wickets_6_overs: int | None
    runs_6_overs: int | None
    top_order_runs: int        # Batting positions #1-#5
    middle_lower_runs: int     # Batting positions #6-#8

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_source_feeds(league_weights_cfg: dict[str, Any]) -> list[SourceFeed]:
    """Flatten `config/league_weights.yaml` into typed `SourceFeed` entries."""
    feeds: list[SourceFeed] = []
    for fmt, items in league_weights_cfg.get("cricsheet_sources", {}).items():
        for item in items:
            feeds.append(
                SourceFeed(
                    source_id=item["id"],
                    label=item["label"],
                    url=item["url"],
                    weight=float(item["weight"]),
                    tier=item["tier"],
                    match_format=fmt,
                )
            )
    return feeds


def download_archive_if_changed(
    feed: SourceFeed,
    raw_dir: Path | str,
    cache: MultiTierCache,
    timeout_seconds: int = 30,
    session: requests.Session | None = None,
) -> DownloadResult:
    """Download a Cricsheet ZIP only if ETag / Last-Modified indicates a change."""
    dest_dir = Path(raw_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    local_zip = dest_dir / f"{feed.source_id}.zip"

    headers = cache.build_conditional_headers(feed.url) if local_zip.exists() else {}
    http = session or requests.Session()
    response = http.get(feed.url, headers=headers, timeout=timeout_seconds, stream=True)

    if response.status_code == 304 and local_zip.exists():
        return DownloadResult(
            source_id=feed.source_id,
            url=feed.url,
            local_path=local_zip,
            status_code=304,
            updated=False,
        )

    response.raise_for_status()
    tmp_zip = local_zip.with_suffix(".zip.tmp")
    with tmp_zip.open("wb") as fh:
        for chunk in response.iter_content(chunk_size=1024 * 64):
            if chunk:
                fh.write(chunk)
    tmp_zip.replace(local_zip)

    cache.save_http_meta(
        url=feed.url,
        etag=response.headers.get("ETag"),
        last_modified=response.headers.get("Last-Modified"),
        local_path=str(local_zip),
    )
    return DownloadResult(
        source_id=feed.source_id,
        url=feed.url,
        local_path=local_zip,
        status_code=response.status_code,
        updated=True,
    )


def _is_legal_ball(delivery: dict[str, Any]) -> bool:
    extras = delivery.get("extras") or {}
    return "wides" not in extras and "noballs" not in extras


def parse_match_json(
    match_data: dict[str, Any],
    match_id: str,
    source_id: str,
    match_format: str,
    league_weight: float,
) -> list[InningsSummary]:
    """Parse one Cricsheet JSON match into separate Innings 1 & Innings 2 summaries."""
    info = match_data.get("info") or {}
    teams = info.get("teams") or []
    if len(teams) != 2:
        return []

    dates = info.get("dates") or [""]
    match_date = str(dates[0])
    venue = str(info.get("venue") or "Unknown Venue")
    city = info.get("city")
    toss = info.get("toss") or {}
    toss_winner = toss.get("winner")
    toss_decision = toss.get("decision")

    summaries: list[InningsSummary] = []
    for idx, inn in enumerate(match_data.get("innings") or [], start=1):
        if idx > 2:
            # Skip super overs for standard 1st/2nd innings modeling
            break

        batting_team = str(inn.get("team") or "")
        bowling_team = teams[1] if teams[0] == batting_team else teams[0]

        total_runs = 0
        wickets_lost = 0
        legal_balls = 0
        wides = 0
        noballs = 0
        byes = 0
        legbyes = 0
        fours = 0
        sixes = 0

        runs_at_ball: dict[int, int] = {}
        wickets_at_ball: dict[int, int] = {}

        batting_order: dict[str, int] = {}
        top_order_runs = 0
        middle_lower_runs = 0

        for over_obj in inn.get("overs") or []:
            for delivery in over_obj.get("deliveries") or []:
                batter = delivery.get("batter") or ""
                if batter and batter not in batting_order:
                    batting_order[batter] = len(batting_order) + 1

                runs_obj = delivery.get("runs") or {}
                batter_runs = int(runs_obj.get("batter", 0))
                delivery_total = int(runs_obj.get("total", 0))
                total_runs += delivery_total

                pos = batting_order.get(batter, 99)
                if 1 <= pos <= 5:
                    top_order_runs += batter_runs
                elif 6 <= pos <= 8:
                    middle_lower_runs += batter_runs

                if batter_runs == 4:
                    fours += 1
                elif batter_runs == 6:
                    sixes += 1

                extras = delivery.get("extras") or {}
                wides += int(extras.get("wides", 0))
                noballs += int(extras.get("noballs", 0))
                byes += int(extras.get("byes", 0))
                legbyes += int(extras.get("legbyes", 0))

                if _is_legal_ball(delivery):
                    legal_balls += 1

                wickets_lost += len(delivery.get("wickets") or [])
                runs_at_ball[legal_balls] = total_runs
                wickets_at_ball[legal_balls] = wickets_lost

        def _snapshot(ball_map: dict[int, int], target_balls: int) -> int | None:
            if legal_balls < target_balls:
                return None
            return ball_map.get(target_balls)

        boundary_pct = (fours + sixes) / max(legal_balls, 1)

        summaries.append(
            InningsSummary(
                match_id=match_id,
                match_date=match_date,
                match_format=match_format,
                source_id=source_id,
                league_weight=league_weight,
                innings_number=idx,
                batting_team=batting_team,
                bowling_team=bowling_team,
                venue=venue,
                city=city,
                toss_winner=toss_winner,
                toss_decision=toss_decision,
                total_runs=total_runs,
                wickets_lost=wickets_lost,
                legal_balls=legal_balls,
                wides=wides,
                noballs=noballs,
                byes=byes,
                legbyes=legbyes,
                fours=fours,
                sixes=sixes,
                boundary_pct=round(boundary_pct, 5),
                runs_5_overs=_snapshot(runs_at_ball, 30),
                runs_10_overs=_snapshot(runs_at_ball, 60),
                runs_15_overs=_snapshot(runs_at_ball, 90),
                runs_6_overs=_snapshot(runs_at_ball, 36),
                wickets_6_overs=_snapshot(wickets_at_ball, 36),
                top_order_runs=top_order_runs,
                middle_lower_runs=middle_lower_runs,
            )
        )
    return summaries


def parse_archive_zip(feed: SourceFeed, zip_path: Path | str, limit: int | None = None) -> list[InningsSummary]:
    """Read match JSON files directly from a Cricsheet ZIP without cluttering disk."""
    results: list[InningsSummary] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        json_names = sorted(name for name in zf.namelist() if name.endswith(".json"))
        if limit is not None:
            json_names = json_names[:limit]
        for name in json_names:
            match_id = Path(name).stem
            with zf.open(name) as fh:
                data = json.load(fh)
            results.extend(
                parse_match_json(
                    match_data=data,
                    match_id=match_id,
                    source_id=feed.source_id,
                    match_format=feed.match_format,
                    league_weight=feed.weight,
                )
            )
    return results
