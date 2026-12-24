"""Module 3: Live Cricsheet archive sync, people.csv registry join, and Parquet rebuild CLI.

Key guarantees:
- T20 and ODI ZIP archives are parsed and saved strictly separately
  (`data/processed/t20/` vs `data/processed/odi/`).
- ETag / Last-Modified headers are respected so unchanged archives cost zero bandwidth.
- Joining Cricsheet's `people.csv` into `data/seeds/players_meta.csv` NEVER overwrites
  manual `batting_hand`, `bowling_style`, or `primary_role` entries.
- Unmatched active players (seen in match data but missing manual tags) are reported
  clearly so gaps can be filled incrementally.

Example CLI usage:
    python -m wcm.ingestion.cricsheet_live --dry-run
    python -m wcm.ingestion.cricsheet_live --formats t20,odi --rebuild-parquet --join-people
"""

from __future__ import annotations

import argparse
import csv
import json
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import requests

from wcm.cache import CacheTier, MultiTierCache
from wcm.config import ModelConfig, load_config
from wcm.features.aggregator import (
    aggregate_features,
    extract_delivery_records,
    save_features_parquet,
)
from wcm.ingestion.cricsheet import (
    InningsSummary,
    SourceFeed,
    download_archive_if_changed,
    load_source_feeds,
    parse_match_json,
)


PLAYERS_META_COLUMNS = [
    "player_id",
    "player_name",
    "country",
    "batting_hand",
    "bowling_style",
    "primary_role",
]


@dataclass(frozen=True)
class PeopleJoinSummary:
    """Audit output of joining Cricsheet `people.csv` into `players_meta.csv`."""

    people_registry_count: int
    existing_meta_count: int
    matched_count: int
    unmatched_active_players: list[str]
    updated_ids_count: int
    output_csv: str


@dataclass(frozen=True)
class LiveSyncSummary:
    """Summary returned by one live or dry-run Cricsheet ingestion pass."""

    dry_run: bool
    formats: list[str]
    feeds_checked: int
    feeds_updated: int
    feeds_cached: int
    feeds_missing: list[str]
    t20_innings_parsed: int
    odi_innings_parsed: int
    parquet_files_written: dict[str, list[str]]
    people_join: PeopleJoinSummary | None


def download_people_register_if_changed(
    url: str,
    cache: MultiTierCache,
    timeout_seconds: int = 30,
    session: requests.Session | None = None,
) -> Path:
    """Download and permanently cache Cricsheet's `people.csv` register using ETag checks."""
    dest = cache.tier_dirs[CacheTier.PERMANENT] / "people.csv"
    headers = cache.build_conditional_headers(url) if dest.exists() else {}
    http = session or requests.Session()
    resp = http.get(url, headers=headers, timeout=timeout_seconds)
    if resp.status_code == 304 and dest.exists():
        return dest

    resp.raise_for_status()
    tmp = dest.with_suffix(".csv.tmp")
    tmp.write_bytes(resp.content)
    tmp.replace(dest)
    cache.save_http_meta(
        url=url,
        etag=resp.headers.get("ETag"),
        last_modified=resp.headers.get("Last-Modified"),
        local_path=str(dest),
    )
    return dest


def load_people_register(people_csv_path: Path | str) -> dict[str, dict[str, str]]:
    """Read Cricsheet `people.csv` indexed by lower-cased player name."""
    by_name: dict[str, dict[str, str]] = {}
    path = Path(people_csv_path)
    if not path.exists():
        return by_name
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            name = (row.get("name") or "").strip()
            pid = (row.get("identifier") or row.get("player_id") or "").strip()
            if name and pid:
                by_name[name.lower()] = {
                    "player_id": pid,
                    "player_name": name,
                    "unique_name": (row.get("unique_name") or name).strip(),
                }
    return by_name


def _read_players_meta(meta_csv_path: Path) -> tuple[list[dict[str, str]], list[str]]:
    """Read existing `players_meta.csv`, preserving comment lines and manual tags."""
    rows: list[dict[str, str]] = []
    comments: list[str] = []
    if not meta_csv_path.exists():
        return rows, comments

    lines = meta_csv_path.read_text(encoding="utf-8").splitlines()
    data_lines: list[str] = []
    for line in lines:
        if line.lstrip().startswith("#"):
            comments.append(line)
        elif line.strip():
            data_lines.append(line)

    if not data_lines:
        return rows, comments

    reader = csv.DictReader(data_lines)
    for row in reader:
        rows.append({col: (row.get(col) or "").strip() for col in PLAYERS_META_COLUMNS})
    return rows, comments


def join_people_to_players_meta(
    people_csv_path: Path | str,
    players_meta_path: Path | str,
    active_players: set[str] | None = None,
    write_back: bool = False,
) -> PeopleJoinSummary:
    """Join Cricsheet `people.csv` IDs into `players_meta.csv` without overwriting manual tags.

    Rules:
    - If a row already has a manual `batting_hand`, `bowling_style`, or `primary_role`,
      those values are NEVER overwritten.
    - If an existing row has a placeholder `player_id` (e.g., `example_001`) and matches
      a real name in `people.csv`, its `player_id` is enriched.
    - Any player in `active_players` who is missing from `players_meta.csv` (or lacks
      manual `batting_hand`/`bowling_style`) is returned in `unmatched_active_players`.
    """
    people_by_name = load_people_register(people_csv_path)
    meta_path = Path(players_meta_path)
    existing_rows, comments = _read_players_meta(meta_path)

    meta_by_name: dict[str, dict[str, str]] = {
        row["player_name"].lower(): row for row in existing_rows if row["player_name"]
    }
    updated_ids = 0
    matched = 0

    for name_key, row in meta_by_name.items():
        reg = people_by_name.get(name_key)
        if reg is not None:
            matched += 1
            if (not row["player_id"]) or row["player_id"].startswith("example_"):
                row["player_id"] = reg["player_id"]
                updated_ids += 1

    # Report active players missing manual metadata
    unmatched_active: list[str] = []
    if active_players:
        for player_name in sorted(active_players):
            row = meta_by_name.get(player_name.lower())
            if row is None or (not row["batting_hand"] and not row["bowling_style"]):
                unmatched_active.append(player_name)

    if write_back and existing_rows:
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        with meta_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=PLAYERS_META_COLUMNS)
            writer.writeheader()
            for comment in comments:
                fh.write(f"{comment}\n")
            for row in existing_rows:
                writer.writerow({col: row.get(col, "") for col in PLAYERS_META_COLUMNS})

    return PeopleJoinSummary(
        people_registry_count=len(people_by_name),
        existing_meta_count=len(existing_rows),
        matched_count=matched,
        unmatched_active_players=unmatched_active,
        updated_ids_count=updated_ids,
        output_csv=str(meta_path),
    )


def _parse_zip_for_summaries_and_deliveries(
    feed: SourceFeed,
    zip_path: Path,
    limit: int | None = None,
) -> tuple[list[InningsSummary], list[dict[str, Any]], set[str]]:
    summaries: list[InningsSummary] = []
    deliveries: list[dict[str, Any]] = []
    active_players: set[str] = set()

    with zipfile.ZipFile(zip_path, "r") as zf:
        json_names = sorted(name for name in zf.namelist() if name.endswith(".json"))
        if limit is not None:
            json_names = json_names[-limit:]  # prefer most recent matches when capped
        for name in json_names:
            match_id = Path(name).stem
            with zf.open(name) as fh:
                data = json.load(fh)
            summaries.extend(
                parse_match_json(data, match_id, feed.source_id, feed.match_format, feed.weight)
            )
            recs = extract_delivery_records(data, match_id, feed.source_id, feed.match_format, feed.weight)
            deliveries.extend(recs)
            for r in recs:
                if r.get("batter"):
                    active_players.add(str(r["batter"]))
                if r.get("bowler"):
                    active_players.add(str(r["bowler"]))
    return summaries, deliveries, active_players


def run_live_ingestion(
    cfg: ModelConfig | None = None,
    formats: tuple[str, ...] = ("t20", "odi"),
    dry_run: bool = False,
    limit_per_feed: int | None = None,
    rebuild_parquet: bool = True,
    join_people: bool = True,
    write_people_back: bool = False,
) -> LiveSyncSummary:
    """Sync Cricsheet feeds incrementally and rebuild separate T20/ODI Parquet caches."""
    config = cfg or load_config()
    cache = MultiTierCache(config.resolve_path("cache_dir"), config.resolve_path("sqlite_db"))
    raw_dir = config.resolve_path("raw_dir")
    processed_dir = config.resolve_path("processed_dir")

    target_formats = {"t20" if f.lower().startswith("t20") else "odi" for f in formats}
    feeds = [f for f in load_source_feeds(config.league_weights) if f.match_format in target_formats]

    feeds_updated = 0
    feeds_cached = 0
    feeds_missing: list[str] = []

    summaries_by_fmt: dict[str, list[InningsSummary]] = {"t20": [], "odi": []}
    deliveries_by_fmt: dict[str, list[dict[str, Any]]] = {"t20": [], "odi": []}
    active_players: set[str] = set()

    for feed in feeds:
        local_zip = raw_dir / f"{feed.source_id}.zip"
        if dry_run:
            if local_zip.exists():
                feeds_cached += 1
            else:
                feeds_missing.append(feed.source_id)
                continue
        else:
            res = download_archive_if_changed(feed, raw_dir, cache)
            if res.updated:
                feeds_updated += 1
            else:
                feeds_cached += 1
            local_zip = res.local_path

        if rebuild_parquet and local_zip.exists():
            inn, dels, players = _parse_zip_for_summaries_and_deliveries(feed, local_zip, limit=limit_per_feed)
            summaries_by_fmt[feed.match_format].extend(inn)
            deliveries_by_fmt[feed.match_format].extend(dels)
            active_players.update(players)

    parquet_written: dict[str, list[str]] = {}
    if rebuild_parquet:
        for fmt in sorted(target_formats):
            if summaries_by_fmt[fmt]:
                feats = aggregate_features(summaries_by_fmt[fmt], deliveries_by_fmt[fmt], match_format=fmt)
                paths = save_features_parquet(feats, processed_dir)
                parquet_written[fmt] = [str(p) for p in paths.values()]

    people_join: PeopleJoinSummary | None = None
    if join_people:
        people_url = config.league_weights.get("registers", {}).get("people_csv_url", "")
        people_path = cache.tier_dirs[CacheTier.PERMANENT] / "people.csv"
        if not dry_run and people_url:
            people_path = download_people_register_if_changed(people_url, cache)
        people_join = join_people_to_players_meta(
            people_csv_path=people_path,
            players_meta_path=config.resolve_path("players_meta_csv"),
            active_players=active_players or None,
            write_back=(write_people_back and not dry_run),
        )

    return LiveSyncSummary(
        dry_run=dry_run,
        formats=sorted(target_formats),
        feeds_checked=len(feeds),
        feeds_updated=feeds_updated,
        feeds_cached=feeds_cached,
        feeds_missing=feeds_missing,
        t20_innings_parsed=len(summaries_by_fmt["t20"]),
        odi_innings_parsed=len(summaries_by_fmt["odi"]),
        parquet_files_written=parquet_written,
        people_join=people_join,
    )


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Incremental Cricsheet archive & people.csv sync CLI")
    p.add_argument("--formats", default="t20,odi", help="Comma-separated formats: t20,odi")
    p.add_argument("--dry-run", action="store_true", help="Inspect local cache without network downloads")
    p.add_argument("--limit-per-feed", type=int, default=None, help="Parse at most N most-recent matches per ZIP")
    p.add_argument("--no-rebuild-parquet", action="store_true", help="Skip rebuilding Parquet tables")
    p.add_argument("--no-join-people", action="store_true", help="Skip people.csv join audit")
    p.add_argument("--write-people-back", action="store_true", help="Enrich placeholder player_ids in players_meta.csv")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    formats = tuple(s.strip() for s in args.formats.split(",") if s.strip())
    summary = run_live_ingestion(
        formats=formats,
        dry_run=args.dry_run,
        limit_per_feed=args.limit_per_feed,
        rebuild_parquet=not args.no_rebuild_parquet,
        join_people=not args.no_join_people,
        write_people_back=args.write_people_back,
    )
    print(json.dumps(asdict(summary), indent=2))


if __name__ == "__main__":
    main()
