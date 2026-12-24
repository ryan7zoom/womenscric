"""Multi-tier caching layer (permanent, medium TTL, short TTL) + ETag/Last-Modified store.

Tiers:
- `permanent`: Never expires (completed match JSONs, Cricsheet People/Venue registers, seeds).
- `medium`: Default 24h TTL (Cricsheet archives, venue baselines, player/team ratings).
- `short`: Default 1h TTL (Open-Meteo forecasts, upcoming match info, toss, confirmed XIs).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any


class CacheTier(str, Enum):
    PERMANENT = "permanent"
    MEDIUM = "medium"
    SHORT = "short"


DEFAULT_TTLS: dict[CacheTier, int | None] = {
    CacheTier.PERMANENT: None,
    CacheTier.MEDIUM: 86_400,  # 24 hours
    CacheTier.SHORT: 3_600,    # 1 hour
}


@dataclass(frozen=True)
class HttpCacheMeta:
    """Stored HTTP conditional request metadata for ETag / Last-Modified checks."""

    url: str
    etag: str | None
    last_modified: str | None
    local_path: str | None
    updated_at: float


class MultiTierCache:
    """Filesystem + SQLite metadata cache optimized for CPU-friendly CI runs."""

    def __init__(
        self,
        base_dir: Path | str,
        sqlite_path: Path | str | None = None,
        ttls: dict[CacheTier, int | None] | None = None,
    ) -> None:
        self.base_dir = Path(base_dir)
        self.sqlite_path = Path(sqlite_path) if sqlite_path else self.base_dir / "cache_meta.sqlite"
        self.ttls = ttls or dict(DEFAULT_TTLS)

        self.tier_dirs = {
            CacheTier.PERMANENT: self.base_dir / "permanent",
            CacheTier.MEDIUM: self.base_dir / "medium_ttl",
            CacheTier.SHORT: self.base_dir / "short_ttl",
        }
        for directory in self.tier_dirs.values():
            directory.mkdir(parents=True, exist_ok=True)
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_sqlite()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.sqlite_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_sqlite(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS http_cache_meta (
                    url TEXT PRIMARY KEY,
                    etag TEXT,
                    last_modified TEXT,
                    local_path TEXT,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    def _key_to_path(self, key: str, tier: CacheTier, suffix: str = ".json") -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
        safe_prefix = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in key)[:40]
        return self.tier_dirs[tier] / f"{safe_prefix}_{digest}{suffix}"

    def get_json(self, key: str, tier: CacheTier, ttl_override: int | None = None) -> Any | None:
        """Return cached JSON value if present and fresh; otherwise None."""
        path = self._key_to_path(key, tier, ".json")
        if not path.exists():
            return None

        ttl = self.ttls[tier] if ttl_override is None else ttl_override
        if ttl is not None:
            age_seconds = time.time() - path.stat().st_mtime
            if age_seconds > ttl:
                return None

        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    def set_json(self, key: str, value: Any, tier: CacheTier) -> Path:
        """Atomically write JSON value to the requested cache tier."""
        path = self._key_to_path(key, tier, ".json")
        tmp_path = path.with_suffix(".json.tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            json.dump(value, fh, ensure_ascii=False, separators=(",", ":"))
        tmp_path.replace(path)
        return path

    def get_http_meta(self, url: str) -> HttpCacheMeta | None:
        """Fetch saved ETag/Last-Modified metadata for a remote URL."""
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT url, etag, last_modified, local_path, updated_at FROM http_cache_meta WHERE url = ?",
                (url,),
            ).fetchone()
        if row is None:
            return None
        return HttpCacheMeta(
            url=row["url"],
            etag=row["etag"],
            last_modified=row["last_modified"],
            local_path=row["local_path"],
            updated_at=float(row["updated_at"]),
        )

    def save_http_meta(
        self,
        url: str,
        etag: str | None,
        last_modified: str | None,
        local_path: str | None,
    ) -> None:
        """Upsert HTTP conditional request headers for a URL."""
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO http_cache_meta (url, etag, last_modified, local_path, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(url) DO UPDATE SET
                    etag = excluded.etag,
                    last_modified = excluded.last_modified,
                    local_path = excluded.local_path,
                    updated_at = excluded.updated_at
                """,
                (url, etag, last_modified, local_path, time.time()),
            )
            conn.commit()

    def build_conditional_headers(self, url: str) -> dict[str, str]:
        """Return `If-None-Match` / `If-Modified-Since` headers if cached."""
        meta = self.get_http_meta(url)
        if meta is None:
            return {}
        headers: dict[str, str] = {}
        if meta.etag:
            headers["If-None-Match"] = meta.etag
        if meta.last_modified:
            headers["If-Modified-Since"] = meta.last_modified
        return headers
