"""Optional Crex enrichment client (`api.goscorer.com`).

Notes:
- Uses `curl_cffi` with `impersonate="chrome120"` when installed.
- Sends `Origin: https://crex.com`, `Referer: https://crex.com/`, `GOSCORER_BEARER_TOKEN`,
  and `GOSCORER_API_VERSION`.
- Defensive parsing (`data.get("data", {})`).
- 401/403/timeouts/missing dependency are treated as non-fatal fallbacks to
  Cricsheet + Open-Meteo + manual Playing XI.
- Remember: Crex `last-10` venue stats can mix domestic games.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from wcm.cache import CacheTier, MultiTierCache


logger = logging.getLogger(__name__)
BASE_URL = "https://api.goscorer.com"


class CrexClient:
    """Defensive, non-fatal optional enrichment client for Crex endpoints."""

    def __init__(self, cache: MultiTierCache, timeout_seconds: int = 10) -> None:
        self.cache = cache
        self.timeout_seconds = timeout_seconds
        self.bearer_token = os.getenv("GOSCORER_BEARER_TOKEN", "").strip()
        self.api_version = os.getenv("GOSCORER_API_VERSION", "").strip()

    @property
    def enabled(self) -> bool:
        return bool(self.bearer_token and self.api_version)

    def _headers(self) -> dict[str, str]:
        return {
            "Origin": "https://crex.com",
            "Referer": "https://crex.com/",
            "Authorization": f"Bearer {self.bearer_token}",
            "Accept": "application/json",
            "X-API-Version": self.api_version,
        }

    def _get(self, endpoint: str, params: dict[str, Any] | None = None, cache_ttl: int = 1800) -> dict[str, Any]:
        """Execute a GET request safely; always return a dict (empty on failure)."""
        if not self.enabled:
            logger.debug("Crex enrichment disabled (missing GOSCORER_BEARER_TOKEN or GOSCORER_API_VERSION).")
            return {}

        cache_key = f"crex_{endpoint}_{sorted((params or {}).items())}"
        cached = self.cache.get_json(cache_key, CacheTier.SHORT, ttl_override=cache_ttl)
        if cached is not None:
            return cached

        try:
            from curl_cffi import requests as cffi_requests  # type: ignore[import-not-found]
        except ImportError:
            logger.warning("curl_cffi not installed; skipping Crex enrichment and falling back.")
            return {}

        url = f"{BASE_URL}/{endpoint.lstrip('/')}"
        try:
            resp = cffi_requests.get(
                url,
                headers=self._headers(),
                params=params or {},
                timeout=self.timeout_seconds,
                impersonate="chrome120",
            )
            if resp.status_code in (401, 403):
                logger.warning("Crex %s returned HTTP %s; falling back non-fatally.", endpoint, resp.status_code)
                return {}
            resp.raise_for_status()
            payload = resp.json() if resp.content else {}
            data = payload.get("data", {}) if isinstance(payload, dict) else {}
            if not isinstance(data, dict):
                data = {"items": data}
            self.cache.set_json(cache_key, data, CacheTier.SHORT)
            return data
        except Exception as exc:  # noqa: BLE001 — intentionally non-fatal fallback
            logger.warning("Crex %s failed (%s); falling back non-fatally.", endpoint, exc)
            return {}

    def get_sv3(self, match_key: str) -> dict[str, Any]:
        """Fetch live/upcoming match schedule & status (`getSV3`)."""
        return self._get("getSV3", {"key": match_key})

    def get_match_detail_v2(self, match_key: str) -> dict[str, Any]:
        """Fetch toss, venue, and status metadata (`getMatchDetailV2`)."""
        return self._get("getMatchDetailV2", {"key": match_key})

    def get_squads(self, match_key: str) -> dict[str, Any]:
        """Fetch announced squads / confirmed Playing XIs (`getSquads`)."""
        return self._get("getSquads", {"key": match_key})

    def get_venue_stats(self, venue_key: str) -> dict[str, Any]:
        """Fetch venue last-10 stats (`getVenueStats`). Note: may mix domestic games."""
        data = self._get("getVenueStats", {"key": venue_key}, cache_ttl=21_600)
        if data:
            data = dict(data)
            data["_warning"] = "Crex last-10 venue stats may mix domestic games."
        return data
