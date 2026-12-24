"""Tests for multi-tier cache and HTTP ETag/Last-Modified metadata store."""

from pathlib import Path

from wcm.cache import CacheTier, MultiTierCache


def test_json_roundtrip_and_ttl(tmp_path: Path) -> None:
    cache = MultiTierCache(tmp_path / "cache")
    cache.set_json("player_stats", {"runs": 420}, CacheTier.MEDIUM)
    assert cache.get_json("player_stats", CacheTier.MEDIUM) == {"runs": 420}
    # Force expiry with ttl_override=0
    assert cache.get_json("player_stats", CacheTier.MEDIUM, ttl_override=0) is None
    # Permanent tier never expires
    cache.set_json("venue_reg", {"mcg": "Australia"}, CacheTier.PERMANENT)
    assert cache.get_json("venue_reg", CacheTier.PERMANENT) == {"mcg": "Australia"}


def test_http_conditional_headers(tmp_path: Path) -> None:
    cache = MultiTierCache(tmp_path / "cache")
    url = "https://cricsheet.org/downloads/t20s_female_json.zip"
    assert cache.build_conditional_headers(url) == {}
    cache.save_http_meta(url, etag='"abc123"', last_modified="Wed, 01 Jan 2025 00:00:00 GMT", local_path="w_t20i.zip")
    headers = cache.build_conditional_headers(url)
    assert headers["If-None-Match"] == '"abc123"'
    assert headers["If-Modified-Since"] == "Wed, 01 Jan 2025 00:00:00 GMT"
