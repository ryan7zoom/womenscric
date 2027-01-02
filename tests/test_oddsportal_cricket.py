"""Offline tests for the Odds Portal cricket scraper."""

from __future__ import annotations

import base64
import gzip
import json
import sys
from datetime import date
from pathlib import Path

import pytest
from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import fetch_oddsportal_cricket as op  # noqa: E402


def encode_ajax(payload: object) -> bytes:
    """Create the site's encoded response shape for a known payload."""
    plain = gzip.compress(json.dumps(payload).encode("utf-8"))
    pad = 16 - (len(plain) % 16)
    plain += bytes([pad]) * pad
    iv = bytes.fromhex("00112233445566778899aabbccddeeff")
    encryptor = Cipher(
        algorithms.AES(op._key()), modes.CBC(iv), backend=default_backend()
    ).encryptor()
    ciphertext = encryptor.update(plain) + encryptor.finalize()
    outer = base64.b64encode(ciphertext).decode("ascii") + ":" + iv.hex()
    return base64.b64encode(outer.encode("ascii"))


class FakeResponse:
    def __init__(self, payload: object | None = None, *, content: bytes | None = None, status: int = 200):
        self.status_code = status
        self.content = content if content is not None else encode_ajax(payload)


class FakeSession:
    """Enough of requests.Session for fetch_cricket_odds."""

    def __init__(self, rows, odds_data, home_data):
        self.rows = rows
        self.odds_data = odds_data
        self.home_data = home_data
        self.timeout = 30.0
        self.calls: list[tuple[str, str]] = []

    def get(self, url, timeout=None):
        self.calls.append(("GET", url))
        if url == op.CRICKET_URL:
            return FakeResponse(content=b"<html>cricket page</html>", status=200)
        if url.endswith("/proxy/api/home-data"):
            return FakeResponse(self.home_data)
        if "/proxy/ajax-nextgames/" in url:
            return FakeResponse({
                "s": 1,
                "d": {"total": len(self.rows), "onePage": 50, "page": 1, "rows": self.rows},
            })
        raise AssertionError(f"unexpected GET {url}")

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append(("POST", url))
        assert json and "onlyEssentials" in json
        return FakeResponse({"s": 1, "d": {"oddsData": self.odds_data}})

    def close(self):
        pass


def _row(event_key, home, away, tournament, status_id, status_name):
    return {
        "id": 111,
        "encodeEventId": event_key,
        "home-name": home,
        "away-name": away,
        "tournament-name": tournament,
        "country-name": "Australia",
        "event-stage-name": status_name,
        "status-id": status_id,
        "date-start-timestamp": 1798877700,
        "url": f"/cricket/h2h/{event_key}/",
        "live-odds": "y" if status_id == 26 else None,
    }


def _event_odds():
    return {
        "event": 111,
        "cnt": 3,
        "odds": [
            {
                "active": True, "maxOdds": 2.15, "avgOdds": 2.1,
                "cntActive": 3, "bettingTypeId": 3, "scopeId": 1,
                "maxOddsProviderName": "DraftKings",
                "maxOddsOpening": 2.25, "maxOddsPrevious": 2.2,
                "maxOddsMovement": "down", "outcomeId": "home-id",
            },
            {
                "active": True, "maxOdds": 1.72, "avgOdds": 1.7,
                "cntActive": 3, "bettingTypeId": 3, "scopeId": 1,
                "maxOddsProviderName": "Fanatics",
                "maxOddsOpening": 1.8, "maxOddsPrevious": 1.75,
                "maxOddsMovement": "down", "outcomeId": "away-id",
            },
        ],
    }


def test_decode_plain_and_encrypted_json():
    assert op.decode_ajax_response('{"s": 1, "d": {}}') == {"s": 1, "d": {}}
    payload = {"s": 1, "d": {"rows": [{"encodeEventId": "x"}]}}
    assert op.decode_ajax_response(encode_ajax(payload)) == payload


def test_decode_rejects_html():
    with pytest.raises(op.OddsPortalError):
        op.decode_ajax_response("<html>Just a moment...</html>")


def test_parse_date():
    assert op.parse_date("2027-01-02") == date(2027, 1, 2)
    assert isinstance(op.parse_date("today"), date)
    with pytest.raises(ValueError):
        op.parse_date("02/01/2027")


def test_womens_detection():
    assert op.is_womens_match({"tournament-name": "Super Smash Women"})
    assert op.is_womens_match({"home-name": "Northern Brave W", "away-name": "Auckland Hearts W"})
    assert op.is_womens_match({"tournament-name": "Women's Big Bash League"})
    assert not op.is_womens_match({"tournament-name": "Big Bash League", "home-name": "Sydney Thunder"})
    assert not op.is_womens_match({"home-name": "Western Australia", "away-name": "Victoria"})


def test_normalizes_home_away_odds():
    row = _row("home-key", "Team A", "Team B", "League", 1, "Scheduled")
    match = op.normalize_match(row, _event_odds())
    assert match["is_scheduled"] and not match["is_live"] and not match["is_finished"]
    assert match["home_team"] == "Team A"
    assert match["away_team"] == "Team B"
    market = match["markets"][0]
    assert market["key"] == "home_away"
    home, away = market["outcomes"]
    assert home["side"] == "home" and home["team"] == "Team A"
    assert away["side"] == "away" and away["team"] == "Team B"
    assert home["best_odds"] == 2.15
    assert away["best_odds"] == 1.72
    assert home["best_bookmaker"] == "DraftKings"
    assert away["best_bookmaker"] == "Fanatics"
    assert home["bookmaker_count"] == 3


def test_fetch_filters_and_uses_expected_endpoints():
    rows = [
        _row("women-key", "Northern Brave W", "Auckland Hearts W", "Super Smash Women", 3, "Finished"),
        _row("men-key", "Sydney Thunder", "Perth Scorchers", "Big Bash League", 1, "Scheduled"),
    ]
    odds = {
        "women-key": _event_odds(),
        "men-key": _event_odds(),
    }
    session = FakeSession(rows, odds, {"bookiehash": "HASH"})
    out = op.fetch_cricket_odds(
        session, date(2027, 1, 2), women_only=True, delay=0.0,
    )
    assert out["counts"]["listing_total"] == 2
    assert out["counts"]["returned"] == 1
    assert out["counts"]["women"] == 1
    assert out["matches"][0]["event_key"] == "women-key"
    assert out["matches"][0]["markets"][0]["outcomes"][0]["best_odds"] == 2.15
    get_urls = [url for method, url in session.calls if method == "GET"]
    post_urls = [url for method, url in session.calls if method == "POST"]
    assert any("/proxy/ajax-nextgames/13/2/2/20270102.dat" in url for url in get_urls)
    assert post_urls == [
        "https://www.oddsportal.com/proxy/ajax-nextgames-odds/13/2/HASH/20270102/1.dat?clickableOdds=1&_=/"
    ]


def test_scheduled_filter_excludes_live_rows():
    rows = [
        _row("live-key", "Team A", "Team B", "League", 26, "1st Inning"),
        _row("scheduled-key", "Team C", "Team D", "League", 1, "Scheduled"),
    ]
    session = FakeSession(rows, {"live-key": _event_odds(), "scheduled-key": _event_odds()}, {"bookiehash": "HASH"})
    out = op.fetch_cricket_odds(session, date(2027, 1, 2), scheduled_only=True, delay=0.0)
    assert [m["event_key"] for m in out["matches"]] == ["scheduled-key"]
    assert out["counts"]["with_odds"] == 1
