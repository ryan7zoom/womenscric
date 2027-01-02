"""Fetch current cricket match-winner odds from Odds Portal.

Odds Portal exposes two public JSON endpoints used by its `/cricket/` page:

    GET  /proxy/ajax-nextgames/13/2/2/{YYYYMMDD}.dat?page=1
    POST /proxy/ajax-nextgames-odds/13/2/{bookiehash}/{YYYYMMDD}/{page}.dat

The responses are ordinarily AES-CBC encrypted with a key/salt embedded in the
site's Next.js JavaScript, even though they are served with an
``application/json`` content type. This module decodes those responses directly;
Playwright/Selenium is not required.

Cricket on Odds Portal currently has one main market per match: the two-way
Home/Away (match winner) market over the site's "FT including OT" scope. The
feed returns best odds, average odds, bookmaker count, the best bookmaker and
opening/previous best prices for each outcome.

Usage:
    python scripts/fetch_oddsportal_cricket.py --date today \
        --out data/oddsportal/cricket_odds_latest.json

    python scripts/fetch_oddsportal_cricket.py --women-only --scheduled-only \
        --out data/oddsportal/womens_cricket_upcoming.json
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import re
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping
from urllib.parse import urlencode

import requests
from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_URL = "https://www.oddsportal.com"
CRICKET_URL = BASE_URL + "/cricket/"
SPORT_ID = 13
# Path components used by the public cricket listing: sport / site section /
# listing sub-type / date. The observed cricket page uses /13/2/2/YYYYMMDD.dat.
LISTING_SECTION = 2
LISTING_TYPE = 2

# Constants extracted from the site's client bundle (next-op, 2026-2027).
# They are used by the browser to decrypt /proxy/ajax-* and /proxy/match-event
# responses. Odds Portal can rotate them; update these two values if decoding
# starts failing (see ODDSPORTAL_CRICKET_API.md).
ENCODING_PASSWORD_B64 = "Sio4c1EhcCQ3YURfZlIyeVdAZ0huKjNiVnAjc0FkTGRfaw=="
ENCODING_SALT_B64 = "NWI5YThmMmMzZTZkMWE0YjdjOGU5ZDBmMWEyYjNjNGQ="

DEFAULT_OUT = "data/oddsportal/cricket_odds_latest.json"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": CRICKET_URL,
    "X-Client-Platform": "next-op",
    "X-Language": "en",
    "X-Requested-With": "XMLHttpRequest",
    "Cache-Control": "no-cache",
    "Pragma": "no-cache",
}

_WOMEN_TEXT_RE = re.compile(
    r"\b(?:women(?:'s|s)?|wbbL|wpl|wt20i|wodi|hundred women)\b", re.IGNORECASE
)
_WOMEN_TEAM_SUFFIX_RE = re.compile(r"(?:\s|^)\(?W\)?$", re.IGNORECASE)


class OddsPortalError(RuntimeError):
    """The Odds Portal endpoint changed, refused the request, or returned junk."""


def _key() -> bytes:
    password = base64.b64decode(ENCODING_PASSWORD_B64)
    salt = base64.b64decode(ENCODING_SALT_B64)
    return hashlib.pbkdf2_hmac("sha256", password, salt, 1000, 32)


def decode_ajax_response(body: bytes | str) -> Any:
    """Decode a plain or AES-CBC encoded Odds Portal JSON response.

    The site's JS first base64-decodes the response, then splits it into
    ``ciphertext_base64:iv_hex``, derives a 256-bit key with
    PBKDF2-HMAC-SHA256(password, salt, 1000), AES-CBC decrypts it, and finally
    gunzips up to three times when required. This mirrors that logic.
    """
    raw_text = body.decode("utf-8", "replace") if isinstance(body, bytes) else body
    text = raw_text.strip()
    if not text:
        raise OddsPortalError("empty response from Odds Portal")
    if text[:1] in "{[":
        return json.loads(text)
    if text[:1] == "<":
        raise OddsPortalError(
            "Odds Portal returned HTML instead of JSON (likely a bot challenge); "
            "retry from a normal residential connection"
        )

    try:
        outer = base64.b64decode(text, validate=False).decode("latin1")
        ciphertext_b64, iv_hex = outer.rsplit(":", 1)
        if not re.fullmatch(r"[0-9a-fA-F]{32}", iv_hex):
            raise ValueError("invalid AES IV")
        ciphertext = base64.b64decode(ciphertext_b64)
        decryptor = Cipher(
            algorithms.AES(_key()),
            modes.CBC(bytes.fromhex(iv_hex)),
            backend=default_backend(),
        ).decryptor()
        plain = decryptor.update(ciphertext) + decryptor.finalize()
    except Exception as exc:
        raise OddsPortalError(
            "could not decode the Odds Portal response; the site's encoding "
            "constants or payload shape may have changed"
        ) from exc

    if not plain or plain[-1] < 1 or plain[-1] > 16:
        raise OddsPortalError("invalid PKCS7 padding in Odds Portal response")
    plain = plain[: -plain[-1]]
    for _ in range(3):
        if plain[:2] == b"\x1f\x8b":
            plain = gzip.decompress(plain)
        else:
            break
    try:
        return json.loads(plain.decode("utf-8"))
    except Exception as exc:
        raise OddsPortalError("decoded Odds Portal response was not valid JSON") from exc


def make_session(
    *,
    timeout: float = 30.0,
    retries: int = 3,
    backoff: float = 0.8,
) -> requests.Session:
    session = requests.Session()
    session.headers.update(HEADERS)
    retry = Retry(
        total=retries,
        connect=retries,
        read=retries,
        backoff_factor=backoff,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET", "POST"}),
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.timeout = timeout  # type: ignore[attr-defined]
    return session


def parse_date(value: str | None) -> date:
    """Resolve YYYY-MM-DD, today, yesterday, or tomorrow (UTC)."""
    if not value or value.lower() == "today":
        return datetime.now(timezone.utc).date()
    if value.lower() == "yesterday":
        return datetime.now(timezone.utc).date() - timedelta(days=1)
    if value.lower() == "tomorrow":
        return datetime.now(timezone.utc).date() + timedelta(days=1)
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError as exc:
        raise ValueError(f"invalid date {value!r}; use YYYY-MM-DD, today, yesterday or tomorrow") from exc


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def is_womens_match(row: Mapping[str, Any]) -> bool:
    """Best-effort gender marker for a cricket fixture.

    Odds Portal has both men's and women's competitions in the same cricket
    feed. This checks the tournament and participant names; examples include
    "Super Smash Women", "WBBL", "WPL", "Women's T20I" and teams ending in W.
    """
    fields = [
        row.get("tournament-name"),
        row.get("home-name"),
        row.get("away-name"),
        row.get("url"),
        row.get("tournament-url"),
    ]
    text = " ".join(str(value) for value in fields if value)
    if _WOMEN_TEXT_RE.search(text):
        return True
    for key in ("home-name", "away-name"):
        value = str(row.get(key) or "").strip()
        if value and _WOMEN_TEAM_SUFFIX_RE.search(value):
            return True
    return False


def _event_url(row: Mapping[str, Any]) -> str:
    raw = str(row.get("url") or "")
    if raw.startswith("http://") or raw.startswith("https://"):
        return raw
    if raw.startswith("/"):
        return BASE_URL + raw
    return BASE_URL + "/" + raw


def _start_time(row: Mapping[str, Any]) -> tuple[int | None, str | None]:
    raw = row.get("date-start-timestamp", row.get("date-start-base"))
    if raw is None:
        return None, None
    try:
        timestamp = int(raw)
    except (TypeError, ValueError):
        return None, None
    start = datetime.fromtimestamp(timestamp, tz=timezone.utc)
    return timestamp, start.isoformat(timespec="seconds").replace("+00:00", "Z")


def _get(session: requests.Session, url: str, *, delay: float = 0.0) -> Any:
    if delay:
        time.sleep(delay)
    response = session.get(url, timeout=getattr(session, "timeout", 30.0))
    if response.status_code != 200:
        raise OddsPortalError(f"GET {url} returned HTTP {response.status_code}")
    return decode_ajax_response(response.content)


def _post(session: requests.Session, url: str, payload: Mapping[str, Any], *, delay: float = 0.0) -> Any:
    if delay:
        time.sleep(delay)
    headers = {"Content-Type": "application/json", "Origin": BASE_URL}
    response = session.post(
        url, json=payload, headers=headers, timeout=getattr(session, "timeout", 30.0)
    )
    if response.status_code != 200:
        raise OddsPortalError(f"POST {url} returned HTTP {response.status_code}")
    return decode_ajax_response(response.content)


def fetch_listing_pages(
    session: requests.Session,
    day: date,
    *,
    delay: float = 0.0,
) -> tuple[list[list[dict[str, Any]]], dict[str, Any]]:
    """Fetch all listing pages for one cricket day.

    Returns each page separately because the odds endpoint takes the same page
    number as the listing page. The endpoint currently has 50 rows per page.
    """
    date_token = day.strftime("%Y%m%d")
    pages: list[list[dict[str, Any]]] = []
    metadata: dict[str, Any] = {}
    total: int | None = None
    page_no = 1
    while page_no <= 50:
        url = (
            f"{BASE_URL}/proxy/ajax-nextgames/{SPORT_ID}/{LISTING_SECTION}/"
            f"{LISTING_TYPE}/{date_token}.dat"
        )
        payload = _get(
            session,
            url + "?" + urlencode({
                "page": page_no,
                "_": "/",
                "hideFinished": 0,
            }),
            delay=delay,
        )
        data = payload.get("d") if isinstance(payload, dict) else None
        if not isinstance(data, dict):
            raise OddsPortalError("unexpected listing payload from Odds Portal")
        rows = data.get("rows") or []
        if not isinstance(rows, list) or not rows:
            break
        pages.append(rows)
        if total is None:
            total = int(data.get("total") or len(rows))
            metadata = {
                "date": day.isoformat(),
                "listing_endpoint": url,
                "listing_total": total,
                "listing_one_page": data.get("onePage"),
                "listing_pages": 0,
            }
        if total is not None and sum(len(page) for page in pages) >= total:
            break
        if data.get("page") is not None and int(data["page"]) >= page_no and not data.get("hasMore"):
            # Some deployments omit hasMore; total is the safer signal.
            if total is not None and len(rows) < int(data.get("onePage") or 50):
                break
        page_no += 1
    if metadata:
        metadata["listing_pages"] = len(pages)
    return pages, metadata


def fetch_odds_page(
    session: requests.Session,
    day: date,
    bookmaker_hash: str,
    rows: Iterable[Mapping[str, Any]],
    page_no: int,
    *,
    delay: float = 0.0,
) -> dict[str, Any]:
    event_ids = [
        str(row.get("encodeEventId"))
        for row in rows
        if row.get("encodeEventId")
    ]
    if not event_ids:
        return {}
    date_token = day.strftime("%Y%m%d")
    url = (
        f"{BASE_URL}/proxy/ajax-nextgames-odds/{SPORT_ID}/{LISTING_SECTION}/"
        f"{bookmaker_hash}/{date_token}/{page_no}.dat"
    )
    payload = _post(
        session,
        url + "?clickableOdds=1&_=/",
        {"onlyEssentials": event_ids},
        delay=delay,
    )
    data = payload.get("d") if isinstance(payload, dict) else None
    if not isinstance(data, dict):
        raise OddsPortalError("unexpected odds payload from Odds Portal")
    odds_data = data.get("oddsData") or {}
    return odds_data if isinstance(odds_data, dict) else {}


def normalize_market(
    row: Mapping[str, Any],
    event_odds: Mapping[str, Any] | None,
    *,
    include_raw: bool = False,
) -> list[dict[str, Any]]:
    """Normalize the listing odds into Home/Away outcomes.

    The Odds Portal odds array is ordered by the listing's column order; for
    cricket that is ``1|2``, i.e. home then away. The rendered match page
    confirms column 1 is the home participant and column 2 is the away
    participant.
    """
    if not isinstance(event_odds, Mapping) or not event_odds.get("odds"):
        return []
    outcomes_raw = event_odds.get("odds") or []
    home = str(row.get("home-name") or "")
    away = str(row.get("away-name") or "")
    outcomes: list[dict[str, Any]] = []
    for index, outcome in enumerate(outcomes_raw):
        if not isinstance(outcome, Mapping):
            continue
        if index == 0:
            side, team = "home", home
        elif index == 1:
            side, team = "away", away
        else:
            side, team = f"outcome_{index + 1}", ""
        item: dict[str, Any] = {
            "side": side,
            "team": team,
            "active": bool(outcome.get("active", True)),
            "best_odds": _number(outcome.get("maxOdds")),
            "average_odds": _number(outcome.get("avgOdds")),
            "bookmaker_count": outcome.get("cntActive"),
            "best_bookmaker": outcome.get("maxOddsProviderName"),
            "opening_best_odds": _number(outcome.get("maxOddsOpening")),
            "previous_best_odds": _number(outcome.get("maxOddsPrevious")),
            "movement": outcome.get("maxOddsMovement"),
            "outcome_id": outcome.get("outcomeId"),
        }
        if include_raw:
            item["raw"] = dict(outcome)
        outcomes.append(item)
    if not outcomes:
        return []
    first = outcomes_raw[0] if isinstance(outcomes_raw[0], Mapping) else {}
    market: dict[str, Any] = {
        "key": "home_away",
        "label": "Home/Away",
        "period": "FT including OT",
        "betting_type_id": first.get("bettingTypeId"),
        "scope_id": first.get("scopeId"),
        "bookmaker_count": event_odds.get("cnt"),
        "outcomes": outcomes,
    }
    if include_raw:
        market["raw"] = dict(event_odds)
    return [market]


def normalize_match(
    row: Mapping[str, Any],
    event_odds: Mapping[str, Any] | None,
    *,
    include_raw: bool = False,
) -> dict[str, Any]:
    timestamp, start_utc = _start_time(row)
    status = str(row.get("event-stage-name") or "")
    status_id = row.get("status-id")
    market = normalize_market(row, event_odds, include_raw=include_raw)
    match: dict[str, Any] = {
        "event_key": row.get("encodeEventId"),
        "event_id": row.get("id"),
        "url": _event_url(row),
        "start_time_utc": start_utc,
        "start_timestamp": timestamp,
        "home_team": row.get("home-name"),
        "away_team": row.get("away-name"),
        "tournament": row.get("tournament-name"),
        "tournament_url": row.get("tournament-url"),
        "country": row.get("country-name"),
        "status": status,
        "status_id": status_id,
        "is_scheduled": status_id == 1,
        "is_live": status_id == 26 or row.get("live-odds") == "y",
        "is_finished": status_id == 3,
        "is_abandoned": status_id == 37,
        "is_womens": is_womens_match(row),
        "home_result": row.get("homeResult"),
        "away_result": row.get("awayResult"),
        "result": row.get("result"),
        "markets": market,
        "has_odds": bool(market),
    }
    if include_raw:
        match["raw_listing"] = dict(row)
        match["raw_odds"] = dict(event_odds) if isinstance(event_odds, Mapping) else event_odds
    return match


def fetch_cricket_odds(
    session: requests.Session,
    day: date,
    *,
    women_only: bool = False,
    scheduled_only: bool = False,
    tournament: str | None = None,
    include_raw: bool = False,
    delay: float = 0.0,
) -> dict[str, Any]:
    """Fetch and normalize one day of Odds Portal cricket odds."""
    # A normal page visit supplies the cookies used by the /proxy endpoints.
    if delay:
        time.sleep(delay)
    landing = session.get(CRICKET_URL, timeout=getattr(session, "timeout", 30.0))
    if landing.status_code != 200:
        raise OddsPortalError(f"GET {CRICKET_URL} returned HTTP {landing.status_code}")

    home_data = _get(session, BASE_URL + "/proxy/api/home-data", delay=delay)
    bookmaker_hash = home_data.get("bookiehash") if isinstance(home_data, dict) else None
    if not bookmaker_hash:
        raise OddsPortalError("Odds Portal did not return a bookmaker hash")

    pages, listing_meta = fetch_listing_pages(session, day, delay=delay)
    all_rows = [row for page in pages for row in page]
    listing_total = int(listing_meta.get("listing_total") or len(all_rows))

    filtered_pages: list[tuple[int, list[dict[str, Any]]]] = []
    for page_no, page in enumerate(pages, start=1):
        selected: list[dict[str, Any]] = []
        for row in page:
            if women_only and not is_womens_match(row):
                continue
            if scheduled_only and row.get("status-id") != 1:
                continue
            if tournament:
                haystack = " ".join(
                    str(row.get(key) or "")
                    for key in ("tournament-name", "home-name", "away-name")
                ).lower()
                if tournament.lower() not in haystack:
                    continue
            selected.append(row)
        filtered_pages.append((page_no, selected))

    odds_by_page: dict[int, dict[str, Any]] = {}
    for page_no, rows in filtered_pages:
        if rows:
            odds_by_page[page_no] = fetch_odds_page(
                session, day, bookmaker_hash, rows, page_no, delay=delay
            )

    matches: list[dict[str, Any]] = []
    for page_no, rows in filtered_pages:
        page_odds = odds_by_page.get(page_no, {})
        for row in rows:
            key = str(row.get("encodeEventId") or "")
            matches.append(normalize_match(
                row, page_odds.get(key), include_raw=include_raw,
            ))
    matches.sort(key=lambda item: (
        item.get("start_time_utc") or "9999",
        item.get("tournament") or "",
        item.get("home_team") or "",
    ))
    scraped = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    return {
        "schema_version": 1,
        "scraped_at_utc": scraped,
        "source": {
            "site": CRICKET_URL,
            "sport": "cricket",
            "sport_id": SPORT_ID,
            "listing_endpoint": listing_meta.get("listing_endpoint"),
            "listing_total": listing_total,
            "listing_pages": listing_meta.get("listing_pages"),
            "bookmaker_hash": bookmaker_hash,
            "note": (
                "Unofficial public web endpoints used by the Odds Portal cricket "
                "page. Responses are encoded/encrypted; this script decodes them "
                "directly without a browser. Best odds are the prices available "
                "to the requesting IP's Odds Portal bookmaker set."
            ),
        },
        "filters": {
            "date": day.isoformat(),
            "women_only": women_only,
            "scheduled_only": scheduled_only,
            "tournament": tournament,
        },
        "counts": {
            "listing_total": listing_total,
            "returned": len(matches),
            "with_odds": sum(1 for match in matches if match["has_odds"]),
            "scheduled": sum(1 for match in matches if match["is_scheduled"]),
            "live": sum(1 for match in matches if match["is_live"]),
            "finished": sum(1 for match in matches if match["is_finished"]),
            "abandoned": sum(1 for match in matches if match["is_abandoned"]),
            "women": sum(1 for match in matches if match["is_womens"]),
        },
        "matches": matches,
    }


def _write_json(path: str | Path, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch Odds Portal cricket match-winner odds for one date."
    )
    parser.add_argument("--date", default="today", help="YYYY-MM-DD, today, yesterday, tomorrow (UTC)")
    parser.add_argument("--out", default=DEFAULT_OUT, help=f"output JSON (default {DEFAULT_OUT})")
    parser.add_argument("--women-only", action="store_true", help="keep only women's fixtures")
    parser.add_argument("--scheduled-only", action="store_true", help="keep only status=Scheduled fixtures")
    parser.add_argument("--tournament", default=None, help="substring filter on competition or participant names")
    parser.add_argument("--include-raw", action="store_true", help="include the decoded source listing/odds objects")
    parser.add_argument("--delay", type=float, default=1.0, help="seconds between HTTP requests (default 1.0)")
    parser.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout in seconds")
    args = parser.parse_args(argv)

    try:
        day = parse_date(args.date)
    except ValueError as exc:
        parser.error(str(exc))
    session = make_session(timeout=args.timeout)
    try:
        payload = fetch_cricket_odds(
            session,
            day,
            women_only=args.women_only,
            scheduled_only=args.scheduled_only,
            tournament=args.tournament,
            include_raw=args.include_raw,
            delay=max(0.0, args.delay),
        )
    except (OddsPortalError, requests.RequestException) as exc:
        print(f"Odds Portal cricket fetch failed: {exc}", file=sys.stderr)
        return 1
    finally:
        session.close()

    _write_json(args.out, payload)
    counts = payload["counts"]
    print(json.dumps({
        "out": args.out,
        "date": payload["filters"]["date"],
        "listing_total": counts["listing_total"],
        "returned": counts["returned"],
        "with_odds": counts["with_odds"],
        "women": counts["women"],
        "scheduled": counts["scheduled"],
        "final_url": payload["source"]["site"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
