# Odds Portal cricket API — scraping notes

**Status:** verified against `https://www.oddsportal.com/cricket/` on 2027-01-02.  
**Script:** [`scripts/fetch_oddsportal_cricket.py`](scripts/fetch_oddsportal_cricket.py)  
**Sample output:** [`data/oddsportal/cricket_odds_2027-01-02.json`](data/oddsportal/cricket_odds_2027-01-02.json)

This is the current, lightweight way to get cricket match-winner odds from Odds Portal.
It uses the site's own public web endpoints directly with `requests`; no browser,
Selenium, Playwright, login, or API key is required.

> This is not an officially supported Odds Portal API. Endpoints and response
> encoding can change without notice. The script fails loudly if the format
> changes. Use a polite request cadence (the sample runs with a default one
> second delay between requests) and comply with Odds Portal's terms.
> The older `gingeleski/odds-portal-scraper` approach (`/feed/match-event` and
> Selenium) is obsolete for the current Next.js site.

## 1. What the feed provides

The `/cricket/` page is backed by a listing endpoint and an odds endpoint:

- **Match listing:** date, teams, competition, country, start time, status,
  event key, event URL.
- **Odds:** the main cricket **Home/Away** market (two-way match winner), with:
  - best odds for home and away;
  - average odds for home and away;
  - the bookmaker offering the best price;
  - active bookmaker count;
  - opening best odds, previous best odds and movement direction;
  - raw bookmaker positions if `--include-raw` is requested.

Cricket's listing currently exposes columns `1|2` (home, away). The odds array
is in the same order: index 0 = home, index 1 = away. The rendered match page
confirms this (`Home/Away` market with columns `1` and `2`).

### Market/scope limitation

This script reads the **listing odds**, which currently provide one market:
the Home/Away match winner. On the live match page the site also has an Asian
Handicap tab and a richer per-bookmaker endpoint, but that is not part of this
script. The listing feed is also not a complete historical odds archive:
`opening_best_odds` and `previous_best_odds` are the movement fields for the
current match, not a full time series.

Some fixtures (for example, Test matches) currently have no odds in this feed.
They are still returned with `has_odds: false` and an empty `markets` list.

## 2. Exact endpoints

Let `DATE` be `YYYYMMDD` (for example `20270102`).

### 2.1 Landing page (sets cookies)

```http
GET https://www.oddsportal.com/cricket/
```

This is just a normal page visit. It sets cookies such as `op_backend=next` and
`op_resolvedGeo`, which the `/proxy` endpoints expect. It is not parsed.

### 2.2 Home data (gives the current bookmaker hash)

```http
GET https://www.oddsportal.com/proxy/api/home-data
```

The decoded response includes `bookiehash`. That hash selects the bookmaker set
currently shown to this IP and must be used in the odds URL. It can change by
region, bookmaker availability or session.

### 2.3 Match listing

```http
GET https://www.oddsportal.com/proxy/ajax-nextgames/13/2/2/{DATE}.dat?page=1&_=/&hideFinished=0
```

- `13` is cricket.
- `2/2` is the site's listing section/type used by the public cricket page.
- `page` is one-based; the response reports `d.total`, `d.onePage` and `d.page`.
- `hideFinished=0` keeps finished/abandoned rows in the listing, each with a
  status. The scraper then filters locally.
- A typical cricket day is under 50 matches (one page). The script loops pages
  until `d.total` is covered.

The decoded response has:

```json
{
  "d": {
    "total": 9,
    "onePage": 50,
    "page": 1,
    "rows": [
      {
        "id": 11117865,
        "encodeEventId": "0lHPddUr",
        "home-name": "Sydney Thunder",
        "away-name": "Perth Scorchers",
        "tournament-name": "Big Bash League",
        "country-name": "Australia",
        "event-stage-name": "Scheduled",
        "status-id": 1,
        "date-start-timestamp": 1798877700,
        "url": "/cricket/h2h/perth-scorchers-UgkXNmRT/sydney-thunder-xQwjriCo/#0lHPddUr"
      }
    ]
  }
}
```

### 2.4 Odds for the listed events

```http
POST https://www.oddsportal.com/proxy/ajax-nextgames-odds/13/2/{BOOKIEHASH}/{DATE}/{PAGE}.dat?clickableOdds=1&_=/
Content-Type: application/json

{"onlyEssentials":["0lHPddUr","SEkJN2xn","..."]}
```

`onlyEssentials` is the list of `encodeEventId` values from the listing page.
Use the same page number as the listing page. The response has:

```json
{
  "d": {
    "oddsData": {
      "0lHPddUr": {
        "event": 11117865,
        "cnt": 3,
        "odds": [
          {
            "active": true,
            "maxOdds": 2.25,
            "avgOdds": 2.2,
            "cntActive": 3,
            "bettingTypeId": 3,
            "scopeId": 1,
            "maxOddsProviderName": "DraftKings",
            "maxOddsOpening": 2.45,
            "maxOddsPrevious": 2.25,
            "maxOddsMovement": "down",
            "outcomeId": "aj999x2rrhkx0xss815"
          },
          {
            "active": true,
            "maxOdds": 1.64,
            "avgOdds": 1.63,
            "cntActive": 3,
            "bettingTypeId": 3,
            "scopeId": 1,
            "maxOddsProviderName": "Fanatics",
            "maxOddsOpening": 1.55,
            "maxOddsPrevious": 1.6,
            "maxOddsMovement": "up",
            "outcomeId": "aj999x2rrhkx0xss817"
          }
        ]
      }
    }
  }
}
```

The actual payload also contains `positionsWithProviders`, `highlight`, history
and bookmaker detail fields. The script keeps the stable aggregate fields and
only includes the raw objects when `--include-raw` is passed.

## 3. Required headers

The listing/odds proxy endpoints close the connection or return non-JSON without
the site's client headers. The working header set is:

```text
User-Agent: Mozilla/5.0 (Windows NT 10.0; Win64; x64) ... Chrome/159...
Accept: application/json, text/plain, */*
Accept-Language: en-US,en;q=0.9
Referer: https://www.oddsportal.com/cricket/
X-Client-Platform: next-op
X-Language: en
X-Requested-With: XMLHttpRequest
Cache-Control: no-cache
Pragma: no-cache
```

For the POST, also send `Content-Type: application/json` and
`Origin: https://www.oddsportal.com`. A persistent `requests.Session` after the
landing-page GET works and carries the required cookies.

## 4. Response encoding/encryption

The `/proxy` endpoints advertise `Content-Type: application/json` but normally
return an encoded string, not plain JSON. The decoding sequence is:

1. Base64-decode the response body to text of the form
   `ciphertext_base64:iv_hex`.
2. Split at the last `:`. The IV is 16 bytes of hex (32 hex characters).
3. Derive a 32-byte key with PBKDF2-HMAC-SHA256:
   - password (base64 literal from the site JS):
     `Sio4c1EhcCQ3YURfZlIyeVdAZ0huKjNiVnAjc0FkTGRfaw==`
   - salt (base64 literal from the site JS):
     `NWI5YThmMmMzZTZkMWE0YjdjOGU5ZDBmMWEyYjNjNGQ=`
   - iterations: `1000`, key length: 32 bytes.
4. Base64-decode `ciphertext_base64`, then AES-256-CBC decrypt with PKCS7 padding.
5. Gunzip up to three times if the decrypted bytes start with `1f 8b`.
6. Parse the resulting UTF-8 bytes as JSON.

These constants are copied from the current front-end chunk (the site's Next.js
bundle). If the script starts raising "could not decode the Odds Portal
response", inspect the current JavaScript for the `atob("...")` password/salt
pair and update `ENCODING_PASSWORD_B64` and `ENCODING_SALT_B64` in the script.
The decoder also accepts plain JSON if the site ever stops encoding a response.

A simple test is:

```python
from scripts.fetch_oddsportal_cricket import decode_ajax_response
# response.content is bytes from a GET/POST above
payload = decode_ajax_response(response.content)
```

## 5. Script output schema

The script writes a JSON object like:

```json
{
  "schema_version": 1,
  "scraped_at_utc": "2027-01-02T05:38:00Z",
  "source": {
    "site": "https://www.oddsportal.com/cricket/",
    "sport": "cricket",
    "sport_id": 13,
    "listing_endpoint": "https://www.oddsportal.com/proxy/ajax-nextgames/13/2/2/20270102.dat",
    "listing_total": 9,
    "listing_pages": 1,
    "bookmaker_hash": "X0X0..."
  },
  "filters": {"date": "2027-01-02", "women_only": false, "scheduled_only": false, "tournament": null},
  "counts": {
    "listing_total": 9, "returned": 9, "with_odds": 9,
    "scheduled": 1, "live": 3, "finished": 1, "abandoned": 4, "women": 3
  },
  "matches": [
    {
      "event_key": "0lHPddUr",
      "event_id": 11117865,
      "url": "https://www.oddsportal.com/cricket/h2h/perth-scorchers-UgkXNmRT/sydney-thunder-xQwjriCo/#0lHPddUr",
      "start_time_utc": "2027-01-02T08:15:00Z",
      "start_timestamp": 1798877700,
      "home_team": "Sydney Thunder",
      "away_team": "Perth Scorchers",
      "tournament": "Big Bash League",
      "country": "Australia",
      "status": "Scheduled",
      "status_id": 1,
      "is_scheduled": true,
      "is_live": false,
      "is_finished": false,
      "is_abandoned": false,
      "is_womens": false,
      "markets": [
        {
          "key": "home_away",
          "label": "Home/Away",
          "period": "FT including OT",
          "betting_type_id": 3,
          "scope_id": 1,
          "bookmaker_count": 3,
          "outcomes": [
            {
              "side": "home",
              "team": "Sydney Thunder",
              "best_odds": 2.25,
              "average_odds": 2.2,
              "bookmaker_count": 3,
              "best_bookmaker": "DraftKings",
              "opening_best_odds": 2.45,
              "previous_best_odds": 2.25,
              "movement": "down",
              "outcome_id": "..."
            }
          ]
        }
      ],
      "has_odds": true
    }
  ]
}
```

### Status IDs seen

| status-id | event-stage-name |
|---:|---|
| 1 | Scheduled |
| 3 | Finished |
| 26 | live (`1st Inning` etc.) |
| 37 | Abandoned |

The script also sets `is_womens` from competition/participant names. It recognizes
strings such as `Women`, `WBBL`, `WPL`, `WT20I`, `WODI`, and team names ending
in `W` / `(W)`. This is a heuristic, not an official gender field.

## 6. Commands

From the repository root:

```bash
# Install the new dependency once (existing environment needs cryptography too)
pip install -r requirements.txt

# Current day, all cricket, all statuses
python scripts/fetch_oddsportal_cricket.py \
  --date today \
  --out data/oddsportal/cricket_odds_latest.json

# Women's matches only
python scripts/fetch_oddsportal_cricket.py --women-only \
  --out data/oddsportal/womens_cricket_latest.json

# Pre-match / scheduled women's matches only
python scripts/fetch_oddsportal_cricket.py --women-only --scheduled-only \
  --out data/oddsportal/womens_cricket_scheduled.json

# A future date (the public listing accepts YYYYMMDD dates)
python scripts/fetch_oddsportal_cricket.py --date 2027-01-03 \
  --out data/oddsportal/cricket_odds_2027-01-03.json
```

`--date` accepts `today`, `yesterday`, `tomorrow`, or `YYYY-MM-DD` (UTC).
`--tournament "Big Bash"` is an optional substring filter. `--include-raw`
adds the decoded listing row and raw odds object for inspecting extra fields.
The default delay is one second between HTTP requests; leave it there unless you
have a reason to slow down. The script exits non-zero on a changed/blocked API.

## 7. What was verified

On 2027-01-02, the live script returned **9 matches, 9 with odds**, including
**3 women's Super Smash matches**. Example checks:

```bash
python scripts/fetch_oddsportal_cricket.py --women-only
python scripts/fetch_oddsportal_cricket.py --women-only --scheduled-only
python scripts/fetch_oddsportal_cricket.py --date 2027-01-03
```

The women's matches on that date were all finished/abandoned, which is why
`--women-only --scheduled-only` returned zero. The future-date test returned
5 scheduled matches. A direct comparison with the rendered match page confirmed
the Home/Away column ordering and best prices.

## 8. Tests

```bash
python -m pytest tests/test_oddsportal_cricket.py -q
```

The offline tests cover plain/encrypted+gzip decoding, women's detection, date
parsing, Home/Away mapping, filters, and the exact listing/odds URLs.

## 9. If Odds Portal changes

Signals that the feed changed:

- HTTP non-200, HTML/Cloudflare challenge, or connection reset.
- Decoder error (key/salt or encoding changed).
- Listing/odds response shape changes (`d.rows` / `d.oddsData` missing).
- Odds arrays no longer ordered home/away, or more than two outcomes.

Then:

1. Open `https://www.oddsportal.com/cricket/` in a browser's Network panel.
2. Look for `/proxy/ajax-nextgames/...` and `/proxy/ajax-nextgames-odds/...`.
3. In the loaded JavaScript, find the current password/salt `atob(...)` values.
4. Re-check the fields used in `normalize_market` / `normalize_match`.

Do not fall back to scraping the rendered HTML or to the old Selenium repo for a
one-off odds check; the JSON path is simpler and much less brittle.
