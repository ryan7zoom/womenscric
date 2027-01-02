# Odds Portal cricket — Gemini quick start

**Read this first.** The cricket odds feed is implemented and tested. Use the
script; do not rebuild the scraper or parse the Odds Portal HTML.

- Script: [`scripts/fetch_oddsportal_cricket.py`](scripts/fetch_oddsportal_cricket.py)
- Technical reference: [`ODDSPORTAL_CRICKET_API.md`](ODDSPORTAL_CRICKET_API.md)
- Sample output: [`data/oddsportal/cricket_odds_2027-01-02.json`](data/oddsportal/cricket_odds_2027-01-02.json)
- Tests: [`tests/test_oddsportal_cricket.py`](tests/test_oddsportal_cricket.py)

## Fetch the odds

From the repository root:

```bash
pip install -r requirements.txt

# All cricket matches for today (UTC)
python scripts/fetch_oddsportal_cricket.py \
  --date today \
  --out data/oddsportal/cricket_odds_latest.json

# Women's matches only
python scripts/fetch_oddsportal_cricket.py --women-only \
  --out data/oddsportal/womens_cricket_latest.json

# Upcoming / scheduled women's matches only
python scripts/fetch_oddsportal_cricket.py --women-only --scheduled-only \
  --out data/oddsportal/womens_cricket_scheduled.json

# A specific day
python scripts/fetch_oddsportal_cricket.py --date 2027-01-03 \
  --out data/oddsportal/cricket_odds_2027-01-03.json
```

The date is the Odds Portal listing day. `--date` accepts `today`, `yesterday`,
`tomorrow`, or `YYYY-MM-DD`. It defaults to today UTC.

Useful extra options:

- `--tournament "Big Bash"` — case-insensitive substring filter.
- `--include-raw` — include the decoded source listing and odds objects alongside
  the normalized fields.
- `--delay 1.0` — seconds between requests (default; leave it alone for normal use).

The script returns exit code 0 with an output file, or non-zero with a clear error
if Odds Portal changes/refuses the feed. It needs `cryptography` from
`requirements.txt`; it does **not** need a browser or any secret.

## What the output contains

Top-level keys: `schema_version`, `scraped_at_utc`, `source`, `filters`, `counts`,
`matches`.

Each match has:

- `event_key`, `event_id`, `url`
- `start_time_utc`, `start_timestamp`
- `home_team`, `away_team`, `tournament`, `country`
- `status`, `status_id`
- booleans: `is_scheduled`, `is_live`, `is_finished`, `is_abandoned`, `is_womens`
- `markets`, `has_odds`

`markets[0]` is the cricket **Home/Away** market. It has two outcomes:

```json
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
    },
    {
      "side": "away",
      "team": "Perth Scorchers",
      "best_odds": 1.64,
      "average_odds": 1.63,
      "bookmaker_count": 3,
      "best_bookmaker": "Fanatics",
      "opening_best_odds": 1.55,
      "previous_best_odds": 1.6,
      "movement": "up",
      "outcome_id": "..."
    }
  ]
}
```

`outcomes[0]` is always **home** and `outcomes[1]` is always **away** for this
cricket feed. `best_odds` and `average_odds` are decimal odds.

## Suggested use in the predictor

```python
import json

with open("data/oddsportal/cricket_odds_latest.json", encoding="utf-8") as fh:
    payload = json.load(fh)

for match in payload["matches"]:
    if not match["has_odds"]:
        continue
    if not match["is_womens"]:       # drop this line for all cricket
        continue
    if not match["is_scheduled"]:    # pre-match only
        continue

    home, away = match["markets"][0]["outcomes"]
    market = {
        "home": home["best_odds"],
        "away": away["best_odds"],
        "home_avg": home["average_odds"],
        "away_avg": away["average_odds"],
        "home_book": home["best_bookmaker"],
        "away_book": away["best_bookmaker"],
        "bookmaker_count": match["markets"][0]["bookmaker_count"],
    }
    print(match["home_team"], "vs", match["away_team"], market)
```

Use `best_odds` if you need the best currently listed price (the relevant price
for a bet), or `average_odds` if you want a market-consensus input. The sample
shows the exact prices at scrape time; they move.

## Important limitations

1. **One market only from this feed:** the two-way **Home/Away** match-winner
   market. There is no draw outcome and no total-runs market in this listing
   feed. Test matches may have no odds (`has_odds: false`), for example.
2. **Not historical data:** it is the current listing for the selected date.
   `opening_best_odds` / `previous_best_odds` are current-match movement fields,
   not a full history archive.
3. **Region/bookmaker-set dependent:** Odds Portal's `bookiehash` is discovered
   at runtime. The bookmakers and prices available to the script depend on the
   requesting IP's provider set.
4. **Unofficial endpoints:** Odds Portal can change the responses. The script
   raises rather than silently returning bad odds. The password/salt for the
   response decoder are in the script and are from the current site JS.
5. **Do not interpret finished/abandoned matches as pre-match opportunities.**
   Always inspect `is_scheduled`, `is_live`, `is_finished`, `is_abandoned`.

## Current verification

On 2027-01-02 the live fetch returned **9 matches, 9 with odds**, including
**3 women's Super Smash matches**. All three women's matches were
finished/abandoned, so `--women-only --scheduled-only` correctly returned zero.
A future-date fetch for 2027-01-03 returned 5 scheduled matches. The script was
also checked against the rendered match page for the home/away ordering.
