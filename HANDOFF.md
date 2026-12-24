# HANDOFF.md

Last updated: 2026-12-24

## Completed Modules

- **Repo & Config Scaffold**:
  - `config/settings.yaml` (paths, TTLs, out-of-sample holdouts, staking rules, weather multipliers, new-ground fallback)
  - `config/league_weights.yaml` (Cricsheet Women's T20 & ODI feeds with league weights 1.00 / 0.85 / 0.60, strictly partitioned by format)
  - `config/fielding_tiers.yaml` (Tier 1 = 0, Tier 2 = +3 T20 / +6 ODI, Tier 3 = +7 T20 / +14 ODI)
  - `config/pitch_archetypes.yaml` (clamped to `[0.92, 1.08]`)
  - `data/seeds/venues_geo.csv` (initial 20 international venues with lat/lon/elevation/timezone)
  - `data/seeds/players_meta.csv` (seed schema for handedness, bowling style, role)
- **Module 1 Core Code (`src/wcm/`)**:
  - `config.py` — YAML loader, fielding penalty lookup, pitch clamp helper
  - `cache.py` — Multi-tier cache (`permanent`, `medium`, `short`) + SQLite ETag/Last-Modified store (uses `contextlib.closing` for clean handle release)
  - `ingestion/cricsheet.py` — Conditional downloader (`If-None-Match` / `If-Modified-Since`) + ZIP-streaming match JSON parser separating 1st vs 2nd innings and T20 vs ODI
  - `enrichment/weather.py` — Open-Meteo client backed by `venues_geo.csv` + short-TTL cache, mapping Sunny/Dry, Overcast/Humid, Wet/Damp + night dew flag
  - `enrichment/crex.py` — Optional `api.goscorer.com` client (`curl_cffi` `chrome120`, defensive `data.get("data", {})`, non-fatal fallbacks on 401/403/timeout)
  - `odds.py` — Proportional two-way vig removal, flat & quarter-Kelly staking with edge gate and cap, CLV CSV logger
  - `providers/interfaces.py` — Protocol interfaces ONLY for future paid feeds (CricketData.org, Sportmonks, Roanuz, EntitySport, Opta/Hawk-Eye)
  - `output/publisher.py` — Private mobile-first static HTML/JSON generator + optional Telegram bot push
- **CI / Automation (`.github/workflows/`)**:
  - `stage1_nightly_update.yml` — Nightly cron + `actions/cache` + ETag/Last-Modified sync + Open-Meteo prefetch
  - `stage2_prematch_run.yml` — Manual `workflow_dispatch` (mobile-friendly) + private HTML/JSON artifact + optional Telegram push
- **Example**: `examples/run_module1_example.py`

## Cache Artifacts

- `data/processed/wcm_cache.sqlite` (generated on Stage 1 run; stores `http_cache_meta` ETag/Last-Modified rows)
- `data/cache/{permanent,medium_ttl,short_ttl}/` (created automatically by `MultiTierCache`)
- `data/raw/*.zip` (downloaded only when changed; cached via `actions/cache`)

## Test Status

- Passing: `7/7` (`tests/test_cache.py`, `tests/test_odds.py`, `tests/test_cricsheet_parser.py`, `tests/test_weather.py`)
- Failing: None

## Next Task (Module 2)

1. Run Stage 1 live download once against Cricsheet archives (or test fixture bundle) and join `people.csv` into `data/seeds/players_meta.csv`.
2. Build `src/wcm/features/aggregator.py` to compute & cache Parquet tables:
   - Recency-weighted batting strike rates, averages, Boundary%
   - Opponent-tier splits (top/similar/bottom), `#1-#5` vs `#6-#8` batting depth
   - Team/bowler extras (wides, no-balls, byes, leg-byes)
   - Phase scoring & wicket rates (0–5, 6–10, 11–15, 16–20 / ODI phases)
   - Opponent-adjusted venue par scores + new-ground shrinkage fallback (country/region → global format average) + 10–15% variance band inflation
   - Separate 2nd-innings chase averages for reference only
3. Build out-of-sample MAE validation harness holding back the most recent 120 T20I and 100 ODI matches.
4. Build Stage 2 post-toss CLI/engine (`< 2s` runtime) outputting 1st-innings mean, SD, O/U curve, 5/10/15-over lines, and fair decimal odds.
