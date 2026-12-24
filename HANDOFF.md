# HANDOFF.md

Last updated: 2026-12-24

## Completed Modules

- **Repo & Config Scaffold**:
  - `config/settings.yaml`, `config/league_weights.yaml`, `config/fielding_tiers.yaml`, `config/pitch_archetypes.yaml`
  - `data/seeds/venues_geo.csv` (20 international venues) and `data/seeds/players_meta.csv`
- **Module 1 Core Code (`src/wcm/`)**:
  - `config.py`, `cache.py` (multi-tier cache + SQLite ETag/Last-Modified store), `ingestion/cricsheet.py`
  - `enrichment/weather.py` (Open-Meteo + short-TTL cache + dew flag), `enrichment/crex.py` (optional non-fatal Crex client)
  - `odds.py` (vig removal, flat/quarter-Kelly staking, CLV log), `providers/interfaces.py` (paid-feed protocols only)
- **Module 2 Feature, Validation & Stage 2 Engine (`src/wcm/`)**:
  - `features/venue_fallback.py` — Hierarchical new-ground fallback (Venue → Country → Region → Global format average) with shrinkage blend and `1.10x–1.15x` variance-band inflation read from `settings.yaml`.
  - `features/aggregator.py` — Recency-weighted & league-weighted feature aggregator saving compressed Parquet tables strictly partitioned by format (`data/processed/t20/` vs `data/processed/odi/`): player batting/bowling ratings + opponent-tier splits (`top`/`similar`/`bottom`), `#1-#5` vs `#6-#8` batting depth, team & bowler extras, phase scoring/wicket rates (`T20: 1-6, 7-15, 16-20`; `ODI: 1-10, 11-40, 41-50`), and opponent-adjusted venue profiles with separate 2nd-innings reference average.
  - `modeling/backtest.py` — Chronological out-of-sample MAE validation holding back the most recent 120 T20I and 100 ODI matches with zero leakage; saves plain-English report to `data/processed/backtest_report.json`.
  - `modeling/predict.py` — `< 2s` Stage 2 post-toss CLI & engine combining cached baselines, fielding penalty, Open-Meteo weather + dew flag, clamped pitch override (`[0.92, 1.08]`), dead-rubber flag, O/U probability curve, 5/10/15-over phase lines, vig-removed fair decimal odds, and flat/quarter-Kelly staking.
  - `output/publisher.py` — Updated mobile-first HTML/JSON dashboard rendering O/U fair odds, vig-removed market check, stake signal, notes/warnings, and runtime.
- **CI / Automation (`.github/workflows/`)**:
  - `stage1_nightly_update.yml` — Nightly ETag/Last-Modified Cricsheet sync + Open-Meteo prefetch
  - `stage2_prematch_run.yml` — Wired directly to `wcm.modeling.predict.predict_innings1` + private `dist/` artifact + optional Telegram push

## Cache Artifacts

- `data/processed/wcm_cache.sqlite` — SQLite ETag/Last-Modified metadata
- `data/processed/{t20,odi}/*.parquet` + `global_summary.json` — Compressed Snappy Parquet feature caches
- `data/processed/backtest_report.json` — Out-of-sample MAE validation report
- `data/cache/{permanent,medium_ttl,short_ttl}/` — Multi-tier JSON cache
- `dist/{index.html,latest.json}` — Private mobile-first output card (gitignored)

## Test Status

- Passing: `13/13` (`test_cache.py`, `test_odds.py`, `test_cricsheet_parser.py`, `test_weather.py`, `test_venue_fallback.py`, `test_aggregator.py`, `test_backtest.py`, `test_predict.py`)
- Failing: None

## Next Task (Module 3 / Live Data Calibration)

1. Run Stage 1 live download against Cricsheet ZIP archives (`t20s_female_json.zip`, `odis_female_json.zip`, WBBL, WPL, Hundred, CEC, RHFT, ECB WODC) to populate `data/processed/{t20,odi}/*.parquet`.
2. Join Cricsheet `people.csv` into `data/seeds/players_meta.csv` for handedness/role/bowling-style enrichment.
3. Run `run_and_save_backtest_report` on real holdouts (120 T20I / 100 ODI) to inspect baseline MAE before tuning coefficients.
4. Optionally add a Stage 1 step that rebuilds Parquet caches automatically whenever any archive returns `updated=True`.
