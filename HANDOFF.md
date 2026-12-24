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
  - `features/aggregator.py` — Recency-weighted & league-weighted feature aggregator saving compressed Parquet tables strictly partitioned by format (`data/processed/t20/` vs `data/processed/odi/`).
  - `modeling/backtest.py` — Chronological out-of-sample MAE validation holding back the most recent 120 T20I and 100 ODI matches (`data/processed/backtest_report.json`).
  - `modeling/predict.py` — `< 2s` Stage 2 post-toss CLI & engine.
- **Module 3 Live Ingestion, Calibration & Hardening (`src/wcm/`)**:
  - `ingestion/cricsheet_live.py` — Incremental ETag/Last-Modified downloader for all T20 & ODI Cricsheet ZIP feeds, permanent cache download of `people.csv`, non-destructive join into `data/seeds/players_meta.csv` (never overwrites manual `batting_hand`/`bowling_style`/`primary_role`), unmatched active-player audit, and CLI entry point (`--dry-run`, `--formats`, `--limit-per-feed`, `--write-people-back`).
  - `modeling/calibrate.py` — Zero-leakage chronological audit (`max(train_date) <= min(test_date)` and disjoint `match_id`s), Over/Under calibration (`over_hit_rate` vs `50%`, `one_sigma_coverage` vs `68.3%`), and non-mutating tuning recommendations saved to `data/processed/calibration_report.json`.
  - **Stage 2 Confidence Flags (`predict.py` & `publisher.py`)**:
    - `confidence_level`: `high` (0 flags), `medium` (1 flag), `low` (2+ flags)
    - `confidence_flags`:
      - `venue_fallback` — venue shrinkage weight `< 0.70`
      - `missing_players_meta` — confirmed XI player missing from `players_meta.csv` or lacking hand/style tags (`missing_players_meta` list included)
      - `crex_fallback` — optional Crex enrichment fell back due to 401/403/timeout (`--crex-fallback` CLI flag / `crex_fallback_used=True`)
    - Mobile-friendly badge & flag pills rendered cleanly in `dist/index.html` and `dist/latest.json`.
- **CI / Automation (`.github/workflows/`)**:
  - `stage1_nightly_update.yml` — Nightly ETag/Last-Modified Cricsheet sync + Open-Meteo prefetch
  - `stage2_prematch_run.yml` — Wired directly to `wcm.modeling.predict.predict_innings1` + private `dist/` artifact + optional Telegram push

## Cache Artifacts

- `data/processed/wcm_cache.sqlite` — SQLite ETag/Last-Modified metadata
- `data/cache/permanent/people.csv` — Cached Cricsheet player ID register
- `data/processed/{t20,odi}/*.parquet` + `global_summary.json` — Compressed Snappy Parquet feature caches
- `data/processed/backtest_report.json` — Out-of-sample MAE validation report
- `data/processed/calibration_report.json` — Leakage audit & non-mutating calibration recommendations
- `dist/{index.html,latest.json}` — Compact private mobile-first output card (gitignored)

## Test Status

- Passing: `17/17` (`test_cache.py`, `test_odds.py`, `test_cricsheet_parser.py`, `test_weather.py`, `test_venue_fallback.py`, `test_aggregator.py`, `test_backtest.py`, `test_predict.py`, `test_cricsheet_live.py`, `test_calibrate.py`)
- Failing: None

## Next Task

1. Run live Cricsheet sync (`python -m wcm.ingestion.cricsheet_live --write-people-back`) on a networked run (or via GitHub Actions `stage1_nightly_update.yml`) to populate `data/raw/*.zip`, `people.csv`, and `data/processed/{t20,odi}/*.parquet`.
2. Run `calibrate.run_and_save_calibration_report` on the real holdouts (120 T20I / 100 ODI) and review `data/processed/calibration_report.json` before manually adjusting any config values.
3. Fill missing active player handedness/bowling-style rows reported in `unmatched_active_players` into `data/seeds/players_meta.csv`.
