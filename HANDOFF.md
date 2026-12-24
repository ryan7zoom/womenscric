# HANDOFF.md

Last updated: 2026-12-24

## Completed Modules

- **Repo & Config Scaffold**:
  - `config/settings.yaml`, `config/league_weights.yaml` (updated `ecb_w_odc` URL to `wod_female_json.zip`), `config/fielding_tiers.yaml`, `config/pitch_archetypes.yaml`
  - `data/seeds/venues_geo.csv` (20 international venues) and `data/seeds/players_meta.csv`
- **Module 1 Core Code (`src/wcm/`)**:
  - `config.py`, `cache.py` (multi-tier cache + SQLite ETag/Last-Modified store), `ingestion/cricsheet.py`
  - `enrichment/weather.py` (Open-Meteo + short-TTL cache + dew flag), `enrichment/crex.py` (optional non-fatal Crex client)
  - `odds.py` (vig removal, flat/quarter-Kelly staking, CLV log), `providers/interfaces.py` (paid-feed protocols only)
- **Module 2 Feature, Validation & Stage 2 Engine (`src/wcm/`)**:
  - `features/venue_fallback.py`, `features/aggregator.py`, `modeling/backtest.py`, `modeling/predict.py`, `output/publisher.py`
- **Module 3 Live Ingestion, Calibration & Hardening (`src/wcm/`)**:
  - `ingestion/cricsheet_live.py` — Incremental ETag/Last-Modified downloader, `people.csv` permanent cache, non-destructive `players_meta.csv` join, unmatched active-player audit.
  - `modeling/calibrate.py` — Added CLI (`python -m wcm.modeling.calibrate`), zero-leakage chronological audit, Over/Under calibration, and non-mutating recommendations saved to `data/processed/calibration_report.json`.
  - **Stage 2 Confidence Flags (`predict.py` & `publisher.py`)**: `confidence_level` (`high`/`medium`/`low`) and `confidence_flags` (`venue_fallback`, `missing_players_meta`, `crex_fallback`).
- **CI / Automation (`.github/workflows/`)**:
  - `stage1_nightly_update.yml`, `stage2_prematch_run.yml`

## First Real-Data Sync & Cache Artifacts (2026-12-24)

- **Feeds synced**: `8/8` (`7` cached `304`, `1` newly downloaded `wod_female_json.zip`).
- **Innings parsed**: `6,396` T20 innings, `1,874` ODI innings.
- **Parquet caches populated**:
  - `data/processed/t20/` (7 Snappy Parquet tables + `global_summary.json`)
  - `data/processed/odi/` (7 Snappy Parquet tables + `global_summary.json`)
- **People registry**: `data/cache/permanent/people.csv` (`18,733` players).
- **Unmatched active players**: `3,146` (`existing_meta_count=8`, `matched_count=0` because seed rows use full names like `"Alyssa Healy"` while Cricsheet uses abbreviated names like `"AJ Healy"`).

## Real-Data Calibration Baseline (`data/processed/calibration_report.json`)

*(No YAML config files were auto-mutated.)*

| Format | Holdout | Train Matches | Leakage Audit | Model MAE | Naive MAE | RMSE | Mean Bias | Over Hit Rate | 1-Sigma Coverage | Suggested (Not Applied) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **T20I** | `120 / 120` | `3,099` | PASS (`2026-09-25 <= 2026-10-03`, `0` overlap) | `34.702` | `35.040` | `43.672` | `-3.288` | `55.8%` | `65.0%` | `bias_offset=+3.29`, `sd_scale=1.00x`, `prior=6.0` |
| **ODI** | `100 / 100` | `848` | PASS (`2026-04-20 <= 2026-04-22`, `0` overlap) | `49.931` | `49.940` | `64.652` | `+1.471` | `51.0%` | `73.0%` | `bias_offset=-1.47`, `sd_scale=1.00x`, `prior=6.0` |

## Stage 2 Real-Data Smoke Test

- Command: `Australia vs England` T20I @ `North Sydney Oval` (`--day-night --line 152.5 --over-odds 1.91 --under-odds 1.91 --publish`)
- Runtime: **`215.51 ms`** (well under 2s target)
- Output: **`126.5 ± 42.4`** (`Wet/Damp 0.92x`, `venue_fallback` 61% venue / 39% country, `confidence_level=low`, flags: `venue_fallback`, `missing_players_meta`)
- Artifacts written: `dist/index.html`, `dist/latest.json`

## Test Status

- Passing: `17/17`
- Failing: None

## Next Task (Module 4 — Sharpening MAE for Top 8–10 Teams)

1. Update `data/seeds/players_meta.csv` to use Cricsheet abbreviated player names (`AJ Healy`, `BL Mooney`, `EA Perry`, `S Ecclestone`, etc.) for top-10 squads so `join_people_to_players_meta` matches `people.csv`.
2. Add top-10 national team filtering/weighting option and explicit opponent-strength regression in `backtest.py` / `calibrate.py` / `predict.py` to cut T20I & ODI MAE meaningfully below global baseline (currently pooled with all associate nations, causing wide SD of ~42 runs in T20).
3. Review whether `t20` / `odi` global mean bias (`-3.29` / `+1.47`) improves after top-10 filtering before touching any YAML config multipliers.
