# HANDOFF.md

Last updated: 2026-12-24

## Completed Modules

- **Repo & Config Scaffold**:
  - `config/settings.yaml`, `config/league_weights.yaml` (`ecb_w_odc` → `wod_female_json.zip`), `config/fielding_tiers.yaml`, `config/pitch_archetypes.yaml`
  - `data/seeds/venues_geo.csv` (20 international venues)
  - `data/seeds/players_meta.csv` — Mapped with real Cricsheet `identifier`, `key_cricinfo`, abbreviated `player_name` (`AJ Healy`, `EA Perry`, `ML Schutt`, `S Ecclestone`, `NR Sciver`, `S Mandhana`, `H Kaur`, `M Kapp`), and `full_name` while preserving manual `batting_hand`/`bowling_style`/`primary_role`.
- **Module 1–3**:
  - `config.py`, `cache.py`, `ingestion/cricsheet.py`, `ingestion/cricsheet_live.py`, `enrichment/weather.py`, `enrichment/crex.py`, `odds.py`, `providers/interfaces.py`, `features/venue_fallback.py`, `features/aggregator.py`, `modeling/backtest.py`, `modeling/calibrate.py`, `modeling/predict.py`, `output/publisher.py`.
- **Module 4 Top-10 Scoping, Player ID Mapping & Tuning**:
  - `src/wcm/features/team_scope.py` — Configurable top-10 team filter/weight (`TeamScopeConfig`), `is_associate_nation`, `match_scope_weight`, `filter_innings_by_scope`, non-destructive `enrich_players_meta_from_people` (matching `identifier` / `key_cricinfo` / abbreviated `name` / `full_name`), and `build_top_team_unmatched_queue`.
  - `modeling/backtest.py` & `modeling/calibrate.py` — Added `top_teams_only` option and `--top-teams-only` CLI flag (writes `data/processed/calibration_report_top10.json` without touching `calibration_report.json` or any YAML config).
  - `modeling/predict.py` — Added explicit opt-in `apply_calibration_bias` / `--apply-calibration-bias` flag reading `recommended_bias_offset` from `data/processed/calibration_report.json`.
  - `README.md` & `.github/workflows/stage1_nightly_update.yml` — Added private GitHub remote push / `GOSCORER_*` / `TELEGRAM_*` secret setup instructions and wired Stage 1 workflow to `cricsheet_live --write-people-back`.

## Real-Data Calibration Comparison (Global vs Top-10 Only)

*(No YAML config files were auto-mutated.)*

| Scope | Format | Holdout | Train | Leakage Audit | Model MAE | Naive MAE | Beat Naive By | RMSE | Mean Bias | Over Rate | 1σ Coverage |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Global | **T20I** | `120/120` | `3,099` | PASS | `34.702` | `35.040` | `0.338` | `43.672` | `-3.288` | `55.8%` | `65.0%` |
| **Top-10** | **T20I** | `120/120` | `573` | PASS (`2024-12-17 <= 2024-12-19`) | **`30.738`** | `36.423` | **`5.685`** | `38.688` | `-16.551` | `69.2%` | `62.5%` |
| Global | **ODI** | `100/100` | `848` | PASS | `49.931` | `49.940` | `0.009` | `64.652` | `+1.471` | `51.0%` | `73.0%` |
| **Top-10** | **ODI** | `100/100` | `450` | PASS (`2025-04-11 <= 2025-04-13`) | **`59.159`** | `64.500` | **`5.341`** | `72.227` | `-28.857` | `73.0%` | `64.0%` |

**Key quantitative insight**: Both top-10 backtests beat the naive baseline by **~5.3–5.7 runs**, and show strong **negative bias** (`-16.6` T20I, `-28.9` ODI) because unweighted historical training data mixes lower-scoring older eras (2003–2018) with modern 2024–2026 scoring inflation. Adding recency decay to `_build_training_lookup` in `backtest.py`/`calibrate.py` is the next highest-leverage MAE win.

## Test Status

- Passing: `21/21` (`test_team_scope.py` added; all Module 1–4 tests passing)
- Failing: None

## Next Task

1. Add exponential recency weighting (e.g., 365–540 day half-life) into `_build_training_lookup` in `backtest.py`/`calibrate.py` and re-measure Top-10 bias/MAE.
2. Push this repo to your private GitHub remote, add optional `GOSCORER_*` and `TELEGRAM_*` secrets, and trigger the first `stage1_nightly_update.yml` run.
3. Expand `data/seeds/players_meta.csv` incrementally using `build_top_team_unmatched_queue`.
