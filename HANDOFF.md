# HANDOFF.md

Last updated: 2026-12-24

## Completed Modules

- **Repo & Config Scaffold**:
  - `config/settings.yaml`, `config/league_weights.yaml` (`ecb_w_odc` → `wod_female_json.zip`), `config/fielding_tiers.yaml`, `config/pitch_archetypes.yaml`
  - `data/seeds/venues_geo.csv` (20 international venues)
  - `data/seeds/players_meta.csv` (8 top-10 anchors mapped with Cricsheet `identifier`, `key_cricinfo`, abbreviated `player_name`, and `full_name`; manual tags preserved)
- **Module 1–4**:
  - `config.py`, `cache.py`, `ingestion/cricsheet.py`, `ingestion/cricsheet_live.py`, `enrichment/weather.py`, `enrichment/crex.py`, `odds.py`, `providers/interfaces.py`, `features/venue_fallback.py`, `features/aggregator.py`, `features/team_scope.py`, `modeling/backtest.py`, `modeling/calibrate.py`, `modeling/predict.py`, `output/publisher.py`.
- **Module 5 Recency Decay, Squad Metadata Queue & Release Prep**:
  - `src/wcm/modeling/backtest.py` & `src/wcm/modeling/calibrate.py` — Added configurable exponential recency decay (`recency_half_life_days`, default helper `450.0`) anchored strictly at `max(train_date)` (zero post-cutoff leakage). Passing `--recency-half-life-days` records `baseline_unweighted` side-by-side inside `data/processed/calibration_report_top10.json` without mutating any YAML configs.
  - `src/wcm/features/team_scope.py` — Added `seed_unmatched_player_stubs` helper to safely append blank stub rows from `people.csv` without overwriting manual `batting_hand`/`bowling_style`/`primary_role` tags.
  - `.github/workflows/stage2_prematch_run.yml` — Added `top_teams_only` and opt-in `apply_calibration_bias` workflow_dispatch inputs.
  - `README.md` — Added **GitHub Push & Workflow Verification Checklist** with exact `git remote add`, `push`, `gh secret set`, and `gh workflow run` commands.

## Top-10 Recency Decay Calibration (`data/processed/calibration_report_top10.json`)

*(No YAML config files were auto-mutated.)*

| Format | Decay | Holdout | Leakage | Model MAE | Naive MAE | RMSE | Mean Bias | Over Rate | 1σ Coverage |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **T20I** | Unweighted | `120/120` | PASS | `30.738` | `36.423` | `38.688` | `-16.551` | `69.2%` | `62.5%` |
| **T20I** | **450d half-life** | `120/120` | PASS | **`29.611`** | `34.439` | **`37.578`** | **`-13.473`** | `70.8%` | **`65.0%`** |
| **ODI** | Unweighted | `100/100` | PASS | `59.159` | `64.500` | `72.227` | `-28.857` | `73.0%` | `64.0%` |
| **ODI** | **450d half-life** | `100/100` | PASS | **`52.895`** | `63.337` | **`66.711`** | **`-20.988`** | `73.0%` | `76.0%` |

## Top-20 Unmatched Top-10 Squad Queue (by appearances)

`HC Knight` (236), `AC Jayangani` (231), `DN Wyatt` (226), `L Wolvaardt` (220), `S Luus` (220), `SW Bates` (219), `BL Mooney` (207), `HK Matthews` (204), `DB Sharma` (199), `SFM Devine` (198), `AE Jones` (195), `TT Beaumont` (193), `Nigar Sultana` (184), `GH Lewis` (180), `ML Green` (177), `JI Rodrigues` (177), `SA Campbelle` (177), `SR Taylor` (175), `CL Tryon` (172), `Nida Dar` (168).

## Test Status

- Passing: `24/24` (`test_recency_decay.py` added; all Module 1–5 tests passing)
- Failing: None

## Next Task

1. Push repo to your private GitHub remote, add optional `GOSCORER_*` and `TELEGRAM_*` secrets, and verify the first `stage1_nightly_update.yml` and `stage2_prematch_run.yml` runs.
2. Seed and manually tag the top-20 unmatched top-10 squad players using `seed_unmatched_player_stubs`.
3. Optionally test shorter half-lives (e.g., `270–365` days) in `calibrate.py` to further reduce the remaining negative scoring-era bias (`-13.5` T20I / `-21.0` ODI).
