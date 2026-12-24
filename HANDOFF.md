# HANDOFF.md

Last updated: 2026-12-24

## Completed Modules

- **Repo & Config Scaffold**:
  - `config/settings.yaml`, `config/league_weights.yaml` (`ecb_w_odc` → `wod_female_json.zip`), `config/fielding_tiers.yaml`, `config/pitch_archetypes.yaml`
  - `data/seeds/venues_geo.csv` (20 international venues)
  - `data/seeds/players_meta.csv` — `28` total rows: `8` fully tagged top-10 anchor rows (manual `batting_hand`/`bowling_style`/`primary_role` untouched) + `20` newly seeded stub rows with Cricsheet `identifier` and `key_cricinfo` ready for manual tagging.
- **Module 1–5**:
  - `config.py`, `cache.py`, `ingestion/cricsheet.py`, `ingestion/cricsheet_live.py`, `enrichment/weather.py`, `enrichment/crex.py`, `odds.py`, `providers/interfaces.py`, `features/venue_fallback.py`, `features/aggregator.py`, `features/team_scope.py` (with `seed_unmatched_player_stubs`), `modeling/backtest.py` & `modeling/calibrate.py` (recency decay + leakage audit), `modeling/predict.py`, `output/publisher.py`.
- **Module 6 Half-Life Sweep & Top-20 Player Stubs**:
  - Swept `recency_half_life_days` across `[180, 270, 365, 450]` for both Top-10 T20I (`120` holdout) and Top-10 ODI (`100` holdout) with **zero post-cutoff leakage**.
  - Recorded full sweep and winning settings inside `data/processed/calibration_report_top10.json` (**no YAML config files auto-mutated**).
  - Appended top-20 highest-appearance unmatched top-10 squad player stubs into `data/seeds/players_meta.csv` (`existing_before=8`, `stubs_added=20`, `total_after=28`).

## Half-Life Sweep Results (`data/processed/calibration_report_top10.json`)

*(Top-10 vs Top-10, zero leakage verified on all runs, no YAML configs mutated.)*

### Women's T20I (`120` holdout, `573` train)

| Half-Life | Leakage | Model MAE | Naive MAE | RMSE | Mean Bias | Over Rate | 1σ Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **180d (Winner)** | PASS | **`28.934`** | `33.603` | **`36.947`** | **`-10.800`** | **`65.8%`** | `60.8%` |
| 270d | PASS | `29.207` | `33.987` | `37.184` | `-12.179` | `67.5%` | `62.5%` |
| 365d | PASS | `29.432` | `34.266` | `37.428` | `-13.026` | `68.3%` | `63.3%` |
| 450d | PASS | `29.611` | `34.439` | `37.578` | `-13.473` | `70.8%` | `65.0%` |

### Women's ODI (`100` holdout, `450` train)

| Half-Life | Leakage | Model MAE | Naive MAE | RMSE | Mean Bias | Over Rate | 1σ Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **180d (Winner)** | PASS | **`51.746`** | `62.343` | `66.801` | **`-15.357`** | **`63.0%`** | `77.0%` |
| 270d | PASS | `51.969` | `62.804` | **`66.414`** | `-18.022` | `70.0%` | `77.0%` |
| 365d | PASS | `52.443` | `63.134` | `66.509` | `-19.828` | `72.0%` | `77.0%` |
| 450d | PASS | `52.895` | `63.337` | `66.711` | `-20.988` | `73.0%` | `76.0%` |

## Seeded Top-20 Unmatched Player Stubs (`data/seeds/players_meta.csv`)

`HC Knight`, `AC Jayangani`, `DN Wyatt`, `L Wolvaardt`, `SW Bates`, `S Luus`, `BL Mooney`, `HK Matthews`, `SFM Devine`, `DB Sharma`, `AE Jones`, `TT Beaumont`, `Nigar Sultana`, `GH Lewis`, `ML Green`, `JI Rodrigues`, `SA Campbelle`, `SR Taylor`, `CL Tryon`, `Nida Dar`.

*(Cricsheet `identifier` and `key_cricinfo` populated; `batting_hand`, `bowling_style`, and `primary_role` left blank for manual tagging.)*

## Test Status

- Passing: `24/24`
- Failing: None

## Next Steps

1. Push repo to your private GitHub remote (`README.md` checklist), add optional `GOSCORER_*` and `TELEGRAM_*` secrets, and verify the first `stage1_nightly_update.yml` & `stage2_prematch_run.yml` runs.
2. Fill in `batting_hand`, `bowling_style`, and `primary_role` for the 20 seeded stubs in `data/seeds/players_meta.csv`.
