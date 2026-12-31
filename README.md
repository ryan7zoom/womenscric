# Women's Cricket Predictor

Browser-first, zero-backend prediction app and causal research pipeline for **Women's International** and **franchise/domestic T20** cricket. Covers **8 competitions** with:

- **1st-Innings Totals Predictor** (with venue adjustments & optional Playing XI swaps)
- **Toss-Free Pre-Match Moneyline** (with live bookie-odds edge & Quarter-Kelly checker)
- **Over/Under Line & Edge Checker** (heavy-tailed Student-t, `df=5`, calibrated via causal Joint Ridge)
- **Daily Auto-Refresh** via GitHub Actions pulling official Cricsheet archives

> All probabilities and tables are precomputed into [`docs/data.json`](docs/data.json) so [`docs/index.html`](docs/index.html) runs instantaneously on GitHub Pages with no server required.

---

## Covered Competitions & Live Metrics

Metrics below reflect the exported walk-forward evaluations currently in [`docs/data.json`](docs/data.json) (generated `2026-12-31 10:04 UTC`).

| Competition | Clean Matches | 1st-Inn MAE | Moneyline Hit Rate | Moneyline LL (vs Elo-24) | Glicko-1 Blend | O/U `n` | Joint Ridge MAE | O/U Normal LL → Student-t (`df=5`) LL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **T20I (Top 10)** | `635` | `23.8` | `74.3%` | **`0.5421`** (vs `0.5504`) | `0.50` | `254` | `24.37` | `0.6248` → **`0.6144`** |
| **ODI (Top 10)** | `466` | `43.6` | `74.1%` | **`0.5063`** (vs `0.5295`) | `0.50` | `186` | `51.65` | `0.6267` → **`0.6158`** |
| **Super Smash (NZ)** | `170` | `19.4` | `64.0%` | **`0.6274`** (vs `0.6349`) | `0.00` | `68` | `18.89` | `0.6770` → **`0.6751`** |
| **WBBL (AUS)** | `507` | `21.9` | `56.1%` | **`0.6838`** (vs `0.7067`) | `0.00` | `203` | `22.91` | `0.6826` → **`0.6823`** |
| **WPL (IND)** | `88` | `24.9` | `52.1%` | **`0.6986`** (vs `0.7235`) | `0.00` | `35` | `24.81` | `0.7040` → `0.7074` |
| **The Hundred (ENG)** | `180` | `18.9` | `60.0%` | **`0.6758`** (vs `0.6878`) | `0.00` | `72` | `19.42` | `0.6716` → **`0.6687`** |
| **T20 Blast (ENG)** | `104` | `21.3` | `66.7%` | **`0.6678`** (vs `0.6793`) | `0.00` | `42` | `19.55` | `0.7035` → `0.7075` |
| **WCPL (WI)** | `30` | `17.0` | `70.0%` | **`0.6510`** (vs `0.6564`) | `0.00` | `10` | `15.95` | `0.6717` → **`0.6673`** |

*Note: The Hundred is displayed in native 100-ball runs (`100/120` scaling). Small-sample leagues (`WPL`, `T20 Blast`, `WCPL`) carry higher variance and should be treated cautiously.*

---

## Models Under the Hood

### 1. Pre-Match Moneyline (Toss-Free) — `src/wcm/modeling/moneyline.py`
Every competition uses a strictly causal, validated recipe:
- **ODI (`glicko_blend=0.50`)**: 50/50 blend of MOV-Elo and Glicko-1 uncertainty ratings (`glicko_mu`, `glicko_rd`), blended with 15% causal T20I Elo and a `+35` Elo home bonus (`0.5063` LL vs `0.5295` Elo-24 baseline).
- **T20I (`glicko_blend=0.50`)**: 50/50 blend of MOV-Elo and Glicko-1 uncertainty ratings, blended with 15% causal ODI Elo and a `+15` Elo home bonus (`0.5421` LL vs `0.5504` Elo-24 baseline).
- **Super Smash (NZ)**: Off-season reset (`0.80`) MOV-Elo + NRR + cross-league player-XI blend (`0.6274` LL vs `0.6349`).
- **WBBL / WPL / The Hundred / T20 Blast / WCPL**: Fast-decay team/NRR and cross-league player-XI blends tuned to high-turnover franchise squads.

### 2. 1st-Innings Totals — `scripts/build_web_data.py`
- **T20I**: `RPO + 365d Era Anchor + Collapse Damper + Past-Only Elo + shrunk venue adjustment`, pulled back toward recent 60-game average.
- **ODI**: `RPO + 365d Era Anchor + Two-Step Train-Wreck + 0.5x Elo/Bowling/Venue`, pulled back toward recent 60-game average.
- **Franchise / Domestic Leagues**: Time-decayed (`180d` half-life) shrunk additive batting, bowling, and venue residuals.
- **Optional Playing XI Swaps**: Cross-league shrunk ball-by-ball player ratings (`<20` balls stay neutral at `0.0`).

### 3. Over/Under Line & Edge Checker — `scripts/build_web_data.py` + `docs/index.html`
- **Residual calibration**: Causal 60/40 walk-forward **Joint time-decayed Ridge regression** (batting team + bowling team + venue solved simultaneously) estimates `σ` and `t_scale` for each competition.
- **Heavy-tailed pricing**: Uses an exact closed-form **Student-t (`df=5`) CDF** in the browser (matching `scipy.stats.t.cdf` to `~1e-16`) to better account for cricket's collapse tails.
- **Edge & sizing**: Enter a line and bookmaker decimal odds to see fair odds, 3% value odds, and Quarter-Kelly stake suggestions (flagged as value when edge ≥ `+2.0%`).

---

## Interactive Web App (`docs/index.html`)

Serve `/docs` via GitHub Pages (with `.nojekyll` already included) for a mobile-friendly, light/dark-mode Material-style interface featuring collapsible cards for:
- Tournament / format selector (all 8 competitions)
- Match setup (teams, optional venue, pitch note context, instant team swap)
- Pre-Match Moneyline & bookmaker edge checker
- Squad & Playing XI selector (optional live tweak)
- 1st-Innings projection & ±MAE range bar
- Over/Under Line & Edge Checker (Student-t `df=5`)
- Plain-English breakdown, Past Accuracy Check, Team Rankings, and Recent Clean Matches
- One-tap **Copy summary** export

---

## Automation (GitHub Actions)

- **`.github/workflows/refresh_data.yml`**: Runs daily (`03:15 UTC`), downloads all 8 Cricsheet women's JSON archives, verifies ZIP integrity, rebuilds `docs/data.json`, and commits only when data changes.
- **`.github/workflows/predict_match.yml`**: Manual mobile-friendly GitHub Actions predictor for T20I & ODI (with optional Telegram delivery via `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` secrets).
- **`.github/workflows/predict_league.yml`**: Manual predictor for franchise/domestic T20 leagues.
- **`.github/workflows/stage1_nightly_update.yml`** / **`stage2_prematch_run.yml`**: Staged nightly update and pre-match pipeline workflows.

---

## Local Development

### Install Dependencies & Run Tests
```bash
pip install -r requirements.txt
pytest -q
```

### Rebuild Web Data (`docs/data.json`)
```bash
PYTHONPATH=src python scripts/build_web_data.py
```

### Run CLI Predictors
```bash
# International (T20I / ODI)
python scripts/run_single_prediction.py \
  --format t20i \
  --batting-first "South Africa" \
  --bowling-first "India" \
  --venue "Willowmoore Park, Benoni" \
  --pitch-note balanced

# Franchise / Domestic league
python scripts/run_league_prediction.py --help
```

---

## Repository Layout

```text
config/            YAML config (settings, league weights, fielding tiers, pitch archetypes)
data/
  raw/             Verified Cricsheet JSON ZIP archives (8 competitions)
  processed/       Benchmark & experiment JSON outputs (incl. round3_deep_brainstorm.json)
  seeds/           Player metadata CSV (bowling styles, Wikipedia tags)
docs/
  index.html       Self-contained browser predictor app (GitHub Pages)
  data.json        Precomputed tables, squads, moneylines & O/U calibrations
experiments/       Walk-forward backtests & Round 1–3 research scripts
scripts/
  build_web_data.py          Rebuilds docs/data.json for all 8 competitions
  run_single_prediction.py   CLI predictor for T20I & ODI
  run_league_prediction.py   CLI predictor for franchise/domestic leagues
  scrape_players_wikipedia.py Player style metadata helper
src/wcm/           Core package (ingestion, features, modeling/moneyline, odds, calibration)
tests/             pytest unit & integration tests (28 tests)
```
