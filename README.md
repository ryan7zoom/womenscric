# Women's Cricket 1st-Innings Model

Lightweight, cached 1st-innings totals predictor for the top-10 Women's International teams (T20I and ODI kept strictly separate).

- **T20I locked model**: `RPO + 365d Era + Collapse Damper + Past-Only Elo` (`23.80` MAE on last 120 clean matches)
- **ODI locked model**: `RPO + 365d Era + Two-Step + 0.5x Elo/Bowling/Venue` (`43.57` MAE on last 100 clean matches)

## Run from Your Phone in 10 Seconds

1. Open the **GitHub** mobile app and go to this private repository.
2. Tap **Actions** → **Predict Match (Manual)** → **Run workflow**.
3. Pick from the dropdowns:
   - `format`: `t20i` or `odi`
   - `batting_first`: team batting 1st
   - `bowling_first`: team bowling 1st
   - `pitch_note`: `balanced`, `slow`, or `flat` *(context label only)*
   - `venue`: *(optional — leave blank if unknown or new; falls back cleanly to 365d era average)*
   - `date`: *(optional — leave blank for today's UTC date)*
4. Tap **Run workflow** and open the run summary to read the clean table.

## Optional Telegram Notifications

If you want each prediction sent directly to your phone via Telegram:

1. In GitHub, open **Settings → Secrets and variables → Actions → New repository secret**.
2. Add both secrets:
   - `TELEGRAM_BOT_TOKEN`
   - `TELEGRAM_CHAT_ID`

If these secrets are not set, the workflow skips Telegram silently and still prints the full summary in GitHub Actions.

## Automatic Data Refresh

`.github/workflows/refresh_data.yml` checks Cricsheet every 2 days, verifies ZIP integrity, and commits updated archives only when new matches are available. Model logic and weights are never modified automatically.

## Run Locally

```bash
python scripts/run_single_prediction.py \
  --format t20i \
  --batting-first "South Africa" \
  --bowling-first "India" \
  --venue "Willowmoore Park, Benoni" \
  --pitch-note balanced
```
