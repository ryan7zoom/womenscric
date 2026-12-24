"""Isolated upcoming T20I check (zero dummy-row contamination) + hot-vs-quiet 2026 comparison.

T20I and ODI are kept strictly separate. 2nd-innings chase dynamics are excluded.
DOES NOT push to GitHub, modify production YAML configs, modify `src/wcm/modeling/predict.py`,
or write to any CSV logs.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from experiments.check_overs_and_t20i_rate import _rpo_and_overs_detail  # noqa: E402
from experiments.fix_intercept_era_backtest import _apply_causal_era_anchor  # noqa: E402
from experiments.odi_rate_twostep_and_sa_check import _dummy_t20  # noqa: E402
from experiments.odi_t20i_regime_tests import _compute_causal_team_rates  # noqa: E402
from experiments.rigorous_benchmark import (  # noqa: E402
    _fit_predict_lookup,
    _load_all_feeds,
    _parse_date,
    _recency_weights,
)
from wcm.config import load_config  # noqa: E402
from wcm.enrichment.weather import load_venues_geo  # noqa: E402
from wcm.features.team_scope import TeamScopeConfig  # noqa: E402
from wcm.features.venue_fallback import FallbackConfig  # noqa: E402


OUT_PATH = ROOT_DIR / "data" / "processed" / "isolated_upcoming_t20i_check.json"


def main() -> None:
    cfg = load_config()
    scope = TeamScopeConfig.from_config(cfg)
    venues_geo = load_venues_geo(cfg.resolve_path("venues_geo_csv"))
    fb_cfg = FallbackConfig.from_settings(cfg.settings)
    all_rows, _ = _load_all_feeds(cfg, scope)

    t20_pool = sorted(
        [
            r for r in all_rows
            if r.match_format == "t20" and r.is_clean_full and (
                (r.is_international and r.is_top10_pair) or r.source_id in ("wbbl", "wpl", "w_hundred")
            )
        ],
        key=lambda x: (x.match_date, x.match_id),
    )
    t20_intl = [r for r in t20_pool if r.is_international and r.is_top10_pair]
    t20_test = t20_intl[-120:]
    t20_ids = {r.match_id for r in t20_test}
    t20_cut = min(r.match_date for r in t20_test)
    t20_cut_dt = _parse_date(t20_cut) or datetime(2024, 10, 17)
    t20_train_pool = [r for r in t20_pool if r.match_date < t20_cut and r.match_id not in t20_ids]
    t20_train_intl = [r for r in t20_intl if r.match_date < t20_cut and r.match_id not in t20_ids]

    # Build locked 24.44 winner predictions on the 120 holdout games
    t20_rpo_raw, _, _ = _rpo_and_overs_detail(t20_train_intl, t20_test, "t20")
    t20_rpo_ref_m = float(np.mean(_rpo_and_overs_detail(t20_train_intl, t20_train_intl[-40:], "t20")[0]))
    t20_rpo_era, _ = _apply_causal_era_anchor(t20_train_intl, t20_test, t20_rpo_raw, t20_rpo_ref_m, "t20", bias_window=30, shrink=0.70)
    t20_col_diff, _, _ = _compute_causal_team_rates(t20_train_intl, t20_test, "t20")
    t20_win_preds = t20_rpo_era + np.clip(-65.0 * np.maximum(t20_col_diff, 0.0), -10.0, 0.0)
    win_map = {r.match_id: float(p) for r, p in zip(t20_test, t20_win_preds)}

    # Build earlier Era-Only lookup predictions (158.9-162.7 range) on the same 120 holdout games
    t20_w = _recency_weights(t20_train_pool, t20_cut_dt, 180.0) * np.array([1.0 if r.is_international else 0.50 for r in t20_train_pool])
    t20_base, _, t20_pool_mean = _fit_predict_lookup(t20_train_pool, t20_w, t20_test, "t20", venues_geo, fb_cfg)
    t20_era_only, _ = _apply_causal_era_anchor(t20_train_intl, t20_test, t20_base, t20_pool_mean, "t20", bias_window=30, shrink=0.70)
    era_map = {r.match_id: float(p) for r, p in zip(t20_test, t20_era_only)}

    # ---------- 1. Isolated Upcoming T20I Check (one match at a time against historical data only) ----------
    upcoming_fixtures = [
        ("2026-12-26", "Willowmoore Park, Benoni", "South Africa", "India"),
        ("2026-12-29", "Senwes Park, Potchefstroom", "South Africa", "India"),
        ("2026-12-30", "Senwes Park, Potchefstroom", "South Africa", "India"),
    ]
    last_dt = datetime(2026, 12, 24)
    recent_365 = [r.norm_total_runs for r in t20_intl if (_parse_date(r.match_date) or last_dt) >= last_dt - timedelta(days=365)]
    era_avg_365 = float(np.mean(recent_365))
    last30_resids = [float(r.norm_total_runs - p) for r, p in zip(t20_test[-30:], t20_rpo_era[-30:])]
    bias_offset = max(-12.0, min(18.0, 0.70 * float(np.mean(last30_resids))))
    up_rpo_ref_m = float(np.mean(_rpo_and_overs_detail(t20_intl, t20_intl[-40:], "t20")[0]))

    isolated_rows = []
    print("=== 1. ISOLATED UPCOMING T20I CHECK (NO DUMMY-ROW CONTAMINATION) ===")
    print(f"  {'Date':<10} | {'Venue':<26} | {'Batting 1st':<12} | {'Isolated Guess':>14} | {'365d Era Avg':>12}")
    print("  " + "-" * 86)
    for dt_s, ven, bat, bowl in upcoming_fixtures:
        single = _dummy_t20(dt_s, ven, bat, bowl)
        # Score strictly ONE row at a time against unmodified historical `t20_intl`
        rp_arr, _, _ = _rpo_and_overs_detail(t20_intl, [single], "t20")
        cd_arr, _, _ = _compute_causal_team_rates(t20_intl, [single], "t20")
        damper = float(np.clip(-65.0 * max(float(cd_arr[0]), 0.0), -10.0, 0.0))
        guess = era_avg_365 + (float(rp_arr[0]) - up_rpo_ref_m) + bias_offset + damper
        isolated_rows.append({
            "date": dt_s,
            "venue": ven,
            "batting_team": bat,
            "bowling_team": bowl,
            "isolated_guess": round(guess, 1),
            "era_avg_365d": round(era_avg_365, 1),
            "bias_offset": round(bias_offset, 1),
            "collapse_damper": round(damper, 1),
        })
        print(f"  {dt_s:<10} | {ven:<26} | {bat:<12} | {guess:14.1f} | {era_avg_365:12.1f}")

    # ---------- 2. Hot-vs-Quiet T20I Check (6 completed 2026 IND vs SA T20Is) ----------
    ind_sa_t20_2026 = sorted(
        [
            r for r in t20_test
            if "2026-01-01" <= r.match_date < "2026-12-26"
            and {r.batting_team, r.bowling_team} == {"India", "South Africa"}
        ],
        key=lambda x: (x.match_date, x.match_id),
    )
    print("\n=== 2. HOT-vs-QUIET T20I CHECK (6 COMPLETED 2026 IND vs SA MATCHES) ===")
    print(f"  {'Date':<10} | {'Actual':>6} | {'Era-Only':>8} | {'Err(E)':>7} | {'RPO Win':>8} | {'Err(W)':>7}")
    print("  " + "-" * 60)
    comp_rows = []
    era_errs, win_errs = [], []
    for r in ind_sa_t20_2026:
        act = int(round(r.norm_total_runs))
        eg = era_map[r.match_id]
        wg = win_map[r.match_id]
        ee = act - eg
        we = act - wg
        era_errs.append(ee)
        win_errs.append(we)
        comp_rows.append({
            "date": r.match_date,
            "batting_team": r.batting_team,
            "actual": act,
            "era_only_guess": round(eg, 1),
            "era_only_err": round(ee, 1),
            "rpo_winner_guess": round(wg, 1),
            "rpo_winner_err": round(we, 1),
        })
        print(f"  {r.match_date:<10} | {act:6d} | {eg:8.1f} | {ee:+7.1f} | {wg:8.1f} | {we:+7.1f}")

    era_mae = float(np.mean(np.abs(era_errs)))
    win_mae = float(np.mean(np.abs(win_errs)))
    era_bias = float(np.mean(era_errs))
    win_bias = float(np.mean(win_errs))
    print(f"  {'SUMMARY':<10} | {'-':>6} | MAE={era_mae:4.1f} | {era_bias:+7.1f} | MAE={win_mae:4.1f} | {win_bias:+7.1f}")

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "isolated_upcoming_t20i": isolated_rows,
        "hot_vs_quiet_2026_ind_sa": {
            "rows": comp_rows,
            "era_only_mae": round(era_mae, 2),
            "era_only_bias_actual_minus_guess": round(era_bias, 2),
            "rpo_winner_mae": round(win_mae, 2),
            "rpo_winner_bias_actual_minus_guess": round(win_bias, 2),
        },
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved results to {OUT_PATH}")


if __name__ == "__main__":
    main()
