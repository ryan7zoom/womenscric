"""Final locked run-accuracy summary for T20I & ODI 1st-innings totals (strictly separate).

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
from experiments.odi_t20i_regime_tests import _compute_causal_team_rates  # noqa: E402
from experiments.odi_rate_twostep_and_sa_check import _dummy_t20  # noqa: E402
from experiments.rigorous_benchmark import (  # noqa: E402
    RichMatch1st,
    _fit_predict_lookup,
    _load_all_feeds,
    _parse_date,
    _recency_weights,
)
from experiments.serious_untested_checks import _two_step_train_wreck  # noqa: E402
from wcm.config import load_config  # noqa: E402
from wcm.enrichment.weather import load_venues_geo  # noqa: E402
from wcm.features.team_scope import TeamScopeConfig  # noqa: E402
from wcm.features.venue_fallback import FallbackConfig  # noqa: E402


OUT_PATH = ROOT_DIR / "data" / "processed" / "final_run_accuracy_summary.json"


def _metrics(preds: np.ndarray, actuals: np.ndarray, tol: float) -> dict[str, Any]:
    diff = actuals - preds
    abs_err = np.abs(diff)
    return {
        "n": int(len(actuals)),
        "mae": round(float(np.mean(abs_err)), 2),
        "median_ae": round(float(np.median(abs_err)), 2),
        "bias_actual_minus_guess": round(float(np.mean(diff)), 2),
        f"within_{int(tol)}_pct": round(float(np.mean(abs_err <= tol) * 100.0), 1),
    }


def main() -> None:
    cfg = load_config()
    scope = TeamScopeConfig.from_config(cfg)
    venues_geo = load_venues_geo(cfg.resolve_path("venues_geo_csv"))
    fb_cfg = FallbackConfig.from_settings(cfg.settings)
    all_rows, _ = _load_all_feeds(cfg, scope)

    # ---------- T20I Winner Lock Check (RPO + 365d Era + Collapse Damper vs 28.61 Baseline) ----------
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
    t20_actuals = np.array([r.norm_total_runs for r in t20_test], dtype=float)

    t20_w = _recency_weights(t20_train_pool, t20_cut_dt, 180.0) * np.array([1.0 if r.is_international else 0.50 for r in t20_train_pool])
    t20_base_preds, _, _ = _fit_predict_lookup(t20_train_pool, t20_w, t20_test, "t20", venues_geo, fb_cfg)

    t20_rpo_raw, _, _ = _rpo_and_overs_detail(t20_train_intl, t20_test, "t20")
    t20_rpo_ref_m = float(np.mean(_rpo_and_overs_detail(t20_train_intl, t20_train_intl[-40:], "t20")[0]))
    t20_rpo_era, _ = _apply_causal_era_anchor(t20_train_intl, t20_test, t20_rpo_raw, t20_rpo_ref_m, "t20", bias_window=30, shrink=0.70)
    t20_col_diff, _, _ = _compute_causal_team_rates(t20_train_intl, t20_test, "t20")
    t20_win_preds = t20_rpo_era + np.clip(-65.0 * np.maximum(t20_col_diff, 0.0), -10.0, 0.0)

    t20_base_m = _metrics(t20_base_preds, t20_actuals, 15.0)
    t20_win_m = _metrics(t20_win_preds, t20_actuals, 15.0)

    # ---------- ODI Winner Lock Check (RPO + 365d Era + Two-Step vs 52.22 Baseline) ----------
    odi_intl = sorted(
        [r for r in all_rows if r.match_format == "odi" and r.is_clean_full and r.is_international and r.is_top10_pair],
        key=lambda x: (x.match_date, x.match_id),
    )
    odi_test = odi_intl[-100:]
    odi_ids = {r.match_id for r in odi_test}
    odi_cut = min(r.match_date for r in odi_test)
    odi_cut_dt = _parse_date(odi_cut) or datetime(2025, 4, 13)
    odi_train_intl = [r for r in odi_intl if r.match_date < odi_cut and r.match_id not in odi_ids]
    odi_actuals = np.array([r.norm_total_runs for r in odi_test], dtype=float)

    odi_w = _recency_weights(odi_train_intl, odi_cut_dt, 180.0)
    odi_base_preds, _, _ = _fit_predict_lookup(odi_train_intl, odi_w, odi_test, "odi", venues_geo, fb_cfg)

    odi_rpo_raw, _, _ = _rpo_and_overs_detail(odi_train_intl, odi_test, "odi")
    odi_rpo_ref_m = float(np.mean(_rpo_and_overs_detail(odi_train_intl, odi_train_intl[-40:], "odi")[0]))
    odi_rpo_era, _ = _apply_causal_era_anchor(odi_train_intl, odi_test, odi_rpo_raw, odi_rpo_ref_m, "odi", bias_window=30, shrink=0.70)
    odi_col_diff, odi_tier_gap, _ = _compute_causal_team_rates(odi_train_intl, odi_test, "odi")
    odi_win_preds, _ = _two_step_train_wreck(odi_rpo_era, odi_col_diff, odi_tier_gap, odi_test, odi_actuals, "odi")

    odi_base_m = _metrics(odi_base_preds, odi_actuals, 25.0)
    odi_win_m = _metrics(odi_win_preds, odi_actuals, 25.0)

    print("=== 1. WINNER LOCK CHECK (vs ORIGINAL CLEAN BASELINES) ===")
    print(f"  T20I (120 games): Baseline MAE {t20_base_m['mae']:.2f} (Bias {t20_base_m['bias_actual_minus_guess']:+.2f}, ±15={t20_base_m['within_15_pct']:.1f}%) -> Winner MAE {t20_win_m['mae']:.2f} (MedAE {t20_win_m['median_ae']:.2f}, Bias {t20_win_m['bias_actual_minus_guess']:+.2f}, ±15={t20_win_m['within_15_pct']:.1f}%) | Improvement: {t20_win_m['mae'] - t20_base_m['mae']:+.2f} runs")
    print(f"  ODI  (100 games): Baseline MAE {odi_base_m['mae']:.2f} (Bias {odi_base_m['bias_actual_minus_guess']:+.2f}, ±25={odi_base_m['within_25_pct']:.1f}%) -> Winner MAE {odi_win_m['mae']:.2f} (MedAE {odi_win_m['median_ae']:.2f}, Bias {odi_win_m['bias_actual_minus_guess']:+.2f}, ±25={odi_win_m['within_25_pct']:.1f}%) | Improvement: {odi_win_m['mae'] - odi_base_m['mae']:+.2f} runs")

    # ---------- 2. 2026 South Africa vs India Final Run Table (8 completed matches) ----------
    t20_map = {r.match_id: float(p) for r, p in zip(t20_test, t20_win_preds)}
    odi_map = {r.match_id: float(p) for r, p in zip(odi_test, odi_win_preds)}
    ind_sa_2026 = sorted(
        [
            r for r in all_rows
            if r.is_clean_full and r.is_international
            and "2026-01-01" <= r.match_date < "2026-12-26"
            and {r.batting_team, r.bowling_team} == {"India", "South Africa"}
        ],
        key=lambda x: (x.match_date, x.match_id),
    )

    print("\n=== 2. 2026 SOUTH AFRICA vs INDIA FINAL RUN TABLE (8 COMPLETED MATCHES) ===")
    print(f"  {'Date':<10} | {'Fmt':<4} | {'Matchup':<24} | {'Guess':>6} | {'Actual':>6} | {'Miss (A-G)':>10}")
    print("  " + "-" * 72)
    sa_ind_rows = []
    for r in ind_sa_2026:
        pmap = t20_map if r.match_format == "t20" else odi_map
        if r.match_id not in pmap:
            continue
        g = pmap[r.match_id]
        a = int(round(r.norm_total_runs))
        miss = a - g
        sa_ind_rows.append({
            "date": r.match_date,
            "format": r.match_format,
            "batting_team": r.batting_team,
            "bowling_team": r.bowling_team,
            "guess": round(g, 1),
            "actual": a,
            "miss_actual_minus_guess": round(miss, 1),
        })
        print(f"  {r.match_date:<10} | {r.match_format.upper():<4} | {r.batting_team + ' vs ' + r.bowling_team:<24} | {g:6.1f} | {a:6d} | {miss:+10.1f}")

    # ---------- 3. Upcoming T20I Sanity Check (2026-12-26, 29, 30 using locked 24.44 winner) ----------
    upcoming = [
        _dummy_t20("2026-12-26", "Willowmoore Park, Benoni", "South Africa", "India"),
        _dummy_t20("2026-12-29", "Senwes Park, Potchefstroom", "South Africa", "India"),
        _dummy_t20("2026-12-30", "Senwes Park, Potchefstroom", "South Africa", "India"),
    ]
    up_rpo_raw, _, _ = _rpo_and_overs_detail(t20_intl, upcoming, "t20")
    up_rpo_ref_m = float(np.mean(_rpo_and_overs_detail(t20_intl, t20_intl[-40:], "t20")[0]))
    last_dt = datetime(2026, 12, 24)
    recent_365 = [r.norm_total_runs for r in t20_intl if (_parse_date(r.match_date) or last_dt) >= last_dt - timedelta(days=365)]
    era_mean_365 = float(np.mean(recent_365))
    last30_resids = [float(r.norm_total_runs - p) for r, p in zip(t20_test[-30:], t20_rpo_era[-30:])]
    bias_offset = max(-12.0, min(18.0, 0.70 * float(np.mean(last30_resids))))
    up_col_diff, _, _ = _compute_causal_team_rates(t20_intl, upcoming, "t20")
    up_damper = np.clip(-65.0 * np.maximum(up_col_diff, 0.0), -10.0, 0.0)

    print("\n=== 3. UPCOMING T20I SANITY CHECK (LOCKED RPO+365d ERA+COLLAPSE DAMPER, NO LOGGING) ===")
    print(f"  {'Date':<10} | {'Venue':<26} | {'Batting 1st':<12} | {'Guess':>6} | {'365d Era Avg':>12}")
    print("  " + "-" * 78)
    upcoming_rows = []
    for r, rp, dm in zip(upcoming, up_rpo_raw, up_damper):
        g = era_mean_365 + (float(rp) - up_rpo_ref_m) + bias_offset + float(dm)
        upcoming_rows.append({
            "date": r.match_date,
            "venue": r.venue,
            "batting_team": r.batting_team,
            "bowling_team": r.bowling_team,
            "guess": round(g, 1),
            "era_avg_365d": round(era_mean_365, 1),
            "bias_offset": round(bias_offset, 1),
            "collapse_damper": round(float(dm), 1),
        })
        print(f"  {r.match_date:<10} | {r.venue:<26} | {r.batting_team:<12} | {g:6.1f} | {era_mean_365:12.1f}")

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "winner_lock": {
            "t20i": {
                "model_name": "RPO x Expected Overs + 365d Era + Collapse Damper",
                "original_clean_baseline": t20_base_m,
                "locked_winner": t20_win_m,
                "mae_improvement_runs": round(t20_win_m["mae"] - t20_base_m["mae"], 2),
            },
            "odi": {
                "model_name": "RPO x Expected Overs + 365d Era + Two-Step",
                "original_clean_baseline": odi_base_m,
                "locked_winner": odi_win_m,
                "mae_improvement_runs": round(odi_win_m["mae"] - odi_base_m["mae"], 2),
            },
        },
        "sa_vs_ind_2026_completed": sa_ind_rows,
        "upcoming_t20i_sanity_check": upcoming_rows,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved results to {OUT_PATH}")


if __name__ == "__main__":
    main()
