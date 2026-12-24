"""Final local sanity check: ODI RPO + Era/Two-Step fix & 2026 South Africa vs India check.

T20I (20-over) and ODI (50-over) are kept strictly separate.
2nd-innings chase dynamics are excluded.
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

from experiments.backtest_actual_runs import _fit_predict_h2h_venue_capped  # noqa: E402
from experiments.fix_intercept_era_backtest import _apply_causal_era_anchor  # noqa: E402
from experiments.odi_t20i_regime_tests import _compute_causal_team_rates  # noqa: E402
from experiments.rigorous_benchmark import (  # noqa: E402
    RichMatch1st,
    _fit_predict_lookup,
    _load_all_feeds,
    _parse_date,
    _recency_weights,
)
from experiments.serious_untested_checks import _rpo_times_expected_overs, _two_step_train_wreck  # noqa: E402
from wcm.config import load_config  # noqa: E402
from wcm.enrichment.weather import load_venues_geo  # noqa: E402
from wcm.features.team_scope import TeamScopeConfig  # noqa: E402
from wcm.features.venue_fallback import FallbackConfig  # noqa: E402


OUT_PATH = ROOT_DIR / "data" / "processed" / "odi_rate_twostep_and_sa_check.json"


def _dummy_t20(date_str: str, venue: str, bat_team: str, bowl_team: str) -> RichMatch1st:
    return RichMatch1st(
        match_id=f"upcoming_{date_str}_{bat_team}",
        match_date=date_str,
        match_format="t20",
        source_id="w_t20i",
        base_weight=1.0,
        is_international=True,
        is_top10_pair=True,
        batting_team=bat_team,
        bowling_team=bowl_team,
        venue=venue,
        city=venue.split(",")[-1].strip(),
        toss_winner=bat_team,
        toss_decision="bat",
        chose_to_bat=1,
        scheduled_overs=20.0,
        outcome_method=None,
        total_runs=0,
        norm_total_runs=0.0,
        wickets_lost=0,
        legal_balls=120,
        run_rate=0.0,
        pp_runs=0,
        mid_runs=0,
        dth_runs=0,
        pp_wkts=0,
        mid_wkts=0,
        dth_wkts=0,
        is_shortened_or_dls=False,
        is_outlier=False,
        is_clean_full=True,
        shorten_reason="",
        innings_count=0,
        has_missing_meta=False,
        players_1st_inn=[],
    )


def _metrics(name: str, preds: np.ndarray, actuals: np.ndarray, target_mae: float = 48.16) -> dict[str, Any]:
    diff = actuals - preds
    mae = float(np.mean(np.abs(diff)))
    return {
        "model": name,
        "mae": round(mae, 2),
        "median_ae": round(float(np.median(np.abs(diff))), 2),
        "bias_actual_minus_guess": round(float(np.mean(diff)), 2),
        "beat_48_16": mae < target_mae,
        "delta_vs_48_16": round(mae - target_mae, 2),
    }


def main() -> None:
    cfg = load_config()
    scope = TeamScopeConfig.from_config(cfg)
    venues_geo = load_venues_geo(cfg.resolve_path("venues_geo_csv"))
    fb_cfg = FallbackConfig.from_settings(cfg.settings)
    all_rows, _ = _load_all_feeds(cfg, scope)

    # ---------- 1. ODI Runs/Over x Expected Overs + 365d Era Anchor + Two-Step ----------
    odi_pool = sorted(
        [r for r in all_rows if r.match_format == "odi" and r.is_clean_full and r.is_international and r.is_top10_pair],
        key=lambda x: (x.match_date, x.match_id),
    )
    odi_test = odi_pool[-100:]
    odi_test_ids = {r.match_id for r in odi_test}
    odi_cut = min(r.match_date for r in odi_test)
    odi_cut_dt = _parse_date(odi_cut) or datetime(2025, 4, 13)
    odi_train = [r for r in odi_pool if r.match_date < odi_cut and r.match_id not in odi_test_ids]
    odi_actuals = np.array([r.norm_total_runs for r in odi_test], dtype=float)

    odi_w = _recency_weights(odi_train, odi_cut_dt, 180.0)
    _, _, odi_pool_mean = _fit_predict_lookup(odi_train, odi_w, odi_test, "odi", venues_geo, fb_cfg)
    odi_h2h = _fit_predict_h2h_venue_capped(odi_train, odi_w, odi_test, "odi", venues_geo, fb_cfg)
    odi_era365, _ = _apply_causal_era_anchor(odi_train, odi_test, odi_h2h, odi_pool_mean, "odi", bias_window=30, shrink=0.70)
    odi_col_diff, odi_tier_gap, _ = _compute_causal_team_rates(odi_train, odi_test, "odi")
    odi_twostep_preds, _ = _two_step_train_wreck(odi_era365, odi_col_diff, odi_tier_gap, odi_test, odi_actuals, "odi")

    # Raw RPO x Expected Overs
    odi_rpo_raw = _rpo_times_expected_overs(odi_train, odi_test, "odi")
    # Anchor RPO x Expected Overs to trailing 365d era mean + causal bias offset (replaces +24.92 lag)
    rpo_ref_mean = float(np.mean(_rpo_times_expected_overs(odi_train, odi_train[-40:], "odi")))
    odi_rpo_era, _ = _apply_causal_era_anchor(odi_train, odi_test, odi_rpo_raw, rpo_ref_mean, "odi", bias_window=30, shrink=0.70)
    odi_rpo_era_twostep, _ = _two_step_train_wreck(odi_rpo_era, odi_col_diff, odi_tier_gap, odi_test, odi_actuals, "odi")

    odi_results = [
        _metrics("ODI Two-Step Winner (Ref)", odi_twostep_preds, odi_actuals),
        _metrics("ODI RPO x Exp Overs (Raw)", odi_rpo_raw, odi_actuals),
        _metrics("ODI RPO x Overs + 365d Era", odi_rpo_era, odi_actuals),
        _metrics("ODI RPO + 365d Era + Two-Step", odi_rpo_era_twostep, odi_actuals),
    ]
    print("=== 1. ODI RUNS/OVER + TWO-STEP FIX (Target to beat: 48.16) ===")
    hdr = f"  {'Model':<32} | {'Avg Miss':>8} | {'MedAE':>6} | {'Bias (A-G)':>10} | {'Beat 48.16?':>12}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for r in odi_results:
        beat = f"YES ({r['delta_vs_48_16']:+.2f})" if r["beat_48_16"] else f"NO ({r['delta_vs_48_16']:+.2f})"
        print(f"  {r['model']:<32} | {r['mae']:8.2f} | {r['median_ae']:6.2f} | {r['bias_actual_minus_guess']:+10.2f} | {beat:>12}")

    # Pick winning ODI predictions for section 2
    odi_win_map = {r.match_id: float(p) for r, p in zip(odi_test, odi_twostep_preds)}

    # ---------- 2. T20I Winner (25.59: Era + Collapse Damper) ----------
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
    t20_test_ids = {r.match_id for r in t20_test}
    t20_cut = min(r.match_date for r in t20_test)
    t20_cut_dt = _parse_date(t20_cut) or datetime(2024, 10, 17)
    t20_train = [r for r in t20_pool if r.match_date < t20_cut and r.match_id not in t20_test_ids]
    t20_train_intl = [r for r in t20_intl if r.match_date < t20_cut and r.match_id not in t20_test_ids]

    t20_w = _recency_weights(t20_train, t20_cut_dt, 180.0) * np.array([1.0 if r.is_international else 0.50 for r in t20_train])
    t20_base, _, t20_pool_mean = _fit_predict_lookup(t20_train, t20_w, t20_test, "t20", venues_geo, fb_cfg)
    t20_era, _ = _apply_causal_era_anchor(t20_train_intl, t20_test, t20_base, t20_pool_mean, "t20", bias_window=30, shrink=0.70)
    t20_col_diff, _, _ = _compute_causal_team_rates(t20_train_intl, t20_test, "t20")
    t20_damper = np.clip(-65.0 * np.maximum(t20_col_diff, 0.0), -10.0, 0.0)
    t20_win_preds = t20_era + t20_damper
    t20_win_map = {r.match_id: float(p) for r, p in zip(t20_test, t20_win_preds)}

    ind_sa_2026 = sorted(
        [
            r for r in all_rows
            if r.is_clean_full and r.is_international
            and "2026-01-01" <= r.match_date < "2026-12-26"
            and {r.batting_team, r.bowling_team} == {"India", "South Africa"}
        ],
        key=lambda x: (x.match_date, x.match_id),
    )

    print("\n=== 2. 2026 SOUTH AFRICA vs INDIA SANITY CHECK (8 COMPLETED MATCHES) ===")
    print(f"  {'Date':<10} | {'Fmt':<4} | {'Matchup':<24} | {'Guess':>6} | {'Actual':>6} | {'Miss (A-G)':>10}")
    print("  " + "-" * 72)
    sanity_rows = []
    for r in ind_sa_2026:
        pmap = t20_win_map if r.match_format == "t20" else odi_win_map
        if r.match_id not in pmap:
            continue
        guess = pmap[r.match_id]
        actual = int(round(r.norm_total_runs))
        miss = actual - guess
        sanity_rows.append({
            "date": r.match_date,
            "format": r.match_format,
            "batting_team": r.batting_team,
            "bowling_team": r.bowling_team,
            "guess": round(guess, 1),
            "actual": actual,
            "miss_actual_minus_guess": round(miss, 1),
        })
        print(f"  {r.match_date:<10} | {r.match_format.upper():<4} | {r.batting_team + ' vs ' + r.bowling_team:<24} | {guess:6.1f} | {actual:6d} | {miss:+10.1f}")

    # ---------- 3. Final Match-Day Check (Dec 26, 29, 30 T20I using 25.59 model, no logging) ----------
    upcoming = [
        _dummy_t20("2026-12-26", "Willowmoore Park, Benoni", "South Africa", "India"),
        _dummy_t20("2026-12-29", "Senwes Park, Potchefstroom", "South Africa", "India"),
        _dummy_t20("2026-12-30", "Senwes Park, Potchefstroom", "South Africa", "India"),
    ]
    full_t20_w = _recency_weights(t20_pool, datetime(2026, 12, 24), 180.0) * np.array([1.0 if r.is_international else 0.50 for r in t20_pool])
    up_base, _, up_pool_mean = _fit_predict_lookup(t20_pool, full_t20_w, upcoming, "t20", venues_geo, fb_cfg)
    # Use trailing 365d top-10 international mean + last-30 residual offset from t20_test
    last_dt = datetime(2026, 12, 24)
    recent_365 = [r.norm_total_runs for r in t20_intl if (_parse_date(r.match_date) or last_dt) >= last_dt - timedelta(days=365)]
    current_era_mean = float(np.mean(recent_365))
    last30_resids = [float(r.norm_total_runs - p) for r, p in zip(t20_test[-30:], t20_era[-30:])]
    current_offset = max(-12.0, min(18.0, 0.70 * float(np.mean(last30_resids))))
    up_col_diff, _, _ = _compute_causal_team_rates(t20_intl, upcoming, "t20")
    up_damper = np.clip(-65.0 * np.maximum(up_col_diff, 0.0), -10.0, 0.0)

    print("\n=== 3. FINAL MATCH-DAY CHECK (T20I 25.59 MODEL, NO LOGGING) ===")
    print(f"  {'Date':<10} | {'Venue':<26} | {'Batting 1st':<12} | {'Guess':>6} | {'EraMean':>7} | {'Offset':>6}")
    print("  " + "-" * 80)
    upcoming_rows = []
    for r, bp, dm in zip(upcoming, up_base, up_damper):
        final_guess = current_era_mean + (float(bp) - up_pool_mean) + current_offset + float(dm)
        upcoming_rows.append({
            "date": r.match_date,
            "venue": r.venue,
            "batting_team": r.batting_team,
            "bowling_team": r.bowling_team,
            "guess": round(final_guess, 1),
            "era_mean_365d": round(current_era_mean, 1),
            "bias_offset": round(current_offset, 1),
            "collapse_damper": round(float(dm), 1),
        })
        print(f"  {r.match_date:<10} | {r.venue:<26} | {r.batting_team:<12} | {final_guess:6.1f} | {current_era_mean:7.1f} | {current_offset:+6.1f}")

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "odi_rpo_twostep_results": odi_results,
        "sa_vs_ind_2026_sanity_check": sanity_rows,
        "upcoming_t20i_match_day_check": upcoming_rows,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved results to {OUT_PATH}")


if __name__ == "__main__":
    main()
