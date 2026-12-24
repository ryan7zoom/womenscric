"""Isolated zero-leakage backtest fixing systematic 1st-innings under-prediction bias.

Re-anchors predictions to a strictly causal trailing-365d top-10 international
1st-innings rolling mean (removing franchise bleed from the intercept) plus a
shrunk, clipped causal rolling residual bias offset (`actual - pred`).

T20I (20-over) and ODI (50-over) are kept strictly separate.
2nd-innings chase dynamics are excluded.
DOES NOT modify production YAML configs, `src/wcm/modeling/predict.py`, or any CSV logs.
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

from experiments.backtest_actual_runs import (  # noqa: E402
    _accuracy_metrics,
    _fit_predict_h2h_venue_capped,
    _tail_splits,
)
from experiments.rigorous_benchmark import (  # noqa: E402
    RichMatch1st,
    _fit_predict_lookup,
    _load_all_feeds,
    _parse_date,
    _recency_weights,
)
from wcm.config import load_config  # noqa: E402
from wcm.enrichment.weather import load_venues_geo  # noqa: E402
from wcm.features.team_scope import TeamScopeConfig  # noqa: E402
from wcm.features.venue_fallback import FallbackConfig  # noqa: E402


OUT_PATH = ROOT_DIR / "data" / "processed" / "fix_intercept_era_backtest.json"


def _apply_causal_era_anchor(
    train_intl_t10: list[RichMatch1st],
    test_rows: list[RichMatch1st],
    base_preds: np.ndarray,
    base_pool_mean: float,
    fmt: str,
    bias_window: int = 30,
    shrink: float = 0.70,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """Re-anchor relative adjustments to strictly pre-match 365d top-10 intl era mean + clipped offset."""
    # Causal rolling history of (datetime, actual_total) strictly from prior top-10 intl matches
    hist_actuals: list[tuple[datetime, float]] = []
    for r in sorted(train_intl_t10, key=lambda x: (x.match_date, x.match_id)):
        dt = _parse_date(r.match_date)
        if dt is not None:
            hist_actuals.append((dt, float(r.norm_total_runs)))

    clip_lo, clip_hi = (-12.0, 18.0) if fmt == "t20" else (-20.0, 30.0)
    resid_buf: list[float] = []
    # Seed residual buffer lightly from differences of last `bias_window` historical actuals vs their own trailing mean
    # so the first holdout match starts neutrally without lookahead
    anchored_preds = np.zeros(len(test_rows), dtype=float)
    trace: list[dict[str, float]] = []

    for i, (r, bp) in enumerate(zip(test_rows, base_preds)):
        dt = _parse_date(r.match_date) or datetime(2025, 1, 1)
        win_start = dt - timedelta(days=365)
        recent_vals = [val for d, val in hist_actuals if win_start <= d < dt]
        if len(recent_vals) < 15:
            recent_vals = [val for d, val in hist_actuals if d < dt][-30:]
        era_mean = float(np.mean(recent_vals)) if recent_vals else base_pool_mean

        rel_adj = float(bp) - base_pool_mean
        era_pred = era_mean + rel_adj

        if len(resid_buf) >= 5:
            raw_bias = float(np.mean(resid_buf[-bias_window:]))
            offset = max(clip_lo, min(clip_hi, shrink * raw_bias))
        else:
            offset = 0.0

        final_p = era_pred + offset
        anchored_preds[i] = final_p
        trace.append({"era_mean": round(era_mean, 2), "rel_adj": round(rel_adj, 2), "bias_offset": round(offset, 2)})

        # Observe actual ONLY AFTER predicting
        actual = float(r.norm_total_runs)
        resid_buf.append(actual - era_pred)
        if len(resid_buf) > bias_window:
            resid_buf.pop(0)
        hist_actuals.append((dt, actual))

    return anchored_preds, trace


def _run_format(
    fmt: str,
    holdout_n: int,
    all_rows: list[RichMatch1st],
    venues_geo: dict[str, Any],
    fb_cfg: FallbackConfig,
) -> tuple[dict[str, Any], dict[str, tuple[float, float, float]]]:
    if fmt == "t20":
        pool = sorted(
            [
                r for r in all_rows
                if r.match_format == "t20" and r.is_clean_full and (
                    (r.is_international and r.is_top10_pair) or r.source_id in ("wbbl", "wpl", "w_hundred")
                )
            ],
            key=lambda x: (x.match_date, x.match_id),
        )
        non_intl_w = 0.50
        tol = 15.0
    else:
        pool = sorted(
            [r for r in all_rows if r.match_format == "odi" and r.is_clean_full and r.is_international and r.is_top10_pair],
            key=lambda x: (x.match_date, x.match_id),
        )
        non_intl_w = 0.0
        tol = 25.0

    intl_t10 = [r for r in pool if r.is_international and r.is_top10_pair]
    test_rows = intl_t10[-holdout_n:]
    test_ids = {r.match_id for r in test_rows}
    cutoff_date = min(r.match_date for r in test_rows)
    cutoff_dt = _parse_date(cutoff_date) or datetime(2025, 1, 1)
    train_rows = [r for r in pool if r.match_date < cutoff_date and r.match_id not in test_ids]
    train_intl_t10 = [r for r in intl_t10 if r.match_date < cutoff_date and r.match_id not in test_ids]

    train_w = _recency_weights(train_rows, cutoff_dt, 180.0) * np.array(
        [1.0 if r.is_international else non_intl_w for r in train_rows], dtype=float
    )
    preds_base, _, base_pool_mean = _fit_predict_lookup(train_rows, train_w, test_rows, fmt, venues_geo, fb_cfg)
    preds_h2h = _fit_predict_h2h_venue_capped(train_rows, train_w, test_rows, fmt, venues_geo, fb_cfg)

    # Use Clean Baseline relative adjustments for T20I, H2H+Venue-Capped relative adjustments for ODI
    chosen_rel_source = preds_base if fmt == "t20" else preds_h2h
    preds_era, _ = _apply_causal_era_anchor(
        train_intl_t10, test_rows, chosen_rel_source, base_pool_mean, fmt, bias_window=30, shrink=0.70
    )
    actuals = np.array([r.norm_total_runs for r in test_rows], dtype=float)

    pred_map = {
        r.match_id: (float(pb), float(ph), float(pe))
        for r, pb, ph, pe in zip(test_rows, preds_base, preds_h2h, preds_era)
    }

    return {
        "format": fmt,
        "leakage_audit": {
            "passed": max(r.match_date for r in train_rows) < cutoff_date,
            "train_max_date": max(r.match_date for r in train_rows),
            "test_min_date": cutoff_date,
            "train_n": len(train_rows),
            "holdout_n": len(test_rows),
        },
        "clean_baseline": _accuracy_metrics(preds_base, actuals, tol),
        "h2h_venue_capped": _accuracy_metrics(preds_h2h, actuals, tol),
        "era_bias_anchored": _accuracy_metrics(preds_era, actuals, tol),
        "tail_splits_vs_baseline": _tail_splits(fmt, test_rows, preds_base, preds_era, actuals),
    }, pred_map


def main() -> None:
    cfg = load_config()
    scope = TeamScopeConfig.from_config(cfg)
    venues_geo = load_venues_geo(cfg.resolve_path("venues_geo_csv"))
    fb_cfg = FallbackConfig.from_settings(cfg.settings)
    all_rows, _ = _load_all_feeds(cfg, scope)

    t20_res, t20_preds = _run_format("t20", 120, all_rows, venues_geo, fb_cfg)
    odi_res, odi_preds = _run_format("odi", 100, all_rows, venues_geo, fb_cfg)

    print("=== 1. HOLDOUT ACCURACY CHECK (Bias = actual - pred) ===")
    for label, res, tol_key in (
        ("T20I (120 holdout)", t20_res, "within_15_runs_pct"),
        ("ODI  (100 holdout)", odi_res, "within_25_runs_pct"),
    ):
        print(f"  {label}:")
        for mk, mname in (("clean_baseline", "Clean Baseline   "), ("h2h_venue_capped", "H2H+Venue-Capped "), ("era_bias_anchored", "Era/Bias-Anchored")):
            m = res[mk]
            print(f"    {mname}: MAE={m['mae']:5.2f} | MedAE={m['median_ae']:5.2f} | Bias={m['bias_actual_minus_pred']:+6.2f} | Within {tol_key.split('_')[1]}={m[tol_key]:5.1f}%")

    print("\n=== 2. TAIL-SPLIT MAE (Clean Baseline -> Era/Bias-Anchored) ===")
    for label, res in (("T20I", t20_res), ("ODI", odi_res)):
        ts = res["tail_splits_vs_baseline"]
        extra = f" | 350+ (n={ts['odi_350_plus']['n']}): {ts['odi_350_plus']['base_mae']} -> {ts['odi_350_plus']['h2h_capped_mae']}" if "odi_350_plus" in ts else ""
        print(
            f"  {label} | Normal (n={ts['normal']['n']}): {ts['normal']['base_mae']} -> {ts['normal']['h2h_capped_mae']} ({ts['normal']['delta']:+.2f})"
            f" | All-out (n={ts['all_out']['n']}): {ts['all_out']['base_mae']} -> {ts['all_out']['h2h_capped_mae']} ({ts['all_out']['delta']:+.2f}){extra}"
        )

    ind_sa_2026 = sorted(
        [
            r for r in all_rows
            if r.is_clean_full
            and r.is_international
            and r.match_date >= "2026-01-01"
            and r.match_date < "2026-12-26"
            and {r.batting_team, r.bowling_team} == {"India", "South Africa"}
        ],
        key=lambda x: (x.match_date, x.match_id),
    )

    series_rows: list[dict[str, Any]] = []
    print("\n=== 3. RECENT 2026 INDIA vs SOUTH AFRICA 1ST-INNINGS CHECK ===")
    print(f"  {'Date':<10} | {'Fmt':<4} | {'Matchup':<24} | {'Pred(Era)':>9} | {'Actual':>6} | {'Error(A-P)':>10}")
    print("  " + "-" * 76)
    for r in ind_sa_2026:
        pmap = t20_preds if r.match_format == "t20" else odi_preds
        if r.match_id not in pmap:
            continue
        _pb, _ph, pe = pmap[r.match_id]
        err = r.norm_total_runs - pe
        series_rows.append({
            "match_date": r.match_date,
            "format": r.match_format,
            "batting_team": r.batting_team,
            "bowling_team": r.bowling_team,
            "venue": r.venue,
            "pred_era_anchored": round(pe, 1),
            "actual": int(round(r.norm_total_runs)),
            "error_actual_minus_pred": round(err, 1),
        })
        print(
            f"  {r.match_date:<10} | {r.match_format.upper():<4} | {r.batting_team + ' vs ' + r.bowling_team:<24} | "
            f"{pe:9.1f} | {int(round(r.norm_total_runs)):6d} | {err:+10.1f}"
        )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "t20i": t20_res,
        "odi": odi_res,
        "india_vs_sa_2026_series_check": series_rows,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved results to {OUT_PATH}")


if __name__ == "__main__":
    main()
