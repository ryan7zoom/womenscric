"""Isolated zero-leakage direct run-accuracy backtest for 1st-innings totals ONLY.

T20I (20-over) and ODI (50-over) are kept strictly separate.
2nd-innings chase dynamics are excluded.
DOES NOT modify production YAML configs, `src/wcm/modeling/predict.py`, or any CSV logs.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from experiments.rigorous_benchmark import RichMatch1st, _fit_predict_lookup, _load_all_feeds, _parse_date, _recency_weights  # noqa: E402
from wcm.config import load_config  # noqa: E402
from wcm.enrichment.weather import load_venues_geo  # noqa: E402
from wcm.features.team_scope import TeamScopeConfig  # noqa: E402
from wcm.features.venue_fallback import FallbackConfig  # noqa: E402


OUT_PATH = ROOT_DIR / "data" / "processed" / "backtest_actual_runs.json"


def _fit_predict_h2h_venue_capped(
    train_rows: list[RichMatch1st],
    train_w: np.ndarray,
    test_rows: list[RichMatch1st],
    fmt: str,
    venues_geo: dict[str, Any],
    fb_cfg: FallbackConfig,
    half_life_days: float = 180.0,
) -> np.ndarray:
    """Clean baseline + recency-weighted head-to-head offset + venue-capped bounds.

    - Venue baseline is capped to the [10th, 90th] percentile of the clean training
      format distribution so sparse extreme venues never pull totals wildly off center.
    - Head-to-head adjustment uses strictly prior matches between (batting_team, bowling_team)
      with heavy shrinkage (`w_h2h = eff_n / (eff_n + 6.0)`) and clamped to +/-12 (T20I) or +/-20 (ODI).
    """
    totals = np.array([r.norm_total_runs for r in train_rows], dtype=float)
    v_lo, v_hi = float(np.quantile(totals, 0.10)), float(np.quantile(totals, 0.90))
    w_sum = float(train_w.sum()) or 1.0
    g_mean = float(np.sum(totals * train_w) / w_sum)

    bat_v: dict[str, float] = defaultdict(float)
    bat_w: dict[str, float] = defaultdict(float)
    bowl_v: dict[str, float] = defaultdict(float)
    bowl_w: dict[str, float] = defaultdict(float)
    ven_v: dict[str, float] = defaultdict(float)
    ven_w: dict[str, float] = defaultdict(float)
    h2h_v: dict[tuple[str, str], float] = defaultdict(float)
    h2h_w: dict[tuple[str, str], float] = defaultdict(float)

    for r, wt in zip(train_rows, train_w):
        wf = float(wt)
        y = r.norm_total_runs
        bat_v[r.batting_team] += y * wf
        bat_w[r.batting_team] += wf
        bowl_v[r.bowling_team] += y * wf
        bowl_w[r.bowling_team] += wf
        vk = r.venue.strip().lower()
        ven_v[vk] += y * wf
        ven_w[vk] += wf
        hkey = (r.batting_team, r.bowling_team)
        h2h_v[hkey] += y * wf
        h2h_w[hkey] += wf

    bat_off = {k: (bat_v[k] / bat_w[k] - g_mean) * (bat_w[k] / (bat_w[k] + 4.0)) for k in bat_v}
    bowl_off = {k: (bowl_v[k] / bowl_w[k] - g_mean) * (bowl_w[k] / (bowl_w[k] + 4.0)) for k in bowl_v}
    h2h_cap = 12.0 if fmt == "t20" else 20.0

    preds: list[float] = []
    for r in test_rows:
        vk = r.venue.strip().lower()
        wn = ven_w.get(vk, 0.0)
        if wn > 0:
            raw_vpar = ven_v[vk] / wn
            capped_vpar = max(v_lo, min(v_hi, raw_vpar))
            v_shrink = wn / (wn + 6.0)
            v_base = v_shrink * capped_vpar + (1.0 - v_shrink) * g_mean
        else:
            v_base = g_mean

        base_pred = v_base + bat_off.get(r.batting_team, 0.0) + bowl_off.get(r.bowling_team, 0.0)

        hkey = (r.batting_team, r.bowling_team)
        hw = h2h_w.get(hkey, 0.0)
        if hw > 0:
            h_mean = h2h_v[hkey] / hw
            h_adj = (h_mean - base_pred) * (hw / (hw + 6.0))
            h_adj = max(-h2h_cap, min(h2h_cap, h_adj))
        else:
            h_adj = 0.0

        preds.append(base_pred + h_adj)
    return np.array(preds, dtype=float)


def _accuracy_metrics(preds: np.ndarray, actuals: np.ndarray, tol: float) -> dict[str, Any]:
    """Compute direct run-accuracy metrics. Bias is defined as `actual - pred`."""
    diff = actuals - preds
    abs_err = np.abs(diff)
    return {
        "n": int(len(actuals)),
        "mae": round(float(np.mean(abs_err)), 2),
        "median_ae": round(float(np.median(abs_err)), 2),
        "bias_actual_minus_pred": round(float(np.mean(diff)), 2),
        f"within_{int(tol)}_runs_pct": round(float(np.mean(abs_err <= tol) * 100.0), 1),
    }


def _tail_splits(
    fmt: str,
    test_rows: list[RichMatch1st],
    preds_base: np.ndarray,
    preds_h2h: np.ndarray,
    actuals: np.ndarray,
) -> dict[str, Any]:
    all_out = np.array([r.wickets_lost >= 10 for r in test_rows], dtype=bool)
    blow_350 = (actuals >= 350.0) if fmt == "odi" else np.zeros(len(test_rows), dtype=bool)
    normal = (~all_out) & (~blow_350)

    def _pair(mask: np.ndarray) -> dict[str, Any]:
        if int(mask.sum()) == 0:
            return {"n": 0}
        return {
            "n": int(mask.sum()),
            "base_mae": round(float(np.mean(np.abs(actuals[mask] - preds_base[mask]))), 2),
            "h2h_capped_mae": round(float(np.mean(np.abs(actuals[mask] - preds_h2h[mask]))), 2),
            "delta": round(float(np.mean(np.abs(actuals[mask] - preds_h2h[mask])) - np.mean(np.abs(actuals[mask] - preds_base[mask]))), 2),
        }

    out = {"normal": _pair(normal), "all_out": _pair(all_out)}
    if fmt == "odi":
        out["odi_350_plus"] = _pair(blow_350)
    return out


def _run_format(
    fmt: str,
    holdout_n: int,
    all_rows: list[RichMatch1st],
    venues_geo: dict[str, Any],
    fb_cfg: FallbackConfig,
) -> tuple[dict[str, Any], dict[str, tuple[float, float]]]:
    # Strict pool purity:
    # - T20I: Top-10 International + Franchise (no associates, no regional CEC, no shortened/DLS)
    # - ODI:  Top-10 International only (no shortened/DLS)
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

    train_w = _recency_weights(train_rows, cutoff_dt, 180.0) * np.array(
        [1.0 if r.is_international else non_intl_w for r in train_rows], dtype=float
    )
    preds_base, _, _ = _fit_predict_lookup(train_rows, train_w, test_rows, fmt, venues_geo, fb_cfg)
    preds_h2h = _fit_predict_h2h_venue_capped(train_rows, train_w, test_rows, fmt, venues_geo, fb_cfg)
    actuals = np.array([r.norm_total_runs for r in test_rows], dtype=float)

    pred_map = {r.match_id: (float(pb), float(ph)) for r, pb, ph in zip(test_rows, preds_base, preds_h2h)}

    return {
        "format": fmt,
        "pool_name": "top10_intl_plus_franchise_no_associates" if fmt == "t20" else "top10_intl_only",
        "leakage_audit": {
            "passed": max(r.match_date for r in train_rows) < cutoff_date,
            "train_max_date": max(r.match_date for r in train_rows),
            "test_min_date": cutoff_date,
            "train_n": len(train_rows),
            "holdout_n": len(test_rows),
        },
        "clean_baseline": _accuracy_metrics(preds_base, actuals, tol),
        "h2h_venue_capped": _accuracy_metrics(preds_h2h, actuals, tol),
        "tail_splits": _tail_splits(fmt, test_rows, preds_base, preds_h2h, actuals),
    }, pred_map


def main() -> None:
    cfg = load_config()
    scope = TeamScopeConfig.from_config(cfg)
    venues_geo = load_venues_geo(cfg.resolve_path("venues_geo_csv"))
    fb_cfg = FallbackConfig.from_settings(cfg.settings)
    all_rows, _ = _load_all_feeds(cfg, scope)

    t20_res, t20_preds = _run_format("t20", 120, all_rows, venues_geo, fb_cfg)
    odi_res, odi_preds = _run_format("odi", 100, all_rows, venues_geo, fb_cfg)

    print("=== 1. DIRECT RUN-ACCURACY BACKTEST (Bias = actual - pred) ===")
    for label, res, tol_key in (("T20I (120 holdout)", t20_res, "within_15_runs_pct"), ("ODI  (100 holdout)", odi_res, "within_25_runs_pct")):
        b = res["clean_baseline"]
        h = res["h2h_venue_capped"]
        print(f"  {label} | Pool: {res['pool_name']}")
        print(f"    Clean Baseline:   MAE={b['mae']:5.2f} | MedAE={b['median_ae']:5.2f} | Bias={b['bias_actual_minus_pred']:+6.2f} | Within {tol_key.split('_')[1]}={b[tol_key]:5.1f}%")
        print(f"    H2H+Venue-Capped: MAE={h['mae']:5.2f} | MedAE={h['median_ae']:5.2f} | Bias={h['bias_actual_minus_pred']:+6.2f} | Within {tol_key.split('_')[1]}={h[tol_key]:5.1f}%")

    print("\n=== 2. TAIL-SPLIT CHECK (MAE) ===")
    for label, res in (("T20I", t20_res), ("ODI", odi_res)):
        ts = res["tail_splits"]
        extra = f" | 350+ (n={ts['odi_350_plus']['n']}): {ts['odi_350_plus']['base_mae']} -> {ts['odi_350_plus']['h2h_capped_mae']}" if "odi_350_plus" in ts else ""
        print(
            f"  {label} | Normal (n={ts['normal']['n']}): {ts['normal']['base_mae']} -> {ts['normal']['h2h_capped_mae']} ({ts['normal']['delta']:+.2f})"
            f" | All-out (n={ts['all_out']['n']}): {ts['all_out']['base_mae']} -> {ts['all_out']['h2h_capped_mae']} ({ts['all_out']['delta']:+.2f}){extra}"
        )

    # 3. Series check: cached India vs South Africa 2026 1st-innings matches (exclude future Dec 26/29/30)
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
    print(f"  {'Date':<10} | {'Fmt':<4} | {'Matchup':<24} | {'Pred(B)':>7} | {'Pred(H)':>7} | {'Actual':>6} | {'Err(A-P_H)':>10}")
    print("  " + "-" * 82)
    for r in ind_sa_2026:
        pmap = t20_preds if r.match_format == "t20" else odi_preds
        if r.match_id not in pmap:
            continue
        pb, ph = pmap[r.match_id]
        err_h = r.norm_total_runs - ph
        series_rows.append({
            "match_date": r.match_date,
            "format": r.match_format,
            "batting_team": r.batting_team,
            "bowling_team": r.bowling_team,
            "venue": r.venue,
            "pred_baseline": round(pb, 1),
            "pred_h2h_capped": round(ph, 1),
            "actual": int(round(r.norm_total_runs)),
            "error_actual_minus_pred_h2h": round(err_h, 1),
        })
        print(
            f"  {r.match_date:<10} | {r.match_format.upper():<4} | {r.batting_team + ' vs ' + r.bowling_team:<24} | "
            f"{pb:7.1f} | {ph:7.1f} | {int(round(r.norm_total_runs)):6d} | {err_h:+10.1f}"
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
