"""Isolated zero-leakage ablation script: T20I remaining levers & ODI regime/mismatch tests.

T20I (20-over) and ODI (50-over) are kept strictly separate.
2nd-innings chase dynamics are excluded.
DOES NOT push to GitHub, modify production YAML configs, or modify `src/wcm/modeling/predict.py`.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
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
)
from experiments.fix_intercept_era_backtest import _apply_causal_era_anchor  # noqa: E402
from experiments.full_signal_search import WeightedHuberRidge  # noqa: E402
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


OUT_PATH = ROOT_DIR / "data" / "processed" / "odi_t20i_regime_tests.json"


def _compute_causal_team_rates(
    train_intl_t10: list[RichMatch1st],
    test_rows: list[RichMatch1st],
    fmt: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal (pre-match only) per-team rates for holdout rows:

    Returns arrays aligned with `test_rows`:
      - `collapse_diff`: expected all-out probability delta vs format baseline
      - `tier_gap`: `(batting_team_avg - format_mean) - (format_mean - bowling_team_conceded_avg)`
        i.e., positive when a strong batting team faces a weak bowling attack.
      - `venue_recent_delta`: 180d shrunken venue mean minus 365d era mean.
    """
    all_hist = sorted(train_intl_t10, key=lambda x: (x.match_date, x.match_id))
    bat_runs: dict[str, list[float]] = defaultdict(list)
    bowl_runs: dict[str, list[float]] = defaultdict(list)
    bat_ao: dict[str, list[float]] = defaultdict(list)
    bowl_ao: dict[str, list[float]] = defaultdict(list)
    ven_hist: dict[str, list[tuple[datetime, float]]] = defaultdict(list)
    global_ao: list[float] = []
    global_runs: list[tuple[datetime, float]] = []

    def _push(r: RichMatch1st) -> None:
        dt = _parse_date(r.match_date)
        if dt is None:
            return
        y = float(r.norm_total_runs)
        ao = 1.0 if r.wickets_lost >= 10 else 0.0
        bat_runs[r.batting_team].append(y)
        bowl_runs[r.bowling_team].append(y)
        bat_ao[r.batting_team].append(ao)
        bowl_ao[r.bowling_team].append(ao)
        ven_hist[r.venue.strip().lower()].append((dt, y))
        global_ao.append(ao)
        global_runs.append((dt, y))

    for r in all_hist:
        _push(r)

    collapse_diffs = np.zeros(len(test_rows), dtype=float)
    tier_gaps = np.zeros(len(test_rows), dtype=float)
    venue_deltas = np.zeros(len(test_rows), dtype=float)

    prior_n = 8.0
    for i, r in enumerate(test_rows):
        dt = _parse_date(r.match_date) or datetime(2025, 1, 1)
        win365 = dt - timedelta(days=365)
        recent_g = [y for d, y in global_runs if win365 <= d < dt]
        g_mean = float(np.mean(recent_g)) if len(recent_g) >= 15 else float(np.mean([y for _, y in global_runs[-40:]]))
        g_ao = float(np.mean(global_ao[-80:])) if global_ao else (0.10 if fmt == "t20" else 0.40)

        # Batting & bowling all-out rates (shrunken toward g_ao)
        b_ao_l = bat_ao.get(r.batting_team, [])[-20:]
        bw_ao_l = bowl_ao.get(r.bowling_team, [])[-20:]
        b_ao_rate = (sum(b_ao_l) + prior_n * g_ao) / (len(b_ao_l) + prior_n)
        bw_ao_rate = (sum(bw_ao_l) + prior_n * g_ao) / (len(bw_ao_l) + prior_n)
        # Positive => more collapse-prone than average
        collapse_diffs[i] = 0.5 * (b_ao_rate - g_ao) + 0.5 * (bw_ao_rate - g_ao)

        # Tier-gap / mismatch score (shrunken toward g_mean)
        br_l = bat_runs.get(r.batting_team, [])[-20:]
        bwr_l = bowl_runs.get(r.bowling_team, [])[-20:]
        b_strength = ((sum(br_l) + prior_n * g_mean) / (len(br_l) + prior_n)) - g_mean
        bw_weakness = ((sum(bwr_l) + prior_n * g_mean) / (len(bwr_l) + prior_n)) - g_mean
        tier_gaps[i] = b_strength + bw_weakness  # positive => blowout mismatch

        # Recency-weighted venue delta (180d half-life, shrunken toward g_mean)
        vk = r.venue.strip().lower()
        vh = [(d, y) for d, y in ven_hist.get(vk, []) if d < dt]
        if vh:
            wts = [math.exp(-math.log(2.0) * max(0.0, (dt - d).total_seconds() / 86_400.0) / 180.0) for d, _ in vh]
            ys = [y for _, y in vh]
            eff_n = sum(wts)
            v_mean = sum(y * w for y, w in zip(ys, wts)) / max(eff_n, 1e-6)
            v_shrink = eff_n / (eff_n + 4.0)
            venue_deltas[i] = v_shrink * (v_mean - g_mean)
        else:
            venue_deltas[i] = 0.0

        # Update strictly AFTER computing features
        _push(r)

    return collapse_diffs, tier_gaps, venue_deltas


def _summarize(name: str, preds: np.ndarray, actuals: np.ndarray, test_rows: list[RichMatch1st], fmt: str, tol: float) -> dict[str, Any]:
    base = _accuracy_metrics(preds, actuals, tol)
    all_out = np.array([r.wickets_lost >= 10 for r in test_rows], dtype=bool)
    blow_350 = (actuals >= 350.0) if fmt == "odi" else np.zeros(len(test_rows), dtype=bool)
    normal = (~all_out) & (~blow_350)

    def _mae(mask: np.ndarray) -> float | None:
        return round(float(np.mean(np.abs(actuals[mask] - preds[mask]))), 2) if int(mask.sum()) > 0 else None

    out: dict[str, Any] = {
        "model": name,
        "mae": base["mae"],
        "median_ae": base["median_ae"],
        "bias": base["bias_actual_minus_pred"],
        "within_tol_pct": base[f"within_{int(tol)}_runs_pct"],
        "normal_mae": _mae(normal),
        "all_out_mae": _mae(all_out),
    }
    if fmt == "odi":
        out["odi_350_plus_mae"] = _mae(blow_350)
    return out


def _run_t20i(all_rows: list[RichMatch1st], venues_geo: dict[str, Any], fb_cfg: FallbackConfig) -> dict[str, Any]:
    pool = sorted(
        [
            r for r in all_rows
            if r.match_format == "t20" and r.is_clean_full and (
                (r.is_international and r.is_top10_pair) or r.source_id in ("wbbl", "wpl", "w_hundred")
            )
        ],
        key=lambda x: (x.match_date, x.match_id),
    )
    intl_t10 = [r for r in pool if r.is_international and r.is_top10_pair]
    test_rows = intl_t10[-120:]
    test_ids = {r.match_id for r in test_rows}
    cut = min(r.match_date for r in test_rows)
    cut_dt = _parse_date(cut) or datetime(2024, 10, 17)
    train_rows = [r for r in pool if r.match_date < cut and r.match_id not in test_ids]
    train_intl_t10 = [r for r in intl_t10 if r.match_date < cut and r.match_id not in test_ids]
    actuals = np.array([r.norm_total_runs for r in test_rows], dtype=float)

    train_w = _recency_weights(train_rows, cut_dt, 180.0) * np.array([1.0 if r.is_international else 0.50 for r in train_rows])
    preds_base, _, base_pool_mean = _fit_predict_lookup(train_rows, train_w, test_rows, "t20", venues_geo, fb_cfg)
    preds_era, trace = _apply_causal_era_anchor(train_intl_t10, test_rows, preds_base, base_pool_mean, "t20", bias_window=30, shrink=0.70)
    era_means = np.array([t["era_mean"] for t in trace], dtype=float)

    collapse_diff, _tier_gap, venue_delta = _compute_causal_team_rates(train_intl_t10, test_rows, "t20")

    # (a) Huber/L1 + Bowling-Tier Collapse Damper
    y_tr = np.array([r.norm_total_runs for r in train_rows], dtype=float)
    hub = WeightedHuberRidge(alpha=15.0, delta=18.0).fit(train_rows, y_tr, train_w, cut_dt, include_toss=False)
    p_hub_raw = hub.predict(test_rows, cut_dt)
    hub_pool_mean = float(np.sum(y_tr * train_w) / (float(train_w.sum()) or 1.0))
    p_hub_era, _ = _apply_causal_era_anchor(train_intl_t10, test_rows, p_hub_raw, hub_pool_mean, "t20", bias_window=30, shrink=0.70)
    # Collapse damper: shift down proportionally when collapse_diff > 0 (more collapse-prone than avg)
    damper_t20 = np.clip(-65.0 * np.maximum(collapse_diff, 0.0), -10.0, 0.0)
    p_hub_damped = p_hub_era + damper_t20

    # (b) Recency-Weighted Venue + Era Blend
    # Blend Era/Bias-Anchored (70%) with causal 180d venue-anchored era mean (30%)
    p_ven_era = 0.70 * preds_era + 0.30 * (era_means + venue_delta)

    # Also check Era + Collapse Damper directly (isolating damper without Huber)
    p_era_damped = preds_era + damper_t20

    models = [
        _summarize("Ref: Era/Bias-Anchored", preds_era, actuals, test_rows, "t20", 15.0),
        _summarize("(a) Huber/L1 + Collapse Damper", p_hub_damped, actuals, test_rows, "t20", 15.0),
        _summarize("(b) Venue-180d + Era Blend", p_ven_era, actuals, test_rows, "t20", 15.0),
        _summarize("Ablation: Era + Collapse Damper", p_era_damped, actuals, test_rows, "t20", 15.0),
    ]
    return {"format": "t20", "holdout_n": len(test_rows), "models": models}


def _run_odi(all_rows: list[RichMatch1st], venues_geo: dict[str, Any], fb_cfg: FallbackConfig) -> dict[str, Any]:
    pool = sorted(
        [r for r in all_rows if r.match_format == "odi" and r.is_clean_full and r.is_international and r.is_top10_pair],
        key=lambda x: (x.match_date, x.match_id),
    )
    test_rows = pool[-100:]
    test_ids = {r.match_id for r in test_rows}
    cut = min(r.match_date for r in test_rows)
    cut_dt = _parse_date(cut) or datetime(2025, 4, 13)
    train_rows = [r for r in pool if r.match_date < cut and r.match_id not in test_ids]
    actuals = np.array([r.norm_total_runs for r in test_rows], dtype=float)

    train_w = _recency_weights(train_rows, cut_dt, 180.0)
    _, _, base_pool_mean = _fit_predict_lookup(train_rows, train_w, test_rows, "odi", venues_geo, fb_cfg)
    preds_h2h = _fit_predict_h2h_venue_capped(train_rows, train_w, test_rows, "odi", venues_geo, fb_cfg)
    preds_era, _ = _apply_causal_era_anchor(train_rows, test_rows, preds_h2h, base_pool_mean, "odi", bias_window=30, shrink=0.70)

    collapse_diff, tier_gap, venue_delta = _compute_causal_team_rates(train_rows, test_rows, "odi")

    # (a) Tier-gap / mismatch blowout feature for 350+ totals (hinge boost above +12 run gap)
    mismatch_boost = np.clip(0.45 * np.maximum(tier_gap - 12.0, 0.0), 0.0, 28.0)
    p_mismatch = preds_era + mismatch_boost

    # (b) Collapse-rate damper for all-out innings (when combined all-out rate exceeds baseline)
    collapse_damp = np.clip(-90.0 * np.maximum(collapse_diff, 0.0), -22.0, 0.0)
    p_collapse = preds_era + collapse_damp

    # (c) Combined Tier-Gap + Collapse Damper
    p_combined = preds_era + mismatch_boost + collapse_damp

    models = [
        _summarize("Ref: Era/Bias-Anchored", preds_era, actuals, test_rows, "odi", 25.0),
        _summarize("(a) Era + Tier-Gap Blowout", p_mismatch, actuals, test_rows, "odi", 25.0),
        _summarize("(b) Era + Collapse Damper", p_collapse, actuals, test_rows, "odi", 25.0),
        _summarize("(c) Era + Tier-Gap + Collapse", p_combined, actuals, test_rows, "odi", 25.0),
        _summarize("Ref: H2H+Venue-Capped (34.5 Med)", preds_h2h, actuals, test_rows, "odi", 25.0),
    ]
    return {"format": "odi", "holdout_n": len(test_rows), "models": models}


def _print_table(title: str, models: list[dict[str, Any]], is_odi: bool) -> None:
    print(f"\n=== {title} ===")
    tol_lbl = "+-25%" if is_odi else "+-15%"
    extra_hdr = f" | {'350+':>6}" if is_odi else ""
    hdr = f"{'Model':<32} | {'MAE':>6} | {'MedAE':>6} | {'Bias':>7} | {tol_lbl:>6} | {'Norm':>6} | {'AllOut':>6}{extra_hdr}"
    print(hdr)
    print("-" * len(hdr))
    for m in models:
        extra = f" | {m['odi_350_plus_mae']:6.2f}" if is_odi and m.get("odi_350_plus_mae") is not None else ""
        print(
            f"{m['model']:<32} | {m['mae']:6.2f} | {m['median_ae']:6.2f} | {m['bias']:+7.2f} | "
            f"{m['within_tol_pct']:5.1f}% | {m['normal_mae']:6.2f} | {m['all_out_mae']:6.2f}{extra}"
        )


def main() -> None:
    cfg = load_config()
    scope = TeamScopeConfig.from_config(cfg)
    venues_geo = load_venues_geo(cfg.resolve_path("venues_geo_csv"))
    fb_cfg = FallbackConfig.from_settings(cfg.settings)
    all_rows, _ = _load_all_feeds(cfg, scope)

    t20_res = _run_t20i(all_rows, venues_geo, fb_cfg)
    odi_res = _run_odi(all_rows, venues_geo, fb_cfg)

    _print_table("WOMEN'S T20I REGIME ABLATIONS (Target to beat: MAE 25.62)", t20_res["models"], is_odi=False)
    _print_table("WOMEN'S ODI  REGIME ABLATIONS (Target to beat: MAE 50.38 / MedAE 34.50)", odi_res["models"], is_odi=True)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "t20i": t20_res,
        "odi": odi_res,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved results to {OUT_PATH}")


if __name__ == "__main__":
    main()
