"""Targeted follow-up experiment: naive baseline audit, Powerplay-only models, and causal SD calibration.

DOES NOT push to GitHub, modify production YAML configs, or modify `src/wcm/modeling/predict.py`.

Uses the exact same zero-leakage holdouts as `experiments/rigorous_benchmark.py`:
- Last 120 clean full-length top-10 Women's T20I matches
- Last 100 clean full-length top-10 Women's ODI matches
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from experiments.rigorous_benchmark import (  # noqa: E402
    RichMatch1st,
    WeightedRidge,
    _fit_predict_lookup,
    _load_all_feeds,
    _parse_date,
    _recency_weights,
)
from wcm.config import load_config  # noqa: E402
from wcm.enrichment.weather import load_venues_geo  # noqa: E402
from wcm.features.team_scope import TeamScopeConfig  # noqa: E402
from wcm.features.venue_fallback import FallbackConfig, resolve_venue_baseline  # noqa: E402


OUT_PATH = ROOT_DIR / "data" / "processed" / "powerplay_calibration.json"


def _fit_predict_lookup_target(
    train_rows: list[RichMatch1st],
    train_y: np.ndarray,
    train_weights: np.ndarray,
    test_rows: list[RichMatch1st],
    fmt: str,
    venues_geo: dict[str, Any],
    fb_cfg: FallbackConfig,
) -> tuple[np.ndarray, float, float]:
    """Hierarchical weighted lookup for an arbitrary target vector (e.g., Powerplay runs)."""
    w = np.asarray(train_weights, dtype=float)
    w_sum = float(w.sum()) or 1.0
    g_mean = float(np.sum(train_y * w) / w_sum)
    g_var = float(np.sum(w * (train_y - g_mean) ** 2) / w_sum)
    g_sd = math.sqrt(max(g_var, 1e-6))

    bat_v: dict[str, float] = {}
    bat_w: dict[str, float] = {}
    bowl_v: dict[str, float] = {}
    bowl_w: dict[str, float] = {}
    v_v: dict[str, float] = {}
    v_w: dict[str, float] = {}
    v_sq: dict[str, float] = {}
    c_v: dict[str, float] = {}
    c_w: dict[str, float] = {}
    reg_v: dict[str, float] = {}
    reg_w: dict[str, float] = {}

    for r, y_val, wf in zip(train_rows, train_y, w):
        y = float(y_val)
        wt = float(wf)
        bat_v[r.batting_team] = bat_v.get(r.batting_team, 0.0) + y * wt
        bat_w[r.batting_team] = bat_w.get(r.batting_team, 0.0) + wt
        bowl_v[r.bowling_team] = bowl_v.get(r.bowling_team, 0.0) + y * wt
        bowl_w[r.bowling_team] = bowl_w.get(r.bowling_team, 0.0) + wt
        vk = r.venue.strip().lower()
        v_v[vk] = v_v.get(vk, 0.0) + y * wt
        v_w[vk] = v_w.get(vk, 0.0) + wt
        v_sq[vk] = v_sq.get(vk, 0.0) + (y * y) * wt
        geo = venues_geo.get(vk)
        if geo is not None:
            ck = geo.country.strip().lower()
            rk = geo.region.strip().lower()
            c_v[ck] = c_v.get(ck, 0.0) + y * wt
            c_w[ck] = c_w.get(ck, 0.0) + wt
            reg_v[rk] = reg_v.get(rk, 0.0) + y * wt
            reg_w[rk] = reg_w.get(rk, 0.0) + wt

    bat_off = {k: (bat_v[k] / bat_w[k] - g_mean) * (bat_w[k] / (bat_w[k] + 4.0)) for k in bat_v}
    bowl_off = {k: (bowl_v[k] / bowl_w[k] - g_mean) * (bowl_w[k] / (bowl_w[k] + 4.0)) for k in bowl_v}
    c_avg = {k: c_v[k] / c_w[k] for k in c_v if c_w[k] > 0}
    reg_avg = {k: reg_v[k] / reg_w[k] for k in reg_v if reg_w[k] > 0}

    venue_stats = {}
    for vk in v_v:
        wn = v_w[vk]
        vm = v_v[vk] / wn
        vv = max(0.0, v_sq[vk] / wn - vm * vm)
        venue_stats[vk] = {
            "effective_matches_1st": wn,
            "opp_adj_par_1st": vm,
            "sd_1st": math.sqrt(vv) if wn > 1.5 else g_sd,
        }

    preds = []
    for r in test_rows:
        res = resolve_venue_baseline(
            venue_name=r.venue,
            match_format=fmt,
            venue_stats=venue_stats,
            country_averages=c_avg,
            region_averages=reg_avg,
            global_avg=g_mean,
            global_sd=g_sd,
            venue_geo=venues_geo.get(r.venue.strip().lower()),
            fallback_cfg=fb_cfg,
        )
        preds.append(res.par_score_1st_innings + bat_off.get(r.batting_team, 0.0) + bowl_off.get(r.bowling_team, 0.0))

    train_preds = np.array([
        (v_v[r.venue.strip().lower()] / v_w[r.venue.strip().lower()])
        + bat_off.get(r.batting_team, 0.0)
        + bowl_off.get(r.bowling_team, 0.0)
        for r in train_rows
    ])
    res_var = float(np.sum(w * (train_y - train_preds) ** 2) / w_sum)
    return np.array(preds, dtype=float), math.sqrt(max(res_var, 0.5)), g_mean


def _causal_sd_calibration(
    errors: np.ndarray,
    base_sd: float,
    prior_residuals: np.ndarray | None = None,
    window: int = 40,
) -> tuple[float, float, float]:
    """Walk-forward strictly causal residual SD multiplier using past errors ONLY.

    Example:
        If `base_sd = 20.0` (from training fit) and the rolling RMS of the last
        40 realized out-of-sample errors is `28.0`, then `scale_t = 28.0 / 20.0 = 1.40`.
        The next prediction uses `sd_t = 20.0 * 1.40 = 28.0`.
    """
    buf: list[float] = list(prior_residuals[-window:]) if prior_residuals is not None and len(prior_residuals) > 0 else []
    raw_in = 0
    cal_in = 0
    multipliers: list[float] = []

    for err in errors:
        e = float(err)
        if abs(e) <= base_sd:
            raw_in += 1

        if len(buf) >= 10:
            rolling_rms = math.sqrt(float(np.mean(np.square(buf))))
            mult = max(0.75, min(2.00, rolling_rms / max(base_sd, 1e-6)))
        else:
            mult = 1.0

        multipliers.append(mult)
        if abs(e) <= base_sd * mult:
            cal_in += 1

        buf.append(e)
        if len(buf) > window:
            buf.pop(0)

    n = max(1, len(errors))
    return (
        round(raw_in / n * 100.0, 2),
        round(cal_in / n * 100.0, 2),
        round(float(np.mean(multipliers)), 3),
    )


def _metrics_row(
    label: str,
    target_kind: str,
    half_life: float,
    preds: np.ndarray,
    actuals: np.ndarray,
    fixed_naive_mean: float,
    base_sd: float,
    seed_residuals: np.ndarray | None = None,
) -> dict[str, Any]:
    errors = preds - actuals
    mae = float(np.mean(np.abs(errors)))
    naive_mae = float(np.mean(np.abs(fixed_naive_mean - actuals)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    bias = float(np.mean(errors))
    over_rate = float(np.mean(actuals > preds)) * 100.0
    raw_cov, cal_cov, mean_mult = _causal_sd_calibration(errors, base_sd, prior_residuals=seed_residuals, window=40)
    return {
        "model": label,
        "target": target_kind,
        "half_life_days": int(half_life),
        "mae": round(mae, 3),
        "fixed_naive_mae": round(naive_mae, 3),
        "beat_naive_by": round(naive_mae - mae, 3),
        "rmse": round(rmse, 3),
        "mean_bias": round(bias, 3),
        "over_rate_pct": round(over_rate, 2),
        "base_sd": round(base_sd, 2),
        "raw_1s_cov_pct": raw_cov,
        "causal_sd_mult": mean_mult,
        "cal_1s_cov_pct": cal_cov,
    }


def _evaluate_t20(
    all_rows: list[RichMatch1st],
    venues_geo: dict[str, Any],
    fb_cfg: FallbackConfig,
) -> dict[str, Any]:
    clean_intl_top10 = sorted(
        [r for r in all_rows if r.match_format == "t20" and r.is_international and r.is_top10_pair and r.is_clean_full],
        key=lambda x: (x.match_date, x.match_id),
    )
    test_rows = clean_intl_top10[-120:]
    test_ids = {r.match_id for r in test_rows}
    cutoff_date = min(r.match_date for r in test_rows)
    cutoff_dt = _parse_date(cutoff_date) or datetime(2024, 10, 17)

    train_intl_top10 = [r for r in clean_intl_top10 if r.match_date < cutoff_date and r.match_id not in test_ids]
    seen: set[str] = set()
    train_pooled: list[RichMatch1st] = []
    for r in all_rows:
        if r.match_format == "t20" and r.is_clean_full and r.match_date < cutoff_date and r.match_id not in test_ids:
            if r.match_id not in seen:
                seen.add(r.match_id)
                train_pooled.append(r)

    # Verify naive mean discrepancy from rigorous_benchmark.json
    w_intl_180 = _recency_weights(train_intl_top10, cutoff_dt, 180.0)
    fixed_naive_mean_full = float(np.sum(np.array([r.norm_total_runs for r in train_intl_top10]) * w_intl_180) / w_intl_180.sum())
    fixed_naive_mean_pp = float(np.sum(np.array([r.pp_runs for r in train_intl_top10]) * w_intl_180) / w_intl_180.sum())

    w_pool_180 = _recency_weights(train_pooled, cutoff_dt, 180.0) * np.array(
        [1.0 if r.is_international else 0.50 for r in train_pooled], dtype=float
    )
    pooled_global_mean = float(np.sum(np.array([r.norm_total_runs for r in train_pooled]) * w_pool_180) / w_pool_180.sum())

    act_full = np.array([r.norm_total_runs for r in test_rows], dtype=float)
    act_pp = np.array([r.pp_runs for r in test_rows], dtype=float)
    fixed_naive_mae_full = float(np.mean(np.abs(fixed_naive_mean_full - act_full)))
    pooled_naive_mae_full = float(np.mean(np.abs(pooled_global_mean - act_full)))

    # Seed causal rolling SD buffer from last 40 pre-cutoff top-10 international matches
    recent_intl_seed = train_intl_top10[-40:]
    results: list[dict[str, Any]] = []

    # Exact 36-ball Powerplay pool (exclude 25-ball w_hundred PP)
    train_pp_pool = [r for r in train_pooled if r.source_id != "w_hundred"]

    for hl in (90.0, 120.0, 180.0):
        # Full-innings Model B (pooled w=0.50)
        w_full = _recency_weights(train_pooled, cutoff_dt, hl) * np.array(
            [1.0 if r.is_international else 0.50 for r in train_pooled], dtype=float
        )
        p_full, sd_full, _ = _fit_predict_lookup(train_pooled, w_full, test_rows, "t20", venues_geo, fb_cfg)
        seed_p_full, _, _ = _fit_predict_lookup(train_pooled, w_full, recent_intl_seed, "t20", venues_geo, fb_cfg)
        seed_err_full = seed_p_full - np.array([r.norm_total_runs for r in recent_intl_seed], dtype=float)
        results.append(
            _metrics_row(f"Model B Full (w=0.50, {int(hl)}d)", "full_20ov", hl, p_full, act_full, fixed_naive_mean_full, sd_full, seed_err_full)
        )

        # Powerplay-only Model B (overs 1-6, pooled w=0.50, exact 36-ball PP)
        w_pp = _recency_weights(train_pp_pool, cutoff_dt, hl) * np.array(
            [1.0 if r.is_international else 0.50 for r in train_pp_pool], dtype=float
        )
        y_pp_train = np.array([r.pp_runs for r in train_pp_pool], dtype=float)
        p_pp, sd_pp, _ = _fit_predict_lookup_target(train_pp_pool, y_pp_train, w_pp, test_rows, "t20", venues_geo, fb_cfg)
        seed_p_pp, _, _ = _fit_predict_lookup_target(train_pp_pool, y_pp_train, w_pp, recent_intl_seed, "t20", venues_geo, fb_cfg)
        seed_err_pp = seed_p_pp - np.array([r.pp_runs for r in recent_intl_seed], dtype=float)
        results.append(
            _metrics_row(f"Model B PP 1-6 (w=0.50, {int(hl)}d)", "pp_1_6", hl, p_pp, act_pp, fixed_naive_mean_pp, sd_pp, seed_err_pp)
        )

    # Also report Model A (180d top-10 intl) against the same fixed naive baseline for apples-to-apples comparison
    p_a, sd_a, _ = _fit_predict_lookup(train_intl_top10, w_intl_180, test_rows, "t20", venues_geo, fb_cfg)
    model_a_row = _metrics_row("Model A Full (Top-10 Intl, 180d)", "full_20ov", 180.0, p_a, act_full, fixed_naive_mean_full, sd_a)

    return {
        "naive_baseline_audit": {
            "fixed_top10_intl_180d_mean": round(fixed_naive_mean_full, 2),
            "fixed_top10_intl_180d_naive_mae": round(fixed_naive_mae_full, 3),
            "pooled_all_t20_180d_mean": round(pooled_global_mean, 2),
            "pooled_all_t20_180d_naive_mae": round(pooled_naive_mae_full, 3),
            "explanation": (
                "In rigorous_benchmark.py, _fit_predict_lookup returned each training pool's own weighted global mean. "
                f"Model B pooled lower-scoring associate T20Is (mean {pooled_global_mean:.1f} vs top-10 intl {fixed_naive_mean_full:.1f}), "
                f"inflating Model B's reported naive MAE from {fixed_naive_mae_full:.2f} to {pooled_naive_mae_full:.2f}. "
                "Below, every model is compared against the single fixed top-10 international 180d naive mean."
            ),
            "fixed_pp_1_6_naive_mean": round(fixed_naive_mean_pp, 2),
        },
        "model_a_reference": model_a_row,
        "rows": results,
    }


def _evaluate_odi(
    all_rows: list[RichMatch1st],
    venues_geo: dict[str, Any],
    fb_cfg: FallbackConfig,
) -> dict[str, Any]:
    clean_intl_top10 = sorted(
        [r for r in all_rows if r.match_format == "odi" and r.is_international and r.is_top10_pair and r.is_clean_full],
        key=lambda x: (x.match_date, x.match_id),
    )
    test_rows = clean_intl_top10[-100:]
    test_ids = {r.match_id for r in test_rows}
    cutoff_date = min(r.match_date for r in test_rows)
    cutoff_dt = _parse_date(cutoff_date) or datetime(2025, 4, 13)

    train_intl_top10 = [r for r in clean_intl_top10 if r.match_date < cutoff_date and r.match_id not in test_ids]
    seen: set[str] = set()
    train_pooled: list[RichMatch1st] = []
    for r in all_rows:
        if r.match_format == "odi" and r.is_clean_full and r.match_date < cutoff_date and r.match_id not in test_ids:
            if r.match_id not in seen:
                seen.add(r.match_id)
                train_pooled.append(r)

    w_intl_180 = _recency_weights(train_intl_top10, cutoff_dt, 180.0)
    fixed_naive_mean_full = float(np.sum(np.array([r.norm_total_runs for r in train_intl_top10]) * w_intl_180) / w_intl_180.sum())
    fixed_naive_mean_pp = float(np.sum(np.array([r.pp_runs for r in train_intl_top10]) * w_intl_180) / w_intl_180.sum())

    act_full = np.array([r.norm_total_runs for r in test_rows], dtype=float)
    act_pp = np.array([r.pp_runs for r in test_rows], dtype=float)
    recent_intl_seed = train_intl_top10[-40:]
    results: list[dict[str, Any]] = []

    for hl in (90.0, 120.0, 180.0):
        w_pool = _recency_weights(train_pooled, cutoff_dt, hl)

        # Full-innings Model E (run-rate + wickets, alpha=5 from benchmark)
        m_wkts = WeightedRidge(alpha=5.0).fit(train_pooled, np.array([r.wickets_lost for r in train_pooled], dtype=float), w_pool, cutoff_dt)
        pw_tr = np.clip(m_wkts.predict(train_pooled, cutoff_dt), 1.0, 10.0)
        m_rr = WeightedRidge(alpha=5.0).fit(train_pooled, np.array([r.run_rate for r in train_pooled], dtype=float), w_pool, cutoff_dt, extra_col=pw_tr)

        pw_te = np.clip(m_wkts.predict(test_rows, cutoff_dt), 1.0, 10.0)
        p_full = np.clip(m_rr.predict(test_rows, cutoff_dt, extra_col=pw_te) * 50.0, 70.0, 420.0)
        sd_full = m_rr.residual_sd * 50.0

        pw_sd = np.clip(m_wkts.predict(recent_intl_seed, cutoff_dt), 1.0, 10.0)
        seed_err_full = (m_rr.predict(recent_intl_seed, cutoff_dt, extra_col=pw_sd) * 50.0) - np.array([r.norm_total_runs for r in recent_intl_seed], dtype=float)
        results.append(
            _metrics_row(f"Model E Full (RR+Wkts, {int(hl)}d)", "full_50ov", hl, p_full, act_full, fixed_naive_mean_full, sd_full, seed_err_full)
        )

        # Powerplay-only Model E (overs 1-10: PP run rate + PP wickets)
        y_pp_wkts = np.array([r.pp_wkts for r in train_pooled], dtype=float)
        y_pp_rr = np.array([r.pp_runs / 10.0 for r in train_pooled], dtype=float)
        m_pp_w = WeightedRidge(alpha=5.0).fit(train_pooled, y_pp_wkts, w_pool, cutoff_dt)
        ppw_tr = np.clip(m_pp_w.predict(train_pooled, cutoff_dt), 0.0, 10.0)
        m_pp_rr = WeightedRidge(alpha=5.0).fit(train_pooled, y_pp_rr, w_pool, cutoff_dt, extra_col=ppw_tr)

        ppw_te = np.clip(m_pp_w.predict(test_rows, cutoff_dt), 0.0, 10.0)
        p_pp = np.clip(m_pp_rr.predict(test_rows, cutoff_dt, extra_col=ppw_te) * 10.0, 10.0, 120.0)
        sd_pp = m_pp_rr.residual_sd * 10.0

        ppw_sd = np.clip(m_pp_w.predict(recent_intl_seed, cutoff_dt), 0.0, 10.0)
        seed_err_pp = (m_pp_rr.predict(recent_intl_seed, cutoff_dt, extra_col=ppw_sd) * 10.0) - np.array([r.pp_runs for r in recent_intl_seed], dtype=float)
        results.append(
            _metrics_row(f"Model E PP 1-10 (RR+Wkts, {int(hl)}d)", "pp_1_10", hl, p_pp, act_pp, fixed_naive_mean_pp, sd_pp, seed_err_pp)
        )

    return {
        "fixed_naive_baselines": {
            "full_50ov_180d_mean": round(fixed_naive_mean_full, 2),
            "pp_1_10_180d_mean": round(fixed_naive_mean_pp, 2),
        },
        "rows": results,
    }


def _print_compact_table(title: str, rows: list[dict[str, Any]]) -> None:
    print(f"\n=== {title} ===")
    hdr = f"{'Model':<34} | {'Target':<9} | {'MAE':>6} | {'Naive':>6} | {'Beat':>6} | {'RMSE':>6} | {'Bias':>7} | {'Raw1s%':>6} | {'Mult':>5} | {'Cal1s%':>6}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r['model']:<34} | {r['target']:<9} | {r['mae']:6.2f} | {r['fixed_naive_mae']:6.2f} | "
            f"{r['beat_naive_by']:+6.2f} | {r['rmse']:6.2f} | {r['mean_bias']:+7.2f} | "
            f"{r['raw_1s_cov_pct']:5.1f}% | {r['causal_sd_mult']:5.2f} | {r['cal_1s_cov_pct']:5.1f}%"
        )


def main() -> None:
    cfg = load_config()
    scope = TeamScopeConfig.from_config(cfg)
    venues_geo = load_venues_geo(cfg.resolve_path("venues_geo_csv"))
    fb_cfg = FallbackConfig.from_settings(cfg.settings)

    all_rows, _ = _load_all_feeds(cfg, scope)
    t20_res = _evaluate_t20(all_rows, venues_geo, fb_cfg)
    odi_res = _evaluate_odi(all_rows, venues_geo, fb_cfg)

    print("1. Naive MAE Discrepancy Check (T20I Model A vs Model B):")
    print("   " + t20_res["naive_baseline_audit"]["explanation"])

    _print_compact_table("WOMEN'S T20I (Holdout=120 clean top-10, Fixed Top-10 Intl 180d Naive)", [t20_res["model_a_reference"]] + t20_res["rows"])
    _print_compact_table("WOMEN'S ODI  (Holdout=100 clean top-10, Fixed Top-10 Intl 180d Naive)", odi_res["rows"])

    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "t20i": t20_res,
        "odi": odi_res,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved results to {OUT_PATH}")


if __name__ == "__main__":
    main()
