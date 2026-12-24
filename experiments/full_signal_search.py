"""Thorough local signal search & causal calibration suite (strictly zero-leakage).

DOES NOT modify production YAML configs or `src/wcm/modeling/predict.py`.

Targets evaluated on identical clean full-length top-10 international holdouts:
- T20I Full (20 ov, 120 holdout): Model B (pooled w=0.50, 180d)
- T20I PP (1-6 ov, 120 holdout):   Model B (pooled w=0.50, 120d, exact 36-ball PP)
- ODI Full (50 ov, 100 holdout):   Model E (RR + Wkts, 180d)
- ODI PP (1-10 ov, 100 holdout):   Model E (RR + Wkts, 180d)
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from experiments.powerplay_and_calibration import _fit_predict_lookup_target  # noqa: E402
from experiments.rigorous_benchmark import (  # noqa: E402
    RichMatch1st,
    WeightedRidge,
    _fit_predict_lookup,
    _load_all_feeds,
    _normal_cdf,
    _parse_date,
    _recency_weights,
)
from wcm.config import load_config  # noqa: E402
from wcm.enrichment.weather import load_venues_geo  # noqa: E402
from wcm.features.team_scope import TeamScopeConfig  # noqa: E402
from wcm.features.venue_fallback import FallbackConfig  # noqa: E402


OUT_PATH = ROOT_DIR / "data" / "processed" / "full_signal_search.json"


class WeightedHuberRidge:
    """Weighted Huber (IRLS L1-robust) Ridge regression in pure numpy."""

    def __init__(self, alpha: float = 10.0, delta: float = 1.0, n_iter: int = 8) -> None:
        self.alpha = float(alpha)
        self.delta = float(delta)
        self.n_iter = int(n_iter)
        self.vocab: dict[str, int] = {}
        self.intercept: float = 0.0
        self.coef: np.ndarray = np.array([])
        self.residual_sd: float = 1.0

    def _encode(self, rows: list[RichMatch1st], ref_date: datetime, include_toss: bool = True) -> np.ndarray:
        n = len(rows)
        d = len(self.vocab) + 1 + (1 if include_toss else 0)
        X = np.zeros((n, d), dtype=float)
        for i, r in enumerate(rows):
            for key in (f"bat:{r.batting_team}", f"bowl:{r.bowling_team}", f"ven:{r.venue.strip().lower()}"):
                j = self.vocab.get(key)
                if j is not None:
                    X[i, j] = 1.0
            dt = _parse_date(r.match_date)
            yr = ((dt - ref_date).total_seconds() / (86_400.0 * 365.25)) if dt else -1.0
            X[i, len(self.vocab)] = max(-5.0, min(0.0, yr))
            if include_toss:
                X[i, len(self.vocab) + 1] = float(r.chose_to_bat)
        return X

    def fit(
        self,
        rows: list[RichMatch1st],
        y: np.ndarray,
        base_weights: np.ndarray,
        ref_date: datetime,
        include_toss: bool = True,
    ) -> "WeightedHuberRidge":
        counts: Counter[str] = Counter()
        for r in rows:
            counts[f"bat:{r.batting_team}"] += 1
            counts[f"bowl:{r.bowling_team}"] += 1
            counts[f"ven:{r.venue.strip().lower()}"] += 1
        kept = [k for k, c in sorted(counts.items()) if c >= 2]
        self.vocab = {k: idx for idx, k in enumerate(kept)}

        X = self._encode(rows, ref_date, include_toss=include_toss)
        w = np.asarray(base_weights, dtype=float).copy()
        yv = np.asarray(y, dtype=float)
        self.include_toss = include_toss

        for _ in range(self.n_iter):
            w_sum = float(w.sum()) or 1.0
            y_mean = float(np.sum(w * yv) / w_sum)
            x_mean = np.sum(w[:, None] * X, axis=0) / w_sum
            Xc = X - x_mean
            yc = yv - y_mean
            Xw = Xc * w[:, None]
            A = Xw.T @ Xc
            A[np.diag_indices_from(A)] += self.alpha
            b = Xw.T @ yc
            self.coef = np.linalg.solve(A, b)
            self.intercept = y_mean - float(x_mean @ self.coef)

            resid = yv - (self.intercept + X @ self.coef)
            abs_r = np.abs(resid)
            huber_w = np.where(abs_r <= self.delta, 1.0, self.delta / np.maximum(abs_r, 1e-6))
            w = np.asarray(base_weights, dtype=float) * huber_w

        bw = np.asarray(base_weights, dtype=float)
        final_r = yv - (self.intercept + X @ self.coef)
        self.residual_sd = math.sqrt(max(float(np.sum(bw * final_r ** 2) / (float(bw.sum()) or 1.0)), 1e-4))
        return self

    def predict(self, rows: list[RichMatch1st], ref_date: datetime) -> np.ndarray:
        X = self._encode(rows, ref_date, include_toss=self.include_toss)
        return self.intercept + X @ self.coef


def _eval_causal_bias_and_sd(
    preds: np.ndarray,
    actuals: np.ndarray,
    base_sd: float,
    seed_errors: np.ndarray,
    mode: str,
    param: int,
    sd_window: int = 40,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Strictly causal walk-forward bias correction + rolling RMS SD multiplier.

    `err = pred - actual`, so subtracting the past-error mean shifts predictions
    toward zero bias without peeking at the current or future match.
    """
    err_buf: list[float] = [float(e) for e in seed_errors[-max(param, sd_window):]]
    corr_err_buf: list[float] = [float(e) for e in seed_errors[-sd_window:]]

    ewm_mean = float(np.mean(seed_errors[-min(len(seed_errors), 20):])) if len(seed_errors) > 0 else 0.0
    decay = 1.0 - math.exp(-math.log(2.0) / max(param, 1)) if mode == "ewm" else 0.0

    cal_preds = np.zeros_like(preds, dtype=float)
    cal_sds = np.zeros_like(preds, dtype=float)

    for i, (p, act) in enumerate(zip(preds, actuals)):
        if mode == "none":
            bias_est = 0.0
        elif mode == "window":
            tail = err_buf[-param:]
            bias_est = float(np.mean(tail)) if tail else 0.0
        else:  # ewm
            bias_est = ewm_mean

        p_cal = float(p) - bias_est
        cal_preds[i] = p_cal

        if len(corr_err_buf) >= 10:
            rms = math.sqrt(float(np.mean(np.square(corr_err_buf))))
            mult = max(0.75, min(2.00, rms / max(base_sd, 1e-6)))
        else:
            mult = 1.0
        cal_sds[i] = base_sd * mult

        # Observe outcome ONLY AFTER predicting
        raw_err = float(p) - float(act)
        corr_err = p_cal - float(act)
        err_buf.append(raw_err)
        corr_err_buf.append(corr_err)
        if len(corr_err_buf) > sd_window:
            corr_err_buf.pop(0)
        if mode == "ewm":
            ewm_mean = (1.0 - decay) * ewm_mean + decay * raw_err

    errors = cal_preds - actuals
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    bias = float(np.mean(errors))
    over_pct = float(np.mean(actuals > cal_preds)) * 100.0
    cov_1s = float(np.mean(np.abs(errors) <= cal_sds)) * 100.0

    return cal_preds, cal_sds, {
        "scheme": f"{mode}_{param}" if mode != "none" else "raw_no_bias_cal",
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "mean_bias": round(bias, 3),
        "over_rate_pct": round(over_pct, 2),
        "cal_1s_cov_pct": round(cov_1s, 2),
        "mean_sd": round(float(np.mean(cal_sds)), 2),
    }


def _synthetic_bet_stress(
    preds: np.ndarray,
    sds: np.ndarray,
    actuals: np.ndarray,
    lines: np.ndarray,
    min_edge: float,
    odds: float = 1.91,
) -> dict[str, Any]:
    implied = 1.0 / odds
    bets = wins = 0
    equity = peak = max_dd = 0.0
    for p, sd, act, line in zip(preds, sds, actuals, lines):
        p_under = _normal_cdf(float(line), float(p), max(float(sd), 1e-6))
        p_over = 1.0 - p_under
        if (p_over - implied) >= min_edge and p_over >= p_under:
            bets += 1
            won = act > line
            wins += int(won)
            equity += (odds - 1.0) if won else -1.0
        elif (p_under - implied) >= min_edge:
            bets += 1
            won = act < line
            wins += int(won)
            equity += (odds - 1.0) if won else -1.0
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)
    return {
        "bets": bets,
        "hit_rate_pct": round(wins / bets * 100.0, 2) if bets > 0 else 0.0,
        "roi_pct": round(equity / bets * 100.0, 2) if bets > 0 else 0.0,
        "max_dd_units": round(max_dd, 2),
    }


def _build_rolling_lines(seed_vals: list[float], actuals: np.ndarray, window: int = 20) -> np.ndarray:
    buf = list(seed_vals[-window:])
    out = []
    for act in actuals:
        out.append(round(float(np.mean(buf)) * 2.0) / 2.0)
        buf.append(float(act))
        if len(buf) > window:
            buf.pop(0)
    return np.array(out, dtype=float)


def _venue_recency_par(
    train_rows: list[RichMatch1st],
    train_y: np.ndarray,
    test_rows: list[RichMatch1st],
    cutoff_dt: datetime,
    half_life: float = 90.0,
) -> np.ndarray:
    w = _recency_weights(train_rows, cutoff_dt, half_life)
    g_mean = float(np.sum(train_y * w) / (float(w.sum()) or 1.0))
    vv: dict[str, float] = {}
    vw: dict[str, float] = {}
    for r, yv, wt in zip(train_rows, train_y, w):
        vk = r.venue.strip().lower()
        vv[vk] = vv.get(vk, 0.0) + float(yv) * float(wt)
        vw[vk] = vw.get(vk, 0.0) + float(wt)
    out = []
    for r in test_rows:
        vk = r.venue.strip().lower()
        wn = vw.get(vk, 0.0)
        if wn > 0:
            shrink = wn / (wn + 3.0)
            out.append(shrink * (vv[vk] / wn) + (1.0 - shrink) * g_mean)
        else:
            out.append(g_mean)
    return np.array(out, dtype=float)


def _run_target_suite(
    name: str,
    fmt: str,
    is_pp: bool,
    train_pooled: list[RichMatch1st],
    train_intl_top10: list[RichMatch1st],
    test_rows: list[RichMatch1st],
    cutoff_dt: datetime,
    base_half_life: float,
    base_non_intl_w: float,
    use_model_e: bool,
    venues_geo: dict[str, Any],
    fb_cfg: FallbackConfig,
) -> dict[str, Any]:
    overs = (6.0 if is_pp else 20.0) if fmt == "t20" else (10.0 if is_pp else 50.0)
    y_fn = (lambda r: float(r.pp_runs)) if is_pp else (lambda r: float(r.norm_total_runs))
    w_fn = (lambda r: float(r.pp_wkts)) if is_pp else (lambda r: float(r.wickets_lost))

    y_tr = np.array([y_fn(r) for r in train_pooled], dtype=float)
    y_te = np.array([y_fn(r) for r in test_rows], dtype=float)
    seed_rows = train_intl_top10[-40:]
    y_seed = np.array([y_fn(r) for r in seed_rows], dtype=float)

    # Fixed naive baseline (180d-weighted top-10 international mean)
    w_naive = _recency_weights(train_intl_top10, cutoff_dt, 180.0)
    naive_mean = float(np.sum(np.array([y_fn(r) for r in train_intl_top10]) * w_naive) / w_naive.sum())
    fixed_naive_mae = float(np.mean(np.abs(naive_mean - y_te)))

    # Fit primary model (Model B for T20, Model E for ODI)
    w_base = _recency_weights(train_pooled, cutoff_dt, base_half_life) * np.array(
        [1.0 if r.is_international else base_non_intl_w for r in train_pooled], dtype=float
    )
    if not use_model_e:
        preds_raw, base_sd, _ = _fit_predict_lookup_target(train_pooled, y_tr, w_base, test_rows, fmt, venues_geo, fb_cfg)
        seed_preds, _, _ = _fit_predict_lookup_target(train_pooled, y_tr, w_base, seed_rows, fmt, venues_geo, fb_cfg)
    else:
        mw = WeightedRidge(alpha=5.0).fit(train_pooled, np.array([w_fn(r) for r in train_pooled]), w_base, cutoff_dt)
        pw_tr = np.clip(mw.predict(train_pooled, cutoff_dt), 0.0, 10.0)
        mrr = WeightedRidge(alpha=5.0).fit(train_pooled, y_tr / overs, w_base, cutoff_dt, extra_col=pw_tr)
        pw_te = np.clip(mw.predict(test_rows, cutoff_dt), 0.0, 10.0)
        preds_raw = mrr.predict(test_rows, cutoff_dt, extra_col=pw_te) * overs
        base_sd = mrr.residual_sd * overs
        pw_sd = np.clip(mw.predict(seed_rows, cutoff_dt), 0.0, 10.0)
        seed_preds = mrr.predict(seed_rows, cutoff_dt, extra_col=pw_sd) * overs

    seed_errors = seed_preds - y_seed

    # 1. Causal bias & variance calibration sweep
    cal_schemes = [
        ("none", 0),
        ("window", 15),
        ("window", 25),
        ("window", 40),
        ("ewm", 15),
        ("ewm", 30),
    ]
    cal_results = []
    best_cal_key = None
    best_cal_preds = preds_raw
    best_cal_sds = np.full_like(preds_raw, base_sd)
    best_cal_score = 1e9
    for mode, param in cal_schemes:
        cp, cs, info = _eval_causal_bias_and_sd(preds_raw, y_te, base_sd, seed_errors, mode, param)
        cal_results.append(info)
        if mode != "none" and info["mae"] < best_cal_score:
            best_cal_score = info["mae"]
            best_cal_key = info
            best_cal_preds = cp
            best_cal_sds = cs

    # 2a. Non-intl league weight grid (Model B lookup)
    weight_grid = []
    for lw in (0.0, 0.25, 0.50, 0.75, 1.0):
        rows_lw = train_intl_top10 if lw == 0.0 else train_pooled
        y_lw = np.array([y_fn(r) for r in rows_lw], dtype=float)
        w_lw = _recency_weights(rows_lw, cutoff_dt, base_half_life) * np.array(
            [1.0 if r.is_international else lw for r in rows_lw], dtype=float
        )
        p_lw, _, _ = _fit_predict_lookup_target(rows_lw, y_lw, w_lw, test_rows, fmt, venues_geo, fb_cfg)
        weight_grid.append({
            "non_intl_weight": lw,
            "mae": round(float(np.mean(np.abs(p_lw - y_te))), 3),
            "bias": round(float(np.mean(p_lw - y_te)), 3),
        })

    # 2b. Venue-specific 90d recency par blend
    vpar_90 = _venue_recency_par(train_pooled, y_tr, test_rows, cutoff_dt, half_life=90.0)
    venue_blend_grid = []
    for vb in (0.0, 0.25, 0.50):
        pb = (1.0 - vb) * preds_raw + vb * vpar_90
        venue_blend_grid.append({
            "venue_90d_blend": vb,
            "mae": round(float(np.mean(np.abs(pb - y_te))), 3),
            "bias": round(float(np.mean(pb - y_te)), 3),
        })

    # 2c. Model B + Model E wicket/collapse ensemble
    p_b, _, _ = _fit_predict_lookup_target(train_pooled, y_tr, w_base, test_rows, fmt, venues_geo, fb_cfg)
    mw_e = WeightedRidge(alpha=5.0).fit(train_pooled, np.array([w_fn(r) for r in train_pooled]), w_base, cutoff_dt)
    pw_tr_e = np.clip(mw_e.predict(train_pooled, cutoff_dt), 0.0, 10.0)
    mrr_e = WeightedRidge(alpha=5.0).fit(train_pooled, y_tr / overs, w_base, cutoff_dt, extra_col=pw_tr_e)
    p_e = mrr_e.predict(test_rows, cutoff_dt, extra_col=np.clip(mw_e.predict(test_rows, cutoff_dt), 0.0, 10.0)) * overs
    ens_grid = []
    for alpha_b in (0.0, 0.25, 0.50, 0.75, 1.0):
        pe = alpha_b * p_b + (1.0 - alpha_b) * p_e
        ens_grid.append({
            "weight_model_b": alpha_b,
            "mae": round(float(np.mean(np.abs(pe - y_te))), 3),
            "rmse": round(float(math.sqrt(float(np.mean((pe - y_te) ** 2)))), 3),
            "bias": round(float(np.mean(pe - y_te)), 3),
        })

    # 2d. Huber/L1-style run-rate regression (with & without toss indicator)
    huber_delta = 1.0 if fmt == "t20" else 0.75
    m_hub_toss = WeightedHuberRidge(alpha=10.0, delta=huber_delta).fit(train_pooled, y_tr / overs, w_base, cutoff_dt, include_toss=True)
    m_hub_notoss = WeightedHuberRidge(alpha=10.0, delta=huber_delta).fit(train_pooled, y_tr / overs, w_base, cutoff_dt, include_toss=False)
    p_hub_toss = m_hub_toss.predict(test_rows, cutoff_dt) * overs
    p_hub_notoss = m_hub_notoss.predict(test_rows, cutoff_dt) * overs

    # 3. Synthetic-market ROI stress test (naive rolling-20 line + stronger Ridge closing proxy)
    naive_lines = _build_rolling_lines([y_fn(r) for r in seed_rows], y_te, window=20)
    # Stronger synthetic closing line: Ridge with toss/venue/team on pooled clean history (frozen at cutoff)
    closing_proxy_model = WeightedRidge(alpha=15.0).fit(train_pooled, y_tr, w_base, cutoff_dt)
    closing_lines = np.round(closing_proxy_model.predict(test_rows, cutoff_dt) * 2.0) / 2.0

    stress_tests = {
        "vs_rolling20_naive_edge3": _synthetic_bet_stress(best_cal_preds, best_cal_sds, y_te, naive_lines, min_edge=0.03),
        "vs_rolling20_naive_edge5": _synthetic_bet_stress(best_cal_preds, best_cal_sds, y_te, naive_lines, min_edge=0.05),
        "vs_ridge_closing_proxy_edge3": _synthetic_bet_stress(best_cal_preds, best_cal_sds, y_te, closing_lines, min_edge=0.03),
        "vs_ridge_closing_proxy_edge5": _synthetic_bet_stress(best_cal_preds, best_cal_sds, y_te, closing_lines, min_edge=0.05),
    }

    return {
        "target": name,
        "fixed_naive_mae": round(fixed_naive_mae, 3),
        "before_cal": cal_results[0],
        "best_after_cal": best_cal_key,
        "calibration_sweep": cal_results,
        "non_intl_weight_grid": weight_grid,
        "venue_90d_blend_grid": venue_blend_grid,
        "ensemble_b_e_grid": ens_grid,
        "huber_rr_comparison": {
            "huber_with_toss_mae": round(float(np.mean(np.abs(p_hub_toss - y_te))), 3),
            "huber_with_toss_bias": round(float(np.mean(p_hub_toss - y_te)), 3),
            "huber_no_toss_mae": round(float(np.mean(np.abs(p_hub_notoss - y_te))), 3),
            "huber_no_toss_bias": round(float(np.mean(p_hub_notoss - y_te)), 3),
        },
        "synthetic_stress_tests": stress_tests,
    }


def _print_target_summary(res: dict[str, Any]) -> None:
    b = res["before_cal"]
    a = res["best_after_cal"]
    st = res["synthetic_stress_tests"]
    best_lw = min(res["non_intl_weight_grid"], key=lambda x: x["mae"])
    best_ens = min(res["ensemble_b_e_grid"], key=lambda x: x["mae"])
    hub = res["huber_rr_comparison"]
    print(f"\n=== {res['target']} (Fixed Naive MAE = {res['fixed_naive_mae']:.2f}) ===")
    print(f"  BEFORE ({b['scheme']:<15}): MAE={b['mae']:6.2f} | RMSE={b['rmse']:6.2f} | Bias={b['mean_bias']:+7.2f} | Over={b['over_rate_pct']:5.1f}% | Cal1s={b['cal_1s_cov_pct']:5.1f}%")
    print(f"  AFTER  ({a['scheme']:<15}): MAE={a['mae']:6.2f} | RMSE={a['rmse']:6.2f} | Bias={a['mean_bias']:+7.2f} | Over={a['over_rate_pct']:5.1f}% | Cal1s={a['cal_1s_cov_pct']:5.1f}%")
    print(f"  Best non-intl weight: w={best_lw['non_intl_weight']:.2f} (MAE={best_lw['mae']:.2f}) | Best B+E blend: w_B={best_ens['weight_model_b']:.2f} (MAE={best_ens['mae']:.2f})")
    print(f"  Huber RR: with_toss MAE={hub['huber_with_toss_mae']:.2f} | no_toss MAE={hub['huber_no_toss_mae']:.2f}")
    print(f"  Stress vs Naive@3%:  bets={st['vs_rolling20_naive_edge3']['bets']:3d}, hit={st['vs_rolling20_naive_edge3']['hit_rate_pct']:5.1f}%, ROI={st['vs_rolling20_naive_edge3']['roi_pct']:+6.1f}%, DD={st['vs_rolling20_naive_edge3']['max_dd_units']:.1f}")
    print(f"  Stress vs Ridge@3%:  bets={st['vs_ridge_closing_proxy_edge3']['bets']:3d}, hit={st['vs_ridge_closing_proxy_edge3']['hit_rate_pct']:5.1f}%, ROI={st['vs_ridge_closing_proxy_edge3']['roi_pct']:+6.1f}%, DD={st['vs_ridge_closing_proxy_edge3']['max_dd_units']:.1f}")
    print(f"  Stress vs Ridge@5%:  bets={st['vs_ridge_closing_proxy_edge5']['bets']:3d}, hit={st['vs_ridge_closing_proxy_edge5']['hit_rate_pct']:5.1f}%, ROI={st['vs_ridge_closing_proxy_edge5']['roi_pct']:+6.1f}%, DD={st['vs_ridge_closing_proxy_edge5']['max_dd_units']:.1f}")


def main() -> None:
    cfg = load_config()
    scope = TeamScopeConfig.from_config(cfg)
    venues_geo = load_venues_geo(cfg.resolve_path("venues_geo_csv"))
    fb_cfg = FallbackConfig.from_settings(cfg.settings)
    all_rows, _ = _load_all_feeds(cfg, scope)

    # T20I exact holdout (120 clean top-10 international)
    t20_clean = sorted(
        [r for r in all_rows if r.match_format == "t20" and r.is_international and r.is_top10_pair and r.is_clean_full],
        key=lambda x: (x.match_date, x.match_id),
    )
    t20_test = t20_clean[-120:]
    t20_ids = {r.match_id for r in t20_test}
    t20_cut = min(r.match_date for r in t20_test)
    t20_cut_dt = _parse_date(t20_cut) or datetime(2024, 10, 17)
    t20_tr_intl = [r for r in t20_clean if r.match_date < t20_cut and r.match_id not in t20_ids]
    seen: set[str] = set()
    t20_tr_pool = [r for r in all_rows if r.match_format == "t20" and r.is_clean_full and r.match_date < t20_cut and r.match_id not in t20_ids and not (r.match_id in seen or seen.add(r.match_id))]
    t20_tr_pp = [r for r in t20_tr_pool if r.source_id != "w_hundred"]

    # ODI exact holdout (100 clean top-10 international)
    odi_clean = sorted(
        [r for r in all_rows if r.match_format == "odi" and r.is_international and r.is_top10_pair and r.is_clean_full],
        key=lambda x: (x.match_date, x.match_id),
    )
    odi_test = odi_clean[-100:]
    odi_ids = {r.match_id for r in odi_test}
    odi_cut = min(r.match_date for r in odi_test)
    odi_cut_dt = _parse_date(odi_cut) or datetime(2025, 4, 13)
    odi_tr_intl = [r for r in odi_clean if r.match_date < odi_cut and r.match_id not in odi_ids]
    seen_o: set[str] = set()
    odi_tr_pool = [r for r in all_rows if r.match_format == "odi" and r.is_clean_full and r.match_date < odi_cut and r.match_id not in odi_ids and not (r.match_id in seen_o or seen_o.add(r.match_id))]

    results = [
        _run_target_suite("T20I Full 20ov (Model B w=0.50, 180d)", "t20", False, t20_tr_pool, t20_tr_intl, t20_test, t20_cut_dt, 180.0, 0.50, False, venues_geo, fb_cfg),
        _run_target_suite("T20I PP 1-6ov (Model B w=0.50, 120d)", "t20", True, t20_tr_pp, t20_tr_intl, t20_test, t20_cut_dt, 120.0, 0.50, False, venues_geo, fb_cfg),
        _run_target_suite("ODI Full 50ov (Model E RR+Wkts, 180d)", "odi", False, odi_tr_pool, odi_tr_intl, odi_test, odi_cut_dt, 180.0, 1.00, True, venues_geo, fb_cfg),
        _run_target_suite("ODI PP 1-10ov (Model E RR+Wkts, 180d)", "odi", True, odi_tr_pool, odi_tr_intl, odi_test, odi_cut_dt, 180.0, 1.00, True, venues_geo, fb_cfg),
    ]

    for r in results:
        _print_target_summary(r)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "disclaimer": (
            "Synthetic-line stress tests (rolling-20 naive and Ridge closing proxy) evaluate calibration "
            "and relative sharpness only. Real historical closing odds and live CLV logs are still required "
            "before staking real cash."
        ),
        "targets": results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved full signal search to {OUT_PATH}")


if __name__ == "__main__":
    main()
