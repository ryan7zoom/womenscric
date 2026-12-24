"""Isolated zero-leakage experiment: historical match-day Open-Meteo weather for 1st-innings totals.

Powerplay targets/features are completely excluded.
T20I (20-over) and ODI (50-over) are kept strictly separate.
2nd-innings chase caps are kept strictly separate.
DOES NOT modify production YAML configs or `src/wcm/modeling/predict.py`.
"""

from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import requests

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from experiments.full_signal_search import _eval_causal_bias_and_sd  # noqa: E402
from experiments.powerplay_and_calibration import _fit_predict_lookup_target  # noqa: E402
from experiments.rigorous_benchmark import WeightedRidge, _parse_date, _recency_weights  # noqa: E402
from experiments.surface_weather_1st_innings import Match1stSurface, _audit_and_load_1st_innings  # noqa: E402
from wcm.config import load_config  # noqa: E402
from wcm.enrichment.weather import VenueGeo, load_venues_geo  # noqa: E402
from wcm.features.team_scope import TeamScopeConfig  # noqa: E402
from wcm.features.venue_fallback import FallbackConfig  # noqa: E402


ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
CACHE_DIR = ROOT_DIR / "data" / "cache" / "open_meteo_archive"
OUT_PATH = ROOT_DIR / "data" / "processed" / "open_meteo_1st_innings.json"

WEATHER_FEATURES = [
    "temp_c",
    "humidity_pct",
    "precip_mm",
    "wind_kmh",
    "cloud_cover_pct",
    "soil_moisture",
    "prior_48h_precip_mm",
]


def _match_venue_geo(venue_name: str, venues_geo: dict[str, VenueGeo]) -> VenueGeo | None:
    """Match Cricsheet venue strings (e.g. 'Newlands, Cape Town') to `venues_geo.csv`."""
    vk = venue_name.strip().lower()
    if vk in venues_geo:
        return venues_geo[vk]
    head = vk.split(",")[0].strip()
    if head in venues_geo:
        return venues_geo[head]
    for key, geo in venues_geo.items():
        if key in vk or vk in key:
            return geo
    return None


def _safe_mean(vals: list[Any]) -> float | None:
    nums = [float(v) for v in vals if v is not None]
    return sum(nums) / len(nums) if nums else None


def _safe_sum(vals: list[Any]) -> float | None:
    nums = [float(v) for v in vals if v is not None]
    return sum(nums) if nums else None


def _fetch_match_weather_cached(
    geo: VenueGeo,
    match_date: str,
    allow_network: bool = True,
    timeout_s: int = 12,
) -> dict[str, float | None] | None:
    """Fetch & locally cache match-day + prior-48h hourly weather from Open-Meteo Archive API."""
    dt = _parse_date(match_date)
    if dt is None:
        return None
    start_date = (dt - timedelta(days=2)).strftime("%Y-%m-%d")
    end_date = dt.strftime("%Y-%m-%d")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{geo.latitude:.3f}_{geo.longitude:.3f}_{match_date}.json"
    raw_json: dict[str, Any] | None = None

    if cache_file.exists():
        try:
            raw_json = json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            raw_json = None

    if raw_json is None and allow_network:
        params = {
            "latitude": geo.latitude,
            "longitude": geo.longitude,
            "start_date": start_date,
            "end_date": end_date,
            "hourly": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,cloud_cover,soil_moisture_0_to_7cm",
            "timezone": geo.timezone,
        }
        try:
            resp = requests.get(ARCHIVE_URL, params=params, timeout=timeout_s)
            if resp.status_code == 200:
                raw_json = resp.json()
                cache_file.write_text(json.dumps(raw_json), encoding="utf-8")
            else:
                return None
        except requests.RequestException:
            return None

    if not raw_json or "hourly" not in raw_json:
        return None

    hourly = raw_json["hourly"]
    times = hourly.get("time") or []
    # Match day = last 24h (hours 10:00..18:00 local daylight/evening window when present)
    day_idx = [i for i, t in enumerate(times) if t.startswith(match_date) and ("T10:" in t or "T11:" in t or "T12:" in t or "T13:" in t or "T14:" in t or "T15:" in t or "T16:" in t or "T17:" in t or "T18:" in t)]
    if not day_idx:
        day_idx = [i for i, t in enumerate(times) if t.startswith(match_date)]
    prior_idx = [i for i, t in enumerate(times) if t < f"{match_date}T00:00"]

    def _slice(key: str, idxs: list[int]) -> list[Any]:
        arr = hourly.get(key) or []
        return [arr[i] for i in idxs if i < len(arr)]

    return {
        "temp_c": _safe_mean(_slice("temperature_2m", day_idx)),
        "humidity_pct": _safe_mean(_slice("relative_humidity_2m", day_idx)),
        "precip_mm": _safe_sum(_slice("precipitation", day_idx)),
        "wind_kmh": _safe_mean(_slice("wind_speed_10m", day_idx)),
        "cloud_cover_pct": _safe_mean(_slice("cloud_cover", day_idx)),
        "soil_moisture": _safe_mean(_slice("soil_moisture_0_to_7cm", day_idx)),
        "prior_48h_precip_mm": _safe_sum(_slice("precipitation", prior_idx)),
    }


def _collect_weather_for_rows(
    rows: list[Match1stSurface],
    venues_geo: dict[str, VenueGeo],
    max_new_requests: int = 180,
) -> tuple[dict[str, dict[str, float | None]], dict[str, Any]]:
    wx_by_match: dict[str, dict[str, float | None]] = {}
    geo_matched = 0
    cache_hits = 0
    new_fetches = 0
    failed = 0

    for r in rows:
        geo = _match_venue_geo(r.venue, venues_geo)
        if geo is None:
            continue
        geo_matched += 1
        cache_file = CACHE_DIR / f"{geo.latitude:.3f}_{geo.longitude:.3f}_{r.match_date}.json"
        is_cached = cache_file.exists()
        allow_net = (not is_cached) and (new_fetches < max_new_requests)
        wx = _fetch_match_weather_cached(geo, r.match_date, allow_network=allow_net)
        if is_cached and wx is not None:
            cache_hits += 1
        elif allow_net:
            new_fetches += 1
            time.sleep(0.05)  # polite pacing
        if wx is not None:
            wx_by_match[r.match_id] = wx
        elif is_cached or allow_net:
            failed += 1

    stats = {
        "rows_total": len(rows),
        "geo_matched_rows": geo_matched,
        "weather_retrieved_rows": len(wx_by_match),
        "coverage_pct": round(len(wx_by_match) / max(len(rows), 1) * 100.0, 2),
        "cache_hits": cache_hits,
        "new_network_fetches": new_fetches,
        "failed_fetches": failed,
    }
    return wx_by_match, stats


def _build_wx_matrix(rows: list[Match1stSurface], wx_map: dict[str, dict[str, float | None]], means: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X = np.zeros((len(rows), len(WEATHER_FEATURES)), dtype=float)
    has_wx = np.zeros(len(rows), dtype=bool)
    for i, r in enumerate(rows):
        wx = wx_map.get(r.match_id)
        if wx is None:
            X[i] = means
        else:
            has_wx[i] = True
            for j, feat in enumerate(WEATHER_FEATURES):
                val = wx.get(feat)
                X[i, j] = float(val) if val is not None else float(means[j])
    return X, has_wx


def _run_format(
    label: str,
    fmt: str,
    all_rows: list[Match1stSurface],
    holdout_n: int,
    non_intl_w: float,
    use_model_e: bool,
    cal_mode: str,
    cal_param: int,
    baseline_ref: dict[str, float],
    venues_geo: dict[str, VenueGeo],
    fb_cfg: FallbackConfig,
    max_train_fetches: int,
) -> dict[str, Any]:
    fmt_rows = sorted([r for r in all_rows if r.match_format == fmt], key=lambda x: (x.match_date, x.match_id))
    intl_top10 = [r for r in fmt_rows if r.is_international and r.is_top10_pair]
    test_rows = intl_top10[-holdout_n:]
    test_ids = {r.match_id for r in test_rows}
    cutoff_date = min(r.match_date for r in test_rows)
    cutoff_dt = _parse_date(cutoff_date) or datetime(2025, 1, 1)

    train_pool = [r for r in fmt_rows if r.match_date < cutoff_date and r.match_id not in test_ids]
    train_intl_top10 = [r for r in intl_top10 if r.match_date < cutoff_date and r.match_id not in test_ids]
    seed_rows = train_intl_top10[-40:]

    # Fetch weather for holdout + most recent geo-matched training matches
    recent_train = list(reversed([r for r in train_pool if _match_venue_geo(r.venue, venues_geo) is not None]))[:max_train_fetches]
    wx_test, test_cov = _collect_weather_for_rows(test_rows, venues_geo, max_new_requests=holdout_n)
    wx_train, train_cov = _collect_weather_for_rows(recent_train, venues_geo, max_new_requests=max_train_fetches)
    wx_all = {**wx_train, **wx_test}

    # Compute baseline predictions strictly on train_pool
    y_tr = np.array([r.total_runs for r in train_pool], dtype=float)
    y_te = np.array([r.total_runs for r in test_rows], dtype=float)
    y_seed = np.array([r.total_runs for r in seed_rows], dtype=float)
    w_base = _recency_weights(train_pool, cutoff_dt, 180.0) * np.array(
        [1.0 if r.is_international else non_intl_w for r in train_pool], dtype=float
    )
    overs = 20.0 if fmt == "t20" else 50.0

    if not use_model_e:
        base_tr, base_sd, _ = _fit_predict_lookup_target(train_pool, y_tr, w_base, train_pool, fmt, venues_geo, fb_cfg)
        base_te, _, _ = _fit_predict_lookup_target(train_pool, y_tr, w_base, test_rows, fmt, venues_geo, fb_cfg)
        base_seed, _, _ = _fit_predict_lookup_target(train_pool, y_tr, w_base, seed_rows, fmt, venues_geo, fb_cfg)
    else:
        mw = WeightedRidge(alpha=5.0).fit(train_pool, np.array([r.wickets_lost for r in train_pool], dtype=float), w_base, cutoff_dt)
        pw_tr = np.clip(mw.predict(train_pool, cutoff_dt), 1.0, 10.0)
        mrr = WeightedRidge(alpha=5.0).fit(train_pool, y_tr / overs, w_base, cutoff_dt, extra_col=pw_tr)
        base_tr = mrr.predict(train_pool, cutoff_dt, extra_col=pw_tr) * overs
        base_sd = mrr.residual_sd * overs
        pw_te = np.clip(mw.predict(test_rows, cutoff_dt), 1.0, 10.0)
        base_te = mrr.predict(test_rows, cutoff_dt, extra_col=pw_te) * overs
        pw_sd = np.clip(mw.predict(seed_rows, cutoff_dt), 1.0, 10.0)
        base_seed = mrr.predict(seed_rows, cutoff_dt, extra_col=pw_sd) * overs

    seed_err_base = base_seed - y_seed
    _, _, before_info = _eval_causal_bias_and_sd(base_te, y_te, base_sd, seed_err_base, cal_mode, cal_param)

    # Fit weather residual model strictly on training rows that have cached historical weather
    tr_wx_rows = [r for r in train_pool if r.match_id in wx_train]
    if len(tr_wx_rows) < 20:
        return {
            "target": label,
            "holdout_weather_coverage": test_cov,
            "train_weather_coverage": train_cov,
            "error": f"Insufficient training weather rows ({len(tr_wx_rows)}) to fit Ridge.",
            "before_weather": before_info,
        }

    # Means computed strictly on training weather rows
    raw_means = []
    for feat in WEATHER_FEATURES:
        vals = [wx_train[r.match_id].get(feat) for r in tr_wx_rows if wx_train[r.match_id].get(feat) is not None]
        raw_means.append(float(np.mean(vals)) if vals else 0.0)
    wx_means = np.array(raw_means, dtype=float)

    X_wx_tr, _ = _build_wx_matrix(tr_wx_rows, wx_all, wx_means)
    X_wx_te, has_wx_te = _build_wx_matrix(test_rows, wx_all, wx_means)
    X_wx_seed, has_wx_seed = _build_wx_matrix(seed_rows, wx_all, wx_means)

    mu = X_wx_tr.mean(axis=0)
    sd = np.where(X_wx_tr.std(axis=0) > 1e-6, X_wx_tr.std(axis=0), 1.0)
    Z_tr = (X_wx_tr - mu) / sd
    Z_te = (X_wx_te - mu) / sd
    Z_seed = (X_wx_seed - mu) / sd

    idx_map = {r.match_id: i for i, r in enumerate(train_pool)}
    tr_resid = np.array([y_tr[idx_map[r.match_id]] - base_tr[idx_map[r.match_id]] for r in tr_wx_rows], dtype=float)
    A = Z_tr.T @ Z_tr
    A[np.diag_indices_from(A)] += 50.0  # strong regularization to prevent overfitting weather noise
    beta = np.linalg.solve(A, Z_tr.T @ tr_resid)

    cap = 12.0 if fmt == "t20" else 20.0
    adj_te = np.where(has_wx_te, np.clip(Z_te @ beta, -cap, cap), 0.0)
    adj_seed = np.where(has_wx_seed, np.clip(Z_seed @ beta, -cap, cap), 0.0)

    preds_wx = base_te + adj_te
    seed_err_wx = (base_seed + adj_seed) - y_seed
    _, _, after_info = _eval_causal_bias_and_sd(preds_wx, y_te, base_sd, seed_err_wx, cal_mode, cal_param)

    # Also compute MAE strictly on the subset of holdout matches WITH weather coverage
    if int(has_wx_te.sum()) > 0:
        sub_before_mae = float(np.mean(np.abs(base_te[has_wx_te] - y_te[has_wx_te])))
        sub_after_mae = float(np.mean(np.abs(preds_wx[has_wx_te] - y_te[has_wx_te])))
        subset_eval = {
            "matches_with_weather": int(has_wx_te.sum()),
            "before_mae_raw": round(sub_before_mae, 3),
            "after_mae_raw": round(sub_after_mae, 3),
            "delta": round(sub_after_mae - sub_before_mae, 3),
        }
    else:
        subset_eval = {"matches_with_weather": 0}

    return {
        "target": label,
        "baseline_ref_mae": baseline_ref["mae"],
        "holdout_weather_coverage": test_cov,
        "train_weather_coverage": train_cov,
        "before_weather_cal": before_info,
        "after_weather_cal": after_info,
        "mae_delta_overall": round(after_info["mae"] - before_info["mae"], 3),
        "subset_with_weather_eval": subset_eval,
        "weather_coefs_std": {k: round(float(v), 3) for k, v in zip(WEATHER_FEATURES, beta)},
    }


def main() -> None:
    cfg = load_config()
    scope = TeamScopeConfig.from_config(cfg)
    venues_geo = load_venues_geo(cfg.resolve_path("venues_geo_csv"))
    fb_cfg = FallbackConfig.from_settings(cfg.settings)

    print("1. Loading clean 1st-innings matches (powerplay excluded)...")
    all_rows, _ = _audit_and_load_1st_innings(cfg, scope)

    refs = {
        "T20I Full 20ov": {"mae": 26.66},
        "ODI Full 50ov": {"mae": 50.66},
    }

    print("2. Fetching/caching historical Open-Meteo archive weather (venues_geo.csv + match_date)...")
    results = [
        _run_format("T20I Full 20ov", "t20", all_rows, 120, 0.50, False, "ewm", 15, refs["T20I Full 20ov"], venues_geo, fb_cfg, max_train_fetches=80),
        _run_format("ODI Full 50ov", "odi", all_rows, 100, 1.00, True, "ewm", 30, refs["ODI Full 50ov"], venues_geo, fb_cfg, max_train_fetches=80),
    ]

    print("\n=== 1ST-INNINGS HISTORICAL WEATHER BENCHMARK (BEFORE vs. AFTER) ===")
    hdr = f"{'Target':<15} | {'HoldCov%':>8} | {'TrWxN':>5} | {'BeforeMAE':>9} | {'AfterMAE':>8} | {'Delta':>6} | {'RMSE':>6} | {'Bias':>7} | {'Over%':>6} | {'Cal1s%':>6}"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        if "after_weather_cal" not in r:
            print(f"{r['target']:<15} | {r['holdout_weather_coverage']['coverage_pct']:7.1f}% | {r['train_weather_coverage']['weather_retrieved_rows']:5d} | SKIPPED: {r.get('error')}")
            continue
        b = r["before_weather_cal"]
        a = r["after_weather_cal"]
        print(
            f"{r['target']:<15} | {r['holdout_weather_coverage']['coverage_pct']:7.1f}% | {r['train_weather_coverage']['weather_retrieved_rows']:5d} | "
            f"{b['mae']:9.2f} | {a['mae']:8.2f} | {r['mae_delta_overall']:+6.2f} | {a['rmse']:6.2f} | {a['mean_bias']:+7.2f} | "
            f"{a['over_rate_pct']:5.1f}% | {a['cal_1s_cov_pct']:5.1f}%"
        )
        sub = r["subset_with_weather_eval"]
        print(f"   -> Weather-covered holdout subset (n={sub.get('matches_with_weather', 0)}): raw MAE {sub.get('before_mae_raw')} -> {sub.get('after_mae_raw')} (delta={sub.get('delta')})")

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cache_dir": str(CACHE_DIR),
        "results": results,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved results to {OUT_PATH}")


if __name__ == "__main__":
    main()
