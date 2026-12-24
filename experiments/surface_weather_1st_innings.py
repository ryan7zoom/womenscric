"""Isolated zero-leakage experiment: surface & weather proxies for 1st-innings totals ONLY.

Powerplay targets/features are completely excluded.
T20I (20-over) and ODI (50-over) are kept strictly separate.
2nd-innings chase caps are kept strictly separate.
DOES NOT modify production YAML configs or `src/wcm/modeling/predict.py`.
"""

from __future__ import annotations

import csv
import json
import math
import sys
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from experiments.full_signal_search import _eval_causal_bias_and_sd  # noqa: E402
from experiments.powerplay_and_calibration import _fit_predict_lookup_target  # noqa: E402
from experiments.rigorous_benchmark import WeightedRidge, _parse_date, _recency_weights  # noqa: E402
from wcm.config import load_config  # noqa: E402
from wcm.enrichment.weather import load_venues_geo  # noqa: E402
from wcm.features.team_scope import TeamScopeConfig  # noqa: E402
from wcm.features.venue_fallback import FallbackConfig  # noqa: E402
from wcm.ingestion.cricsheet import load_source_feeds  # noqa: E402


OUT_PATH = ROOT_DIR / "data" / "processed" / "surface_weather_1st_innings.json"
SHADOW_CSV = ROOT_DIR / "data" / "processed" / "clv_shadow_log.csv"


@dataclass
class Match1stSurface:
    match_id: str
    match_date: str
    match_dt: datetime
    match_format: str
    source_id: str
    base_weight: float
    is_international: bool
    is_top10_pair: bool
    batting_team: str
    bowling_team: str
    venue: str
    city: str | None
    chose_to_bat: int
    total_runs: float
    wickets_lost: int
    legal_balls: int
    boundary_count: int
    dot_balls: int
    stumped_wkts: int
    pace_proxy_wkts: int   # caught_behind/bowled proxy not used blindly; track stumped+lbw vs total


def _audit_and_load_1st_innings(cfg: Any, scope: TeamScopeConfig) -> tuple[list[Match1stSurface], dict[str, Any]]:
    raw_dir = cfg.resolve_path("raw_dir")
    rows: list[Match1stSurface] = []
    info_key_counts: Counter[str] = Counter()
    total_matches = 0
    has_venue = 0
    has_city = 0
    has_date = 0

    for feed in load_source_feeds(cfg.league_weights):
        zip_path = raw_dir / f"{feed.source_id}.zip"
        if not zip_path.exists():
            continue
        fmt = feed.match_format
        is_hundred = feed.source_id == "w_hundred"
        is_intl = feed.tier == "international"
        min_full_balls = 95 if is_hundred else (114 if fmt == "t20" else 288)
        low_out, high_out = (40, 250) if fmt == "t20" else (70, 410)
        expected_sched = 20 if fmt == "t20" else 50

        with zipfile.ZipFile(zip_path, "r") as zf:
            for name in sorted(n for n in zf.namelist() if n.endswith(".json")):
                match_id = Path(name).stem
                with zf.open(name) as fh:
                    data = json.load(fh)
                info = data.get("info") or {}
                total_matches += 1
                for k in info.keys():
                    info_key_counts[k] += 1
                if info.get("venue"):
                    has_venue += 1
                if info.get("city"):
                    has_city += 1
                if info.get("dates"):
                    has_date += 1

                teams = info.get("teams") or []
                innings = data.get("innings") or []
                dates = info.get("dates") or []
                if len(teams) != 2 or len(innings) < 2 or not dates:
                    continue
                if (info.get("outcome") or {}).get("method"):
                    continue
                sched = info.get("overs")
                if (not is_hundred) and sched is not None and int(sched) != expected_sched:
                    continue
                dt = _parse_date(str(dates[0]))
                if dt is None:
                    continue

                inn1 = innings[0]
                bat_team = str(inn1.get("team") or "")
                bowl_team = teams[1] if teams[0] == bat_team else teams[0]
                toss = info.get("toss") or {}
                chose_to_bat = 1 if (toss.get("winner") == bat_team and toss.get("decision") == "bat") else 0

                total_runs = 0.0
                wkts = 0
                legal_balls = 0
                boundaries = 0
                dots = 0
                stumped = 0
                other_wkts = 0

                for ov in inn1.get("overs") or []:
                    for d in ov.get("deliveries") or []:
                        ro = d.get("runs") or {}
                        r_bat = int(ro.get("batter", 0))
                        r_tot = int(ro.get("total", 0))
                        extras = d.get("extras") or {}
                        is_legal = 1 if ("wides" not in extras and "noballs" not in extras) else 0
                        total_runs += r_tot
                        legal_balls += is_legal
                        if r_bat in (4, 6):
                            boundaries += 1
                        if is_legal and r_tot == 0:
                            dots += 1
                        for w in d.get("wickets") or []:
                            wkts += 1
                            if w.get("kind") == "stumped":
                                stumped += 1
                            else:
                                other_wkts += 1

                if legal_balls < min_full_balls and wkts < 10:
                    continue
                norm_total = total_runs * (120.0 / 100.0) if is_hundred else total_runs
                if norm_total < low_out or norm_total > high_out:
                    continue

                rows.append(
                    Match1stSurface(
                        match_id=match_id,
                        match_date=str(dates[0]),
                        match_dt=dt,
                        match_format=fmt,
                        source_id=feed.source_id,
                        base_weight=float(feed.weight),
                        is_international=is_intl,
                        is_top10_pair=(bat_team in scope.top_teams) and (bowl_team in scope.top_teams),
                        batting_team=bat_team,
                        bowling_team=bowl_team,
                        venue=str(info.get("venue") or "Unknown Venue").strip(),
                        city=info.get("city"),
                        chose_to_bat=chose_to_bat,
                        total_runs=round(norm_total, 2),
                        wickets_lost=wkts,
                        legal_balls=legal_balls,
                        boundary_count=boundaries,
                        dot_balls=dots,
                        stumped_wkts=stumped,
                        pace_proxy_wkts=other_wkts,
                    )
                )

    # Check cached Open-Meteo files
    short_cache = cfg.resolve_path("cache_dir") / "short_ttl"
    om_files = list(short_cache.glob("openmeteo_*.json")) if short_cache.exists() else []

    audit = {
        "total_matches_scanned": total_matches,
        "clean_1st_innings_kept": len(rows),
        "pitch_type_present_count": int(info_key_counts.get("pitch_type", 0)),
        "weather_present_count": int(info_key_counts.get("weather", 0)),
        "temperature_present_count": int(info_key_counts.get("temperature", 0)),
        "humidity_present_count": int(info_key_counts.get("humidity", 0)),
        "venue_coverage_pct": round(has_venue / max(total_matches, 1) * 100.0, 2),
        "city_coverage_pct": round(has_city / max(total_matches, 1) * 100.0, 2),
        "dates_coverage_pct": round(has_date / max(total_matches, 1) * 100.0, 2),
        "cached_open_meteo_files": len(om_files),
        "cached_open_meteo_note": (
            "Open-Meteo short_ttl cache stores live/forecast snapshots only (not historical "
            "2007-2026 match-day weather), so historical weather join coverage on the holdout is 0%."
        ),
        "cricsheet_info_keys_seen": sorted(info_key_counts.keys()),
    }
    return rows, audit


class CausalSurfaceBook:
    """Strictly pre-match venue surface proxy store (updated ONLY after each match)."""

    def __init__(self, fmt: str, g_mean: float, g_sd: float, g_bnd: float, g_dot: float, g_stump: float, g_350: float) -> None:
        self.fmt = fmt
        self.g_mean = g_mean
        self.g_sd = g_sd
        self.g_bnd = g_bnd
        self.g_dot = g_dot
        self.g_stump = g_stump
        self.g_350 = g_350
        self.history: dict[str, list[Match1stSurface]] = defaultdict(list)

    def get_features(self, venue: str, window: int = 12) -> list[float]:
        hist = self.history.get(venue.strip().lower(), [])[-window:]
        n = len(hist)
        prior_n = 5.0
        w = n / (n + prior_n)

        if n == 0:
            v_mean, v_sd, v_bnd, v_dot, v_stump, v_350 = self.g_mean, self.g_sd, self.g_bnd, self.g_dot, self.g_stump, self.g_350
        else:
            totals = np.array([r.total_runs for r in hist], dtype=float)
            v_mean = w * float(totals.mean()) + (1.0 - w) * self.g_mean
            v_sd = w * (float(totals.std(ddof=0)) if n >= 2 else self.g_sd) + (1.0 - w) * self.g_sd
            balls = max(1, sum(r.legal_balls for r in hist))
            tot_wkts = max(1, sum(r.wickets_lost for r in hist))
            raw_bnd = sum(r.boundary_count for r in hist) / balls
            raw_dot = sum(r.dot_balls for r in hist) / balls
            raw_stump = sum(r.stumped_wkts for r in hist) / tot_wkts
            raw_350 = sum(1 for r in hist if r.total_runs >= 350.0) / n
            v_bnd = w * raw_bnd + (1.0 - w) * self.g_bnd
            v_dot = w * raw_dot + (1.0 - w) * self.g_dot
            v_stump = w * raw_stump + (1.0 - w) * self.g_stump
            v_350 = w * raw_350 + (1.0 - w) * self.g_350

        feats = [
            v_mean - self.g_mean,
            v_sd - self.g_sd,
            v_bnd - self.g_bnd,
            v_dot - self.g_dot,
            v_stump - self.g_stump,
        ]
        if self.fmt == "odi":
            feats.append(v_350 - self.g_350)
        return feats

    def update(self, row: Match1stSurface) -> None:
        self.history[row.venue.strip().lower()].append(row)


def _prune_powerplay_from_shadow_csv() -> int:
    if not SHADOW_CSV.exists():
        return 0
    with SHADOW_CSV.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    kept = [r for r in rows if (r.get("market") or "").strip().lower() not in ("pp_1_6", "pp_1_10")]
    removed = len(rows) - len(kept)
    if removed > 0:
        with SHADOW_CSV.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(kept)
    return removed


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
    venues_geo: dict[str, Any],
    fb_cfg: FallbackConfig,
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

    g_mean = float(np.mean([r.total_runs for r in train_pool]))
    g_sd = float(np.std([r.total_runs for r in train_pool], ddof=0))
    tot_balls = max(1, sum(r.legal_balls for r in train_pool))
    tot_wkts = max(1, sum(r.wickets_lost for r in train_pool))
    g_bnd = sum(r.boundary_count for r in train_pool) / tot_balls
    g_dot = sum(r.dot_balls for r in train_pool) / tot_balls
    g_stump = sum(r.stumped_wkts for r in train_pool) / tot_wkts
    g_350 = sum(1 for r in train_pool if r.total_runs >= 350.0) / max(1, len(train_pool))

    book = CausalSurfaceBook(fmt, g_mean, g_sd, g_bnd, g_dot, g_stump, g_350)
    surf_tr = []
    for r in train_pool:
        surf_tr.append(book.get_features(r.venue))
        book.update(r)
    surf_te = []
    for r in test_rows:
        surf_te.append(book.get_features(r.venue))
        book.update(r)

    X_surf_tr = np.array(surf_tr, dtype=float)
    X_surf_te = np.array(surf_te, dtype=float)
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

    # Standardize surface features on train_pool only & fit Ridge residual adjustment
    mu = X_surf_tr.mean(axis=0)
    sd = np.where(X_surf_tr.std(axis=0) > 1e-6, X_surf_tr.std(axis=0), 1.0)
    Xs_tr = (X_surf_tr - mu) / sd
    Xs_te = (X_surf_te - mu) / sd

    cut = len(train_pool) // 2
    resid = y_tr[cut:] - base_tr[cut:]
    A = Xs_tr[cut:].T @ Xs_tr[cut:]
    A[np.diag_indices_from(A)] += 50.0
    beta = np.linalg.solve(A, Xs_tr[cut:].T @ resid)
    cap = 15.0 if fmt == "t20" else 25.0
    adj_te = np.clip(Xs_te @ beta, -cap, cap)

    preds_surf = base_te + adj_te
    seed_idx = {r.match_id: i for i, r in enumerate(train_pool)}
    seed_adj = np.array([
        float(np.clip(Xs_tr[seed_idx[r.match_id]] @ beta, -cap, cap)) if r.match_id in seed_idx else 0.0
        for r in seed_rows
    ])
    seed_err = (base_seed + seed_adj) - y_seed

    _, _, surf_raw = _eval_causal_bias_and_sd(preds_surf, y_te, base_sd, seed_err, "none", 0)
    _, _, surf_cal = _eval_causal_bias_and_sd(preds_surf, y_te, base_sd, seed_err, cal_mode, cal_param)

    feat_names = ["venue_roll_mean", "venue_roll_sd", "venue_boundary_rate", "venue_dot_rate", "venue_stumped_share_spin_proxy"]
    if fmt == "odi":
        feat_names.append("venue_350_tail_rate")

    return {
        "target": label,
        "baseline_team_xi_ref": baseline_ref,
        "surface_raw": surf_raw,
        "surface_calibrated": surf_cal,
        "mae_delta_vs_ref": round(surf_cal["mae"] - baseline_ref["mae"], 3),
        "surface_feature_coefs_std": {k: round(float(v), 3) for k, v in zip(feat_names, beta)},
    }


def main() -> None:
    cfg = load_config()
    scope = TeamScopeConfig.from_config(cfg)
    venues_geo = load_venues_geo(cfg.resolve_path("venues_geo_csv"))
    fb_cfg = FallbackConfig.from_settings(cfg.settings)

    print("1. Auditing Cricsheet surface/weather fields & loading 1st-innings rows...")
    all_rows, audit = _audit_and_load_1st_innings(cfg, scope)
    print(f"   Scanned {audit['total_matches_scanned']} matches -> {audit['clean_1st_innings_kept']} clean 1st-innings rows.")
    print(f"   pitch_type={audit['pitch_type_present_count']}, weather={audit['weather_present_count']}, temp={audit['temperature_present_count']}, humidity={audit['humidity_present_count']}")
    print(f"   Coverage: venue={audit['venue_coverage_pct']}%, city={audit['city_coverage_pct']}%, dates={audit['dates_coverage_pct']}%")
    print(f"   Cached Open-Meteo files (short_ttl live snapshots only): {audit['cached_open_meteo_files']}")

    refs = {
        "T20I Full 20ov": {"mae": 26.75, "rmse": 34.01, "mean_bias": -2.77, "over_rate_pct": 50.8, "cal_1s_cov_pct": 63.3},
        "ODI Full 50ov": {"mae": 50.66, "rmse": 63.12, "mean_bias": -10.88, "over_rate_pct": 51.0, "cal_1s_cov_pct": 63.0},
    }

    results = [
        _run_format("T20I Full 20ov", "t20", all_rows, 120, 0.50, False, "ewm", 15, refs["T20I Full 20ov"], venues_geo, fb_cfg),
        _run_format("ODI Full 50ov", "odi", all_rows, 100, 1.00, True, "ewm", 30, refs["ODI Full 50ov"], venues_geo, fb_cfg),
    ]

    print("\n=== 1ST-INNINGS FULL TOTALS: TEAM+XI BASELINE vs. CAUSAL SURFACE PROXIES ===")
    hdr = f"{'Target':<15} | {'Ref MAE':>7} | {'Surf MAE':>8} | {'Delta':>6} | {'RMSE':>6} | {'Bias':>7} | {'Over%':>6} | {'Cal1s%':>6}"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        ref = r["baseline_team_xi_ref"]
        sc = r["surface_calibrated"]
        print(
            f"{r['target']:<15} | {ref['mae']:7.2f} | {sc['mae']:8.2f} | {r['mae_delta_vs_ref']:+6.2f} | "
            f"{sc['rmse']:6.2f} | {sc['mean_bias']:+7.2f} | {sc['over_rate_pct']:5.1f}% | {sc['cal_1s_cov_pct']:5.1f}%"
        )

    removed_pp = _prune_powerplay_from_shadow_csv()
    print(f"\nPruned pp_1_6 / pp_1_10 rows from clv_shadow_log.csv: {removed_pp}")

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "audit": audit,
        "results": results,
        "shadow_csv_pp_rows_removed": removed_pp,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved results to {OUT_PATH}")


if __name__ == "__main__":
    main()
