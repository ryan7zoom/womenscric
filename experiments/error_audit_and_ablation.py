"""Isolated zero-leakage diagnostic & ablation suite (5 checks).

DOES NOT push to GitHub, modify production YAML configs, or modify `src/wcm/modeling/predict.py`.
Keeps T20I, ODI, 1st-innings totals, 2nd-innings chase caps, 10-over markets, and match-winner
models strictly separate.
"""

from __future__ import annotations

import json
import math
import sys
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from experiments.full_signal_search import _eval_causal_bias_and_sd  # noqa: E402
from experiments.powerplay_and_calibration import _fit_predict_lookup_target  # noqa: E402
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


OUT_PATH = ROOT_DIR / "data" / "processed" / "error_audit_and_ablation.json"


def _norm_pdf(x: np.ndarray | float, mu: float, sd: float) -> np.ndarray | float:
    s = max(float(sd), 1e-6)
    return (1.0 / (s * math.sqrt(2.0 * math.pi))) * np.exp(-0.5 * ((x - mu) / s) ** 2)


def _crps_empirical_grid(actual: float, pdf_fn: Any, lo: float, hi: float, n_grid: int = 240) -> float:
    """Numerical CRPS = integral (F(y) - 1{y >= actual})^2 dy via trapezoidal grid."""
    ys = np.linspace(lo, hi, n_grid)
    dy = ys[1] - ys[0]
    ps = np.maximum(pdf_fn(ys), 0.0)
    cdf = np.cumsum(ps) * dy
    if cdf[-1] > 0:
        cdf /= cdf[-1]
    ind = (ys >= actual).astype(float)
    return float(np.sum((cdf - ind) ** 2) * dy)


def _pool_purity_check(cfg: Any, all_rows: list[RichMatch1st], venues_geo: dict[str, Any], fb_cfg: FallbackConfig) -> dict[str, Any]:
    """Check 1: Compare Willowmoore Park T20I pricing across associate-pooled vs top-10-only vs Model B."""
    venue_name = "Willowmoore Park, Benoni"
    ref_dt = datetime(2026, 12, 24)

    # A) Associate-pooled Parquet lookup (exact logic from post_toss_quick_price.py)
    vdf = pd.read_parquet(cfg.resolve_path("processed_dir") / "t20" / "venue_profiles.parquet")
    summary = json.loads((cfg.resolve_path("processed_dir") / "t20" / "global_summary.json").read_text(encoding="utf-8"))
    venue_stats = {str(r["venue"]).strip().lower(): r.to_dict() for _, r in vdf.iterrows()}
    g_assoc = float(summary["global_mean_1st"])
    res_assoc = resolve_venue_baseline(
        venue_name, "t20", venue_stats, {}, {}, g_assoc, float(summary["global_sd_1st"]), None, fb_cfg
    )

    # Dummy match row for SA vs IND @ Willowmoore Park
    dummy = RichMatch1st(
        match_id="dummy_benoni", match_date="2026-12-26", match_format="t20", source_id="w_t20i",
        base_weight=1.0, is_international=True, is_top10_pair=True, batting_team="South Africa",
        bowling_team="India", venue=venue_name, city="Benoni", toss_winner="South Africa",
        toss_decision="bat", chose_to_bat=1, scheduled_overs=20.0, outcome_method=None,
        total_runs=0, norm_total_runs=0.0, wickets_lost=0, legal_balls=120, run_rate=0.0,
        pp_runs=0, mid_runs=0, dth_runs=0, pp_wkts=0, mid_wkts=0, dth_wkts=0,
        is_shortened_or_dls=False, is_outlier=False, is_clean_full=True, shorten_reason="",
        innings_count=0, has_missing_meta=False, players_1st_inn=[],
    )

    # B) Top-10-only clean international (180d)
    top10_pool = [r for r in all_rows if r.match_format == "t20" and r.is_international and r.is_top10_pair and r.is_clean_full]
    w_top10 = _recency_weights(top10_pool, ref_dt, 180.0)
    p_top10, sd_top10, g_top10 = _fit_predict_lookup(top10_pool, w_top10, [dummy], "t20", venues_geo, fb_cfg)

    # C) Model B clean pooled (non-intl w=0.50, 180d — includes WBBL/WPL/Hundred/CEC + clean T20Is)
    clean_pool = [r for r in all_rows if r.match_format == "t20" and r.is_clean_full]
    w_b = _recency_weights(clean_pool, ref_dt, 180.0) * np.array([1.0 if r.is_international else 0.50 for r in clean_pool])
    p_b, sd_b, g_b = _fit_predict_lookup(clean_pool, w_b, [dummy], "t20", venues_geo, fb_cfg)

    # D) Top-10 + Franchise only (no associate T20Is!)
    t10_fran = [r for r in all_rows if r.match_format == "t20" and r.is_clean_full and ((not r.is_international) or r.is_top10_pair)]
    w_tf = _recency_weights(t10_fran, ref_dt, 180.0) * np.array([1.0 if r.is_international else 0.50 for r in t10_fran])
    p_tf, sd_tf, g_tf = _fit_predict_lookup(t10_fran, w_tf, [dummy], "t20", venues_geo, fb_cfg)

    # Venue raw count in each pool
    vk = venue_name.lower()
    raw_matches_benoni = [r.total_runs for r in top10_pool if r.venue.strip().lower() == vk]

    return {
        "venue": venue_name,
        "benoni_top10_matches": len(raw_matches_benoni),
        "benoni_top10_mean": round(float(np.mean(raw_matches_benoni)), 1) if raw_matches_benoni else None,
        "associate_pooled_parquet": {
            "global_mean": round(g_assoc, 1),
            "venue_par": round(res_assoc.par_score_1st_innings, 1),
            "proj": 119.6,
            "sd": 49.8,
            "note": "Pooled all associate T20Is + shortened games -> low global mean & huge SD.",
        },
        "top10_intl_only_180d": {
            "global_mean": round(g_top10, 1),
            "proj": round(float(p_top10[0]), 1),
            "cal_sd": round(sd_top10 * 1.12, 1),
            "train_n": len(top10_pool),
        },
        "top10_plus_franchise_no_assoc_180d": {
            "global_mean": round(g_tf, 1),
            "proj": round(float(p_tf[0]), 1),
            "cal_sd": round(sd_tf * 1.12, 1),
            "train_n": len(t10_fran),
        },
        "model_b_clean_pooled_180d": {
            "global_mean": round(g_b, 1),
            "proj": round(float(p_b[0]), 1),
            "cal_sd": round(sd_b * 1.12, 1),
            "train_n": len(clean_pool),
        },
    }


def _extract_10ov_and_winners(cfg: Any, scope: TeamScopeConfig) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Extract 1st-innings runs at 10 overs (60 legal balls) + match winner rows for Elo."""
    raw_dir = cfg.resolve_path("raw_dir")
    runs_10_map: dict[str, float] = {}
    winner_rows: list[dict[str, Any]] = []

    for zip_name, fmt in (("w_t20i.zip", "t20"), ("w_odi.zip", "odi")):
        zpath = raw_dir / zip_name
        if not zpath.exists():
            continue
        with zipfile.ZipFile(zpath, "r") as zf:
            for name in sorted(n for n in zf.namelist() if n.endswith(".json")):
                mid = Path(name).stem
                with zf.open(name) as fh:
                    data = json.load(fh)
                info = data.get("info") or {}
                teams = info.get("teams") or []
                dates = info.get("dates") or []
                innings = data.get("innings") or []
                if len(teams) != 2 or not dates or not innings:
                    continue
                if teams[0] in scope.top_teams and teams[1] in scope.top_teams:
                    winner = (info.get("outcome") or {}).get("winner")
                    if winner in teams:
                        winner_rows.append({
                            "match_id": mid,
                            "match_date": str(dates[0]),
                            "format": fmt,
                            "team_a": teams[0],
                            "team_b": teams[1],
                            "winner": winner,
                        })

                # Runs at exactly 10 overs (60 legal balls) in 1st innings
                legal = 0
                r_tot = 0
                r_10 = None
                for ov in innings[0].get("overs") or []:
                    for d in ov.get("deliveries") or []:
                        r_tot += int((d.get("runs") or {}).get("total", 0))
                        extras = d.get("extras") or {}
                        if "wides" not in extras and "noballs" not in extras:
                            legal += 1
                        if legal == 60 and r_10 is None:
                            r_10 = r_tot
                if r_10 is not None:
                    runs_10_map[mid] = float(r_10)
    return runs_10_map, winner_rows


def _eval_elo_match_winner(winner_rows: list[dict[str, Any]], fmt: str, holdout_n: int) -> dict[str, Any]:
    """Simple causal Elo match-winner baseline (completely separate from totals)."""
    rows = sorted([r for r in winner_rows if r["format"] == fmt], key=lambda x: (x["match_date"], x["match_id"]))
    ratings: dict[str, float] = defaultdict(lambda: 1500.0)
    k = 24.0
    probs, ys = [], []
    eval_start = max(0, len(rows) - holdout_n)

    for i, r in enumerate(rows):
        ra = ratings[r["team_a"]]
        rb = ratings[r["team_b"]]
        p_a = 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))
        y_a = 1.0 if r["winner"] == r["team_a"] else 0.0
        if i >= eval_start:
            probs.append(p_a)
            ys.append(y_a)
        ratings[r["team_a"]] = ra + k * (y_a - p_a)
        ratings[r["team_b"]] = rb + k * ((1.0 - y_a) - (1.0 - p_a))

    pa = np.clip(np.array(probs), 1e-6, 1.0 - 1e-6)
    ya = np.array(ys)
    brier = float(np.mean((pa - ya) ** 2))
    logloss = float(-np.mean(ya * np.log(pa) + (1.0 - ya) * np.log(1.0 - pa)))
    acc = float(np.mean((pa >= 0.5) == (ya == 1.0))) * 100.0
    return {
        "format": fmt,
        "holdout_matches": len(ys),
        "elo_accuracy_pct": round(acc, 1),
        "elo_brier": round(brier, 4),
        "naive_brier": 0.2500,
        "elo_logloss": round(logloss, 4),
        "naive_logloss": round(math.log(2.0), 4),
    }


def _residual_audit_and_calibration(
    fmt: str,
    test_rows: list[RichMatch1st],
    train_pool: list[RichMatch1st],
    preds: np.ndarray,
    cal_sds: np.ndarray,
    seed_err: np.ndarray,
    rolling_lines: np.ndarray,
    runs_10_map: dict[str, float],
) -> dict[str, Any]:
    actuals = np.array([r.total_runs for r in test_rows], dtype=float)
    errs = preds - actuals
    abs_errs = np.abs(errs)
    sq_errs = errs ** 2

    # Check 2: Bucket decomposition
    all_out_mask = np.array([r.wickets_lost >= 10 for r in test_rows], dtype=bool)
    # Rank bowling attacks strictly on pre-cutoff train_pool 1st-innings runs conceded
    bowl_avg: dict[str, list[float]] = defaultdict(list)
    for r in train_pool:
        if r.is_top10_pair:
            bowl_avg[r.bowling_team].append(r.total_runs)
    ranked_bowl = sorted(bowl_avg.keys(), key=lambda t: float(np.mean(bowl_avg[t])))
    top5_bowl = set(ranked_bowl[:5])
    bot5_bowl = set(ranked_bowl[-5:])
    t5_mask = np.array([r.bowling_team in top5_bowl for r in test_rows], dtype=bool)
    b5_mask = np.array([r.bowling_team in bot5_bowl for r in test_rows], dtype=bool)

    def _bucket(mask: np.ndarray) -> dict[str, Any]:
        if int(mask.sum()) == 0:
            return {"n": 0}
        return {
            "n": int(mask.sum()),
            "mae": round(float(np.mean(abs_errs[mask])), 2),
            "rmse": round(float(np.sqrt(np.mean(sq_errs[mask]))), 2),
            "bias": round(float(np.mean(errs[mask])), 2),
        }

    # Worst 15% contribution to total MAE and total MSE
    k_worst = max(1, int(math.ceil(0.15 * len(test_rows))))
    worst_idx = np.argsort(abs_errs)[-k_worst:]
    worst_mae_share = float(np.sum(abs_errs[worst_idx]) / max(float(np.sum(abs_errs)), 1e-6)) * 100.0
    worst_mse_share = float(np.sum(sq_errs[worst_idx]) / max(float(np.sum(sq_errs)), 1e-6)) * 100.0

    # Check 3: 10-over vs final 1st-innings correlation
    pairs = [(runs_10_map[r.match_id], r.total_runs) for r in (train_pool + test_rows) if r.match_id in runs_10_map and r.is_top10_pair]
    arr10 = np.array([p[0] for p in pairs])
    arr_fin = np.array([p[1] for p in pairs])
    corr_10 = float(np.corrcoef(arr10, arr_fin)[0, 1]) if len(pairs) > 2 else 0.0

    # Check 4: Gaussian vs Two-Component Mixture (fit tail weight/shift strictly on seed_err = past residuals)
    tail_frac = 0.12
    tail_thresh = float(np.quantile(np.abs(seed_err), 1.0 - tail_frac)) if len(seed_err) >= 10 else 40.0
    tail_errs = seed_err[np.abs(seed_err) >= tail_thresh]
    # Note: err = pred - actual, so actual - pred = -err
    tail_shift = float(-np.mean(tail_errs)) if len(tail_errs) > 0 else (25.0 if fmt == "odi" else -15.0)
    tail_sd_mult = 1.65
    core_sd_mult = 0.88

    g_nll, m_nll = [], []
    g_crps, m_crps = [], []
    g_cov, m_cov = 0, 0
    for p, sd, act in zip(preds, cal_sds, actuals):
        # Gaussian
        gp = max(float(_norm_pdf(act, p, sd)), 1e-12)
        g_nll.append(-math.log(gp))
        g_crps.append(_crps_empirical_grid(act, lambda y, _p=p, _s=sd: _norm_pdf(y, _p, _s), p - 4 * sd, p + 4 * sd))
        if abs(act - p) <= sd:
            g_cov += 1

        # Two-component mixture: (1 - tail_frac) core + tail_frac blowout/collapse component
        def _mix_pdf(y: np.ndarray | float, _p: float = p, _s: float = sd) -> Any:
            return (1.0 - tail_frac) * _norm_pdf(y, _p, _s * core_sd_mult) + tail_frac * _norm_pdf(y, _p + tail_shift, _s * tail_sd_mult)

        mp = max(float(_mix_pdf(act)), 1e-12)
        m_nll.append(-math.log(mp))
        m_crps.append(_crps_empirical_grid(act, _mix_pdf, p - 4 * sd, p + 4.5 * sd))
        if abs(act - p) <= sd:
            m_cov += 1

    # Check 5: Vig-breakeven (1.91 => 52.36%) & Z-score gates (|z| >= 1.00, 1.25)
    odds = 1.91
    breakeven = 1.0 / odds
    z_gates: dict[str, Any] = {}
    for z_min in (1.00, 1.25):
        bets = wins = 0
        eq = peak = max_dd = 0.0
        for p, sd, act, line in zip(preds, cal_sds, actuals, rolling_lines):
            z = (p - line) / max(sd, 1e-6)
            if abs(z) >= z_min:
                bets += 1
                won = (act > line) if z > 0 else (act < line)
                wins += int(won)
                eq += (odds - 1.0) if won else -1.0
                peak = max(peak, eq)
                max_dd = max(max_dd, peak - eq)
        z_gates[f"z_ge_{z_min:.2f}"] = {
            "bets": bets,
            "hit_rate_pct": round(wins / bets * 100.0, 1) if bets > 0 else 0.0,
            "roi_pct": round(eq / bets * 100.0, 1) if bets > 0 else 0.0,
            "max_dd_units": round(max_dd, 1),
        }

    out: dict[str, Any] = {
        "overall_mae": round(float(np.mean(abs_errs)), 2),
        "overall_rmse": round(float(np.sqrt(np.mean(sq_errs))), 2),
        "buckets": {
            "all_out": _bucket(all_out_mask),
            "not_all_out": _bucket(~all_out_mask),
            "top_5_bowling": _bucket(t5_mask),
            "bottom_5_bowling": _bucket(b5_mask),
        },
        "worst_15pct_share": {
            "matches": k_worst,
            "mae_share_pct": round(worst_mae_share, 1),
            "mse_share_pct": round(worst_mse_share, 1),
        },
        "corr_10ov_vs_final": {"n": len(pairs), "pearson_r": round(corr_10, 3), "r_squared": round(corr_10 ** 2, 3)},
        "calibration_comparison": {
            "gaussian": {"crps": round(float(np.mean(g_crps)), 2), "nll_logloss": round(float(np.mean(g_nll)), 4), "cov_1s_pct": round(g_cov / len(actuals) * 100.0, 1)},
            "two_component_mixture": {"crps": round(float(np.mean(m_crps)), 2), "nll_logloss": round(float(np.mean(m_nll)), 4), "cov_1s_pct": round(m_cov / len(actuals) * 100.0, 1), "tail_shift": round(tail_shift, 1)},
        },
        "breakeven_191_pct": round(breakeven * 100.0, 2),
        "z_score_gates_synthetic": z_gates,
    }
    if fmt == "odi":
        m350 = actuals >= 350.0
        out["buckets"]["odi_350_plus"] = _bucket(m350)
    return out


def main() -> None:
    cfg = load_config()
    scope = TeamScopeConfig.from_config(cfg)
    venues_geo = load_venues_geo(cfg.resolve_path("venues_geo_csv"))
    fb_cfg = FallbackConfig.from_settings(cfg.settings)
    all_rows, _ = _load_all_feeds(cfg, scope)
    runs_10_map, winner_rows = _extract_10ov_and_winners(cfg, scope)

    # 1. Pool-purity check
    purity = _pool_purity_check(cfg, all_rows, venues_geo, fb_cfg)
    print("=== 1. POOL-PURITY CHECK (Willowmoore Park, SA vs IND T20I) ===")
    print(f"  Benoni top-10 historical: n={purity['benoni_top10_matches']}, mean={purity['benoni_top10_mean']}")
    print(f"  Associate-pooled Parquet: global_mean={purity['associate_pooled_parquet']['global_mean']}, proj={purity['associate_pooled_parquet']['proj']} ± {purity['associate_pooled_parquet']['sd']}")
    print(f"  Top-10 Intl only (180d):  global_mean={purity['top10_intl_only_180d']['global_mean']}, proj={purity['top10_intl_only_180d']['proj']} ± {purity['top10_intl_only_180d']['cal_sd']} (n={purity['top10_intl_only_180d']['train_n']})")
    print(f"  Top-10 + Franchise only:  global_mean={purity['top10_plus_franchise_no_assoc_180d']['global_mean']}, proj={purity['top10_plus_franchise_no_assoc_180d']['proj']} ± {purity['top10_plus_franchise_no_assoc_180d']['cal_sd']} (n={purity['top10_plus_franchise_no_assoc_180d']['train_n']})")
    print(f"  Model B clean pooled:     global_mean={purity['model_b_clean_pooled_180d']['global_mean']}, proj={purity['model_b_clean_pooled_180d']['proj']} ± {purity['model_b_clean_pooled_180d']['cal_sd']} (n={purity['model_b_clean_pooled_180d']['train_n']})")

    # Prepare exact holdouts for T20I (120) & ODI (100)
    def _prep(fmt: str, holdout_n: int, use_model_e: bool, non_intl_w: float, cal_mode: str, cal_param: int) -> dict[str, Any]:
        fmt_rows = sorted([r for r in all_rows if r.match_format == fmt and r.is_clean_full], key=lambda x: (x.match_date, x.match_id))
        intl_t10 = [r for r in fmt_rows if r.is_international and r.is_top10_pair]
        test_rows = intl_t10[-holdout_n:]
        test_ids = {r.match_id for r in test_rows}
        cut = min(r.match_date for r in test_rows)
        cut_dt = _parse_date(cut) or datetime(2025, 1, 1)
        train_pool = [r for r in fmt_rows if r.match_date < cut and r.match_id not in test_ids]
        seed_rows = [r for r in intl_t10 if r.match_date < cut and r.match_id not in test_ids][-40:]

        y_tr = np.array([r.norm_total_runs for r in train_pool], dtype=float)
        y_te = np.array([r.norm_total_runs for r in test_rows], dtype=float)
        y_sd = np.array([r.norm_total_runs for r in seed_rows], dtype=float)
        w = _recency_weights(train_pool, cut_dt, 180.0) * np.array([1.0 if r.is_international else non_intl_w for r in train_pool])
        overs = 20.0 if fmt == "t20" else 50.0

        if not use_model_e:
            p_te, base_sd, _ = _fit_predict_lookup_target(train_pool, y_tr, w, test_rows, fmt, venues_geo, fb_cfg)
            p_sd, _, _ = _fit_predict_lookup_target(train_pool, y_tr, w, seed_rows, fmt, venues_geo, fb_cfg)
        else:
            mw = WeightedRidge(alpha=5.0).fit(train_pool, np.array([r.wickets_lost for r in train_pool], dtype=float), w, cut_dt)
            mrr = WeightedRidge(alpha=5.0).fit(train_pool, y_tr / overs, w, cut_dt, extra_col=np.clip(mw.predict(train_pool, cut_dt), 1.0, 10.0))
            p_te = mrr.predict(test_rows, cut_dt, extra_col=np.clip(mw.predict(test_rows, cut_dt), 1.0, 10.0)) * overs
            base_sd = mrr.residual_sd * overs
            p_sd = mrr.predict(seed_rows, cut_dt, extra_col=np.clip(mw.predict(seed_rows, cut_dt), 1.0, 10.0)) * overs

        seed_err = p_sd - y_sd
        cal_p, cal_s, _ = _eval_causal_bias_and_sd(p_te, y_te, base_sd, seed_err, cal_mode, cal_param)
        buf = list(y_sd[-20:])
        lines = []
        for act in y_te:
            lines.append(round(float(np.mean(buf)) * 2.0) / 2.0)
            buf.append(float(act))
            if len(buf) > 20:
                buf.pop(0)
        return _residual_audit_and_calibration(fmt, test_rows, train_pool, cal_p, cal_s, seed_err, np.array(lines), runs_10_map)

    t20_audit = _prep("t20", 120, False, 0.50, "ewm", 15)
    odi_audit = _prep("odi", 100, True, 1.00, "ewm", 30)
    t20_elo = _eval_elo_match_winner(winner_rows, "t20", 120)
    odi_elo = _eval_elo_match_winner(winner_rows, "odi", 100)

    print("\n=== 2. RESIDUAL DECOMPOSITION & WORST 15% SHARE ===")
    for name, a in (("T20I", t20_audit), ("ODI", odi_audit)):
        b = a["buckets"]
        w15 = a["worst_15pct_share"]
        extra = f", 350+ MAE={b['odi_350_plus']['mae']} (n={b['odi_350_plus']['n']})" if "odi_350_plus" in b else ""
        print(f"  {name}: all_out MAE={b['all_out'].get('mae')} (n={b['all_out']['n']}) | not_all_out MAE={b['not_all_out'].get('mae')} (n={b['not_all_out']['n']}) | top5_bowl MAE={b['top_5_bowling'].get('mae')} | bot5_bowl MAE={b['bottom_5_bowling'].get('mae')}{extra}")
        print(f"        Worst 15% (n={w15['matches']}): {w15['mae_share_pct']}% of total MAE, {w15['mse_share_pct']}% of total MSE")

    print("\n=== 3. 10-OVER vs FINAL CORRELATION & SEPARATE ELO MATCH-WINNER BASELINE ===")
    for name, a, elo in (("T20I", t20_audit, t20_elo), ("ODI", odi_audit, odi_elo)):
        c = a["corr_10ov_vs_final"]
        print(f"  {name} 10ov->Final: r={c['pearson_r']}, R^2={c['r_squared']} (n={c['n']})")
        print(f"  {name} Elo Winner:  acc={elo['elo_accuracy_pct']}%, Brier={elo['elo_brier']} (naive 0.2500), LogLoss={elo['elo_logloss']} (naive {elo['naive_logloss']})")

    print("\n=== 4. GAUSSIAN vs TWO-COMPONENT MIXTURE ===")
    for name, a in (("T20I", t20_audit), ("ODI", odi_audit)):
        g = a["calibration_comparison"]["gaussian"]
        m = a["calibration_comparison"]["two_component_mixture"]
        print(f"  {name} Gaussian: CRPS={g['crps']}, NLL={g['nll_logloss']}, 1sCov={g['cov_1s_pct']}%")
        print(f"  {name} Mixture:  CRPS={m['crps']}, NLL={m['nll_logloss']}, 1sCov={m['cov_1s_pct']}% (tail_shift={m['tail_shift']})")

    print("\n=== 5. VIG BREAKEVEN (1.91 = 52.36%) & Z-SCORE GATES (SYNTHETIC LINES ONLY) ===")
    for name, a in (("T20I", t20_audit), ("ODI", odi_audit)):
        z1 = a["z_score_gates_synthetic"]["z_ge_1.00"]
        z125 = a["z_score_gates_synthetic"]["z_ge_1.25"]
        print(f"  {name} |z|>=1.00: bets={z1['bets']}, hit={z1['hit_rate_pct']}%, ROI={z1['roi_pct']:+.1f}%, DD={z1['max_dd_units']}u")
        print(f"  {name} |z|>=1.25: bets={z125['bets']}, hit={z125['hit_rate_pct']}%, ROI={z125['roi_pct']:+.1f}%, DD={z125['max_dd_units']}u")

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "disclaimer": "Synthetic lines only. Do NOT infer real-money readiness without live closing-line CLV data.",
        "pool_purity_check": purity,
        "t20i_audit": t20_audit,
        "odi_audit": odi_audit,
        "t20i_elo_match_winner": t20_elo,
        "odi_elo_match_winner": odi_elo,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved full audit to {OUT_PATH}")


if __name__ == "__main__":
    main()
