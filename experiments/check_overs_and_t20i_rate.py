"""Check T20I Runs/Over + 365d Era + Collapse Damper, ODI overs-left accuracy, and biggest misses.

T20I (20-over) and ODI (50-over) are kept strictly separate.
2nd-innings chase dynamics are excluded.
DOES NOT push to GitHub, modify production YAML configs, modify `src/wcm/modeling/predict.py`,
or write to any CSV logs.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from experiments.fix_intercept_era_backtest import _apply_causal_era_anchor  # noqa: E402
from experiments.odi_t20i_regime_tests import _compute_causal_team_rates  # noqa: E402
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


OUT_PATH = ROOT_DIR / "data" / "processed" / "check_overs_and_t20i_rate.json"


def _rpo_and_overs_detail(
    train_intl_t10: list[RichMatch1st],
    test_rows: list[RichMatch1st],
    fmt: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (pred_runs, exp_rpo, exp_overs) strictly from prior matches."""
    full_overs = 20.0 if fmt == "t20" else 50.0
    bat_rpo: dict[str, list[float]] = defaultdict(list)
    bowl_rpo: dict[str, list[float]] = defaultdict(list)
    ven_rpo: dict[str, list[float]] = defaultdict(list)
    bat_ao: dict[str, list[float]] = defaultdict(list)
    bowl_ao: dict[str, list[float]] = defaultdict(list)
    ao_overs_hist: list[float] = []
    g_rpo_hist: list[float] = []
    g_ao_hist: list[float] = []

    def _push(r: RichMatch1st) -> None:
        overs_played = max(1.0, r.legal_balls / 6.0)
        rpo = r.norm_total_runs / overs_played
        is_ao = 1.0 if r.wickets_lost >= 10 else 0.0
        bat_rpo[r.batting_team].append(rpo)
        bowl_rpo[r.bowling_team].append(rpo)
        ven_rpo[r.venue.strip().lower()].append(rpo)
        bat_ao[r.batting_team].append(is_ao)
        bowl_ao[r.bowling_team].append(is_ao)
        if is_ao > 0:
            ao_overs_hist.append(min(full_overs, overs_played))
        g_rpo_hist.append(rpo)
        g_ao_hist.append(is_ao)

    for r in sorted(train_intl_t10, key=lambda x: (x.match_date, x.match_id)):
        _push(r)

    preds, rpos, ex_overs = [], [], []
    prior_n = 8.0
    for r in test_rows:
        g_rpo = float(np.mean(g_rpo_hist[-60:]))
        g_ao = float(np.mean(g_ao_hist[-80:]))
        avg_ao_overs = float(np.mean(ao_overs_hist[-60:])) if ao_overs_hist else (full_overs * 0.85)

        br = bat_rpo.get(r.batting_team, [])[-20:]
        bwr = bowl_rpo.get(r.bowling_team, [])[-20:]
        vr = ven_rpo.get(r.venue.strip().lower(), [])[-12:]
        b_adj = ((sum(br) + prior_n * g_rpo) / (len(br) + prior_n)) - g_rpo
        bw_adj = ((sum(bwr) + prior_n * g_rpo) / (len(bwr) + prior_n)) - g_rpo
        v_adj = ((sum(vr) + 6.0 * g_rpo) / (len(vr) + 6.0)) - g_rpo
        exp_rpo = max(2.5 if fmt == "odi" else 4.5, g_rpo + 0.8 * b_adj + 0.8 * bw_adj + 0.5 * v_adj)

        bao = bat_ao.get(r.batting_team, [])[-20:]
        bwao = bowl_ao.get(r.bowling_team, [])[-20:]
        p_ao = 0.5 * ((sum(bao) + prior_n * g_ao) / (len(bao) + prior_n)) + 0.5 * ((sum(bwao) + prior_n * g_ao) / (len(bwao) + prior_n))
        p_ao = max(0.0, min(0.85, p_ao))
        exp_ov = (1.0 - p_ao) * full_overs + p_ao * avg_ao_overs

        preds.append(exp_rpo * exp_ov)
        rpos.append(exp_rpo)
        ex_overs.append(exp_ov)
        _push(r)

    return np.array(preds), np.array(rpos), np.array(ex_overs)


def _metrics(name: str, preds: np.ndarray, actuals: np.ndarray, target: float) -> dict[str, Any]:
    diff = actuals - preds
    mae = float(np.mean(np.abs(diff)))
    return {
        "model": name,
        "mae": round(mae, 2),
        "median_ae": round(float(np.median(np.abs(diff))), 2),
        "bias_actual_minus_guess": round(float(np.mean(diff)), 2),
        "beat_target": mae < target,
        "delta": round(mae - target, 2),
    }


def _top_k_misses(rows: list[RichMatch1st], preds: np.ndarray, actuals: np.ndarray, k: int = 5) -> list[dict[str, Any]]:
    abs_err = np.abs(actuals - preds)
    idxs = np.argsort(abs_err)[-k:][::-1]
    out = []
    for i in idxs:
        r = rows[int(i)]
        g = float(preds[int(i)])
        a = int(round(actuals[int(i)]))
        out.append({
            "date": r.match_date,
            "matchup": f"{r.batting_team} vs {r.bowling_team}",
            "venue": r.venue,
            "score_wkts_overs": f"{a}/{r.wickets_lost} ({r.legal_balls / 6.0:.1f} ov)",
            "guess": round(g, 1),
            "actual": a,
            "miss_actual_minus_guess": round(a - g, 1),
        })
    return out


def main() -> None:
    cfg = load_config()
    scope = TeamScopeConfig.from_config(cfg)
    venues_geo = load_venues_geo(cfg.resolve_path("venues_geo_csv"))
    fb_cfg = FallbackConfig.from_settings(cfg.settings)
    all_rows, _ = _load_all_feeds(cfg, scope)

    # ---------- 1. T20I Runs/Over + 365d Era + Collapse Damper (beat < 25.59) ----------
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

    # Reference 25.59
    t20_w = _recency_weights(t20_train_pool, t20_cut_dt, 180.0) * np.array([1.0 if r.is_international else 0.50 for r in t20_train_pool])
    t20_base, _, t20_pool_mean = _fit_predict_lookup(t20_train_pool, t20_w, t20_test, "t20", venues_geo, fb_cfg)
    t20_era, _ = _apply_causal_era_anchor(t20_train_intl, t20_test, t20_base, t20_pool_mean, "t20", bias_window=30, shrink=0.70)
    t20_col_diff, t20_tier_gap, _ = _compute_causal_team_rates(t20_train_intl, t20_test, "t20")
    t20_damper = np.clip(-65.0 * np.maximum(t20_col_diff, 0.0), -10.0, 0.0)
    t20_ref = t20_era + t20_damper

    # T20I Runs/Over x Expected Overs + 365d Era + Collapse Damper
    t20_rpo_raw, _, _ = _rpo_and_overs_detail(t20_train_intl, t20_test, "t20")
    t20_rpo_ref_m = float(np.mean(_rpo_and_overs_detail(t20_train_intl, t20_train_intl[-40:], "t20")[0]))
    t20_rpo_era, _ = _apply_causal_era_anchor(t20_train_intl, t20_test, t20_rpo_raw, t20_rpo_ref_m, "t20", bias_window=30, shrink=0.70)
    t20_rpo_era_damp = t20_rpo_era + t20_damper
    t20_rpo_era_twostep, _ = _two_step_train_wreck(t20_rpo_era, t20_col_diff, t20_tier_gap, t20_test, t20_actuals, "t20")

    t20_models = [
        _metrics("Ref: Era + Collapse Damper", t20_ref, t20_actuals, 25.59),
        _metrics("RPO x Overs (Raw)", t20_rpo_raw, t20_actuals, 25.59),
        _metrics("RPO + 365d Era", t20_rpo_era, t20_actuals, 25.59),
        _metrics("RPO + 365d Era + Collapse Damp", t20_rpo_era_damp, t20_actuals, 25.59),
        _metrics("RPO + 365d Era + Two-Step", t20_rpo_era_twostep, t20_actuals, 25.59),
    ]
    print("=== 1. T20I RUNS/OVER + 365d ERA CHECK (Beat < 25.59) ===")
    hdr = f"  {'Model':<32} | {'Avg Miss':>8} | {'MedAE':>6} | {'Bias (A-G)':>10} | {'Beat 25.59?':>12}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for m in t20_models:
        b = f"YES ({m['delta']:+.2f})" if m["beat_target"] else f"NO ({m['delta']:+.2f})"
        print(f"  {m['model']:<32} | {m['mae']:8.2f} | {m['median_ae']:6.2f} | {m['bias_actual_minus_guess']:+10.2f} | {b:>12}")

    # Pick best T20I model for biggest misses
    best_t20_preds = min(
        [("Ref", t20_ref), ("RPO+Era", t20_rpo_era), ("RPO+Era+Damp", t20_rpo_era_damp), ("RPO+Era+TwoStep", t20_rpo_era_twostep)],
        key=lambda x: float(np.mean(np.abs(t20_actuals - x[1]))),
    )

    # ---------- 2. ODI Overs-Left Check on the 43.70 Winner ----------
    odi_pool = sorted(
        [r for r in all_rows if r.match_format == "odi" and r.is_clean_full and r.is_international and r.is_top10_pair],
        key=lambda x: (x.match_date, x.match_id),
    )
    odi_test = odi_pool[-100:]
    odi_ids = {r.match_id for r in odi_test}
    odi_cut = min(r.match_date for r in odi_test)
    odi_train = [r for r in odi_pool if r.match_date < odi_cut and r.match_id not in odi_ids]
    odi_actuals = np.array([r.norm_total_runs for r in odi_test], dtype=float)
    odi_actual_overs = np.array([r.legal_balls / 6.0 for r in odi_test], dtype=float)

    odi_rpo_raw, _, odi_exp_overs = _rpo_and_overs_detail(odi_train, odi_test, "odi")
    odi_rpo_ref_m = float(np.mean(_rpo_and_overs_detail(odi_train, odi_train[-40:], "odi")[0]))
    odi_rpo_era, _ = _apply_causal_era_anchor(odi_train, odi_test, odi_rpo_raw, odi_rpo_ref_m, "odi", bias_window=30, shrink=0.70)
    odi_col_diff, odi_tier_gap, _ = _compute_causal_team_rates(odi_train, odi_test, "odi")
    odi_4370_preds, _ = _two_step_train_wreck(odi_rpo_era, odi_col_diff, odi_tier_gap, odi_test, odi_actuals, "odi")

    bowled_out_early = np.array([r.wickets_lost >= 10 and (r.legal_balls / 6.0) < 49.5 for r in odi_test], dtype=bool)
    batted_full_50 = ~bowled_out_early

    def _overs_bucket(mask: np.ndarray, label: str) -> dict[str, Any]:
        ao = odi_actual_overs[mask]
        po = odi_exp_overs[mask]
        diff_ov = ao - po
        return {
            "group": label,
            "n": int(mask.sum()),
            "actual_overs_mean": round(float(np.mean(ao)), 1),
            "pred_overs_mean": round(float(np.mean(po)), 1),
            "overs_mae": round(float(np.mean(np.abs(diff_ov))), 2),
            "overs_bias_actual_minus_pred": round(float(np.mean(diff_ov)), 2),
            "runs_mae_4370_model": round(float(np.mean(np.abs(odi_actuals[mask] - odi_4370_preds[mask]))), 2),
        }

    odi_overs_split = [
        _overs_bucket(batted_full_50, "Batted full ~50 ov"),
        _overs_bucket(bowled_out_early, "Bowled out early (<49.5 ov)"),
    ]
    print("\n=== 2. ODI OVERS-LEFT CHECK ON THE 43.70 WINNER (100 games) ===")
    ohdr = f"  {'Group':<28} | {'n':>3} | {'ActOv':>5} | {'PredOv':>6} | {'OvMAE':>5} | {'OvBias':>6} | {'RunsMAE':>7}"
    print(ohdr)
    print("  " + "-" * (len(ohdr) - 2))
    for s in odi_overs_split:
        print(f"  {s['group']:<28} | {s['n']:3d} | {s['actual_overs_mean']:5.1f} | {s['pred_overs_mean']:6.1f} | {s['overs_mae']:5.2f} | {s['overs_bias_actual_minus_pred']:+6.2f} | {s['runs_mae_4370_model']:7.2f}")

    # ---------- 3. Biggest Misses (Top 5 T20I & Top 5 ODI) ----------
    t20_misses = _top_k_misses(t20_test, best_t20_preds[1], t20_actuals, k=5)
    odi_misses = _top_k_misses(odi_test, odi_4370_preds, odi_actuals, k=5)

    print(f"\n=== 3A. TOP 5 WORST T20I MISSES ({best_t20_preds[0]}) ===")
    for m in t20_misses:
        print(f"  {m['date']} | {m['matchup']:<28} | {m['score_wkts_overs']:<16} | guess={m['guess']:5.1f} | miss={m['miss_actual_minus_guess']:+6.1f} | {m['venue']}")

    print("\n=== 3B. TOP 5 WORST ODI MISSES (43.70 Winner: RPO+365d Era+Two-Step) ===")
    for m in odi_misses:
        print(f"  {m['date']} | {m['matchup']:<28} | {m['score_wkts_overs']:<16} | guess={m['guess']:5.1f} | miss={m['miss_actual_minus_guess']:+6.1f} | {m['venue']}")

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "t20i_rate_models": t20_models,
        "t20i_best_model_used_for_misses": best_t20_preds[0],
        "odi_overs_left_split": odi_overs_split,
        "top_5_worst_t20i_misses": t20_misses,
        "top_5_worst_odi_misses": odi_misses,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved results to {OUT_PATH}")


if __name__ == "__main__":
    main()
