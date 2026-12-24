"""Past-only top-quartile collapse flag backtest (T20I and ODI kept strictly separate).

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

from experiments.check_overs_and_t20i_rate import _rpo_and_overs_detail  # noqa: E402
from experiments.fix_intercept_era_backtest import _apply_causal_era_anchor  # noqa: E402
from experiments.odi_t20i_regime_tests import _compute_causal_team_rates  # noqa: E402
from experiments.rigorous_benchmark import RichMatch1st, _load_all_feeds  # noqa: E402
from experiments.serious_untested_checks import _two_step_train_wreck  # noqa: E402
from wcm.config import load_config  # noqa: E402
from wcm.features.team_scope import TeamScopeConfig  # noqa: E402


OUT_PATH = ROOT_DIR / "data" / "processed" / "collapse_flag_backtest.json"


def _compute_top_quartile_collapse_flags(
    train_intl_t10: list[RichMatch1st],
    test_rows: list[RichMatch1st],
    fmt: str,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Strictly causal flag: True when BOTH batting team's past all-out rate AND bowling team's

    past all-out-forced rate sit in their respective top quartile (75th percentile) among top-10 teams.
    """
    bat_ao: dict[str, list[float]] = defaultdict(list)
    bowl_ao: dict[str, list[float]] = defaultdict(list)
    g_ao: list[float] = []

    def _push(r: RichMatch1st) -> None:
        is_ao = 1.0 if r.wickets_lost >= 10 else 0.0
        bat_ao[r.batting_team].append(is_ao)
        bowl_ao[r.bowling_team].append(is_ao)
        g_ao.append(is_ao)

    for r in sorted(train_intl_t10, key=lambda x: (x.match_date, x.match_id)):
        _push(r)

    flags = np.zeros(len(test_rows), dtype=bool)
    details: list[dict[str, Any]] = []
    prior_n = 6.0

    for i, r in enumerate(test_rows):
        base_ao = float(np.mean(g_ao[-80:])) if g_ao else (0.10 if fmt == "t20" else 0.40)

        # Compute current shrunken rates across all seen teams to get causal 75th percentile
        bat_rates = {
            t: (sum(v[-20:]) + prior_n * base_ao) / (len(v[-20:]) + prior_n)
            for t, v in bat_ao.items()
        }
        bowl_rates = {
            t: (sum(v[-20:]) + prior_n * base_ao) / (len(v[-20:]) + prior_n)
            for t, v in bowl_ao.items()
        }
        q75_bat = float(np.quantile(list(bat_rates.values()), 0.75)) if bat_rates else base_ao
        q75_bowl = float(np.quantile(list(bowl_rates.values()), 0.75)) if bowl_rates else base_ao

        br = bat_rates.get(r.batting_team, base_ao)
        bwr = bowl_rates.get(r.bowling_team, base_ao)
        flagged = (br >= q75_bat) and (bwr >= q75_bowl)
        flags[i] = flagged
        details.append({
            "date": r.match_date,
            "matchup": f"{r.batting_team} vs {r.bowling_team}",
            "bat_ao_rate": round(br, 3),
            "bowl_ao_rate": round(bwr, 3),
            "q75_bat": round(q75_bat, 3),
            "q75_bowl": round(q75_bowl, 3),
            "flagged": bool(flagged),
        })
        _push(r)

    return flags, details


def _metrics(name: str, preds: np.ndarray, actuals: np.ndarray, target: float) -> dict[str, Any]:
    diff = actuals - preds
    mae = float(np.mean(np.abs(diff)))
    return {
        "model": name,
        "mae": round(mae, 2),
        "median_ae": round(float(np.median(np.abs(diff))), 2),
        "bias": round(float(np.mean(diff)), 2),
        "beat_target": mae < target,
        "delta": round(mae - target, 2),
    }


def main() -> None:
    cfg = load_config()
    scope = TeamScopeConfig.from_config(cfg)
    all_rows, _ = _load_all_feeds(cfg, scope)

    # ---------- T20I (beat < 24.44) ----------
    t20_intl = sorted(
        [r for r in all_rows if r.match_format == "t20" and r.is_clean_full and r.is_international and r.is_top10_pair],
        key=lambda x: (x.match_date, x.match_id),
    )
    t20_test = t20_intl[-120:]
    t20_ids = {r.match_id for r in t20_test}
    t20_cut = min(r.match_date for r in t20_test)
    t20_train = [r for r in t20_intl if r.match_date < t20_cut and r.match_id not in t20_ids]
    t20_actuals = np.array([r.norm_total_runs for r in t20_test], dtype=float)

    t20_rpo_raw, t20_exp_rpo, t20_exp_ov = _rpo_and_overs_detail(t20_train, t20_test, "t20")
    t20_rpo_ref_m = float(np.mean(_rpo_and_overs_detail(t20_train, t20_train[-40:], "t20")[0]))
    t20_rpo_era, _ = _apply_causal_era_anchor(t20_train, t20_test, t20_rpo_raw, t20_rpo_ref_m, "t20", bias_window=30, shrink=0.70)
    t20_col_diff, _, _ = _compute_causal_team_rates(t20_train, t20_test, "t20")
    t20_ref = t20_rpo_era + np.clip(-65.0 * np.maximum(t20_col_diff, 0.0), -10.0, 0.0)

    t20_flags, t20_flag_details = _compute_top_quartile_collapse_flags(t20_train, t20_test, "t20")
    # Apply overs reduction when both sides are in top collapse quartile
    t20_cut_1ov = t20_ref - np.where(t20_flags, 1.0 * t20_exp_rpo, 0.0)
    t20_cut_2ov = t20_ref - np.where(t20_flags, 2.0 * t20_exp_rpo, 0.0)
    t20_cut_3ov = t20_ref - np.where(t20_flags, 3.0 * t20_exp_rpo, 0.0)

    t20_models = [
        _metrics("T20I Ref (24.44)", t20_ref, t20_actuals, 24.44),
        _metrics("T20I + Q75 Flag (-1.0 ov)", t20_cut_1ov, t20_actuals, 24.44),
        _metrics("T20I + Q75 Flag (-2.0 ov)", t20_cut_2ov, t20_actuals, 24.44),
        _metrics("T20I + Q75 Flag (-3.0 ov)", t20_cut_3ov, t20_actuals, 24.44),
    ]

    # ---------- ODI (beat < 43.70) ----------
    odi_intl = sorted(
        [r for r in all_rows if r.match_format == "odi" and r.is_clean_full and r.is_international and r.is_top10_pair],
        key=lambda x: (x.match_date, x.match_id),
    )
    odi_test = odi_intl[-100:]
    odi_ids = {r.match_id for r in odi_test}
    odi_cut = min(r.match_date for r in odi_test)
    odi_train = [r for r in odi_intl if r.match_date < odi_cut and r.match_id not in odi_ids]
    odi_actuals = np.array([r.norm_total_runs for r in odi_test], dtype=float)
    odi_actual_ov = np.array([r.legal_balls / 6.0 for r in odi_test], dtype=float)

    odi_rpo_raw, odi_exp_rpo, odi_exp_ov = _rpo_and_overs_detail(odi_train, odi_test, "odi")
    odi_rpo_ref_m = float(np.mean(_rpo_and_overs_detail(odi_train, odi_train[-40:], "odi")[0]))
    odi_rpo_era, _ = _apply_causal_era_anchor(odi_train, odi_test, odi_rpo_raw, odi_rpo_ref_m, "odi", bias_window=30, shrink=0.70)
    odi_col_diff, odi_tier_gap, _ = _compute_causal_team_rates(odi_train, odi_test, "odi")
    odi_ref, _ = _two_step_train_wreck(odi_rpo_era, odi_col_diff, odi_tier_gap, odi_test, odi_actuals, "odi")

    odi_flags, odi_flag_details = _compute_top_quartile_collapse_flags(odi_train, odi_test, "odi")
    odi_cut_3ov = odi_ref - np.where(odi_flags, 3.0 * odi_exp_rpo, 0.0)
    odi_cut_5ov = odi_ref - np.where(odi_flags, 5.0 * odi_exp_rpo, 0.0)
    odi_cut_7ov = odi_ref - np.where(odi_flags, 7.0 * odi_exp_rpo, 0.0)

    odi_models = [
        _metrics("ODI Ref (43.70)", odi_ref, odi_actuals, 43.70),
        _metrics("ODI + Q75 Flag (-3.0 ov)", odi_cut_3ov, odi_actuals, 43.70),
        _metrics("ODI + Q75 Flag (-5.0 ov)", odi_cut_5ov, odi_actuals, 43.70),
        _metrics("ODI + Q75 Flag (-7.0 ov)", odi_cut_7ov, odi_actuals, 43.70),
    ]

    # Pick best ODI flagged variant for split check
    best_odi_cut_ov = np.where(odi_flags, 3.0, 0.0)
    odi_best_preds = odi_cut_3ov
    best_odi_row = min(odi_models, key=lambda x: x["mae"])
    if "5.0" in best_odi_row["model"]:
        best_odi_cut_ov = np.where(odi_flags, 5.0, 0.0)
        odi_best_preds = odi_cut_5ov
    elif "7.0" in best_odi_row["model"]:
        best_odi_cut_ov = np.where(odi_flags, 7.0, 0.0)
        odi_best_preds = odi_cut_7ov
    elif "Ref" in best_odi_row["model"]:
        best_odi_cut_ov = np.zeros(len(odi_test))
        odi_best_preds = odi_ref

    odi_adj_ov = odi_exp_ov - best_odi_cut_ov
    early_mask = np.array([r.wickets_lost >= 10 and (r.legal_balls / 6.0) < 49.5 for r in odi_test], dtype=bool)
    full_mask = ~early_mask

    def _split(mask: np.ndarray, label: str) -> dict[str, Any]:
        return {
            "group": label,
            "n": int(mask.sum()),
            "overs_mae_before": round(float(np.mean(np.abs(odi_actual_ov[mask] - odi_exp_ov[mask]))), 2),
            "overs_mae_after": round(float(np.mean(np.abs(odi_actual_ov[mask] - odi_adj_ov[mask]))), 2),
            "runs_mae_before": round(float(np.mean(np.abs(odi_actuals[mask] - odi_ref[mask]))), 2),
            "runs_mae_after": round(float(np.mean(np.abs(odi_actuals[mask] - odi_best_preds[mask]))), 2),
        }

    odi_splits = [_split(full_mask, "Full ~50 ov"), _split(early_mask, "Early fold (<49.5 ov)")]

    # Check the 3 specific T20I all-out misses (49/10, 55/10, 80/10)
    t20_big3 = []
    target_scores = {49, 55, 80}
    for i, r in enumerate(t20_test):
        if r.wickets_lost >= 10 and int(round(r.norm_total_runs)) in target_scores:
            t20_big3.append({
                "date": r.match_date,
                "matchup": f"{r.batting_team} vs {r.bowling_team}",
                "actual": int(round(r.norm_total_runs)),
                "flagged_q75": bool(t20_flags[i]),
                "bat_ao_rate": t20_flag_details[i]["bat_ao_rate"],
                "bowl_ao_rate": t20_flag_details[i]["bowl_ao_rate"],
                "ref_guess": round(float(t20_ref[i]), 1),
                "cut2ov_guess": round(float(t20_cut_2ov[i]), 1),
                "miss_after": round(float(t20_actuals[i] - t20_cut_2ov[i]), 1),
            })

    print("=== 1. VERDICT TABLE (PAST-ONLY TOP-QUARTILE COLLAPSE FLAG) ===")
    print(f"  Flagged matches: T20I={int(t20_flags.sum())}/120, ODI={int(odi_flags.sum())}/100")
    hdr = f"  {'Model':<28} | {'MAE':>6} | {'MedAE':>6} | {'Bias':>7} | {'Beat Target?':>13}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for m in t20_models + odi_models:
        bt = f"YES ({m['delta']:+.2f})" if m["beat_target"] else f"NO ({m['delta']:+.2f})"
        print(f"  {m['model']:<28} | {m['mae']:6.2f} | {m['median_ae']:6.2f} | {m['bias']:+7.2f} | {bt:>13}")

    print("\n=== 2. ODI EARLY-FOLD vs FULL-50 SPLIT (Before -> Best Flag) ===")
    for s in odi_splits:
        print(f"  {s['group']:<22} (n={s['n']:2d}) | OvMAE: {s['overs_mae_before']:.2f} -> {s['overs_mae_after']:.2f} | RunsMAE: {s['runs_mae_before']:.2f} -> {s['runs_mae_after']:.2f}")

    print("\n=== 3. T20I SPECIFIC COLLAPSES (49/10, 55/10, 80/10) ===")
    for x in t20_big3:
        print(f"  {x['date']} | {x['matchup']:<26} | act={x['actual']} | flagged={str(x['flagged_q75']):<5} (bat={x['bat_ao_rate']}, bowl={x['bowl_ao_rate']}) | ref={x['ref_guess']} -> {x['cut2ov_guess']} (miss={x['miss_after']:+.1f})")

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "t20i_flagged_count": int(t20_flags.sum()),
        "odi_flagged_count": int(odi_flags.sum()),
        "t20i_models": t20_models,
        "odi_models": odi_models,
        "odi_early_vs_full_split": odi_splits,
        "t20i_specific_collapses": t20_big3,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved results to {OUT_PATH}")


if __name__ == "__main__":
    main()
