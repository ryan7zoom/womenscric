"""Four plain-English zero-leakage checks on 1st-innings totals (T20I and ODI kept separate).

DOES NOT push to GitHub, modify production YAML configs, modify `src/wcm/modeling/predict.py`,
or write to any CSV logs.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from experiments.backtest_actual_runs import _fit_predict_h2h_venue_capped  # noqa: E402
from experiments.fix_intercept_era_backtest import _apply_causal_era_anchor  # noqa: E402
from experiments.odi_t20i_regime_tests import _compute_causal_team_rates  # noqa: E402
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


OUT_PATH = ROOT_DIR / "data" / "processed" / "serious_untested_checks.json"

TARGETS_TO_BEAT = {
    "t20": 25.59,
    "odi": 48.73,
}


def _metrics(name: str, preds: np.ndarray, actuals: np.ndarray, target_mae: float) -> dict[str, Any]:
    diff = actuals - preds  # bias = actual minus guess
    mae = float(np.mean(np.abs(diff)))
    return {
        "check": name,
        "mae": round(mae, 2),
        "bias_actual_minus_guess": round(float(np.mean(diff)), 2),
        "beat_target": mae < target_mae,
        "delta_vs_target": round(mae - target_mae, 2),
    }


def _dumb_last5_ground_avg(
    train_rows: list[RichMatch1st],
    test_rows: list[RichMatch1st],
) -> np.ndarray:
    """Dead-simple baseline: mean of last 5 clean 1st-innings scores at that ground."""
    ven_hist: dict[str, list[float]] = defaultdict(list)
    global_hist: list[float] = []
    for r in sorted(train_rows, key=lambda x: (x.match_date, x.match_id)):
        ven_hist[r.venue.strip().lower()].append(float(r.norm_total_runs))
        global_hist.append(float(r.norm_total_runs))

    preds = []
    for r in test_rows:
        vk = r.venue.strip().lower()
        last5 = ven_hist.get(vk, [])[-5:]
        if last5:
            preds.append(float(np.mean(last5)))
        else:
            preds.append(float(np.mean(global_hist[-30:])))
        # Observe strictly after guessing
        ven_hist[vk].append(float(r.norm_total_runs))
        global_hist.append(float(r.norm_total_runs))
    return np.array(preds, dtype=float)


def _era_window_preds(
    train_intl_t10: list[RichMatch1st],
    test_rows: list[RichMatch1st],
    base_preds: np.ndarray,
    base_pool_mean: float,
    fmt: str,
    window_days: int,
    bias_window: int = 30,
    shrink: float = 0.70,
) -> np.ndarray:
    """Strictly past-only rolling era mean using `window_days` (90, 180, or 365)."""
    hist: list[tuple[datetime, float]] = []
    for r in sorted(train_intl_t10, key=lambda x: (x.match_date, x.match_id)):
        dt = _parse_date(r.match_date)
        if dt is not None:
            hist.append((dt, float(r.norm_total_runs)))

    clip_lo, clip_hi = (-12.0, 18.0) if fmt == "t20" else (-20.0, 30.0)
    resid_buf: list[float] = []
    out = np.zeros(len(test_rows), dtype=float)

    for i, (r, bp) in enumerate(zip(test_rows, base_preds)):
        dt = _parse_date(r.match_date) or datetime(2025, 1, 1)
        win_start = dt - timedelta(days=window_days)
        recent = [v for d, v in hist if win_start <= d < dt]
        if len(recent) < 10:
            recent = [v for d, v in hist if d < dt][-25:]
        era_mean = float(np.mean(recent)) if recent else base_pool_mean
        era_pred = era_mean + (float(bp) - base_pool_mean)
        offset = max(clip_lo, min(clip_hi, shrink * float(np.mean(resid_buf[-bias_window:])))) if len(resid_buf) >= 5 else 0.0
        out[i] = era_pred + offset

        act = float(r.norm_total_runs)
        resid_buf.append(act - era_pred)
        if len(resid_buf) > bias_window:
            resid_buf.pop(0)
        hist.append((dt, act))
    return out


def _rpo_times_expected_overs(
    train_intl_t10: list[RichMatch1st],
    test_rows: list[RichMatch1st],
    fmt: str,
) -> np.ndarray:
    """Predict runs-per-over x expected overs (using past all-out rate & overs survived)."""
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

    preds = []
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
        exp_overs = (1.0 - p_ao) * full_overs + p_ao * avg_ao_overs

        preds.append(exp_rpo * exp_overs)
        _push(r)
    return np.array(preds, dtype=float)


def _two_step_train_wreck(
    base_era_preds: np.ndarray,
    collapse_diff: np.ndarray,
    tier_gap: np.ndarray,
    test_rows: list[RichMatch1st],
    actuals: np.ndarray,
    fmt: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Two-step guess:
      Step 1: Flag likely collapse (past all-out diff > +0.06) or blowout (past tier gap > +14/+22)
      Step 2: Apply a regime-specific shift to the prediction.
    """
    gap_thresh = 14.0 if fmt == "t20" else 22.0
    collapse_shift = -14.0 if fmt == "t20" else -26.0
    blowout_shift = 12.0 if fmt == "t20" else 28.0

    preds = base_era_preds.copy()
    flags = []
    for i in range(len(test_rows)):
        if collapse_diff[i] >= 0.06:
            preds[i] += collapse_shift
            flags.append("collapse")
        elif tier_gap[i] >= gap_thresh:
            preds[i] += blowout_shift
            flags.append("blowout")
        else:
            flags.append("normal")

    all_out = np.array([r.wickets_lost >= 10 for r in test_rows], dtype=bool)
    blow_350 = (actuals >= 350.0) if fmt == "odi" else np.zeros(len(test_rows), dtype=bool)
    normal = (~all_out) & (~blow_350)

    def _mae(mask: np.ndarray) -> float | None:
        return round(float(np.mean(np.abs(actuals[mask] - preds[mask]))), 2) if int(mask.sum()) > 0 else None

    split_info = {
        "flagged_collapse_count": flags.count("collapse"),
        "flagged_blowout_count": flags.count("blowout"),
        "flagged_normal_count": flags.count("normal"),
        "normal_games_mae": _mae(normal),
        "all_out_collapses_mae": _mae(all_out),
    }
    if fmt == "odi":
        split_info["odi_350_plus_mae"] = _mae(blow_350)
    return preds, split_info


def _run_format(
    fmt: str,
    holdout_n: int,
    all_rows: list[RichMatch1st],
    venues_geo: dict[str, Any],
    fb_cfg: FallbackConfig,
) -> dict[str, Any]:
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
    else:
        pool = sorted(
            [r for r in all_rows if r.match_format == "odi" and r.is_clean_full and r.is_international and r.is_top10_pair],
            key=lambda x: (x.match_date, x.match_id),
        )
        non_intl_w = 0.0

    intl_t10 = [r for r in pool if r.is_international and r.is_top10_pair]
    test_rows = intl_t10[-holdout_n:]
    test_ids = {r.match_id for r in test_rows}
    cut = min(r.match_date for r in test_rows)
    cut_dt = _parse_date(cut) or datetime(2025, 1, 1)
    train_rows = [r for r in pool if r.match_date < cut and r.match_id not in test_ids]
    train_intl_t10 = [r for r in intl_t10 if r.match_date < cut and r.match_id not in test_ids]
    actuals = np.array([r.norm_total_runs for r in test_rows], dtype=float)
    target_mae = TARGETS_TO_BEAT[fmt]

    train_w = _recency_weights(train_rows, cut_dt, 180.0) * np.array(
        [1.0 if r.is_international else non_intl_w for r in train_rows], dtype=float
    )
    preds_base, _, base_pool_mean = _fit_predict_lookup(train_rows, train_w, test_rows, fmt, venues_geo, fb_cfg)
    preds_h2h = _fit_predict_h2h_venue_capped(train_rows, train_w, test_rows, fmt, venues_geo, fb_cfg)
    rel_src = preds_base if fmt == "t20" else preds_h2h
    preds_era365, _ = _apply_causal_era_anchor(train_intl_t10, test_rows, rel_src, base_pool_mean, fmt, bias_window=30, shrink=0.70)
    collapse_diff, tier_gap, _ = _compute_causal_team_rates(train_intl_t10, test_rows, fmt)

    # Check 1: Dumb last-5 ground average
    p_dumb = _dumb_last5_ground_avg(train_rows, test_rows)
    c1 = _metrics("Last-5 Ground Avg", p_dumb, actuals, target_mae)

    # Check 2: Time-window speed (90d, 180d, 365d)
    c2 = [
        _metrics("90-day Era Window", _era_window_preds(train_intl_t10, test_rows, rel_src, base_pool_mean, fmt, 90), actuals, target_mae),
        _metrics("180-day Era Window", _era_window_preds(train_intl_t10, test_rows, rel_src, base_pool_mean, fmt, 180), actuals, target_mae),
        _metrics("365-day Era Window", _era_window_preds(train_intl_t10, test_rows, rel_src, base_pool_mean, fmt, 365), actuals, target_mae),
    ]

    # Check 3: Runs-per-over x Expected Overs
    p_rpo = _rpo_times_expected_overs(train_intl_t10, test_rows, fmt)
    c3 = _metrics("Runs/Over x Expected Overs", p_rpo, actuals, target_mae)

    # Check 4: Two-Step "Train Wreck" Check
    p_tw, tw_splits = _two_step_train_wreck(preds_era365, collapse_diff, tier_gap, test_rows, actuals, fmt)
    c4 = _metrics("Two-Step Train Wreck", p_tw, actuals, target_mae)
    c4["splits"] = tw_splits

    return {
        "format": fmt,
        "target_mae_to_beat": target_mae,
        "holdout_n": len(test_rows),
        "check_1_dumb_average": c1,
        "check_2_time_windows": c2,
        "check_3_rpo_x_overs": c3,
        "check_4_two_step_train_wreck": c4,
    }


def _print_check_table(title: str, rows: list[dict[str, Any]], target_mae: float) -> None:
    print(f"\n=== {title} (Beat < {target_mae:.2f}) ===")
    hdr = f"{'Test':<28} | {'Avg Miss (MAE)':>14} | {'Bias (Act-Guess)':>16} | {'Beat Target?':>12}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        beat = f"YES ({r['delta_vs_target']:+.2f})" if r["beat_target"] else f"NO ({r['delta_vs_target']:+.2f})"
        print(f"{r['check']:<28} | {r['mae']:14.2f} | {r['bias_actual_minus_guess']:+16.2f} | {beat:>12}")


def main() -> None:
    cfg = load_config()
    scope = TeamScopeConfig.from_config(cfg)
    venues_geo = load_venues_geo(cfg.resolve_path("venues_geo_csv"))
    fb_cfg = FallbackConfig.from_settings(cfg.settings)
    all_rows, _ = _load_all_feeds(cfg, scope)

    t20 = _run_format("t20", 120, all_rows, venues_geo, fb_cfg)
    odi = _run_format("odi", 100, all_rows, venues_geo, fb_cfg)

    for label, res in (("WOMEN'S T20I (120 past games)", t20), ("WOMEN'S ODI (100 past games)", odi)):
        rows = [res["check_1_dumb_average"]] + res["check_2_time_windows"] + [res["check_3_rpo_x_overs"], res["check_4_two_step_train_wreck"]]
        _print_check_table(label, rows, res["target_mae_to_beat"])
        sp = res["check_4_two_step_train_wreck"]["splits"]
        print(f"   Two-Step flags: collapse={sp['flagged_collapse_count']}, blowout={sp['flagged_blowout_count']}, normal={sp['flagged_normal_count']}")
        extra = f", 350+ MAE={sp['odi_350_plus_mae']}" if "odi_350_plus_mae" in sp else ""
        print(f"   Two-Step split MAE: normal={sp['normal_games_mae']}, all-out={sp['all_out_collapses_mae']}{extra}")

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "t20i": t20,
        "odi": odi,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved results to {OUT_PATH}")


if __name__ == "__main__":
    main()
