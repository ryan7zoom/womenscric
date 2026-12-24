"""Final local pre-deploy audit for locked T20I & ODI 1st-innings models (strictly separate).

1. Time-split stability check (first half vs second half chronologically)
2. Top-5 worst misses audit for both locked winners
3. Isolated upcoming SA vs IND T20I predictions (both toss outcomes, no dummy state pollution)
4. Reproducibility & single-match runtime check

DOES NOT push to GitHub, modify production YAML configs, modify `src/wcm/modeling/predict.py`,
or write to any CSV logs.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from experiments.check_overs_and_t20i_rate import _rpo_and_overs_detail  # noqa: E402
from experiments.elo_bowling_venue_check import _causal_features, _load_match_winners  # noqa: E402
from experiments.fix_intercept_era_backtest import _apply_causal_era_anchor  # noqa: E402
from experiments.odi_rate_twostep_and_sa_check import _dummy_t20  # noqa: E402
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


OUT_PATH = ROOT_DIR / "data" / "processed" / "final_pre_deploy_checks.json"


def _compute_current_elos(rows: list[RichMatch1st], winners_map: dict[str, str]) -> dict[str, float]:
    elo: dict[str, float] = defaultdict(lambda: 1500.0)
    k = 24.0
    for r in sorted(rows, key=lambda x: (x.match_date, x.match_id)):
        win = winners_map.get(r.match_id)
        if win in (r.batting_team, r.bowling_team):
            ra, rb = elo[r.batting_team], elo[r.bowling_team]
            pa = 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))
            ya = 1.0 if win == r.batting_team else 0.0
            elo[r.batting_team] = ra + k * (ya - pa)
            elo[r.bowling_team] = rb + k * ((1.0 - ya) - (1.0 - pa))
    return dict(elo)


def _half_split(preds_base: np.ndarray, preds_win: np.ndarray, actuals: np.ndarray, dates: list[str], label: str) -> list[dict[str, Any]]:
    mid = len(actuals) // 2
    out = []
    for h_name, s, e in (("First half", 0, mid), ("Second half", mid, len(actuals))):
        b_mae = float(np.mean(np.abs(actuals[s:e] - preds_base[s:e])))
        w_mae = float(np.mean(np.abs(actuals[s:e] - preds_win[s:e])))
        w_bias = float(np.mean(actuals[s:e] - preds_win[s:e]))
        out.append({
            "format": label,
            "half": h_name,
            "n": e - s,
            "date_range": f"{dates[s]}..{dates[e - 1]}",
            "baseline_mae": round(b_mae, 2),
            "winner_mae": round(w_mae, 2),
            "delta": round(w_mae - b_mae, 2),
            "winner_bias": round(w_bias, 2),
            "beats_baseline": w_mae < b_mae,
        })
    return out


def _top_5_misses(rows: list[RichMatch1st], preds: np.ndarray, actuals: np.ndarray) -> list[dict[str, Any]]:
    idxs = np.argsort(np.abs(actuals - preds))[-5:][::-1]
    out = []
    for i in idxs:
        r = rows[int(i)]
        g = float(preds[int(i)])
        a = int(round(actuals[int(i)]))
        out.append({
            "date": r.match_date,
            "matchup": f"{r.batting_team} vs {r.bowling_team}",
            "venue": r.venue,
            "actual": a,
            "wickets_lost": int(r.wickets_lost),
            "guess": round(g, 1),
            "miss_actual_minus_guess": round(a - g, 1),
        })
    return out


def main() -> None:
    cfg = load_config()
    scope = TeamScopeConfig.from_config(cfg)
    venues_geo = load_venues_geo(cfg.resolve_path("venues_geo_csv"))
    fb_cfg = FallbackConfig.from_settings(cfg.settings)
    all_rows, _ = _load_all_feeds(cfg, scope)

    # ---------- T20I Setup & Locked Winner (23.80 MAE) ----------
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

    t20_w = _recency_weights(t20_train_pool, t20_cut_dt, 180.0) * np.array([1.0 if r.is_international else 0.50 for r in t20_train_pool])
    t20_base_preds, _, _ = _fit_predict_lookup(t20_train_pool, t20_w, t20_test, "t20", venues_geo, fb_cfg)

    t20_rpo_raw, _, _ = _rpo_and_overs_detail(t20_train_intl, t20_test, "t20")
    t20_rpo_ref_m = float(np.mean(_rpo_and_overs_detail(t20_train_intl, t20_train_intl[-40:], "t20")[0]))
    t20_rpo_era, _ = _apply_causal_era_anchor(t20_train_intl, t20_test, t20_rpo_raw, t20_rpo_ref_m, "t20", bias_window=30, shrink=0.70)
    t20_col_diff, _, _ = _compute_causal_team_rates(t20_train_intl, t20_test, "t20")
    t20_ref = t20_rpo_era + np.clip(-65.0 * np.maximum(t20_col_diff, 0.0), -10.0, 0.0)
    t20_winners_map = _load_match_winners(cfg, "t20")
    t20_elo_gap, _, _, _ = _causal_features(t20_train_intl, t20_test, t20_winners_map, "t20")
    t20_win_preds = t20_ref + np.clip(0.04 * t20_elo_gap, -18.0, 18.0)

    # ---------- ODI Setup & Locked Winner (43.57 MAE) ----------
    odi_intl = sorted(
        [r for r in all_rows if r.match_format == "odi" and r.is_clean_full and r.is_international and r.is_top10_pair],
        key=lambda x: (x.match_date, x.match_id),
    )
    odi_test = odi_intl[-100:]
    odi_ids = {r.match_id for r in odi_test}
    odi_cut = min(r.match_date for r in odi_test)
    odi_cut_dt = _parse_date(odi_cut) or datetime(2025, 4, 13)
    odi_train_intl = [r for r in odi_intl if r.match_date < odi_cut and r.match_id not in odi_ids]
    odi_actuals = np.array([r.norm_total_runs for r in odi_test], dtype=float)

    odi_w = _recency_weights(odi_train_intl, odi_cut_dt, 180.0)
    odi_base_preds, _, _ = _fit_predict_lookup(odi_train_intl, odi_w, odi_test, "odi", venues_geo, fb_cfg)

    odi_rpo_raw, _, _ = _rpo_and_overs_detail(odi_train_intl, odi_test, "odi")
    odi_rpo_ref_m = float(np.mean(_rpo_and_overs_detail(odi_train_intl, odi_train_intl[-40:], "odi")[0]))
    odi_rpo_era, _ = _apply_causal_era_anchor(odi_train_intl, odi_test, odi_rpo_raw, odi_rpo_ref_m, "odi", bias_window=30, shrink=0.70)
    odi_col_diff, odi_tier_gap, _ = _compute_causal_team_rates(odi_train_intl, odi_test, "odi")
    odi_ref, _ = _two_step_train_wreck(odi_rpo_era, odi_col_diff, odi_tier_gap, odi_test, odi_actuals, "odi")
    odi_winners_map = _load_match_winners(cfg, "odi")
    odi_elo_gap, odi_brpo_d, odi_bwpo_d, odi_ven_d = _causal_features(odi_train_intl, odi_test, odi_winners_map, "odi")
    p_elo = odi_ref + np.clip(0.12 * odi_elo_gap, -32.0, 32.0)
    p_bowl = odi_ref + np.clip(10.0 * odi_brpo_d - 60.0 * odi_bwpo_d, -30.0, 30.0)
    p_ven = odi_ref + 0.35 * odi_ven_d
    odi_win_preds = odi_ref + 0.5 * (p_elo - odi_ref) + 0.5 * (p_bowl - odi_ref) + 0.5 * (p_ven - odi_ref)

    # 1. Time-split stability check
    t20_halves = _half_split(t20_base_preds, t20_win_preds, t20_actuals, [r.match_date for r in t20_test], "T20I")
    odi_halves = _half_split(odi_base_preds, odi_win_preds, odi_actuals, [r.match_date for r in odi_test], "ODI")

    print("=== 1. TIME-SPLIT STABILITY CHECK (First Half vs Second Half) ===")
    for h in t20_halves + odi_halves:
        print(f"  {h['format']:<4} | {h['half']:<11} ({h['n']} games, {h['date_range']}) | Base={h['baseline_mae']:.2f} -> Winner={h['winner_mae']:.2f} ({h['delta']:+.2f}) | Bias={h['winner_bias']:+.2f} | Beats={h['beats_baseline']}")

    # 2. Worst-miss & extreme-error audit
    t20_misses = _top_5_misses(t20_test, t20_win_preds, t20_actuals)
    odi_misses = _top_5_misses(odi_test, odi_win_preds, odi_actuals)
    print("\n=== 2A. TOP 5 WORST T20I MISSES (Locked Winner: 23.80 MAE) ===")
    for m in t20_misses:
        print(f"  {m['date']} | {m['matchup']:<28} | act={m['actual']:3d}/{m['wickets_lost']:<2d} | guess={m['guess']:5.1f} | miss={m['miss_actual_minus_guess']:+6.1f}")
    print("\n=== 2B. TOP 5 WORST ODI MISSES (Locked Winner: 43.57 MAE) ===")
    for m in odi_misses:
        print(f"  {m['date']} | {m['matchup']:<28} | act={m['actual']:3d}/{m['wickets_lost']:<2d} | guess={m['guess']:5.1f} | miss={m['miss_actual_minus_guess']:+6.1f}")

    # 3. Upcoming SA vs IND T20I Predictions (Both Toss Outcomes, Isolated)
    current_elos = _compute_current_elos(t20_intl, t20_winners_map)
    sa_elo = round(current_elos.get("South Africa", 1500.0), 1)
    ind_elo = round(current_elos.get("India", 1500.0), 1)
    last_dt = datetime(2026, 12, 24)
    recent_365 = [r.norm_total_runs for r in t20_intl if (_parse_date(r.match_date) or last_dt) >= last_dt - timedelta(days=365)]
    era_avg_365 = float(np.mean(recent_365))
    last30_resids = [float(r.norm_total_runs - p) for r, p in zip(t20_test[-30:], t20_rpo_era[-30:])]
    bias_offset = max(-12.0, min(18.0, 0.70 * float(np.mean(last30_resids))))
    up_rpo_ref_m = float(np.mean(_rpo_and_overs_detail(t20_intl, t20_intl[-40:], "t20")[0]))

    fixtures = [
        ("2026-12-26", "Willowmoore Park, Benoni"),
        ("2026-12-29", "Senwes Park, Potchefstroom"),
        ("2026-12-30", "Senwes Park, Potchefstroom"),
    ]
    upcoming_rows = []
    t_single_start = time.perf_counter()
    for dt_s, ven in fixtures:
        for bat, bowl, bat_elo, bowl_elo in (
            ("South Africa", "India", sa_elo, ind_elo),
            ("India", "South Africa", ind_elo, sa_elo),
        ):
            single = _dummy_t20(dt_s, ven, bat, bowl)
            rp_arr, _, _ = _rpo_and_overs_detail(t20_intl, [single], "t20")
            cd_arr, _, _ = _compute_causal_team_rates(t20_intl, [single], "t20")
            damper = float(np.clip(-65.0 * max(float(cd_arr[0]), 0.0), -10.0, 0.0))
            elo_adj = float(np.clip(0.04 * (bat_elo - bowl_elo), -18.0, 18.0))
            guess = era_avg_365 + (float(rp_arr[0]) - up_rpo_ref_m) + bias_offset + damper + elo_adj
            upcoming_rows.append({
                "date": dt_s,
                "venue": ven,
                "batting_first": bat,
                "bowling_first": bowl,
                "guess": round(guess, 1),
                "era_avg_365d": round(era_avg_365, 1),
                "bat_elo": bat_elo,
                "bowl_elo": bowl_elo,
                "elo_adj": round(elo_adj, 1),
            })
    single_ms = round(((time.perf_counter() - t_single_start) * 1000.0) / len(upcoming_rows), 1)

    print("\n=== 3. UPCOMING SA vs IND T20I PREDICTIONS (BOTH TOSS OUTCOMES, ISOLATED) ===")
    print(f"  Current Past-Only T20I Elo: India={ind_elo}, South Africa={sa_elo} | 365d Era Avg={era_avg_365:.1f}")
    print(f"  {'Date':<10} | {'Venue':<26} | {'Batting 1st':<12} | {'Guess':>6} | {'Elo Adj':>7}")
    print("  " + "-" * 74)
    for u in upcoming_rows:
        print(f"  {u['date']:<10} | {u['venue']:<26} | {u['batting_first']:<12} | {u['guess']:6.1f} | {u['elo_adj']:+7.1f}")

    # 4. Reproducibility & Packaging Check
    required_files = [
        "data/raw/w_t20i.zip",
        "data/raw/w_odi.zip",
        "data/raw/wbbl.zip",
        "data/raw/wpl.zip",
        "data/raw/w_hundred.zip",
        "data/seeds/venues_geo.csv",
        "config/settings.yaml",
        "config/league_weights.yaml",
        "src/wcm/config.py",
        "src/wcm/enrichment/weather.py",
        "src/wcm/features/team_scope.py",
        "src/wcm/features/venue_fallback.py",
        "src/wcm/ingestion/cricsheet.py",
        "experiments/rigorous_benchmark.py",
        "experiments/fix_intercept_era_backtest.py",
        "experiments/odi_t20i_regime_tests.py",
        "experiments/serious_untested_checks.py",
        "experiments/check_overs_and_t20i_rate.py",
        "experiments/elo_bowling_venue_check.py",
    ]
    missing = [f for f in required_files if not (ROOT_DIR / f).exists()]
    print(f"\n=== 4. REPRODUCIBILITY & PACKAGING CHECK ===")
    print(f"  Required local files present: {len(required_files) - len(missing)}/{len(required_files)} (missing={missing})")
    print(f"  Single-match isolated scoring runtime (in-memory): {single_ms} ms")

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "time_split_stability": {"t20i": t20_halves, "odi": odi_halves},
        "worst_5_misses": {"t20i": t20_misses, "odi": odi_misses},
        "upcoming_sa_vs_ind_both_toss": {
            "era_avg_365d": round(era_avg_365, 1),
            "current_elos": {"India": ind_elo, "South Africa": sa_elo},
            "predictions": upcoming_rows,
        },
        "reproducibility": {
            "required_files": required_files,
            "missing_files": missing,
            "single_match_runtime_ms": single_ms,
        },
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved results to {OUT_PATH}")


if __name__ == "__main__":
    main()
