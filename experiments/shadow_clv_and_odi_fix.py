"""T20I shadow CLV ledger setup + ODI full-innings bias & dispersion diagnostic.

DOES NOT modify production YAML configs or `src/wcm/modeling/predict.py`.
"""

from __future__ import annotations

import csv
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

from experiments.full_signal_search import _eval_causal_bias_and_sd  # noqa: E402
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
from wcm.features.venue_fallback import FallbackConfig  # noqa: E402


SHADOW_CSV_PATH = ROOT_DIR / "data" / "processed" / "clv_shadow_log.csv"
DIAG_JSON_PATH = ROOT_DIR / "data" / "processed" / "shadow_and_odi_diag.json"

SHADOW_COLUMNS = [
    "match_date",
    "format",
    "market",
    "batting_team",
    "bowling_team",
    "line",
    "model_proj",
    "model_sd",
    "model_p_over",
    "opening_odds",
    "bet_odds",
    "closing_odds",
    "actual_total",
    "clv_edge",
]


def _seed_t20_shadow_csv(
    all_rows: list[RichMatch1st],
    venues_geo: dict[str, Any],
    fb_cfg: FallbackConfig,
) -> list[dict[str, Any]]:
    """Compute current Model B (pooled w=0.50, 180d) baselines & write `clv_shadow_log.csv`."""
    t20_pool = [r for r in all_rows if r.match_format == "t20" and r.is_clean_full]
    ref_dt = datetime(2026, 12, 24)
    w_pool = _recency_weights(t20_pool, ref_dt, 180.0) * np.array(
        [1.0 if r.is_international else 0.50 for r in t20_pool], dtype=float
    )

    upcoming = [
        ("2026-12-26", "Willowmoore Park, Benoni"),
        ("2026-12-29", "Senwes Park, Potchefstroom"),
        ("2026-12-30", "Senwes Park, Potchefstroom"),
    ]
    dummy_rows: list[RichMatch1st] = []
    for dt, ven in upcoming:
        dummy_rows.append(
            RichMatch1st(
                match_id=f"upcoming_{dt}",
                match_date=dt,
                match_format="t20",
                source_id="w_t20i",
                base_weight=1.0,
                is_international=True,
                is_top10_pair=True,
                batting_team="South Africa",
                bowling_team="India",
                venue=ven,
                city=ven.split(",")[-1].strip(),
                toss_winner=None,
                toss_decision=None,
                chose_to_bat=0,
                scheduled_overs=20.0,
                outcome_method=None,
                total_runs=0,
                norm_total_runs=0.0,
                wickets_lost=0,
                legal_balls=120,
                run_rate=0.0,
                pp_runs=0,
                mid_runs=0,
                dth_runs=0,
                pp_wkts=0,
                mid_wkts=0,
                dth_wkts=0,
                is_shortened_or_dls=False,
                is_outlier=False,
                is_clean_full=True,
                shorten_reason="",
                innings_count=0,
                has_missing_meta=False,
                players_1st_inn=[],
            )
        )

    preds, res_sd, _ = _fit_predict_lookup(t20_pool, w_pool, dummy_rows, "t20", venues_geo, fb_cfg)
    # Apply causal calibrated SD scale observed in powerplay_calibration.json (~1.12x for T20I Full Model B 180d)
    cal_sd = round(res_sd * 1.12, 1)

    csv_rows: list[dict[str, Any]] = []
    for (dt, _ven), p in zip(upcoming, preds):
        csv_rows.append(
            {
                "match_date": dt,
                "format": "t20i",
                "market": "full_20ov",
                "batting_team": "South Africa",
                "bowling_team": "India",
                "line": "",
                "model_proj": round(float(p), 1),
                "model_sd": cal_sd,
                "model_p_over": "",
                "opening_odds": "",
                "bet_odds": "",
                "closing_odds": "",
                "actual_total": "",
                "clv_edge": "",
            }
        )

    SHADOW_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SHADOW_CSV_PATH.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SHADOW_COLUMNS)
        writer.writeheader()
        writer.writerows(csv_rows)
    return csv_rows


def _run_odi_diagnostic(all_rows: list[RichMatch1st]) -> dict[str, Any]:
    odi_clean = sorted(
        [r for r in all_rows if r.match_format == "odi" and r.is_international and r.is_top10_pair and r.is_clean_full],
        key=lambda x: (x.match_date, x.match_id),
    )
    test_rows = odi_clean[-100:]
    test_ids = {r.match_id for r in test_rows}
    cutoff_date = min(r.match_date for r in test_rows)
    cutoff_dt = _parse_date(cutoff_date) or datetime(2025, 4, 13)

    train_intl_top10 = [r for r in odi_clean if r.match_date < cutoff_date and r.match_id not in test_ids]
    seen: set[str] = set()
    train_pooled: list[RichMatch1st] = []
    for r in all_rows:
        if r.match_format == "odi" and r.is_clean_full and r.match_date < cutoff_date and r.match_id not in test_ids:
            if r.match_id not in seen:
                seen.add(r.match_id)
                train_pooled.append(r)

    y_te = np.array([r.norm_total_runs for r in test_rows], dtype=float)
    seed_rows = train_intl_top10[-40:]
    y_seed = np.array([r.norm_total_runs for r in seed_rows], dtype=float)

    # Check 350+ run outliers and Dec 2026 IND vs SA ODIs in holdout / raw cache
    outliers_350 = [
        {
            "match_id": r.match_id,
            "match_date": r.match_date,
            "matchup": f"{r.batting_team} vs {r.bowling_team}",
            "venue": r.venue,
            "total_runs": r.total_runs,
            "wickets_lost": r.wickets_lost,
        }
        for r in test_rows
        if r.total_runs >= 350
    ]
    dec_2026_ind_sa = [
        {
            "match_id": r.match_id,
            "match_date": r.match_date,
            "matchup": f"{r.batting_team} vs {r.bowling_team}",
            "venue": r.venue,
            "total_runs": r.total_runs,
            "wickets_lost": r.wickets_lost,
            "is_clean_full": r.is_clean_full,
        }
        for r in all_rows
        if r.match_format == "odi"
        and r.match_date >= "2026-12-01"
        and {r.batting_team, r.bowling_team} == {"India", "South Africa"}
    ]

    # Half-year scoring regime breakdown across holdout
    by_half_year: dict[str, list[float]] = defaultdict(list)
    for r in test_rows:
        y = r.match_date[:4]
        h = "H1" if int(r.match_date[5:7]) <= 6 else "H2"
        by_half_year[f"{y}-{h}"].append(float(r.total_runs))
    regime_summary = {
        k: {"matches": len(v), "mean_1st_inn": round(float(np.mean(v)), 1), "max_1st_inn": int(max(v))}
        for k, v in sorted(by_half_year.items())
    }

    # Test 60d / 90d / 120d / 180d recency decay on Model E (before vs after causal ewm_30 + SD cal)
    decay_results = []
    worst_residuals_180: list[dict[str, Any]] = []
    for hl in (60.0, 90.0, 120.0, 180.0):
        w_pool = _recency_weights(train_pooled, cutoff_dt, hl)
        mw = WeightedRidge(alpha=5.0).fit(train_pooled, np.array([r.wickets_lost for r in train_pooled], dtype=float), w_pool, cutoff_dt)
        pw_tr = np.clip(mw.predict(train_pooled, cutoff_dt), 1.0, 10.0)
        mrr = WeightedRidge(alpha=5.0).fit(train_pooled, np.array([r.run_rate for r in train_pooled], dtype=float), w_pool, cutoff_dt, extra_col=pw_tr)

        pw_te = np.clip(mw.predict(test_rows, cutoff_dt), 1.0, 10.0)
        preds_raw = np.clip(mrr.predict(test_rows, cutoff_dt, extra_col=pw_te) * 50.0, 70.0, 420.0)
        base_sd = mrr.residual_sd * 50.0

        pw_sd = np.clip(mw.predict(seed_rows, cutoff_dt), 1.0, 10.0)
        seed_preds = np.clip(mrr.predict(seed_rows, cutoff_dt, extra_col=pw_sd) * 50.0, 70.0, 420.0)
        seed_errors = seed_preds - y_seed

        _, _, before = _eval_causal_bias_and_sd(preds_raw, y_te, base_sd, seed_errors, "none", 0)
        cal_preds, _, after = _eval_causal_bias_and_sd(preds_raw, y_te, base_sd, seed_errors, "ewm", 30)

        # Also check mean bias excluding 350+ outliers (diagnostic only)
        mask_no350 = y_te < 350
        bias_no350 = float(np.mean(cal_preds[mask_no350] - y_te[mask_no350]))
        mae_no350 = float(np.mean(np.abs(cal_preds[mask_no350] - y_te[mask_no350])))

        decay_results.append({
            "half_life_days": int(hl),
            "before_cal": before,
            "after_ewm30_cal": after,
            "after_cal_excl_350plus": {
                "matches": int(mask_no350.sum()),
                "mae": round(mae_no350, 3),
                "mean_bias": round(bias_no350, 3),
            },
        })

        if hl == 180.0:
            errs = preds_raw - y_te
            idx_sorted = np.argsort(errs)[:8]  # largest under-predictions (actual >> pred)
            for i in idx_sorted:
                r = test_rows[int(i)]
                worst_residuals_180.append({
                    "match_date": r.match_date,
                    "matchup": f"{r.batting_team} vs {r.bowling_team}",
                    "venue": r.venue,
                    "pred_raw": round(float(preds_raw[int(i)]), 1),
                    "actual": int(r.total_runs),
                    "residual": round(float(errs[int(i)]), 1),
                    "wickets_lost": int(r.wickets_lost),
                })

    return {
        "holdout_count": len(test_rows),
        "holdout_date_range": [cutoff_date, max(r.match_date for r in test_rows)],
        "outliers_350plus_in_holdout": outliers_350,
        "dec_2026_ind_vs_sa_in_cache": dec_2026_ind_sa,
        "holdout_half_year_regime": regime_summary,
        "model_e_decay_diagnostic": decay_results,
        "worst_8_underpredictions_180d": worst_residuals_180,
    }


def main() -> None:
    cfg = load_config()
    scope = TeamScopeConfig.from_config(cfg)
    venues_geo = load_venues_geo(cfg.resolve_path("venues_geo_csv"))
    fb_cfg = FallbackConfig.from_settings(cfg.settings)
    all_rows, _ = _load_all_feeds(cfg, scope)

    shadow_rows = _seed_t20_shadow_csv(all_rows, venues_geo, fb_cfg)
    odi_diag = _run_odi_diagnostic(all_rows)

    print("=== 1. T20I Shadow CLV Ledger Seeded (data/processed/clv_shadow_log.csv) ===")
    for r in shadow_rows:
        print(f"  {r['match_date']} | {r['batting_team']} vs {r['bowling_team']} | {r['market']} | proj={r['model_proj']} ± {r['model_sd']}")

    print(f"\n=== 2. ODI Full-Innings Bias & Dispersion Diagnostic ({odi_diag['holdout_count']} holdout, {odi_diag['holdout_date_range'][0]}..{odi_diag['holdout_date_range'][1]}) ===")
    print(f"  350+ run outliers in holdout: {len(odi_diag['outliers_350plus_in_holdout'])}")
    for o in odi_diag["outliers_350plus_in_holdout"]:
        print(f"    - {o['match_date']} {o['matchup']} @ {o['venue']}: {o['total_runs']}/{o['wickets_lost']}")

    print(f"  Dec 2026 India vs South Africa ODIs in cache: {len(odi_diag['dec_2026_ind_vs_sa_in_cache'])}")
    for m in odi_diag["dec_2026_ind_vs_sa_in_cache"]:
        print(f"    - {m['match_date']} {m['matchup']} @ {m['venue']}: {m['total_runs']}/{m['wickets_lost']} (clean={m['is_clean_full']})")

    print("\n  Holdout scoring regime by half-year:")
    for k, v in odi_diag["holdout_half_year_regime"].items():
        print(f"    {k}: n={v['matches']:2d}, mean={v['mean_1st_inn']:.1f}, max={v['max_1st_inn']}")

    print("\n  Model E Recency Decay (Before vs After causal ewm_30 + SD cal):")
    hdr = f"  {'HL':>4} | {'State':<8} | {'MAE':>6} | {'RMSE':>6} | {'Bias':>7} | {'Over%':>6} | {'Cal1s%':>6} | {'No350+ Bias':>11}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for d in odi_diag["model_e_decay_diagnostic"]:
        b = d["before_cal"]
        a = d["after_ewm30_cal"]
        n350 = d["after_cal_excl_350plus"]
        print(f"  {d['half_life_days']:3d}d | {'before':<8} | {b['mae']:6.2f} | {b['rmse']:6.2f} | {b['mean_bias']:+7.2f} | {b['over_rate_pct']:5.1f}% | {b['cal_1s_cov_pct']:5.1f}% | {'-':>11}")
        print(f"  {d['half_life_days']:3d}d | {'ewm_30':<8} | {a['mae']:6.2f} | {a['rmse']:6.2f} | {a['mean_bias']:+7.2f} | {a['over_rate_pct']:5.1f}% | {a['cal_1s_cov_pct']:5.1f}% | {n350['mean_bias']:+11.2f}")

    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "t20i_shadow_ledger_path": str(SHADOW_CSV_PATH),
        "t20i_shadow_rows": shadow_rows,
        "odi_diagnostic": odi_diag,
    }
    DIAG_JSON_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved diagnostic JSON to {DIAG_JSON_PATH}")


if __name__ == "__main__":
    main()
