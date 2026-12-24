"""Past-only Team Elo, Bowling Attack Strength, and Venue Scoring Rate checks.

T20I (20-over) and ODI (50-over) are kept strictly separate.
2nd-innings chase dynamics are excluded.
DOES NOT push to GitHub, modify production YAML configs, modify `src/wcm/modeling/predict.py`,
or write to any CSV logs.
"""

from __future__ import annotations

import json
import sys
import zipfile
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from experiments.check_overs_and_t20i_rate import _rpo_and_overs_detail  # noqa: E402
from experiments.fix_intercept_era_backtest import _apply_causal_era_anchor  # noqa: E402
from experiments.odi_t20i_regime_tests import _compute_causal_team_rates  # noqa: E402
from experiments.rigorous_benchmark import RichMatch1st, _load_all_feeds, _parse_date  # noqa: E402
from experiments.serious_untested_checks import _two_step_train_wreck  # noqa: E402
from wcm.config import load_config  # noqa: E402
from wcm.features.team_scope import TeamScopeConfig  # noqa: E402


OUT_PATH = ROOT_DIR / "data" / "processed" / "elo_bowling_venue_check.json"


def _load_match_winners(cfg: Any, fmt: str) -> dict[str, str]:
    zip_name = "w_t20i.zip" if fmt == "t20" else "w_odi.zip"
    zpath = cfg.resolve_path("raw_dir") / zip_name
    winners: dict[str, str] = {}
    if not zpath.exists():
        return winners
    with zipfile.ZipFile(zpath, "r") as zf:
        for name in zf.namelist():
            if not name.endswith(".json"):
                continue
            mid = Path(name).stem
            with zf.open(name) as fh:
                data = json.load(fh)
            w = ((data.get("info") or {}).get("outcome") or {}).get("winner")
            if w:
                winners[mid] = str(w)
    return winners


def _causal_features(
    train_intl: list[RichMatch1st],
    test_rows: list[RichMatch1st],
    winners_map: dict[str, str],
    fmt: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal (pre-match only) features aligned with `test_rows`:

    Returns:
      - `elo_gap`: `elo_bat - elo_bowl` (format-specific Elo, starts at 1500, k=24)
      - `bowl_rpo_delta`: bowling team's past RPO conceded minus format baseline
      - `bowl_wkt_delta`: bowling team's past wickets/over minus format baseline
      - `venue_delta`: shrunk venue 1st-innings mean minus trailing 365d era average
    """
    elo: dict[str, float] = defaultdict(lambda: 1500.0)
    k = 24.0
    bowl_rpo: dict[str, list[float]] = defaultdict(list)
    bowl_wpo: dict[str, list[float]] = defaultdict(list)
    ven_hist: dict[str, list[tuple[datetime, float]]] = defaultdict(list)
    g_rpo: list[float] = []
    g_wpo: list[float] = []
    g_runs: list[tuple[datetime, float]] = []

    def _push(r: RichMatch1st) -> None:
        dt = _parse_date(r.match_date)
        ov = max(1.0, r.legal_balls / 6.0)
        rpo = r.norm_total_runs / ov
        wpo = r.wickets_lost / ov
        bowl_rpo[r.bowling_team].append(rpo)
        bowl_wpo[r.bowling_team].append(wpo)
        g_rpo.append(rpo)
        g_wpo.append(wpo)
        if dt is not None:
            ven_hist[r.venue.strip().lower()].append((dt, float(r.norm_total_runs)))
            g_runs.append((dt, float(r.norm_total_runs)))

        win = winners_map.get(r.match_id)
        if win in (r.batting_team, r.bowling_team):
            ra = elo[r.batting_team]
            rb = elo[r.bowling_team]
            pa = 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))
            ya = 1.0 if win == r.batting_team else 0.0
            elo[r.batting_team] = ra + k * (ya - pa)
            elo[r.bowling_team] = rb + k * ((1.0 - ya) - (1.0 - pa))

    for r in sorted(train_intl, key=lambda x: (x.match_date, x.match_id)):
        _push(r)

    elo_gaps = np.zeros(len(test_rows), dtype=float)
    b_rpo_d = np.zeros(len(test_rows), dtype=float)
    b_wpo_d = np.zeros(len(test_rows), dtype=float)
    ven_d = np.zeros(len(test_rows), dtype=float)
    prior_n = 8.0

    for i, r in enumerate(test_rows):
        dt = _parse_date(r.match_date) or datetime(2025, 1, 1)
        elo_gaps[i] = elo[r.batting_team] - elo[r.bowling_team]

        base_rpo = float(np.mean(g_rpo[-60:]))
        base_wpo = float(np.mean(g_wpo[-60:]))
        br = bowl_rpo.get(r.bowling_team, [])[-20:]
        bw = bowl_wpo.get(r.bowling_team, [])[-20:]
        b_rpo_d[i] = ((sum(br) + prior_n * base_rpo) / (len(br) + prior_n)) - base_rpo
        b_wpo_d[i] = ((sum(bw) + prior_n * base_wpo) / (len(bw) + prior_n)) - base_wpo

        win365 = dt - timedelta(days=365)
        recent_g = [y for d, y in g_runs if win365 <= d < dt]
        era_mean = float(np.mean(recent_g)) if len(recent_g) >= 15 else float(np.mean([y for _, y in g_runs[-40:]]))
        vh = [y for d, y in ven_hist.get(r.venue.strip().lower(), []) if d < dt][-15:]
        if vh:
            shrink = len(vh) / (len(vh) + 6.0)
            ven_d[i] = shrink * (float(np.mean(vh)) - era_mean)
        else:
            ven_d[i] = 0.0

        _push(r)

    return elo_gaps, b_rpo_d, b_wpo_d, ven_d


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


def _run_format(cfg: Any, all_rows: list[RichMatch1st], fmt: str, holdout_n: int, target_mae: float) -> dict[str, Any]:
    intl = sorted(
        [r for r in all_rows if r.match_format == fmt and r.is_clean_full and r.is_international and r.is_top10_pair],
        key=lambda x: (x.match_date, x.match_id),
    )
    test_rows = intl[-holdout_n:]
    test_ids = {r.match_id for r in test_rows}
    cut = min(r.match_date for r in test_rows)
    train_rows = [r for r in intl if r.match_date < cut and r.match_id not in test_ids]
    actuals = np.array([r.norm_total_runs for r in test_rows], dtype=float)

    # Current locked winner predictions
    rpo_raw, _, _ = _rpo_and_overs_detail(train_rows, test_rows, fmt)
    rpo_ref_m = float(np.mean(_rpo_and_overs_detail(train_rows, train_rows[-40:], fmt)[0]))
    rpo_era, _ = _apply_causal_era_anchor(train_rows, test_rows, rpo_raw, rpo_ref_m, fmt, bias_window=30, shrink=0.70)
    col_diff, tier_gap, _ = _compute_causal_team_rates(train_rows, test_rows, fmt)

    if fmt == "t20":
        ref = rpo_era + np.clip(-65.0 * np.maximum(col_diff, 0.0), -10.0, 0.0)
        elo_coef = 0.04      # +100 Elo gap -> +4 runs in T20I
        bowl_rpo_coef = 4.0  # +1.0 RPO conceded -> +4 runs
        bowl_wkt_coef = -25.0
        ven_blend = 0.35
    else:
        ref, _ = _two_step_train_wreck(rpo_era, col_diff, tier_gap, test_rows, actuals, "odi")
        elo_coef = 0.12      # +100 Elo gap -> +12 runs in ODI
        bowl_rpo_coef = 10.0
        bowl_wkt_coef = -60.0
        ven_blend = 0.35

    winners_map = _load_match_winners(cfg, fmt)
    elo_gap, bowl_rpo_d, bowl_wpo_d, ven_d = _causal_features(train_rows, test_rows, winners_map, fmt)

    # 1. Past-only Team Elo adjustment
    p_elo = ref + np.clip(elo_coef * elo_gap, -18.0 if fmt == "t20" else -32.0, 18.0 if fmt == "t20" else 32.0)

    # 2. Bowling Attack Strength (RPO conceded + wicket pressure)
    p_bowl = ref + np.clip(bowl_rpo_coef * bowl_rpo_d + bowl_wkt_coef * bowl_wpo_d, -16.0 if fmt == "t20" else -30.0, 16.0 if fmt == "t20" else 30.0)

    # 3. Shrunk Venue Scoring Rate check
    p_venue = ref + ven_blend * ven_d

    # Combined test (Elo + Bowling + Venue)
    p_all3 = ref + 0.5 * (p_elo - ref) + 0.5 * (p_bowl - ref) + 0.5 * (p_venue - ref)

    models = [
        _metrics(f"Ref Winner ({target_mae:.2f})", ref, actuals, target_mae),
        _metrics("1. + Past-Only Team Elo", p_elo, actuals, target_mae),
        _metrics("2. + Bowling Strength", p_bowl, actuals, target_mae),
        _metrics("3. + Venue Rate Blend", p_venue, actuals, target_mae),
        _metrics("4. Combined (0.5x each)", p_all3, actuals, target_mae),
    ]
    return {"format": fmt, "target_mae": target_mae, "holdout_n": len(test_rows), "models": models}


def _print_table(title: str, res: dict[str, Any]) -> None:
    print(f"\n=== {title} (Beat < {res['target_mae']:.2f}) ===")
    hdr = f"  {'Model':<26} | {'MAE':>6} | {'MedAE':>6} | {'Bias (A-G)':>10} | {'Beat Target?':>13}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for m in res["models"]:
        bt = f"YES ({m['delta']:+.2f})" if m["beat_target"] else f"NO ({m['delta']:+.2f})"
        print(f"  {m['model']:<26} | {m['mae']:6.2f} | {m['median_ae']:6.2f} | {m['bias']:+10.2f} | {bt:>13}")


def main() -> None:
    cfg = load_config()
    scope = TeamScopeConfig.from_config(cfg)
    all_rows, _ = _load_all_feeds(cfg, scope)

    t20 = _run_format(cfg, all_rows, "t20", 120, 24.44)
    odi = _run_format(cfg, all_rows, "odi", 100, 43.70)

    _print_table("WOMEN'S T20I (120 past games)", t20)
    _print_table("WOMEN'S ODI  (100 past games)", odi)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "t20i": t20,
        "odi": odi,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved results to {OUT_PATH}")


if __name__ == "__main__":
    main()
