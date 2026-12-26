"""Standalone read-only single-match 1st-innings predictor for Women's T20I & ODI.

Wraps the locked experiment winners strictly in isolated mode (never appends
dummy `total_runs = 0` rows into rolling state):
- T20I: RPO + 365d Era + Collapse Damper + Past-Only Elo (23.80 MAE)
- ODI:  RPO + 365d Era + Two-Step + 0.5x Elo/Bowling/Venue (43.57 MAE)

Prints a clean plain-English summary table to stdout, appends the exact same
summary to `GITHUB_STEP_SUMMARY` (when running in GitHub Actions), and
optionally pushes to Telegram if `TELEGRAM_BOT_TOKEN` & `TELEGRAM_CHAT_ID` are set.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import requests

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from experiments.check_overs_and_t20i_rate import _rpo_and_overs_detail  # noqa: E402
from experiments.elo_bowling_venue_check import _causal_features, _load_match_winners  # noqa: E402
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


def _make_dummy_match(match_format: str, date_str: str, venue: str, bat_team: str, bowl_team: str) -> RichMatch1st:
    return RichMatch1st(
        match_id=f"predict_{match_format}_{date_str}",
        match_date=date_str,
        match_format=match_format,
        source_id="w_t20i" if match_format == "t20" else "w_odi",
        base_weight=1.0,
        is_international=True,
        is_top10_pair=True,
        batting_team=bat_team,
        bowling_team=bowl_team,
        venue=venue,
        city=venue.split(",")[-1].strip() if venue else None,
        toss_winner=bat_team,
        toss_decision="bat",
        chose_to_bat=1,
        scheduled_overs=20.0 if match_format == "t20" else 50.0,
        outcome_method=None,
        total_runs=0,
        norm_total_runs=0.0,
        wickets_lost=0,
        legal_balls=120 if match_format == "t20" else 300,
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


def _resolve_venue_status(raw_venue: str, known_venues: set[str]) -> tuple[str, str]:
    """Return (venue_for_model, plain_english_status)."""
    cleaned = (raw_venue or "").strip()
    if not cleaned or cleaned.lower() == "auto":
        return "__UNKNOWN_VENUE__", "Venue not in dataset (used 365d era average)"
    vk = cleaned.lower()
    if vk in known_venues:
        return cleaned, f"Matched ({cleaned})"
    # Partial prefix match (e.g., "Benoni" matching "Willowmoore Park, Benoni")
    matches = [v for v in known_venues if vk in v]
    if len(matches) == 1:
        return matches[0], f"Matched ({cleaned})"
    return "__UNKNOWN_VENUE__", f"Venue not in dataset (used 365d era average)"


def _send_telegram(text: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": text, "disable_web_page_preview": True},
            timeout=10,
        )
    except requests.RequestException:
        pass


def _parse_user_date(raw_date: str) -> tuple[str, str, datetime]:
    """Parse DD-MM-YYYY or YYYY-MM-DD (blank = today UTC).

    Returns (iso_yyyy_mm_dd, display_dd_mm_yyyy, naive_datetime).
    """
    cleaned = (raw_date or "").strip()
    if not cleaned:
        dt = datetime.now(timezone.utc).replace(tzinfo=None)
        return dt.strftime("%Y-%m-%d"), dt.strftime("%d-%m-%Y"), dt
    for fmt in ("%d-%m-%Y", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(cleaned, fmt)
            return dt.strftime("%Y-%m-%d"), dt.strftime("%d-%m-%Y"), dt
        except ValueError:
            continue
    # Safe fallback to today UTC if input format is unexpected
    dt = datetime.now(timezone.utc).replace(tzinfo=None)
    return dt.strftime("%Y-%m-%d"), dt.strftime("%d-%m-%Y"), dt


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Standalone Women's Cricket 1st-Innings Predictor")
    p.add_argument("--format", dest="match_format", choices=["t20i", "odi"], required=True)
    p.add_argument("--date", nargs="?", const="", default="", help="Optional DD-MM-YYYY or YYYY-MM-DD (defaults to today UTC)")
    p.add_argument("--venue", nargs="?", const="auto", default="auto", help="Optional venue name (blank or 'auto' uses era fallback)")
    p.add_argument("--batting-first", required=True)
    p.add_argument("--bowling-first", required=True)
    p.add_argument("--bowling-xi", nargs="?", const="", default="", help="Optional comma-separated bowling XI for ODI spin/pace adjustment")
    p.add_argument("--pitch-note", choices=["balanced", "slow", "flat"], default="balanced")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    fmt = "t20" if args.match_format == "t20i" else "odi"
    match_date, display_date, target_dt = _parse_user_date(args.date)

    cfg = load_config()
    scope = TeamScopeConfig.from_config(cfg)
    venues_geo = load_venues_geo(cfg.resolve_path("venues_geo_csv"))
    fb_cfg = FallbackConfig.from_settings(cfg.settings)
    all_rows, _ = _load_all_feeds(cfg, scope)

    # Strictly separate format history (international top-10 clean full-length matches)
    intl_rows = sorted(
        [
            r for r in all_rows
            if r.match_format == fmt and r.is_clean_full and r.is_international and r.is_top10_pair
            and r.match_date < match_date
        ],
        key=lambda x: (x.match_date, x.match_id),
    )
    if len(intl_rows) < 60:
        intl_rows = sorted(
            [r for r in all_rows if r.match_format == fmt and r.is_clean_full and r.is_international and r.is_top10_pair],
            key=lambda x: (x.match_date, x.match_id),
        )

    known_venues = {r.venue.strip().lower() for r in intl_rows}
    model_venue, venue_status = _resolve_venue_status(args.venue, known_venues)
    single = _make_dummy_match(fmt, match_date, model_venue, args.batting_first, args.bowling_first)

    # Trailing 365-day era average (prior matches only, anchored to match date)
    recent_365 = [
        r.norm_total_runs
        for r in intl_rows
        if (_parse_date(r.match_date) or target_dt) >= target_dt - timedelta(days=365)
    ]
    era_avg_365 = float(np.mean(recent_365)) if recent_365 else float(np.mean([r.norm_total_runs for r in intl_rows[-40:]]))

    winners_map = _load_match_winners(cfg, fmt)
    elos = _compute_current_elos(intl_rows, winners_map)
    bat_elo = round(elos.get(args.batting_first, 1500.0), 1)
    bowl_elo = round(elos.get(args.bowling_first, 1500.0), 1)

    if fmt == "t20":
        # Locked T20I Winner: RPO + 365d Era + Collapse Damper + Past-Only Elo (23.80 MAE)
        holdout_n = 120
        hist_test = intl_rows[-holdout_n:]
        hist_train = intl_rows[:-holdout_n] if len(intl_rows) > holdout_n + 40 else intl_rows
        h_rpo_raw, _, _ = _rpo_and_overs_detail(hist_train, hist_test, "t20")
        h_rpo_ref_m = float(np.mean(_rpo_and_overs_detail(hist_train, hist_train[-40:], "t20")[0]))
        h_rpo_era, _ = _apply_causal_era_anchor(hist_train, hist_test, h_rpo_raw, h_rpo_ref_m, "t20", bias_window=30, shrink=0.70)
        last30_resids = [float(r.norm_total_runs - p) for r, p in zip(hist_test[-30:], h_rpo_era[-30:])]
        bias_offset = max(-12.0, min(18.0, 0.70 * float(np.mean(last30_resids))))

        up_rpo_ref_m = float(np.mean(_rpo_and_overs_detail(intl_rows, intl_rows[-40:], "t20")[0]))
        rp_arr, _, _ = _rpo_and_overs_detail(intl_rows, [single], "t20")
        cd_arr, _, _ = _compute_causal_team_rates(intl_rows, [single], "t20")
        damper = float(np.clip(-65.0 * max(float(cd_arr[0]), 0.0), -10.0, 0.0))
        elo_adj = float(np.clip(0.04 * (bat_elo - bowl_elo), -18.0, 18.0))
        pred_total = era_avg_365 + (float(rp_arr[0]) - up_rpo_ref_m) + bias_offset + damper + elo_adj
        model_label = "T20I Locked Winner (RPO + 365d Era + Collapse Damp + Past-Only Elo)"
    else:
        # Locked ODI Winner: RPO + 365d Era + Two-Step + 0.5x Elo/Bowling/Venue (43.57 MAE)
        holdout_n = 100
        hist_test = intl_rows[-holdout_n:]
        hist_train = intl_rows[:-holdout_n] if len(intl_rows) > holdout_n + 40 else intl_rows
        h_rpo_raw, _, _ = _rpo_and_overs_detail(hist_train, hist_test, "odi")
        h_rpo_ref_m = float(np.mean(_rpo_and_overs_detail(hist_train, hist_train[-40:], "odi")[0]))
        h_rpo_era, _ = _apply_causal_era_anchor(hist_train, hist_test, h_rpo_raw, h_rpo_ref_m, "odi", bias_window=30, shrink=0.70)
        last30_resids = [float(r.norm_total_runs - p) for r, p in zip(hist_test[-30:], h_rpo_era[-30:])]
        bias_offset = max(-20.0, min(30.0, 0.70 * float(np.mean(last30_resids))))

        up_rpo_ref_m = float(np.mean(_rpo_and_overs_detail(intl_rows, intl_rows[-40:], "odi")[0]))
        rp_arr, _, _ = _rpo_and_overs_detail(intl_rows, [single], "odi")
        cd_arr, tg_arr, _ = _compute_causal_team_rates(intl_rows, [single], "odi")
        base_era = era_avg_365 + (float(rp_arr[0]) - up_rpo_ref_m) + bias_offset
        tw_arr, _ = _two_step_train_wreck(np.array([base_era]), cd_arr, tg_arr, [single], np.array([era_avg_365]), "odi")
        odi_ref = float(tw_arr[0])

        elo_gap, brpo_d, bwpo_d, ven_d = _causal_features(intl_rows, [single], winners_map, "odi")
        p_elo = odi_ref + float(np.clip(0.12 * elo_gap[0], -32.0, 32.0))
        p_bowl = odi_ref + float(np.clip(10.0 * brpo_d[0] - 60.0 * bwpo_d[0], -30.0, 30.0))
        p_ven = odi_ref + (0.0 if model_venue == "__UNKNOWN_VENUE__" else 0.35 * float(ven_d[0]))
        pred_total = odi_ref + 0.5 * (p_elo - odi_ref) + 0.5 * (p_bowl - odi_ref) + 0.5 * (p_ven - odi_ref)
        model_label = "ODI Locked Winner (RPO + 365d Era + Two-Step + 0.5x Elo/Bowling/Venue + 15% Era60 Pullback)"

    # Validated pullback toward recent 60-match average (improved both older and newest holdout windows)
    era_avg_60 = float(np.mean([r.norm_total_runs for r in intl_rows[-60:]]))
    pullback_w = 0.90 if fmt == "t20" else 0.85
    if fmt == "t20":
        model_label += " + 10% Era60 Pullback"
    pred_total = pullback_w * pred_total + (1.0 - pullback_w) * era_avg_60

    spin_note = "Not applied (no bowling XI given)"
    if fmt == "odi" and (args.bowling_xi or "").strip():
        import csv as _csv
        spin_styles = {"OB", "SLA", "LB", "LWS", "LS", "RS"}
        pace_styles = {"RF", "RMF", "RM", "LF", "LMF", "LM"}
        meta_p = cfg.resolve_path("players_meta_csv")
        bowl_map: dict[str, str] = {}
        if meta_p.exists():
            lines = [ln for ln in meta_p.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
            for row in _csv.DictReader(lines):
                nm = (row.get("player_name") or "").strip().lower()
                st = (row.get("bowling_style") or "").strip()
                if nm and st in spin_styles:
                    bowl_map[nm] = "spin"
                elif nm and st in pace_styles:
                    bowl_map[nm] = "pace"
        xi_names = [x.strip() for x in args.bowling_xi.split(",") if x.strip()]
        matched_styles = [bowl_map[x.lower()] for x in xi_names if x.lower() in bowl_map]
        if len(matched_styles) >= 3:
            spin_frac = sum(1 for s in matched_styles if s == "spin") / len(matched_styles)
            spin_adj = float(np.clip(-25.0 * (spin_frac - 0.50), -12.5, 12.5))
            pred_total += spin_adj
            model_label += " + Spin/Pace XI"
            spin_note = f"{spin_adj:+.1f} runs ({int(round(spin_frac * 100))}% spin across {len(matched_styles)} matched bowlers)"
        else:
            spin_note = f"Skipped (only {len(matched_styles)} matched bowlers)"

    pred_rounded = round(float(pred_total), 1)
    mae_band = 23.8 if fmt == "t20" else 43.6
    range_low = round(pred_rounded - mae_band, 1)
    range_high = round(pred_rounded + mae_band, 1)
    range_label = f"`{range_low}` to `{range_high}` runs (`±{mae_band}`)"

    summary_md = "\n".join([
        f"### Women's {args.match_format.upper()} — 1st-Innings Projection",
        "",
        "| Field | Value |",
        "| :--- | :--- |",
        f"| **Match** | **{args.batting_first}** (bat 1st) vs **{args.bowling_first}** |",
        f"| **Date** | `{display_date}` |",
        f"| **Predicted 1st-Innings Total** | **`{pred_rounded}` runs** |",
        f"| **± MAE Ballpark Range** | {range_label} |",
        f"| **365-Day Era Average** | `{era_avg_365:.1f}` runs |",
        f"| **Past-Only Elo** | {args.batting_first}: `{bat_elo}` vs {args.bowling_first}: `{bowl_elo}` |",
        f"| **Venue Status** | {venue_status} |",
        f"| **Spin/Pace XI (ODI)** | {spin_note} |",
        f"| **Pitch Note (context only)** | `{args.pitch_note}` (no unvalidated adjustment applied) |",
        f"| **Model** | {model_label} |",
        "",
    ])

    print(summary_md)

    step_summary = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if step_summary:
        with open(step_summary, mode="a", encoding="utf-8") as fh:
            fh.write(summary_md + "\n")
            fh.flush()

    telegram_text = (
        f"Women's {args.match_format.upper()} 1st-Innings Total\n"
        f"{args.batting_first} (bat 1st) vs {args.bowling_first} ({display_date})\n"
        f"Predicted Total: {pred_rounded} runs\n"
        f"Ballpark Range: {range_low} to {range_high} (±{mae_band})\n"
        f"365d Era Avg: {era_avg_365:.1f} runs\n"
        f"Elo: {args.batting_first} {bat_elo} vs {args.bowling_first} {bowl_elo}\n"
        f"Venue: {venue_status}\n"
        f"Pitch note (context only): {args.pitch_note}"
    )
    _send_telegram(telegram_text)


if __name__ == "__main__":
    main()
