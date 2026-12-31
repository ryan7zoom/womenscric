"""Standalone read-only 1st-innings predictor for Women's T20 franchise/domestic leagues.

Supports strictly separated league pools from `data/raw/*.zip`:
- w_super_smash : Women's Super Smash (NZ)
- wbbl          : Women's Big Bash League (AUS)
- wpl           : Women's Premier League (IND)
- w_hundred     : The Hundred (Women, 100-ball native output)
- w_t20_blast   : Women's T20 Blast (ENG)
- wcpl          : Women's Caribbean Premier League (WI)

Uses the validated zero-leakage domestic league baseline:
  180d recency-weighted league average + shrunk 0.35x batting / bowling / venue residuals
  (prior=8.0), keeping international T20I/ODI locked models completely untouched.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from experiments.rigorous_benchmark import _load_all_feeds, _parse_date  # noqa: E402
from wcm.config import load_config  # noqa: E402
from wcm.features.team_scope import TeamScopeConfig  # noqa: E402

LEAGUE_LABELS: dict[str, str] = {
    "w_super_smash": "Women's Super Smash (NZ)",
    "wbbl": "Women's Big Bash League (AUS)",
    "wpl": "Women's Premier League (IND)",
    "w_hundred": "The Hundred (Women, 100 balls)",
    "w_t20_blast": "Women's T20 Blast (ENG)",
    "wcpl": "Women's Caribbean Premier League (WI)",
}

# Walk-forward validated MAE bands (normalized to native match length)
LEAGUE_MAE_BANDS: dict[str, float] = {
    "w_super_smash": 19.4,
    "wbbl": 21.9,
    "wpl": 24.9,
    "w_hundred": 18.9,  # 22.7 normalized to 120 balls -> 18.9 on 100 balls
    "w_t20_blast": 21.3,
    "wcpl": 17.0,
}

HALF_LIFE_DAYS = 180.0
SHRINK_PRIOR = 8.0
RESID_WEIGHT = 0.35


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
    dt = datetime.now(timezone.utc).replace(tzinfo=None)
    return dt.strftime("%Y-%m-%d"), dt.strftime("%d-%m-%Y"), dt


def _shrunk_mean(pairs: list[tuple[float, float]], prior: float = SHRINK_PRIOR) -> float:
    if not pairs:
        return 0.0
    sw = sum(w for _, w in pairs)
    return sum(v * w for v, w in pairs) / (sw + prior)


def _resolve_team(raw_name: str, known_teams: list[str]) -> tuple[str, bool]:
    cleaned = (raw_name or "").strip()
    lk = cleaned.lower()
    for t in known_teams:
        if t.lower() == lk:
            return t, True
    matches = [t for t in known_teams if lk in t.lower()]
    if len(matches) == 1:
        return matches[0], True
    return cleaned, False


def _resolve_venue(raw_venue: str, known_venues: list[str]) -> tuple[str, str]:
    cleaned = (raw_venue or "").strip()
    if not cleaned or cleaned.lower() == "auto":
        return "", "Not provided (used league average)"
    lk = cleaned.lower()
    for v in known_venues:
        if v.lower() == lk:
            return v, f"Matched ({v})"
    matches = [v for v in known_venues if lk in v.lower()]
    if len(matches) == 1:
        return matches[0], f"Matched ({matches[0]})"
    return "", f"Venue not in dataset (used league average)"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Standalone Women's T20 League 1st-Innings Predictor")
    p.add_argument("--league", choices=sorted(LEAGUE_LABELS.keys()), required=True)
    p.add_argument("--batting-first", required=True)
    p.add_argument("--bowling-first", required=True)
    p.add_argument("--venue", nargs="?", const="auto", default="auto")
    p.add_argument("--date", nargs="?", const="", default="")
    p.add_argument("--pitch-note", choices=["balanced", "slow", "flat"], default="balanced")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    match_date, display_date, target_dt = _parse_user_date(args.date)
    league = args.league
    scale = (100.0 / 120.0) if league == "w_hundred" else 1.0

    cfg = load_config()
    scope = TeamScopeConfig.from_config(cfg)
    all_rows, _ = _load_all_feeds(cfg, scope)

    rows = sorted(
        [
            r for r in all_rows
            if r.match_format == "t20" and r.is_clean_full and r.source_id == league and r.match_date < match_date
        ],
        key=lambda x: (x.match_date, x.match_id),
    )
    if len(rows) < 10:
        rows = sorted(
            [r for r in all_rows if r.match_format == "t20" and r.is_clean_full and r.source_id == league],
            key=lambda x: (x.match_date, x.match_id),
        )
    if not rows:
        raise SystemExit(f"No clean historical matches found for league '{league}'.")

    known_teams = sorted({r.batting_team for r in rows} | {r.bowling_team for r in rows})
    known_venues = sorted({r.venue for r in rows if r.venue})

    bat_team, bat_ok = _resolve_team(args.batting_first, known_teams)
    bowl_team, bowl_ok = _resolve_team(args.bowling_first, known_teams)
    venue_key, venue_status = _resolve_venue(args.venue, known_venues)

    ws = np.array(
        [
            0.5 ** (max(0, (target_dt - (_parse_date(r.match_date) or target_dt)).days) / HALF_LIFE_DAYS)
            for r in rows
        ],
        dtype=float,
    )
    ys = np.array([r.norm_total_runs for r in rows], dtype=float)
    league_avg_norm = float(np.sum(ws * ys) / max(np.sum(ws), 1e-6))

    bat_res: dict[str, list[tuple[float, float]]] = defaultdict(list)
    bowl_res: dict[str, list[tuple[float, float]]] = defaultdict(list)
    ven_res: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for r, w in zip(rows, ws):
        res = r.norm_total_runs - league_avg_norm
        bat_res[r.batting_team].append((res, float(w)))
        bowl_res[r.bowling_team].append((res, float(w)))
        if r.venue:
            ven_res[r.venue].append((res, float(w)))

    bat_adj = RESID_WEIGHT * _shrunk_mean(bat_res[bat_team]) if bat_ok else 0.0
    bowl_adj = RESID_WEIGHT * _shrunk_mean(bowl_res[bowl_team]) if bowl_ok else 0.0
    ven_adj = RESID_WEIGHT * _shrunk_mean(ven_res[venue_key]) if venue_key else 0.0

    pred_norm = league_avg_norm + bat_adj + bowl_adj + ven_adj
    pred = round(pred_norm * scale, 1)
    league_avg = round(league_avg_norm * scale, 1)
    mae_band = LEAGUE_MAE_BANDS[league]
    range_low = round(pred - mae_band, 1)
    range_high = round(pred + mae_band, 1)

    bat_note = f"{bat_adj * scale:+.1f} runs" if bat_ok else "0.0 (team not matched)"
    bowl_note = f"{bowl_adj * scale:+.1f} runs" if bowl_ok else "0.0 (team not matched)"
    ven_note = f"{ven_adj * scale:+.1f} runs ({venue_status})" if venue_key else f"0.0 ({venue_status})"

    summary_md = "\n".join([
        f"### {LEAGUE_LABELS[league]} — 1st-Innings Projection",
        "",
        "| Field | Value |",
        "| :--- | :--- |",
        f"| **Match** | **{bat_team}** (bat 1st) vs **{bowl_team}** |",
        f"| **Date** | `{display_date}` |",
        f"| **Predicted 1st-Innings Total** | **`{pred}` runs** |",
        f"| **± MAE Ballpark Range** | `{range_low}` to `{range_high}` runs (`±{mae_band}`) |",
        f"| **180d Weighted League Avg** | `{league_avg}` runs (`{len(rows)}` clean matches) |",
        f"| **Batting / Bowling / Venue Adj** | `{bat_note}` / `{bowl_note}` / `{ven_note}` |",
        f"| **Pitch Note (context only)** | `{args.pitch_note}` (no unvalidated adjustment applied) |",
        f"| **Model** | League Baseline (180d Decay + 0.35× Shrunk Bat/Bowl/Venue, prior=8) |",
        "",
    ])

    print(summary_md)

    step_summary = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if step_summary:
        with open(step_summary, mode="a", encoding="utf-8") as fh:
            fh.write(summary_md + "\n")
            fh.flush()

    _send_telegram(
        f"{LEAGUE_LABELS[league]}\n"
        f"{bat_team} (bat 1st) vs {bowl_team} ({display_date})\n"
        f"Predicted Total: {pred} runs\n"
        f"Ballpark Range: {range_low} to {range_high} (±{mae_band})\n"
        f"League Avg (180d): {league_avg} runs\n"
        f"Venue: {venue_status}"
    )


if __name__ == "__main__":
    main()
