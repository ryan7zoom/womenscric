"""Fast (< 2s) local post-toss CLI pricer for 1st-innings totals ONLY (no powerplay).

Uses a locally cached, strictly clean **Top-10 International + Franchise** pool for T20I
(NO associate T20Is, NO shortened/DLS games) and clean **Top-10 International** pool for ODI.
Cache files are built once on first run under `data/processed/{t20,odi}/clean_quick_cache.json`
so every subsequent CLI call runs in < 200 ms with ZERO network calls.

DOES NOT modify production YAML configs or `src/wcm/modeling/predict.py`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from wcm.config import load_config  # noqa: E402
from wcm.enrichment.weather import VenueGeo, load_venues_geo  # noqa: E402
from wcm.features.team_scope import TeamScopeConfig  # noqa: E402
from wcm.features.venue_fallback import FallbackConfig, resolve_venue_baseline  # noqa: E402
from wcm.ingestion.cricsheet import load_source_feeds  # noqa: E402


SHADOW_CSV = ROOT_DIR / "data" / "processed" / "clv_shadow_log.csv"

PITCH_REGIME_MULTIPLIERS: dict[str, float] = {
    "bowling": 0.94,
    "balanced": 1.00,
    "batting": 1.06,
}

# Causal SD multipliers validated on the zero-leakage holdouts (powerplay_calibration.json)
CALIBRATED_SD_MULT: dict[str, float] = {
    "t20": 1.12,
    "odi": 1.26,
}


def _normal_cdf(x: float, mean: float, sd: float) -> float:
    z = (x - mean) / max(sd, 1e-6)
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _match_venue_geo(venue_name: str, venues_geo: dict[str, VenueGeo]) -> VenueGeo | None:
    vk = venue_name.strip().lower()
    if vk in venues_geo:
        return venues_geo[vk]
    head = vk.split(",")[0].strip()
    if head in venues_geo:
        return venues_geo[head]
    return None


def _build_or_load_clean_cache(
    cfg: Any,
    fmt_dir: str,
    venues_geo: dict[str, VenueGeo],
    half_life_days: float = 180.0,
    non_intl_weight: float = 0.50,
) -> dict[str, Any]:
    """Build once & cache clean 1st-innings baseline stats (NO associate T20Is, NO DLS/shortened)."""
    cache_path = cfg.resolve_path("processed_dir") / fmt_dir / "clean_quick_cache.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    scope = TeamScopeConfig.from_config(cfg)
    raw_dir = cfg.resolve_path("raw_dir")
    feeds = [f for f in load_source_feeds(cfg.league_weights) if f.match_format == fmt_dir]
    ref_dt = datetime(2026, 12, 24)
    min_full_balls = 114 if fmt_dir == "t20" else 288
    expected_sched = 20 if fmt_dir == "t20" else 50
    low_out, high_out = (40, 250) if fmt_dir == "t20" else (70, 410)

    kept_rows: list[tuple[float, float, str, str, str]] = []  # (y, weight, bat, bowl, venue)
    for feed in feeds:
        zip_path = raw_dir / f"{feed.source_id}.zip"
        if not zip_path.exists():
            continue
        is_intl = feed.tier == "international"
        is_hundred = feed.source_id == "w_hundred"
        if fmt_dir == "odi" and not is_intl:
            # ODI top-10 international baseline (regional feeds slightly hurt ODI MAE)
            continue
        if fmt_dir == "t20" and feed.tier == "regional":
            # Keep strictly Top-10 International + Franchise (wbbl, wpl, w_hundred)
            continue

        with zipfile.ZipFile(zip_path, "r") as zf:
            for name in sorted(n for n in zf.namelist() if n.endswith(".json")):
                with zf.open(name) as fh:
                    data = json.load(fh)
                info = data.get("info") or {}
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

                inn1 = innings[0]
                bat_team = str(inn1.get("team") or "")
                bowl_team = teams[1] if teams[0] == bat_team else teams[0]
                # Exclude associate-nation internationals completely!
                if is_intl and not ((bat_team in scope.top_teams) and (bowl_team in scope.top_teams)):
                    continue

                total_runs = 0.0
                wkts = 0
                legal_balls = 0
                for ov in inn1.get("overs") or []:
                    for d in ov.get("deliveries") or []:
                        total_runs += float((d.get("runs") or {}).get("total", 0))
                        wkts += len(d.get("wickets") or [])
                        extras = d.get("extras") or {}
                        if "wides" not in extras and "noballs" not in extras:
                            legal_balls += 1

                min_b = 95 if is_hundred else min_full_balls
                if legal_balls < min_b and wkts < 10:
                    continue
                y = total_runs * (120.0 / 100.0) if is_hundred else total_runs
                if y < low_out or y > high_out:
                    continue

                try:
                    dt = datetime.fromisoformat(str(dates[0])[:10])
                    age_days = max(0.0, (ref_dt - dt).total_seconds() / 86_400.0)
                    rec_w = math.exp(-math.log(2.0) * age_days / half_life_days)
                except ValueError:
                    rec_w = 0.5
                wt = rec_w * (1.0 if is_intl else non_intl_weight)
                kept_rows.append((y, wt, bat_team, bowl_team, str(info.get("venue") or "Unknown Venue").strip()))

    ys = np.array([r[0] for r in kept_rows], dtype=float)
    ws = np.array([r[1] for r in kept_rows], dtype=float)
    w_sum = float(ws.sum()) or 1.0
    g_mean = float(np.sum(ys * ws) / w_sum)
    g_sd = math.sqrt(max(float(np.sum(ws * (ys - g_mean) ** 2) / w_sum), 1.0))

    bat_v: dict[str, float] = defaultdict(float)
    bat_w: dict[str, float] = defaultdict(float)
    bowl_v: dict[str, float] = defaultdict(float)
    bowl_w: dict[str, float] = defaultdict(float)
    v_v: dict[str, float] = defaultdict(float)
    v_w: dict[str, float] = defaultdict(float)
    v_sq: dict[str, float] = defaultdict(float)
    c_v: dict[str, float] = defaultdict(float)
    c_w: dict[str, float] = defaultdict(float)
    reg_v: dict[str, float] = defaultdict(float)
    reg_w: dict[str, float] = defaultdict(float)

    for y, wt, bat, bowl, ven in kept_rows:
        bat_v[bat] += y * wt
        bat_w[bat] += wt
        bowl_v[bowl] += y * wt
        bowl_w[bowl] += wt
        vk = ven.lower()
        v_v[vk] += y * wt
        v_w[vk] += wt
        v_sq[vk] += (y * y) * wt
        g = _match_venue_geo(ven, venues_geo)
        if g is not None:
            ck, rk = g.country.lower(), g.region.lower()
            c_v[ck] += y * wt
            c_w[ck] += wt
            reg_v[rk] += y * wt
            reg_w[rk] += wt

    bat_offsets = {k: round((bat_v[k] / bat_w[k] - g_mean) * (bat_w[k] / (bat_w[k] + 4.0)), 3) for k in bat_v}
    bowl_offsets = {k: round((bowl_v[k] / bowl_w[k] - g_mean) * (bowl_w[k] / (bowl_w[k] + 4.0)), 3) for k in bowl_v}
    venue_stats = {}
    for vk in v_v:
        wn = v_w[vk]
        vm = v_v[vk] / wn
        vv = max(0.0, v_sq[vk] / wn - vm * vm)
        venue_stats[vk] = {
            "effective_matches_1st": round(wn, 3),
            "opp_adj_par_1st": round(vm, 2),
            "sd_1st": round(math.sqrt(vv) if wn > 1.5 else g_sd, 2),
        }

    # Estimate weighted residual SD on the clean pool
    res_sq = []
    for y, wt, bat, bowl, ven in kept_rows:
        vm = venue_stats[ven.lower()]["opp_adj_par_1st"]
        pred = vm + bat_offsets.get(bat, 0.0) + bowl_offsets.get(bowl, 0.0)
        res_sq.append(wt * (y - pred) ** 2)
    res_sd = math.sqrt(max(float(sum(res_sq) / w_sum), 1.0))

    payload = {
        "pool_name": "top10_intl_plus_franchise_no_associates" if fmt_dir == "t20" else "top10_intl_only",
        "matches_in_pool": len(kept_rows),
        "global_mean_1st": round(g_mean, 2),
        "global_sd_1st": round(g_sd, 2),
        "residual_sd_1st": round(res_sd, 2),
        "bat_offsets": bat_offsets,
        "bowl_offsets": bowl_offsets,
        "venue_stats": venue_stats,
        "country_avgs": {k: round(c_v[k] / c_w[k], 2) for k in c_v if c_w[k] > 0},
        "region_avgs": {k: round(reg_v[k] / reg_w[k], 2) for k in reg_v if reg_w[k] > 0},
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _estimate_auto_pitch_regime(venue_par: float, all_venue_pars: np.ndarray) -> tuple[str, float]:
    if len(all_venue_pars) == 0:
        return "balanced", 50.0
    pct_rank = float(np.mean(all_venue_pars <= venue_par) * 100.0)
    if pct_rank < 33.3:
        regime = "bowling"
    elif pct_rank > 66.7:
        regime = "batting"
    else:
        regime = "balanced"
    return regime, round(pct_rank, 1)


def _append_shadow_row(row: dict[str, Any]) -> None:
    cols = [
        "match_date", "format", "market", "batting_team", "bowling_team",
        "line", "model_proj", "model_sd", "model_p_over",
        "opening_odds", "bet_odds", "closing_odds", "actual_total", "clv_edge",
    ]
    exists = SHADOW_CSV.exists() and SHADOW_CSV.stat().st_size > 0
    if exists:
        with SHADOW_CSV.open("r", encoding="utf-8", newline="") as fh:
            cols = next(csv.reader(fh), cols)
    out_row = {c: row.get(c, "") for c in cols}
    with SHADOW_CSV.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        if not exists:
            writer.writeheader()
        writer.writerow(out_row)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fast local post-toss 1st-innings pricer (< 2s, clean pool)")
    p.add_argument("--format", dest="match_format", choices=["t20i", "odi"], required=True)
    p.add_argument("--batting-team", required=True)
    p.add_argument("--bowling-team", required=True)
    p.add_argument("--venue", required=True)
    p.add_argument("--toss-winner", required=True)
    p.add_argument("--decision", choices=["bat", "bowl"], required=True)
    p.add_argument("--pitch-regime", choices=["auto", "bowling", "balanced", "batting"], default="auto")
    p.add_argument("--book-line", type=float, default=None)
    p.add_argument("--odds", type=float, default=1.91)
    p.add_argument("--match-date", default=datetime.now().strftime("%Y-%m-%d"))
    p.add_argument("--log", action="store_true", help="Append row to data/processed/clv_shadow_log.csv")
    return p.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = _parse_args()
    fmt_dir = "t20" if args.match_format == "t20i" else "odi"
    cfg = load_config()
    venues_geo = load_venues_geo(cfg.resolve_path("venues_geo_csv"))
    fb_cfg = FallbackConfig.from_settings(cfg.settings)

    pool = _build_or_load_clean_cache(cfg, fmt_dir, venues_geo)
    geo = _match_venue_geo(args.venue, venues_geo)
    resolved = resolve_venue_baseline(
        venue_name=args.venue,
        match_format=fmt_dir,
        venue_stats=pool["venue_stats"],
        country_averages=pool["country_avgs"],
        region_averages=pool["region_avgs"],
        global_avg=pool["global_mean_1st"],
        global_sd=pool["global_sd_1st"],
        venue_geo=geo,
        fallback_cfg=fb_cfg,
    )

    all_pars = np.array([v["opp_adj_par_1st"] for v in pool["venue_stats"].values()], dtype=float)
    auto_regime, pct_rank = _estimate_auto_pitch_regime(resolved.par_score_1st_innings, all_pars)
    if args.pitch_regime == "auto":
        applied_regime = f"auto ({auto_regime})"
        pitch_mult = 1.00
    else:
        applied_regime = args.pitch_regime
        pitch_mult = PITCH_REGIME_MULTIPLIERS[args.pitch_regime]

    bat_off = float(pool["bat_offsets"].get(args.batting_team, 0.0))
    bowl_off = float(pool["bowl_offsets"].get(args.bowling_team, 0.0))
    proj = (resolved.par_score_1st_innings + bat_off + bowl_off) * pitch_mult
    cal_sd = float(pool["residual_sd_1st"]) * CALIBRATED_SD_MULT[fmt_dir]

    toss_ok = (args.decision == "bat" and args.toss_winner.strip().lower() == args.batting_team.strip().lower()) or (
        args.decision == "bowl" and args.toss_winner.strip().lower() == args.bowling_team.strip().lower()
    )

    p_over: float | None = None
    edge_pct: float | None = None
    if args.book_line is not None:
        p_over = round(1.0 - _normal_cdf(args.book_line, proj, cal_sd), 4)
        implied = 1.0 / args.odds
        edge_pct = round(max(p_over - implied, (1.0 - p_over) - implied), 4)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    market_name = "full_20ov" if fmt_dir == "t20" else "full_50ov"

    output: dict[str, Any] = {
        "pool_name": pool["pool_name"],
        "pool_global_mean": pool["global_mean_1st"],
        "pool_matches": pool["matches_in_pool"],
        "match_date": args.match_date,
        "format": args.match_format,
        "market": market_name,
        "batting_team": args.batting_team,
        "bowling_team": args.bowling_team,
        "venue": args.venue,
        "toss_sanity_ok": toss_ok,
        "projection": round(proj, 1),
        "calibrated_sd": round(cal_sd, 1),
        "venue_par_baseline": round(resolved.par_score_1st_innings, 1),
        "venue_percentile_rank": pct_rank,
        "auto_pitch_regime": auto_regime,
        "applied_pitch_regime": applied_regime,
        "pitch_multiplier": pitch_mult,
        "book_line": args.book_line,
        "odds": args.odds if args.book_line is not None else None,
        "p_over": p_over,
        "edge": edge_pct,
        "logged_to_shadow_csv": bool(args.log),
        "elapsed_ms": elapsed_ms,
        "speed_note": "OK (< 2s local cache)" if elapsed_ms < 2000.0 else "SLOW (>= 2s)",
    }

    if args.log:
        _append_shadow_row(
            {
                "match_date": args.match_date,
                "format": args.match_format,
                "market": market_name,
                "batting_team": args.batting_team,
                "bowling_team": args.bowling_team,
                "line": args.book_line if args.book_line is not None else "",
                "model_proj": round(proj, 1),
                "model_sd": round(cal_sd, 1),
                "model_p_over": f"{p_over:.4f}" if p_over is not None else "",
                "opening_odds": args.odds if args.book_line is not None else "",
                "bet_odds": "",
                "closing_odds": "",
                "actual_total": "",
                "clv_edge": "",
            }
        )

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
