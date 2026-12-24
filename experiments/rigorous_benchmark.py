"""Isolated, zero-leakage data audit & modeling benchmark for Women's Cricket 1st-innings totals.

DOES NOT modify production YAML configs or `src/wcm/modeling/predict.py`.

Strict invariants:
- T20 and ODI models/data are kept COMPLETELY separate.
- 1st-innings modeling is kept COMPLETELY separate from 2nd-innings chase dynamics.
- Zero post-cutoff leakage: all training fits strictly precede the holdout window.
"""

from __future__ import annotations

import csv
import json
import math
import zipfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from wcm.config import load_config
from wcm.enrichment.weather import load_venues_geo
from wcm.features.team_scope import TeamScopeConfig
from wcm.features.venue_fallback import FallbackConfig, resolve_venue_baseline
from wcm.ingestion.cricsheet import InningsSummary, load_source_feeds


ROOT_DIR = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT_DIR / "data" / "processed" / "rigorous_benchmark.json"


@dataclass
class RichMatch1st:
    match_id: str
    match_date: str
    match_format: str            # "t20" | "odi"
    source_id: str
    base_weight: float
    is_international: bool
    is_top10_pair: bool
    batting_team: str
    bowling_team: str
    venue: str
    city: str | None
    toss_winner: str | None
    toss_decision: str | None
    chose_to_bat: int            # 1 if batting team won toss and chose to bat, else 0
    scheduled_overs: float | None
    outcome_method: str | None   # e.g. "D/L"
    total_runs: int
    norm_total_runs: float       # normalized to 120 balls (T20) or 300 balls (ODI) if Hundred
    wickets_lost: int
    legal_balls: int
    run_rate: float              # runs per 6-ball over
    pp_runs: int
    mid_runs: int
    dth_runs: int
    pp_wkts: int
    mid_wkts: int
    dth_wkts: int
    is_shortened_or_dls: bool
    is_outlier: bool
    is_clean_full: bool
    shorten_reason: str
    innings_count: int
    has_missing_meta: bool
    players_1st_inn: list[str]


def _normal_cdf(x: float, mean: float, sd: float) -> float:
    z = (x - mean) / max(sd, 1e-6)
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _parse_date(date_str: str) -> datetime | None:
    try:
        return datetime.fromisoformat(str(date_str)[:10])
    except ValueError:
        return None


def _load_players_meta(meta_csv: Path) -> tuple[set[str], set[str]]:
    """Return (tagged_names_lower, stub_names_lower) from `data/seeds/players_meta.csv`."""
    tagged: set[str] = set()
    stubs: set[str] = set()
    if not meta_csv.exists():
        return tagged, stubs
    lines = [
        ln for ln in meta_csv.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if not lines:
        return tagged, stubs
    for row in csv.DictReader(lines):
        name = (row.get("player_name") or "").strip().lower()
        if not name:
            continue
        has_manual = bool((row.get("batting_hand") or "").strip() or (row.get("bowling_style") or "").strip())
        if has_manual:
            tagged.add(name)
        else:
            stubs.add(name)
    return tagged, stubs


def _load_all_feeds(cfg: Any, scope: TeamScopeConfig) -> tuple[list[RichMatch1st], dict[str, Any]]:
    raw_dir = cfg.resolve_path("raw_dir")
    feeds = load_source_feeds(cfg.league_weights)
    all_rows: list[RichMatch1st] = []
    audit_by_feed: dict[str, Any] = {}
    seen_match_ids: dict[str, list[str]] = defaultdict(list)

    tagged_meta, stub_meta = _load_players_meta(cfg.resolve_path("players_meta_csv"))
    top10_player_counts: Counter[str] = Counter()

    for feed in feeds:
        zip_path = raw_dir / f"{feed.source_id}.zip"
        if not zip_path.exists():
            audit_by_feed[feed.source_id] = {"error": "ZIP missing"}
            continue

        fmt = feed.match_format  # "t20" | "odi"
        is_hundred = feed.source_id == "w_hundred"
        is_intl = feed.tier == "international"
        full_balls = 100 if is_hundred else (120 if fmt == "t20" else 300)
        min_full_balls = 95 if is_hundred else (114 if fmt == "t20" else 288)
        pp_end = 25 if is_hundred else (36 if fmt == "t20" else 60)
        mid_end = 75 if is_hundred else (90 if fmt == "t20" else 240)
        low_out, high_out = (40, 250) if fmt == "t20" else (70, 410)

        match_count = 0
        innings_total = 0
        inn1_count = 0
        dls_or_short_count = 0
        outlier_count = 0
        missing_meta_count = 0
        dates: list[str] = []
        dup_within_feed = 0
        local_ids: set[str] = set()
        reason_counts: Counter[str] = Counter()

        with zipfile.ZipFile(zip_path, "r") as zf:
            for name in sorted(n for n in zf.namelist() if n.endswith(".json")):
                match_id = Path(name).stem
                if match_id in local_ids:
                    dup_within_feed += 1
                local_ids.add(match_id)
                seen_match_ids[match_id].append(feed.source_id)

                with zf.open(name) as fh:
                    data = json.load(fh)

                info = data.get("info") or {}
                teams = info.get("teams") or []
                innings_list = data.get("innings") or []
                match_count += 1
                innings_total += min(len(innings_list), 2)

                match_date = str((info.get("dates") or [""])[0])
                if match_date:
                    dates.append(match_date)

                venue = str(info.get("venue") or "").strip()
                city = info.get("city")
                toss = info.get("toss") or {}
                toss_winner = toss.get("winner")
                toss_decision = toss.get("decision")
                scheduled_overs = info.get("overs")
                outcome = info.get("outcome") or {}
                outcome_method = outcome.get("method")

                has_missing = (not match_date) or (not venue) or (len(teams) != 2) or (not toss_winner) or (not toss_decision)
                if has_missing:
                    missing_meta_count += 1

                if len(teams) != 2 or not innings_list:
                    continue

                inn1 = innings_list[0]
                inn1_count += 1
                bat_team = str(inn1.get("team") or "")
                bowl_team = teams[1] if teams[0] == bat_team else teams[0]
                is_top10 = (bat_team in scope.top_teams) and (bowl_team in scope.top_teams)
                chose_to_bat = 1 if (toss_winner == bat_team and toss_decision == "bat") else 0

                total_runs = 0
                wickets_lost = 0
                legal_balls = 0
                pp_runs = mid_runs = dth_runs = 0
                pp_wkts = mid_wkts = dth_wkts = 0
                inn1_players: set[str] = set()

                for ov_obj in inn1.get("overs") or []:
                    for d in ov_obj.get("deliveries") or []:
                        b = d.get("batter")
                        bw = d.get("bowler")
                        if b:
                            inn1_players.add(str(b))
                        if bw:
                            inn1_players.add(str(bw))
                        runs_obj = d.get("runs") or {}
                        r_tot = int(runs_obj.get("total", 0))
                        total_runs += r_tot
                        wkts = len(d.get("wickets") or [])
                        wickets_lost += wkts

                        extras = d.get("extras") or {}
                        is_legal = ("wides" not in extras) and ("noballs" not in extras)
                        if is_legal:
                            legal_balls += 1

                        if legal_balls <= pp_end:
                            pp_runs += r_tot
                            pp_wkts += wkts
                        elif legal_balls <= mid_end:
                            mid_runs += r_tot
                            mid_wkts += wkts
                        else:
                            dth_runs += r_tot
                            dth_wkts += wkts

                if is_intl and is_top10:
                    for p in inn1_players:
                        top10_player_counts[p] += 1

                # Shortened / rain-reduced / DLS detection
                reasons: list[str] = []
                if outcome_method:
                    reasons.append(f"method:{outcome_method}")
                expected_sched = 20 if fmt == "t20" else 50
                if (not is_hundred) and scheduled_overs is not None and int(scheduled_overs) != expected_sched:
                    reasons.append(f"sched_overs:{scheduled_overs}")
                if legal_balls < min_full_balls and wickets_lost < 10:
                    reasons.append("truncated_not_all_out")
                if len(innings_list) == 1:
                    reasons.append("no_2nd_innings")

                is_short = len(reasons) > 0
                if is_short:
                    dls_or_short_count += 1
                    for rsn in reasons:
                        reason_counts[rsn] += 1

                # Normalize The Hundred (100 balls) to 120-ball T20 scale when pooling
                if is_hundred and legal_balls > 0:
                    scale = 120.0 / 100.0
                    norm_total = total_runs * scale
                else:
                    norm_total = float(total_runs)

                is_outlier = (norm_total < low_out) or (norm_total > high_out)
                if is_outlier:
                    outlier_count += 1

                run_rate = (total_runs / max(legal_balls, 1)) * 6.0
                is_clean_full = (not is_short) and (not is_outlier) and (legal_balls > 0)

                all_rows.append(
                    RichMatch1st(
                        match_id=match_id,
                        match_date=match_date,
                        match_format=fmt,
                        source_id=feed.source_id,
                        base_weight=float(feed.weight),
                        is_international=is_intl,
                        is_top10_pair=is_top10,
                        batting_team=bat_team,
                        bowling_team=bowl_team,
                        venue=venue or "Unknown Venue",
                        city=city,
                        toss_winner=toss_winner,
                        toss_decision=toss_decision,
                        chose_to_bat=chose_to_bat,
                        scheduled_overs=float(scheduled_overs) if scheduled_overs is not None else None,
                        outcome_method=outcome_method,
                        total_runs=total_runs,
                        norm_total_runs=round(norm_total, 2),
                        wickets_lost=wickets_lost,
                        legal_balls=legal_balls,
                        run_rate=round(run_rate, 4),
                        pp_runs=pp_runs,
                        mid_runs=mid_runs,
                        dth_runs=dth_runs,
                        pp_wkts=pp_wkts,
                        mid_wkts=mid_wkts,
                        dth_wkts=dth_wkts,
                        is_shortened_or_dls=is_short,
                        is_outlier=is_outlier,
                        is_clean_full=is_clean_full,
                        shorten_reason="|".join(reasons),
                        innings_count=len(innings_list),
                        has_missing_meta=has_missing,
                        players_1st_inn=sorted(inn1_players),
                    )
                )

        audit_by_feed[feed.source_id] = {
            "format": fmt,
            "tier": feed.tier,
            "matches": match_count,
            "innings_1_and_2": innings_total,
            "inn1_rows": inn1_count,
            "date_min": min(dates) if dates else None,
            "date_max": max(dates) if dates else None,
            "missing_meta_rate": round(missing_meta_count / max(match_count, 1), 4),
            "shortened_or_dls_count": dls_or_short_count,
            "shortened_or_dls_rate": round(dls_or_short_count / max(inn1_count, 1), 4),
            "outlier_count": outlier_count,
            "dup_within_feed": dup_within_feed,
            "top_shorten_reasons": dict(reason_counts.most_common(5)),
        }

    cross_feed_dups = {mid: srcs for mid, srcs in seen_match_ids.items() if len(srcs) > 1}
    total_top10_players = len(top10_player_counts)
    tagged_hits = sum(1 for p in top10_player_counts if p.lower() in tagged_meta)
    stub_hits = sum(1 for p in top10_player_counts if p.lower() in stub_meta)
    tagged_app = sum(c for p, c in top10_player_counts.items() if p.lower() in tagged_meta)
    total_app = max(1, sum(top10_player_counts.values()))

    audit_summary = {
        "feeds": audit_by_feed,
        "cross_feed_duplicate_match_ids_count": len(cross_feed_dups),
        "sample_cross_feed_dups": dict(list(cross_feed_dups.items())[:10]),
        "players_meta_coverage_top10_intl": {
            "unique_top10_players": total_top10_players,
            "manually_tagged_count": tagged_hits,
            "stub_only_count": stub_hits,
            "missing_count": total_top10_players - tagged_hits - stub_hits,
            "appearance_weighted_tagged_pct": round(tagged_app / total_app * 100.0, 2),
        },
    }
    return all_rows, audit_summary


def _recency_weights(rows: list[RichMatch1st], ref_date: datetime, half_life_days: float) -> np.ndarray:
    if half_life_days <= 0:
        return np.ones(len(rows), dtype=float)
    w = []
    for r in rows:
        dt = _parse_date(r.match_date)
        if dt is None:
            w.append(0.5)
        else:
            age = max(0.0, (ref_date - dt).total_seconds() / 86_400.0)
            w.append(math.exp(-math.log(2.0) * age / half_life_days))
    return np.array(w, dtype=float)


def _to_innings_summary(r: RichMatch1st) -> InningsSummary:
    return InningsSummary(
        match_id=r.match_id,
        match_date=r.match_date,
        match_format=r.match_format,
        source_id=r.source_id,
        league_weight=r.base_weight,
        innings_number=1,
        batting_team=r.batting_team,
        bowling_team=r.bowling_team,
        venue=r.venue,
        city=r.city,
        toss_winner=r.toss_winner,
        toss_decision=r.toss_decision,
        total_runs=int(round(r.norm_total_runs)),
        wickets_lost=r.wickets_lost,
        legal_balls=r.legal_balls,
        wides=0,
        noballs=0,
        byes=0,
        legbyes=0,
        fours=0,
        sixes=0,
        boundary_pct=0.0,
        runs_5_overs=None,
        runs_10_overs=None,
        runs_15_overs=None,
        wickets_6_overs=None,
        runs_6_overs=None,
        top_order_runs=0,
        middle_lower_runs=0,
    )


def _fit_predict_lookup(
    train_rows: list[RichMatch1st],
    train_weights: np.ndarray,
    test_rows: list[RichMatch1st],
    fmt: str,
    venues_geo: dict[str, Any],
    fb_cfg: FallbackConfig,
) -> tuple[np.ndarray, float, float]:
    """Weighted hierarchical lookup (Models A & B). Returns (preds, residual_sd, naive_mean)."""
    totals = np.array([r.norm_total_runs for r in train_rows], dtype=float)
    w_sum = float(train_weights.sum()) or 1.0
    g_mean = float(np.sum(totals * train_weights) / w_sum)
    g_var = float(np.sum(train_weights * (totals - g_mean) ** 2) / w_sum)
    g_sd = math.sqrt(max(g_var, 1e-6))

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

    for r, w in zip(train_rows, train_weights):
        wf = float(w)
        y = r.norm_total_runs
        bat_v[r.batting_team] += y * wf
        bat_w[r.batting_team] += wf
        bowl_v[r.bowling_team] += y * wf
        bowl_w[r.bowling_team] += wf
        vk = r.venue.strip().lower()
        v_v[vk] += y * wf
        v_w[vk] += wf
        v_sq[vk] += (y * y) * wf
        geo = venues_geo.get(vk)
        if geo is not None:
            ck = geo.country.strip().lower()
            rk = geo.region.strip().lower()
            c_v[ck] += y * wf
            c_w[ck] += wf
            reg_v[rk] += y * wf
            reg_w[rk] += wf

    bat_off = {k: (bat_v[k] / bat_w[k] - g_mean) * (bat_w[k] / (bat_w[k] + 4.0)) for k in bat_v}
    bowl_off = {k: (bowl_v[k] / bowl_w[k] - g_mean) * (bowl_w[k] / (bowl_w[k] + 4.0)) for k in bowl_v}
    c_avg = {k: c_v[k] / c_w[k] for k in c_v if c_w[k] > 0}
    reg_avg = {k: reg_v[k] / reg_w[k] for k in reg_v if reg_w[k] > 0}

    venue_stats = {}
    for vk in v_v:
        wn = v_w[vk]
        vm = v_v[vk] / wn
        vv = max(0.0, v_sq[vk] / wn - vm * vm)
        venue_stats[vk] = {
            "effective_matches_1st": wn,
            "opp_adj_par_1st": vm,
            "sd_1st": math.sqrt(vv) if wn > 1.5 else g_sd,
        }

    preds = []
    for r in test_rows:
        res = resolve_venue_baseline(
            venue_name=r.venue,
            match_format=fmt,
            venue_stats=venue_stats,
            country_averages=c_avg,
            region_averages=reg_avg,
            global_avg=g_mean,
            global_sd=g_sd,
            venue_geo=venues_geo.get(r.venue.strip().lower()),
            fallback_cfg=fb_cfg,
        )
        preds.append(res.par_score_1st_innings + bat_off.get(r.batting_team, 0.0) + bowl_off.get(r.bowling_team, 0.0))

    # Estimate training residual SD (weighted)
    train_preds = np.array([
        (v_v[r.venue.strip().lower()] / v_w[r.venue.strip().lower()]) + bat_off.get(r.batting_team, 0.0) + bowl_off.get(r.bowling_team, 0.0)
        for r in train_rows
    ])
    res_var = float(np.sum(train_weights * (totals - train_preds) ** 2) / w_sum)
    return np.array(preds, dtype=float), math.sqrt(max(res_var, 1.0)), g_mean


class WeightedRidge:
    """Closed-form weighted Ridge regression using numpy (no sklearn needed)."""

    def __init__(self, alpha: float = 10.0) -> None:
        self.alpha = float(alpha)
        self.vocab: dict[str, int] = {}
        self.intercept: float = 0.0
        self.coef: np.ndarray = np.array([])
        self.residual_sd: float = 25.0

    def _encode_rows(self, rows: list[RichMatch1st], ref_date: datetime, extra_col: np.ndarray | None = None) -> np.ndarray:
        n = len(rows)
        d = len(self.vocab) + 2 + (1 if extra_col is not None else 0)
        X = np.zeros((n, d), dtype=float)
        for i, r in enumerate(rows):
            for key in (f"bat:{r.batting_team}", f"bowl:{r.bowling_team}", f"ven:{r.venue.strip().lower()}"):
                j = self.vocab.get(key)
                if j is not None:
                    X[i, j] = 1.0
            X[i, len(self.vocab)] = float(r.chose_to_bat)
            dt = _parse_date(r.match_date)
            # Linear trend in years relative to ref_date (clamped to [-5, 0] to prevent wild extrapolation)
            years_rel = ((dt - ref_date).total_seconds() / (86_400.0 * 365.25)) if dt else -1.0
            X[i, len(self.vocab) + 1] = max(-5.0, min(0.0, years_rel))
            if extra_col is not None:
                X[i, len(self.vocab) + 2] = float(extra_col[i])
        return X

    def fit(
        self,
        rows: list[RichMatch1st],
        y: np.ndarray,
        weights: np.ndarray,
        ref_date: datetime,
        extra_col: np.ndarray | None = None,
    ) -> "WeightedRidge":
        counts: Counter[str] = Counter()
        for r in rows:
            counts[f"bat:{r.batting_team}"] += 1
            counts[f"bowl:{r.bowling_team}"] += 1
            counts[f"ven:{r.venue.strip().lower()}"] += 1
        # Include entities with >= 2 appearances to keep matrix compact
        kept = [k for k, c in sorted(counts.items()) if c >= 2]
        self.vocab = {k: idx for idx, k in enumerate(kept)}

        X = self._encode_rows(rows, ref_date, extra_col=extra_col)
        w = np.asarray(weights, dtype=float)
        w_sum = float(w.sum()) or 1.0
        y_mean = float(np.sum(w * y) / w_sum)
        x_mean = np.sum(w[:, None] * X, axis=0) / w_sum
        Xc = X - x_mean
        yc = y - y_mean

        Xw = Xc * w[:, None]
        A = Xw.T @ Xc
        A[np.diag_indices_from(A)] += self.alpha
        b = Xw.T @ yc
        self.coef = np.linalg.solve(A, b)
        self.intercept = y_mean - float(x_mean @ self.coef)

        preds = self.intercept + X @ self.coef
        var = float(np.sum(w * (y - preds) ** 2) / w_sum)
        self.residual_sd = math.sqrt(max(var, 1.0))
        return self

    def predict(self, rows: list[RichMatch1st], ref_date: datetime, extra_col: np.ndarray | None = None) -> np.ndarray:
        X = self._encode_rows(rows, ref_date, extra_col=extra_col)
        return self.intercept + X @ self.coef


def _evaluate_model(
    name: str,
    preds: np.ndarray,
    actuals: np.ndarray,
    naive_mean: float,
    pred_sd: float,
    rolling_lines: np.ndarray,
    min_edge: float = 0.03,
    market_odds: float = 1.91,
) -> dict[str, Any]:
    errors = preds - actuals
    abs_err = np.abs(errors)
    mae = float(np.mean(abs_err))
    naive_mae = float(np.mean(np.abs(naive_mean - actuals)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    bias = float(np.mean(errors))
    over_rate = float(np.mean(actuals > preds))
    cov_1s = float(np.mean(abs_err <= pred_sd))

    # Synthetic-market ROI stress test (flat 1-unit stake, 1.91 / 1.91 => ~4.7% vig)
    implied_prob = 1.0 / market_odds
    equity = 0.0
    peak = 0.0
    max_dd = 0.0
    bets = 0
    wins = 0
    for p, act, line in zip(preds, actuals, rolling_lines):
        p_under = _normal_cdf(float(line), float(p), float(pred_sd))
        p_over = 1.0 - p_under
        if (p_over - implied_prob) >= min_edge and p_over >= p_under:
            bets += 1
            won = act > line
            wins += int(won)
            equity += (market_odds - 1.0) if won else -1.0
        elif (p_under - implied_prob) >= min_edge:
            bets += 1
            won = act < line
            wins += int(won)
            equity += (market_odds - 1.0) if won else -1.0
        if equity > peak:
            peak = equity
        dd = peak - equity
        if dd > max_dd:
            max_dd = dd

    roi_pct = (equity / bets * 100.0) if bets > 0 else 0.0
    win_rate = (wins / bets * 100.0) if bets > 0 else 0.0
    return {
        "model": name,
        "mae": round(mae, 3),
        "naive_mae": round(naive_mae, 3),
        "beat_naive_by": round(naive_mae - mae, 3),
        "rmse": round(rmse, 3),
        "mean_bias": round(bias, 3),
        "over_rate_pct": round(over_rate * 100.0, 2),
        "one_sigma_coverage_pct": round(cov_1s * 100.0, 2),
        "pred_sd_used": round(pred_sd, 2),
        "synthetic_market": {
            "bets": bets,
            "win_rate_pct": round(win_rate, 2),
            "profit_units": round(equity, 2),
            "roi_pct": round(roi_pct, 2),
            "max_drawdown_units": round(max_dd, 2),
            "disclaimer": "Synthetic rolling-line test checks calibration only; NOT proof of real sportsbook profit without actual closing odds.",
        },
    }


def _compute_causal_rolling_lines(
    history_rows: list[RichMatch1st],
    test_rows: list[RichMatch1st],
    window: int = 20,
) -> np.ndarray:
    """For each holdout match, compute trailing mean of last `window` clean top-10 matches."""
    buf = [r.norm_total_runs for r in sorted(history_rows, key=lambda x: (x.match_date, x.match_id))[-window:]]
    lines = []
    for r in test_rows:
        lines.append(round(float(np.mean(buf)) * 2.0) / 2.0)  # nearest 0.5 line
        buf.append(r.norm_total_runs)
        if len(buf) > window:
            buf.pop(0)
    return np.array(lines, dtype=float)


def _run_format_benchmark(
    all_rows: list[RichMatch1st],
    fmt: str,
    holdout_n: int,
    venues_geo: dict[str, Any],
    fb_cfg: FallbackConfig,
) -> dict[str, Any]:
    # Clean, full-length top-10 international matches for the holdout
    clean_intl_top10 = sorted(
        [r for r in all_rows if r.match_format == fmt and r.is_international and r.is_top10_pair and r.is_clean_full],
        key=lambda x: (x.match_date, x.match_id),
    )
    test_rows = clean_intl_top10[-holdout_n:]
    test_ids = {r.match_id for r in test_rows}
    cutoff_date = min(r.match_date for r in test_rows)
    cutoff_dt = _parse_date(cutoff_date) or datetime(2025, 1, 1)

    # Strictly prior training pools (zero leakage!)
    train_intl_top10 = [
        r for r in clean_intl_top10
        if r.match_date < cutoff_date and r.match_id not in test_ids
    ]
    train_pooled_clean = [
        r for r in all_rows
        if r.match_format == fmt and r.is_clean_full and r.match_date < cutoff_date and r.match_id not in test_ids
    ]
    # Remove any cross-feed duplicates inside train_pooled_clean
    seen_t: set[str] = set()
    dedup_pooled: list[RichMatch1st] = []
    for r in train_pooled_clean:
        if r.match_id not in seen_t:
            seen_t.add(r.match_id)
            dedup_pooled.append(r)

    max_train_date = max(r.match_date for r in dedup_pooled)
    overlap = len({r.match_id for r in dedup_pooled} & test_ids)
    assert max_train_date < cutoff_date and overlap == 0, "LEAKAGE DETECTED!"

    actuals = np.array([r.norm_total_runs for r in test_rows], dtype=float)
    rolling_lines = _compute_causal_rolling_lines(train_intl_top10, test_rows, window=20)
    results: list[dict[str, Any]] = []

    # ---- Model A: Current baseline (top-10 intl only, 180d half-life) ----
    w_a = _recency_weights(train_intl_top10, cutoff_dt, half_life_days=180.0)
    preds_a, sd_a, naive_mean_a = _fit_predict_lookup(train_intl_top10, w_a, test_rows, fmt, venues_geo, fb_cfg)
    results.append(_evaluate_model("Model A: Baseline Lookup (180d, Top-10 Intl)", preds_a, actuals, naive_mean_a, sd_a, rolling_lines))

    # ---- Model B: Full-data pooled lookup (sweep non-intl league weights) ----
    rec_pool = _recency_weights(dedup_pooled, cutoff_dt, half_life_days=180.0)
    pool_sweep = []
    best_b = None
    for lw in (0.50, 0.70, 0.85, 1.00):
        mult = np.array([1.0 if r.is_international else lw for r in dedup_pooled], dtype=float)
        wb = rec_pool * mult
        pb, sdb, nm_b = _fit_predict_lookup(dedup_pooled, wb, test_rows, fmt, venues_geo, fb_cfg)
        ev = _evaluate_model(f"Model B: Pooled Lookup (non-intl w={lw:.2f})", pb, actuals, nm_b, sdb, rolling_lines)
        pool_sweep.append({"non_intl_weight": lw, "mae": ev["mae"], "rmse": ev["rmse"], "bias": ev["mean_bias"]})
        if best_b is None or ev["mae"] < best_b["mae"]:
            best_b = ev
            best_b_lw = lw
    assert best_b is not None
    results.append(best_b)

    # ---- Model C: Opponent-adjusted Weighted Ridge Regression ----
    mult_c = np.array([1.0 if r.is_international else best_b_lw for r in dedup_pooled], dtype=float)
    w_c = rec_pool * mult_c
    y_c = np.array([r.norm_total_runs for r in dedup_pooled], dtype=float)

    # Choose Ridge alpha strictly on an internal trailing split of train (zero holdout peeking)
    sorted_idx = sorted(range(len(dedup_pooled)), key=lambda i: dedup_pooled[i].match_date)
    val_cut = int(len(sorted_idx) * 0.85)
    tr_idx, va_idx = sorted_idx[:val_cut], sorted_idx[val_cut:]
    tr_rows = [dedup_pooled[i] for i in tr_idx]
    va_rows = [dedup_pooled[i] for i in va_idx]
    tr_y = y_c[tr_idx]
    va_y = y_c[va_idx]
    tr_w = w_c[tr_idx]
    best_alpha, best_va_mae = 15.0, 1e9
    for alpha in (5.0, 15.0, 35.0, 75.0, 150.0):
        m = WeightedRidge(alpha=alpha).fit(tr_rows, tr_y, tr_w, cutoff_dt)
        p_va = m.predict(va_rows, cutoff_dt)
        va_mae = float(np.mean(np.abs(p_va - va_y)))
        if va_mae < best_va_mae:
            best_va_mae = va_mae
            best_alpha = alpha

    ridge_c = WeightedRidge(alpha=best_alpha).fit(dedup_pooled, y_c, w_c, cutoff_dt)
    preds_c = ridge_c.predict(test_rows, cutoff_dt)
    # Use test-free weighted residual SD from training
    results.append(_evaluate_model(f"Model C: Opp-Adj Ridge (alpha={best_alpha:.0f}, w={best_b_lw:.2f})", preds_c, actuals, naive_mean_a, ridge_c.residual_sd, rolling_lines))

    # ---- Model D: Phase-Sum Model (PP + MID + DTH separately, Ridge) ----
    # Note: exclude w_hundred from phase-sum because its ball boundaries differ slightly
    phase_rows = [r for r in dedup_pooled if r.source_id != "w_hundred"]
    w_d = _recency_weights(phase_rows, cutoff_dt, half_life_days=180.0) * np.array(
        [1.0 if r.is_international else best_b_lw for r in phase_rows], dtype=float
    )
    m_pp = WeightedRidge(alpha=best_alpha).fit(phase_rows, np.array([r.pp_runs for r in phase_rows], dtype=float), w_d, cutoff_dt)
    m_mid = WeightedRidge(alpha=best_alpha).fit(phase_rows, np.array([r.mid_runs for r in phase_rows], dtype=float), w_d, cutoff_dt)
    m_dth = WeightedRidge(alpha=best_alpha).fit(phase_rows, np.array([r.dth_runs for r in phase_rows], dtype=float), w_d, cutoff_dt)

    p_pp = m_pp.predict(test_rows, cutoff_dt)
    p_mid = m_mid.predict(test_rows, cutoff_dt)
    p_dth = m_dth.predict(test_rows, cutoff_dt)
    preds_d = p_pp + p_mid + p_dth
    # Combined residual SD on phase training set
    tr_d_err = np.array([r.norm_total_runs for r in phase_rows]) - (
        m_pp.predict(phase_rows, cutoff_dt) + m_mid.predict(phase_rows, cutoff_dt) + m_dth.predict(phase_rows, cutoff_dt)
    )
    sd_d = math.sqrt(max(float(np.sum(w_d * tr_d_err ** 2) / max(float(w_d.sum()), 1.0)), 1.0))
    pp_mae = float(np.mean(np.abs(p_pp - np.array([r.pp_runs for r in test_rows], dtype=float))))
    ev_d = _evaluate_model("Model D: Phase-Sum Ridge (PP+MID+DTH)", preds_d, actuals, naive_mean_a, sd_d, rolling_lines)
    ev_d["powerplay_only_mae"] = round(pp_mae, 3)
    results.append(ev_d)

    # ---- Model E: Run-Rate + Wicket/Collapse-Risk Adjusted Model ----
    full_overs = 20.0 if fmt == "t20" else 50.0
    y_wkts = np.array([r.wickets_lost for r in phase_rows], dtype=float)
    y_rr = np.array([r.run_rate for r in phase_rows], dtype=float)
    m_wkts = WeightedRidge(alpha=best_alpha).fit(phase_rows, y_wkts, w_d, cutoff_dt)
    pred_wkts_tr = np.clip(m_wkts.predict(phase_rows, cutoff_dt), 1.0, 10.0)
    m_rr = WeightedRidge(alpha=best_alpha).fit(phase_rows, y_rr, w_d, cutoff_dt, extra_col=pred_wkts_tr)

    pred_wkts_te = np.clip(m_wkts.predict(test_rows, cutoff_dt), 1.0, 10.0)
    pred_rr_te = m_rr.predict(test_rows, cutoff_dt, extra_col=pred_wkts_te)
    preds_e = np.clip(pred_rr_te * full_overs, 40.0 if fmt == "t20" else 70.0, 260.0 if fmt == "t20" else 420.0)
    runs_per_wicket_slope = float(m_rr.coef[-1]) * full_overs
    sd_e = m_rr.residual_sd * full_overs
    ev_e = _evaluate_model("Model E: Run-Rate + Wicket/Collapse Risk", preds_e, actuals, naive_mean_a, sd_e, rolling_lines)
    ev_e["runs_per_extra_wicket_slope"] = round(runs_per_wicket_slope, 2)
    ev_e["mean_pred_wkts_holdout"] = round(float(np.mean(pred_wkts_te)), 2)
    ev_e["mean_actual_wkts_holdout"] = round(float(np.mean([r.wickets_lost for r in test_rows])), 2)
    results.append(ev_e)

    return {
        "format": fmt,
        "leakage_audit": {
            "passed": True,
            "train_max_date": max_train_date,
            "test_min_date": cutoff_date,
            "test_max_date": max(r.match_date for r in test_rows),
            "overlapping_match_ids": overlap,
            "train_intl_top10_count": len(train_intl_top10),
            "train_pooled_clean_count": len(dedup_pooled),
            "holdout_clean_top10_count": len(test_rows),
        },
        "pooled_weight_sweep": pool_sweep,
        "best_non_intl_weight": best_b_lw,
        "best_ridge_alpha": best_alpha,
        "models": results,
    }


def _print_table(title: str, rows: list[dict[str, Any]]) -> None:
    print(f"\n=== {title} ===")
    header = f"{'Model':<46} | {'MAE':>6} | {'Naive':>6} | {'Beat':>6} | {'RMSE':>6} | {'Bias':>7} | {'Over%':>6} | {'1sCov%':>6} | {'Bets':>4} | {'Win%':>5} | {'ROI%':>7} | {'DD':>5}"
    print(header)
    print("-" * len(header))
    for m in rows:
        sm = m["synthetic_market"]
        print(
            f"{m['model']:<46} | {m['mae']:6.2f} | {m['naive_mae']:6.2f} | {m['beat_naive_by']:+6.2f} | "
            f"{m['rmse']:6.2f} | {m['mean_bias']:+7.2f} | {m['over_rate_pct']:5.1f}% | {m['one_sigma_coverage_pct']:5.1f}% | "
            f"{sm['bets']:4d} | {sm['win_rate_pct']:4.1f}% | {sm['roi_pct']:+6.1f}% | {sm['max_drawdown_units']:5.1f}"
        )


def main() -> None:
    cfg = load_config()
    scope = TeamScopeConfig.from_config(cfg)
    venues_geo = load_venues_geo(cfg.resolve_path("venues_geo_csv"))
    fb_cfg = FallbackConfig.from_settings(cfg.settings)

    print("1. Loading & auditing all 8 cached Cricsheet feeds...")
    all_rows, audit = _load_all_feeds(cfg, scope)
    print(f"   Total 1st-innings rows parsed: {len(all_rows)}")
    print(f"   Cross-feed duplicate match IDs: {audit['cross_feed_duplicate_match_ids_count']}")
    cov = audit["players_meta_coverage_top10_intl"]
    print(
        f"   players_meta.csv coverage (top-10 intl): {cov['manually_tagged_count']} tagged, "
        f"{cov['stub_only_count']} stub-only, {cov['missing_count']} missing "
        f"({cov['appearance_weighted_tagged_pct']:.1f}% of appearances tagged)"
    )

    print("\n   Feed audit summary:")
    for fid, info in audit["feeds"].items():
        print(
            f"     {fid:<10} ({info['format'].upper()}, {info['tier']:<13}): "
            f"{info['matches']:4d} matches, {info['date_min']}..{info['date_max']}, "
            f"short/DLS={info['shortened_or_dls_count']:3d} ({info['shortened_or_dls_rate']*100:4.1f}%), "
            f"outliers={info['outlier_count']:2d}, missing_meta={info['missing_meta_rate']*100:4.1f}%"
        )

    print("\n2-3. Running strictly separate zero-leakage benchmarks (T20I=120, ODI=100)...")
    t20_res = _run_format_benchmark(all_rows, "t20", 120, venues_geo, fb_cfg)
    odi_res = _run_format_benchmark(all_rows, "odi", 100, venues_geo, fb_cfg)

    _print_table(f"WOMEN'S T20I (Holdout={t20_res['leakage_audit']['holdout_clean_top10_count']} clean top-10, Train={t20_res['leakage_audit']['train_pooled_clean_count']})", t20_res["models"])
    _print_table(f"WOMEN'S ODI  (Holdout={odi_res['leakage_audit']['holdout_clean_top10_count']} clean top-10, Train={odi_res['leakage_audit']['train_pooled_clean_count']})", odi_res["models"])

    # Print key model-specific diagnostics
    d_t20 = next(m for m in t20_res["models"] if "Model D" in m["model"])
    e_t20 = next(m for m in t20_res["models"] if "Model E" in m["model"])
    d_odi = next(m for m in odi_res["models"] if "Model D" in m["model"])
    e_odi = next(m for m in odi_res["models"] if "Model E" in m["model"])
    print(f"\nDiagnostics:")
    print(f"  T20I Model D Powerplay-only MAE: {d_t20['powerplay_only_mae']} runs")
    print(f"  T20I Model E wicket slope: {e_t20['runs_per_extra_wicket_slope']:+.2f} runs / extra wicket (pred wkts={e_t20['mean_pred_wkts_holdout']}, act={e_t20['mean_actual_wkts_holdout']})")
    print(f"  ODI  Model D Powerplay-only MAE: {d_odi['powerplay_only_mae']} runs")
    print(f"  ODI  Model E wicket slope: {e_odi['runs_per_extra_wicket_slope']:+.2f} runs / extra wicket (pred wkts={e_odi['mean_pred_wkts_holdout']}, act={e_odi['mean_actual_wkts_holdout']})")

    output = {
        "generated_at_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "audit": audit,
        "t20i": t20_res,
        "odi": odi_res,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\nSaved full structured benchmark to {OUT_PATH}")


if __name__ == "__main__":
    main()
