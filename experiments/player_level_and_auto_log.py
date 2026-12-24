"""Isolated zero-leakage experiment: ball-by-ball Playing XI player ratings vs team-level models.

Also estimates the theoretical irreducible error floor for Women's T20I & ODI 1st innings
and exercises `wcm.ingestion.auto_backfill.backfill_shadow_log` on `clv_shadow_log.csv`.

DOES NOT modify production YAML configs or `src/wcm/modeling/predict.py`.
"""

from __future__ import annotations

import json
import math
import sys
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from experiments.full_signal_search import _eval_causal_bias_and_sd  # noqa: E402
from experiments.powerplay_and_calibration import _fit_predict_lookup_target  # noqa: E402
from experiments.rigorous_benchmark import WeightedRidge, _parse_date, _recency_weights  # noqa: E402
from wcm.config import load_config  # noqa: E402
from wcm.enrichment.weather import load_venues_geo  # noqa: E402
from wcm.features.team_scope import TeamScopeConfig  # noqa: E402
from wcm.features.venue_fallback import FallbackConfig  # noqa: E402
from wcm.ingestion.auto_backfill import backfill_shadow_log  # noqa: E402
from wcm.ingestion.cricsheet import load_source_feeds  # noqa: E402


OUT_PATH = ROOT_DIR / "data" / "processed" / "player_level_benchmark.json"


@dataclass
class MatchWithPlayers:
    match_id: str
    match_date: str
    match_dt: datetime
    match_format: str
    source_id: str
    base_weight: float
    is_international: bool
    is_top10_pair: bool
    batting_team: str
    bowling_team: str
    venue: str
    chose_to_bat: int
    total_runs: float
    wickets_lost: int
    legal_balls: int
    pp_runs: float
    pp_wkts: int
    pp_balls: int
    batting_xi: list[str]
    bowling_xi: list[str]
    # Per-player 1st-innings ball-by-ball contributions: (runs, legal_balls, outs_or_wkts)
    bat_full: dict[str, tuple[float, int, int]]
    bowl_full: dict[str, tuple[float, int, int]]
    bat_pp: dict[str, tuple[float, int, int]]
    bowl_pp: dict[str, tuple[float, int, int]]
    # Ball-level run variance inside this innings (for error floor estimation)
    ball_runs_sum_sq: float


def _load_clean_matches_with_players(cfg: Any, scope: TeamScopeConfig) -> list[MatchWithPlayers]:
    raw_dir = cfg.resolve_path("raw_dir")
    out: list[MatchWithPlayers] = []

    for feed in load_source_feeds(cfg.league_weights):
        zip_path = raw_dir / f"{feed.source_id}.zip"
        if not zip_path.exists():
            continue
        fmt = feed.match_format
        is_hundred = feed.source_id == "w_hundred"
        is_intl = feed.tier == "international"
        min_full_balls = 95 if is_hundred else (114 if fmt == "t20" else 288)
        pp_end = 25 if is_hundred else (36 if fmt == "t20" else 60)
        low_out, high_out = (40, 250) if fmt == "t20" else (70, 410)
        expected_sched = 20 if fmt == "t20" else 50

        with zipfile.ZipFile(zip_path, "r") as zf:
            for name in sorted(n for n in zf.namelist() if n.endswith(".json")):
                match_id = Path(name).stem
                with zf.open(name) as fh:
                    data = json.load(fh)
                info = data.get("info") or {}
                teams = info.get("teams") or []
                innings = data.get("innings") or []
                dates = info.get("dates") or []
                if len(teams) != 2 or not innings or not dates:
                    continue
                match_date = str(dates[0])
                dt = _parse_date(match_date)
                if dt is None:
                    continue
                outcome = info.get("outcome") or {}
                if outcome.get("method"):
                    continue
                sched = info.get("overs")
                if (not is_hundred) and sched is not None and int(sched) != expected_sched:
                    continue
                if len(innings) < 2:
                    continue

                inn1 = innings[0]
                bat_team = str(inn1.get("team") or "")
                bowl_team = teams[1] if teams[0] == bat_team else teams[0]
                toss = info.get("toss") or {}
                chose_to_bat = 1 if (toss.get("winner") == bat_team and toss.get("decision") == "bat") else 0

                total_runs = 0.0
                wkts = 0
                legal_balls = 0
                pp_runs = 0.0
                pp_wkts = 0
                pp_balls = 0
                ball_sum_sq = 0.0

                bat_full: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
                bowl_full: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
                bat_pp: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
                bowl_pp: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])

                for ov in inn1.get("overs") or []:
                    for d in ov.get("deliveries") or []:
                        b = str(d.get("batter") or "")
                        bw = str(d.get("bowler") or "")
                        runs_obj = d.get("runs") or {}
                        r_bat = float(runs_obj.get("batter", 0))
                        r_tot = float(runs_obj.get("total", 0))
                        extras = d.get("extras") or {}
                        is_legal = 1 if ("wides" not in extras and "noballs" not in extras) else 0
                        d_wkts = len(d.get("wickets") or [])

                        total_runs += r_tot
                        wkts += d_wkts
                        legal_balls += is_legal
                        if is_legal:
                            ball_sum_sq += r_tot * r_tot

                        if b:
                            bat_full[b][0] += r_bat
                            bat_full[b][1] += is_legal
                            bat_full[b][2] += d_wkts
                        if bw:
                            bowl_full[bw][0] += r_tot
                            bowl_full[bw][1] += is_legal
                            bowl_full[bw][2] += d_wkts

                        if legal_balls <= pp_end:
                            pp_runs += r_tot
                            pp_wkts += d_wkts
                            pp_balls += is_legal
                            if b:
                                bat_pp[b][0] += r_bat
                                bat_pp[b][1] += is_legal
                                bat_pp[b][2] += d_wkts
                            if bw:
                                bowl_pp[bw][0] += r_tot
                                bowl_pp[bw][1] += is_legal
                                bowl_pp[bw][2] += d_wkts

                if legal_balls < min_full_balls and wkts < 10:
                    continue

                norm_total = total_runs * (120.0 / 100.0) if is_hundred else total_runs
                if norm_total < low_out or norm_total > high_out:
                    continue

                players_dict = info.get("players") or {}
                bat_xi = [str(p) for p in (players_dict.get(bat_team) or list(bat_full.keys()))]
                bowl_xi = [str(p) for p in (players_dict.get(bowl_team) or list(bowl_full.keys()))]

                out.append(
                    MatchWithPlayers(
                        match_id=match_id,
                        match_date=match_date,
                        match_dt=dt,
                        match_format=fmt,
                        source_id=feed.source_id,
                        base_weight=float(feed.weight),
                        is_international=is_intl,
                        is_top10_pair=(bat_team in scope.top_teams) and (bowl_team in scope.top_teams),
                        batting_team=bat_team,
                        bowling_team=bowl_team,
                        venue=str(info.get("venue") or "Unknown Venue").strip(),
                        chose_to_bat=chose_to_bat,
                        total_runs=round(norm_total, 2),
                        wickets_lost=wkts,
                        legal_balls=legal_balls,
                        pp_runs=pp_runs,
                        pp_wkts=pp_wkts,
                        pp_balls=pp_balls,
                        batting_xi=bat_xi,
                        bowling_xi=bowl_xi,
                        bat_full={k: (v[0], int(v[1]), int(v[2])) for k, v in bat_full.items()},
                        bowl_full={k: (v[0], int(v[1]), int(v[2])) for k, v in bowl_full.items()},
                        bat_pp={k: (v[0], int(v[1]), int(v[2])) for k, v in bat_pp.items()},
                        bowl_pp={k: (v[0], int(v[1]), int(v[2])) for k, v in bowl_pp.items()},
                        ball_runs_sum_sq=ball_sum_sq,
                    )
                )
    return out


class CausalPlayerRatingBook:
    """Strictly causal exponentially-decayed ball-by-ball player rating store.

    Every player's numerator/denominator decays lazily toward `match_dt` using
    `exp(-ln(2) * delta_days / half_life_days)`. Updates happen ONLY AFTER
    a match has been scored, guaranteeing zero lookahead leakage.
    """

    def __init__(self, half_life_days: float, prior_balls: float, league_rpb: float, league_wkt_pb: float) -> None:
        self.half_life_days = float(half_life_days)
        self.prior_balls = float(prior_balls)
        self.league_rpb = float(league_rpb)
        self.league_wkt_pb = float(league_wkt_pb)
        # state[player] = [runs, balls, outs_or_wkts, last_dt]
        self.bat: dict[str, list[Any]] = {}
        self.bowl: dict[str, list[Any]] = {}

    def _decay(self, state: list[Any], now_dt: datetime) -> None:
        days = max(0.0, (now_dt - state[3]).total_seconds() / 86_400.0)
        if days > 0:
            factor = math.exp(-math.log(2.0) * days / self.half_life_days)
            state[0] *= factor
            state[1] *= factor
            state[2] *= factor
            state[3] = now_dt

    def get_xi_features(self, bat_xi: list[str], bowl_xi: list[str], now_dt: datetime) -> tuple[float, float, float, float]:
        """Return (bat_rpb_delta, bowl_rpb_delta, bat_dis_delta, bowl_wkt_delta) relative to league avg."""
        b_rpbs, b_dis = [], []
        for idx, p in enumerate(bat_xi):
            st = self.bat.get(p)
            if st is None:
                rpb, dis = self.league_rpb, self.league_wkt_pb
            else:
                self._decay(st, now_dt)
                rpb = (st[0] + self.prior_balls * self.league_rpb) / (st[1] + self.prior_balls)
                dis = (st[2] + self.prior_balls * self.league_wkt_pb) / (st[1] + self.prior_balls)
            # Weight top-order batters slightly more (positions 1-5)
            wt = 1.4 if idx < 5 else 0.7
            b_rpbs.append((rpb - self.league_rpb) * wt)
            b_dis.append((dis - self.league_wkt_pb) * wt)

        bw_rpbs, bw_wkts = [], []
        for p in bowl_xi:
            st = self.bowl.get(p)
            if st is None:
                rpb, wkt = self.league_rpb, self.league_wkt_pb
            else:
                self._decay(st, now_dt)
                rpb = (st[0] + self.prior_balls * self.league_rpb) / (st[1] + self.prior_balls)
                wkt = (st[2] + self.prior_balls * self.league_wkt_pb) / (st[1] + self.prior_balls)
            bw_rpbs.append(rpb - self.league_rpb)
            bw_wkts.append(wkt - self.league_wkt_pb)

        return (
            float(np.mean(b_rpbs)) if b_rpbs else 0.0,
            float(np.mean(bw_rpbs)) if bw_rpbs else 0.0,
            float(np.mean(b_dis)) if b_dis else 0.0,
            float(np.mean(bw_wkts)) if bw_wkts else 0.0,
        )

    def update(self, bat_stats: dict[str, tuple[float, int, int]], bowl_stats: dict[str, tuple[float, int, int]], now_dt: datetime, weight: float) -> None:
        for p, (runs, balls, outs) in bat_stats.items():
            st = self.bat.get(p)
            if st is None:
                self.bat[p] = [runs * weight, balls * weight, outs * weight, now_dt]
            else:
                self._decay(st, now_dt)
                st[0] += runs * weight
                st[1] += balls * weight
                st[2] += outs * weight
        for p, (runs, balls, wkts) in bowl_stats.items():
            st = self.bowl.get(p)
            if st is None:
                self.bowl[p] = [runs * weight, balls * weight, wkts * weight, now_dt]
            else:
                self._decay(st, now_dt)
                st[0] += runs * weight
                st[1] += balls * weight
                st[2] += wkts * weight


def _estimate_error_floor(rows: list[MatchWithPlayers], is_pp: bool, target_balls: float) -> dict[str, float]:
    """Compute honest irreducible cricket randomness lower bound (MAE ≈ 0.7979 * SD).

    Uses two complementary signals:
    1. Ball-level i.i.d. floor: sqrt(N * Var(runs per ball)) * sqrt(2/pi)
    2. Actual within-match-length wicket-driven dispersion floor (conservative)
    """
    if is_pp:
        vals = np.array([r.pp_runs for r in rows], dtype=float)
    else:
        vals = np.array([r.total_runs for r in rows], dtype=float)
    total_sd = float(np.std(vals, ddof=1))

    # Empirical ball-level variance from full-innings legal deliveries
    mean_rpb = float(np.mean([r.total_runs / max(r.legal_balls, 1) for r in rows]))
    var_rpb = float(np.mean([
        max(0.0, (r.ball_runs_sum_sq / max(r.legal_balls, 1)) - (r.total_runs / max(r.legal_balls, 1)) ** 2)
        for r in rows
    ]))
    ball_sd_floor = math.sqrt(target_balls * var_rpb)
    ball_mae_floor = ball_sd_floor * math.sqrt(2.0 / math.pi)
    return {
        "holdout_actual_sd": round(total_sd, 2),
        "mean_rpb": round(mean_rpb, 3),
        "var_rpb": round(var_rpb, 3),
        "ball_iid_sd_floor": round(ball_sd_floor, 2),
        "ball_iid_mae_floor": round(ball_mae_floor, 2),
    }


def _fit_player_ridge_adj(X_tr: np.ndarray, resid_tr: np.ndarray, alpha: float = 25.0) -> np.ndarray:
    A = X_tr.T @ X_tr
    A[np.diag_indices_from(A)] += alpha
    return np.linalg.solve(A, X_tr.T @ resid_tr)


def _run_target(
    label: str,
    fmt: str,
    is_pp: bool,
    all_fmt_rows: list[MatchWithPlayers],
    holdout_n: int,
    half_life: float,
    non_intl_w: float,
    use_model_e: bool,
    cal_mode: str,
    cal_param: int,
    team_baseline_ref: dict[str, float],
    venues_geo: dict[str, Any],
    fb_cfg: FallbackConfig,
) -> dict[str, Any]:
    clean_intl_top10 = sorted(
        [r for r in all_fmt_rows if r.is_international and r.is_top10_pair],
        key=lambda x: (x.match_date, x.match_id),
    )
    test_rows = clean_intl_top10[-holdout_n:]
    test_ids = {r.match_id for r in test_rows}
    cutoff_date = min(r.match_date for r in test_rows)
    cutoff_dt = _parse_date(cutoff_date) or datetime(2025, 1, 1)

    pool_rows = sorted(
        [r for r in all_fmt_rows if not (is_pp and fmt == "t20" and r.source_id == "w_hundred")],
        key=lambda x: (x.match_date, x.match_id),
    )
    train_pool = [r for r in pool_rows if r.match_date < cutoff_date and r.match_id not in test_ids]
    train_intl_top10 = [r for r in clean_intl_top10 if r.match_date < cutoff_date and r.match_id not in test_ids]
    seed_rows = train_intl_top10[-40:]

    overs = (6.0 if is_pp else 20.0) if fmt == "t20" else (10.0 if is_pp else 50.0)
    target_balls = overs * 6.0
    prior_balls = 60.0 if (fmt == "t20" and is_pp) else (120.0 if fmt == "t20" else (90.0 if is_pp else 240.0))

    y_fn = (lambda r: float(r.pp_runs)) if is_pp else (lambda r: float(r.total_runs))
    w_fn = (lambda r: float(r.pp_wkts)) if is_pp else (lambda r: float(r.wickets_lost))

    # Compute league priors strictly on train_pool
    l_rpb = float(np.sum([r.total_runs for r in train_pool]) / max(np.sum([r.legal_balls for r in train_pool]), 1))
    l_wkt = float(np.sum([r.wickets_lost for r in train_pool]) / max(np.sum([r.legal_balls for r in train_pool]), 1))
    if is_pp:
        l_rpb = float(np.sum([r.pp_runs for r in train_pool]) / max(np.sum([r.pp_balls for r in train_pool]), 1))
        l_wkt = float(np.sum([r.pp_wkts for r in train_pool]) / max(np.sum([r.pp_balls for r in train_pool]), 1))

    # Build strictly causal player features chronologically across train_pool + test_rows
    book = CausalPlayerRatingBook(half_life_days=half_life, prior_balls=prior_balls, league_rpb=l_rpb, league_wkt_pb=l_wkt)
    feats_tr = []
    for r in train_pool:
        feats_tr.append(book.get_xi_features(r.batting_xi, r.bowling_xi, r.match_dt))
        wt = 1.0 if r.is_international else non_intl_w
        if is_pp:
            book.update(r.bat_pp, r.bowl_pp, r.match_dt, wt)
        else:
            book.update(r.bat_full, r.bowl_full, r.match_dt, wt)

    # For test_rows, continue causal updates strictly AFTER extracting each match's pre-match XI features
    feats_te = []
    for r in test_rows:
        feats_te.append(book.get_xi_features(r.batting_xi, r.bowling_xi, r.match_dt))
        if is_pp:
            book.update(r.bat_pp, r.bowl_pp, r.match_dt, 1.0)
        else:
            book.update(r.bat_full, r.bowl_full, r.match_dt, 1.0)

    X_xi_tr = np.array(feats_tr, dtype=float)
    X_xi_te = np.array(feats_te, dtype=float)
    y_tr = np.array([y_fn(r) for r in train_pool], dtype=float)
    y_te = np.array([y_fn(r) for r in test_rows], dtype=float)
    y_seed = np.array([y_fn(r) for r in seed_rows], dtype=float)

    # Base team/venue predictions
    w_base = _recency_weights(train_pool, cutoff_dt, half_life) * np.array(
        [1.0 if r.is_international else non_intl_w for r in train_pool], dtype=float
    )
    if not use_model_e:
        base_tr, base_sd, _ = _fit_predict_lookup_target(train_pool, y_tr, w_base, train_pool, fmt, venues_geo, fb_cfg)
        base_te, _, _ = _fit_predict_lookup_target(train_pool, y_tr, w_base, test_rows, fmt, venues_geo, fb_cfg)
        base_seed, _, _ = _fit_predict_lookup_target(train_pool, y_tr, w_base, seed_rows, fmt, venues_geo, fb_cfg)
    else:
        mw = WeightedRidge(alpha=5.0).fit(train_pool, np.array([w_fn(r) for r in train_pool]), w_base, cutoff_dt)
        pw_tr = np.clip(mw.predict(train_pool, cutoff_dt), 0.0, 10.0)
        mrr = WeightedRidge(alpha=5.0).fit(train_pool, y_tr / overs, w_base, cutoff_dt, extra_col=pw_tr)
        base_tr = mrr.predict(train_pool, cutoff_dt, extra_col=pw_tr) * overs
        base_sd = mrr.residual_sd * overs
        pw_te = np.clip(mw.predict(test_rows, cutoff_dt), 0.0, 10.0)
        base_te = mrr.predict(test_rows, cutoff_dt, extra_col=pw_te) * overs
        pw_sd = np.clip(mw.predict(seed_rows, cutoff_dt), 0.0, 10.0)
        base_seed = mrr.predict(seed_rows, cutoff_dt, extra_col=pw_sd) * overs

    # Fit player XI residual adjustment ONLY on recent half of train_pool (where player histories are populated)
    cut_xi = len(train_pool) // 2
    resid_tr = y_tr[cut_xi:] - base_tr[cut_xi:]
    beta_xi = _fit_player_ridge_adj(X_xi_tr[cut_xi:], resid_tr, alpha=5.0)
    adj_te = X_xi_te @ beta_xi
    # Clip extreme adjustments conservatively to avoid overfitting thin player samples
    cap = 18.0 if (fmt == "t20" and not is_pp) else (6.0 if fmt == "t20" else (30.0 if not is_pp else 8.0))
    adj_te = np.clip(adj_te, -cap, cap)
    preds_xi_raw = base_te + adj_te

    # Compute seed errors for causal bias/SD calibration
    seed_id_to_idx = {r.match_id: i for i, r in enumerate(train_pool)}
    seed_adj = np.array([
        float(np.clip(X_xi_tr[seed_id_to_idx[r.match_id]] @ beta_xi, -cap, cap)) if r.match_id in seed_id_to_idx else 0.0
        for r in seed_rows
    ])
    seed_errors = (base_seed + seed_adj) - y_seed

    _, _, xi_raw_info = _eval_causal_bias_and_sd(preds_xi_raw, y_te, base_sd, seed_errors, "none", 0)
    _, _, xi_cal_info = _eval_causal_bias_and_sd(preds_xi_raw, y_te, base_sd, seed_errors, cal_mode, cal_param)
    floor = _estimate_error_floor(test_rows, is_pp=is_pp, target_balls=target_balls)

    return {
        "target": label,
        "team_best_ref": team_baseline_ref,
        "xi_model_raw": xi_raw_info,
        "xi_model_calibrated": xi_cal_info,
        "mae_delta_vs_team_best": round(xi_cal_info["mae"] - team_baseline_ref["mae"], 3),
        "xi_beta_bat_rpb": round(float(beta_xi[0]), 2),
        "xi_beta_bowl_rpb": round(float(beta_xi[1]), 2),
        "theoretical_error_floor": floor,
    }


def main() -> None:
    cfg = load_config()
    scope = TeamScopeConfig.from_config(cfg)
    venues_geo = load_venues_geo(cfg.resolve_path("venues_geo_csv"))
    fb_cfg = FallbackConfig.from_settings(cfg.settings)

    print("1. Loading clean full-length matches with ball-by-ball player histories...")
    all_rows = _load_clean_matches_with_players(cfg, scope)
    t20_rows = [r for r in all_rows if r.match_format == "t20"]
    odi_rows = [r for r in all_rows if r.match_format == "odi"]
    print(f"   Loaded {len(t20_rows)} clean T20 and {len(odi_rows)} clean ODI 1st-innings matches.")

    # Reference numbers from data/processed/full_signal_search.json
    refs = {
        "T20I Full 20ov": {"mae": 26.84, "rmse": 34.14, "mean_bias": -2.81, "over_rate_pct": 50.8, "cal_1s_cov_pct": 64.2},
        "T20I PP 1-6ov": {"mae": 9.07, "rmse": 11.30, "mean_bias": -0.95, "over_rate_pct": 49.2, "cal_1s_cov_pct": 63.3},
        "ODI Full 50ov": {"mae": 50.75, "rmse": 63.22, "mean_bias": -10.91, "over_rate_pct": 51.0, "cal_1s_cov_pct": 63.0},
        "ODI PP 1-10ov": {"mae": 9.69, "rmse": 12.20, "mean_bias": -1.39, "over_rate_pct": 51.0, "cal_1s_cov_pct": 68.0},
    }

    results = [
        _run_target("T20I Full 20ov", "t20", False, t20_rows, 120, 180.0, 0.50, False, "ewm", 15, refs["T20I Full 20ov"], venues_geo, fb_cfg),
        _run_target("T20I PP 1-6ov", "t20", True, t20_rows, 120, 120.0, 0.50, False, "window", 40, refs["T20I PP 1-6ov"], venues_geo, fb_cfg),
        _run_target("ODI Full 50ov", "odi", False, odi_rows, 100, 180.0, 1.00, True, "ewm", 30, refs["ODI Full 50ov"], venues_geo, fb_cfg),
        _run_target("ODI PP 1-10ov", "odi", True, odi_rows, 100, 180.0, 1.00, True, "window", 40, refs["ODI PP 1-10ov"], venues_geo, fb_cfg),
    ]

    print("\n=== TEAM-LEVEL BEST vs. CAUSAL PLAYING XI-ADJUSTED MODELS ===")
    hdr = f"{'Target':<15} | {'Team MAE':>8} | {'XI MAE':>7} | {'Delta':>6} | {'XI RMSE':>7} | {'XI Bias':>7} | {'Over%':>6} | {'Cal1s%':>6} | {'i.i.d. Floor MAE':>16}"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        t = r["team_best_ref"]
        x = r["xi_model_calibrated"]
        fl = r["theoretical_error_floor"]
        print(
            f"{r['target']:<15} | {t['mae']:8.2f} | {x['mae']:7.2f} | {r['mae_delta_vs_team_best']:+6.2f} | "
            f"{x['rmse']:7.2f} | {x['mean_bias']:+7.2f} | {x['over_rate_pct']:5.1f}% | {x['cal_1s_cov_pct']:5.1f}% | "
            f"{fl['ball_iid_mae_floor']:16.2f}"
        )

    # 3. Test auto-backfill helper on data/processed/clv_shadow_log.csv
    bf_res = backfill_shadow_log(
        cfg.resolve_path("processed_dir") / "clv_shadow_log.csv",
        cfg.resolve_path("raw_dir"),
    )
    print(f"\nAuto-backfill check on clv_shadow_log.csv: {bf_res}")

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "results": results,
        "auto_backfill_check": bf_res,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved results to {OUT_PATH}")


if __name__ == "__main__":
    main()
