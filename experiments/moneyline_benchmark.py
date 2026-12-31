"""Rigorous, strictly causal walk-forward benchmark of pre-match (toss-free) Moneyline models.

Evaluates multiple candidate win-probability models across all 8 competitions:
  - t20i (Top-10 pairs, comparing Top-10-only vs all-team Elo history)
  - odi  (Top-10 pairs, comparing Top-10-only vs all-team Elo history)
  - w_super_smash (NZ)
  - wbbl (AUS)
  - wpl (IND)
  - w_hundred (ENG, 100-ball)
  - w_t20_blast (ENG)
  - wcpl (WI)

Metrics:
  - Log Loss (proper scoring rule; lower is better; 0.6931 = coin flip)
  - Brier Score (proper scoring rule; lower is better; 0.2500 = coin flip)
  - Accuracy (%)
  - ROC AUC
  - Expected Calibration Error (ECE, 5 bins)
  - Calibration reliability by bucket
  - Paired bootstrap p-value vs coin flip and vs baseline Elo (K=24)

Strictly zero future leakage: every prediction for match `i` uses only matches
with index `< i` (chronologically sorted by date, match_id). Does NOT modify any
production files.
"""

from __future__ import annotations

import json
import math
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
OUT_PATH = ROOT_DIR / "data" / "processed" / "moneyline_benchmark.json"

TOP10 = {
    "Australia", "England", "India", "New Zealand", "South Africa",
    "West Indies", "Sri Lanka", "Pakistan", "Bangladesh", "Ireland",
}

COMPS = [
    ("t20i", "w_t20i.zip", True),
    ("odi", "w_odi.zip", True),
    ("w_super_smash", "w_super_smash.zip", False),
    ("wbbl", "wbbl.zip", False),
    ("wpl", "wpl.zip", False),
    ("w_hundred", "w_hundred.zip", False),
    ("w_t20_blast", "w_t20_blast.zip", False),
    ("wcpl", "wcpl.zip", False),
]


@dataclass
class MatchRec:
    match_id: str
    date_str: str
    dt: datetime
    team_a: str  # sorted alphabetically for symmetry!
    team_b: str
    winner_is_a: int  # 1 if team_a won, 0 if team_b won
    venue: str
    is_top10_pair: bool
    is_dls: bool
    is_tie_elim: bool
    # Margin-of-victory strength in [0.0, 1.0] (1.0 = blowout, 0.0 = tie/1-run)
    mov_score: float
    # Net run rate contribution for team_a (rpo_a - rpo_b)
    nrr_a: float | None
    bat_first_is_a: int
    runs_a: int | None
    runs_b: int | None


def _parse_dt(s: str) -> datetime:
    return datetime.strptime(s[:10], "%Y-%m-%d")


def _compute_mov(info: dict[str, Any], inns: list[dict[str, Any]], fmt_balls: int) -> float:
    """Compute bounded win-margin intensity in [0.5, 1.75] for MOV-Elo."""
    out = info.get("outcome") or {}
    if out.get("result") == "tie":
        return 0.55
    by = out.get("by") or {}
    if "runs" in by:
        r = float(by["runs"])
        scale = 35.0 if fmt_balls <= 120 else 75.0
        return float(np.clip(0.75 + 0.35 * math.log1p(max(r, 0.0) / scale * 3.0), 0.65, 1.75))
    if "wickets" in by:
        w = float(by["wickets"])
        # Incorporate remaining balls if available
        balls_left = 0.0
        if len(inns) >= 2:
            b_faced = 0
            for ov in inns[1].get("overs", []):
                for dl in ov.get("deliveries", []):
                    ext = dl.get("extras") or {}
                    if "wides" not in ext and "noballs" not in ext:
                        b_faced += 1
            balls_left = max(0.0, fmt_balls - b_faced)
        pct_left = balls_left / max(fmt_balls, 1.0)
        return float(np.clip(0.70 + 0.06 * w + 0.85 * pct_left, 0.65, 1.75))
    return 1.0


def _innings_rpo(inn: dict[str, Any], fmt_balls: int, all_out_full: bool = True) -> tuple[int, float] | None:
    runs = 0
    legal_balls = 0
    wkts = 0
    for ov in inn.get("overs", []):
        for dl in ov.get("deliveries", []):
            runs += int((dl.get("runs") or {}).get("total", 0))
            ext = dl.get("extras") or {}
            if "wides" not in ext and "noballs" not in ext:
                legal_balls += 1
            wkts += len(dl.get("wickets") or [])
    if legal_balls <= 0:
        return None
    # Standard cricket NRR convention: if all out, treat denominator as full quota
    denom_balls = fmt_balls if (all_out_full and wkts >= 10) else legal_balls
    return runs, runs / (denom_balls / 6.0)


def load_matches(zip_name: str, comp_id: str) -> list[MatchRec]:
    zp = RAW_DIR / zip_name
    fmt_balls = 300 if comp_id == "odi" else (100 if comp_id == "w_hundred" else 120)
    rows: list[MatchRec] = []
    with zipfile.ZipFile(zp, "r") as zf:
        for fn in sorted(zf.namelist()):
            if not fn.endswith(".json"):
                continue
            d = json.load(zf.open(fn))
            info = d.get("info") or {}
            ts = info.get("teams") or []
            dates = info.get("dates") or []
            if len(ts) != 2 or not dates:
                continue
            out = info.get("outcome") or {}
            winner = out.get("winner")
            is_tie_elim = False
            if out.get("result") == "tie":
                if out.get("eliminator"):
                    winner = out.get("eliminator")
                    is_tie_elim = True
            if winner not in ts:
                continue

            # Canonical alphabetical ordering removes any implicit "batting first" or "home" bias
            t_a, t_b = sorted([str(ts[0]), str(ts[1])])
            winner_is_a = 1 if str(winner) == t_a else 0
            inns = d.get("innings") or []
            bat_first = str(inns[0].get("team", "")) if inns else ""
            bat_first_is_a = 1 if bat_first == t_a else 0
            is_dls = bool(out.get("method"))
            mov = _compute_mov(info, inns, fmt_balls)

            nrr_a: float | None = None
            runs_a: int | None = None
            runs_b: int | None = None
            if len(inns) >= 2 and not is_dls:
                r0 = _innings_rpo(inns[0], fmt_balls, all_out_full=True)
                r1 = _innings_rpo(inns[1], fmt_balls, all_out_full=(winner != inns[1].get("team")))
                if r0 is not None and r1 is not None:
                    if str(inns[0].get("team")) == t_a:
                        runs_a, rpo_a = r0
                        runs_b, rpo_b = r1
                    else:
                        runs_b, rpo_b = r0
                        runs_a, rpo_a = r1
                    nrr_a = float(np.clip(rpo_a - rpo_b, -5.0, 5.0))

            rows.append(MatchRec(
                match_id=Path(fn).stem,
                date_str=str(dates[0]),
                dt=_parse_dt(str(dates[0])),
                team_a=t_a,
                team_b=t_b,
                winner_is_a=winner_is_a,
                venue=str(info.get("venue") or "").strip(),
                is_top10_pair=(t_a in TOP10 and t_b in TOP10),
                is_dls=is_dls,
                is_tie_elim=is_tie_elim,
                mov_score=mov,
                nrr_a=nrr_a,
                bat_first_is_a=bat_first_is_a,
                runs_a=runs_a,
                runs_b=runs_b,
            ))
    rows.sort(key=lambda r: (r.date_str, r.match_id))
    return rows


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    x_c = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_c))


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def brier_score(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((y - p) ** 2))


def accuracy(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p >= 0.5).astype(int) == y))


def roc_auc(y: np.ndarray, p: np.ndarray) -> float:
    pos = y == 1
    neg = y == 0
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(p)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(p) + 1, dtype=float)
    # Handle ties with average rank
    _, inv, counts = np.unique(p, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        rank_sums = np.bincount(inv, weights=ranks)
        ranks = (rank_sums / counts)[inv]
    u = np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def ece_score(y: np.ndarray, p: np.ndarray, n_bins: int = 5) -> float:
    # Fold to confidence in [0.5, 1.0] for symmetry
    conf = np.where(p >= 0.5, p, 1.0 - p)
    hit = ((p >= 0.5).astype(int) == y).astype(float)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf >= lo) & (conf < hi if hi < 1.0 else conf <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / len(y)) * abs(float(np.mean(hit[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def bootstrap_logloss_pvalue(y: np.ndarray, p_new: np.ndarray, p_ref: np.ndarray, n_boot: int = 1500, seed: int = 42) -> float:
    """One-sided paired bootstrap p-value: P(ll(new) >= ll(ref))."""
    rng = np.random.default_rng(seed)
    pn = np.clip(p_new, 1e-6, 1.0 - 1e-6)
    pr = np.clip(p_ref, 1e-6, 1.0 - 1e-6)
    diff = -(y * np.log(pn) + (1.0 - y) * np.log(1.0 - pn)) + (y * np.log(pr) + (1.0 - y) * np.log(1.0 - pr))
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return float(np.mean(means >= 0.0))


def _fit_temp_scale(elo_diffs: np.ndarray, y: np.ndarray) -> float:
    """Fit positive logit slope `s` such that p = sigmoid(s * elo_diff)."""
    if len(y) < 30:
        return math.log(10.0) / 400.0
    s0 = math.log(10.0) / 400.0

    def obj(params: np.ndarray) -> float:
        s = float(params[0])
        p = np.clip(sigmoid(s * elo_diffs), 1e-6, 1.0 - 1e-6)
        # Weak ridge prior toward standard Elo scale prevents overfitting on small leagues
        reg = 2.0 * ((s - s0) / s0) ** 2
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)) + 0.01 * reg)

    res = minimize(obj, x0=np.array([s0]), bounds=[(s0 * 0.25, s0 * 2.5)], method="L-BFGS-B")
    return float(res.x[0])


def _fit_logreg_zero_intercept(X: np.ndarray, y: np.ndarray, l2: float = 1.0) -> np.ndarray:
    """Symmetric zero-intercept L2-regularized logistic regression (no team-A/B ordering bias)."""
    d = X.shape[1]
    if len(y) < 40:
        w = np.zeros(d)
        w[0] = 0.8
        return w

    def obj(w: np.ndarray) -> float:
        z = X @ w
        p = np.clip(sigmoid(z), 1e-6, 1.0 - 1e-6)
        ll = -np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
        return float(ll + 0.5 * l2 * np.sum(w ** 2) / len(y))

    res = minimize(obj, x0=np.zeros(d), method="BFGS")
    return res.x


def extract_causal_features(
    rows: list[MatchRec],
    elo_k: float = 24.0,
    idle_decay_half_life: float | None = 365.0 * 3,
    nrr_half_life: float = 240.0,
    form_half_life: float = 180.0,
) -> dict[str, np.ndarray]:
    """Compute strictly causal pre-match features for every match in `rows`."""
    n = len(rows)
    out = {
        "y": np.zeros(n, dtype=float),
        "elo24_diff": np.zeros(n, dtype=float),
        "elo_std_diff": np.zeros(n, dtype=float),
        "elo_mov_diff": np.zeros(n, dtype=float),
        "elo_dec_diff": np.zeros(n, dtype=float),
        "nrr_diff": np.zeros(n, dtype=float),
        "form_diff": np.zeros(n, dtype=float),
        "h2h_diff": np.zeros(n, dtype=float),
        "venue_aff_diff": np.zeros(n, dtype=float),
        "is_top10_pair": np.zeros(n, dtype=bool),
    }

    elo24: dict[str, float] = defaultdict(lambda: 1500.0)
    elo_std: dict[str, float] = defaultdict(lambda: 1500.0)
    elo_mov: dict[str, float] = defaultdict(lambda: 1500.0)
    elo_dec: dict[str, float] = defaultdict(lambda: 1500.0)
    last_dt: dict[str, datetime] = {}

    nrr_hist: dict[str, list[tuple[datetime, float]]] = defaultdict(list)
    win_hist: dict[str, list[tuple[datetime, float]]] = defaultdict(list)
    h2h_hist: dict[tuple[str, str], list[tuple[datetime, float]]] = defaultdict(list)
    ven_hist: dict[tuple[str, str], list[tuple[datetime, float]]] = defaultdict(list)

    def _decayed_elo(team: str, now_dt: datetime) -> float:
        r = elo_dec[team]
        if idle_decay_half_life is None or team not in last_dt:
            return r
        days = max(0, (now_dt - last_dt[team]).days)
        if days <= 0:
            return r
        factor = 0.5 ** (days / idle_decay_half_life)
        return 1500.0 + (r - 1500.0) * factor

    def _weighted_mean(hist: list[tuple[datetime, float]], now_dt: datetime, hl: float, prior_w: float, prior_v: float) -> float:
        sw = 0.0
        sv = 0.0
        for dt_h, val in hist[-40:]:
            days = max(0, (now_dt - dt_h).days)
            w = 0.5 ** (days / hl)
            sw += w
            sv += w * val
        return (sv + prior_w * prior_v) / (sw + prior_w)

    for i, r in enumerate(rows):
        a, b = r.team_a, r.team_b
        out["y"][i] = float(r.winner_is_a)
        out["is_top10_pair"][i] = r.is_top10_pair

        # Strictly pre-match snapshots
        out["elo24_diff"][i] = elo24[a] - elo24[b]
        out["elo_std_diff"][i] = elo_std[a] - elo_std[b]
        out["elo_mov_diff"][i] = elo_mov[a] - elo_mov[b]

        da = _decayed_elo(a, r.dt)
        db = _decayed_elo(b, r.dt)
        out["elo_dec_diff"][i] = da - db

        nrr_a = _weighted_mean(nrr_hist[a], r.dt, nrr_half_life, prior_w=6.0, prior_v=0.0)
        nrr_b = _weighted_mean(nrr_hist[b], r.dt, nrr_half_life, prior_w=6.0, prior_v=0.0)
        out["nrr_diff"][i] = nrr_a - nrr_b

        form_a = _weighted_mean(win_hist[a], r.dt, form_half_life, prior_w=6.0, prior_v=0.5)
        form_b = _weighted_mean(win_hist[b], r.dt, form_half_life, prior_w=6.0, prior_v=0.5)
        out["form_diff"][i] = form_a - form_b

        h2h_p = _weighted_mean(h2h_hist[(a, b)], r.dt, 540.0, prior_w=5.0, prior_v=0.5)
        out["h2h_diff"][i] = h2h_p - 0.5

        if r.venue:
            va = _weighted_mean(ven_hist[(a, r.venue)], r.dt, 730.0, prior_w=8.0, prior_v=form_a) - form_a
            vb = _weighted_mean(ven_hist[(b, r.venue)], r.dt, 730.0, prior_w=8.0, prior_v=form_b) - form_b
            out["venue_aff_diff"][i] = va - vb

        # ---- Update states AFTER recording prediction features ----
        ya = float(r.winner_is_a)

        # Elo24 (current repo baseline)
        pa24 = 1.0 / (1.0 + 10.0 ** ((elo24[b] - elo24[a]) / 400.0))
        elo24[a] += 24.0 * (ya - pa24)
        elo24[b] += 24.0 * ((1.0 - ya) - (1.0 - pa24))

        # Standard Elo with tunable K
        pa_s = 1.0 / (1.0 + 10.0 ** ((elo_std[b] - elo_std[a]) / 400.0))
        elo_std[a] += elo_k * (ya - pa_s)
        elo_std[b] += elo_k * ((1.0 - ya) - (1.0 - pa_s))

        # MOV-Elo
        pa_m = 1.0 / (1.0 + 10.0 ** ((elo_mov[b] - elo_mov[a]) / 400.0))
        k_eff = elo_k * r.mov_score
        elo_mov[a] += k_eff * (ya - pa_m)
        elo_mov[b] += k_eff * ((1.0 - ya) - (1.0 - pa_m))

        # Time-decayed MOV-Elo
        pa_d = 1.0 / (1.0 + 10.0 ** ((db - da) / 400.0))
        elo_dec[a] = da + k_eff * (ya - pa_d)
        elo_dec[b] = db + k_eff * ((1.0 - ya) - (1.0 - pa_d))
        last_dt[a] = r.dt
        last_dt[b] = r.dt

        if r.nrr_a is not None:
            nrr_hist[a].append((r.dt, r.nrr_a))
            nrr_hist[b].append((r.dt, -r.nrr_a))
        win_hist[a].append((r.dt, ya))
        win_hist[b].append((r.dt, 1.0 - ya))
        h2h_hist[(a, b)].append((r.dt, ya))
        if r.venue:
            ven_hist[(a, r.venue)].append((r.dt, ya))
            ven_hist[(b, r.venue)].append((r.dt, 1.0 - ya))

    return out


def eval_competition(comp_id: str, zip_name: str, is_intl: bool) -> dict[str, Any]:
    rows = load_matches(zip_name, comp_id)
    feats_all = extract_causal_features(rows, elo_k=32.0, idle_decay_half_life=365.0 * 2.5)

    # For international, evaluate strictly on Top-10 vs Top-10 pairs
    if is_intl:
        eval_mask = feats_all["is_top10_pair"]
        rows_eval = [r for r, m in zip(rows, eval_mask) if m]
        # Also compare training Elo on Top-10 only vs ALL international matches
        feats_t10 = extract_causal_features(rows_eval, elo_k=32.0, idle_decay_half_life=365.0 * 2.5)
        eval_idx = np.where(eval_mask)[0]
        feats = {k: v[eval_idx] for k, v in feats_all.items()}
        feats["elo_t10_diff"] = feats_t10["elo_dec_diff"]
    else:
        feats = feats_all
        rows_eval = rows

    n = len(rows_eval)
    y = feats["y"]
    # Holdout: last ~40% of matches (min burn-in of 25-40% or 20 matches)
    if n < 60:
        burn = max(12, n // 3)
    else:
        burn = max(40, int(n * 0.40))
    test_slice = np.arange(burn, n)
    y_test = y[test_slice]

    # Candidate predictions on test_slice (strictly causal)
    s_elo_base = math.log(10.0) / 400.0
    preds: dict[str, np.ndarray] = {}
    preds["coin_flip"] = np.full(len(test_slice), 0.5)
    preds["elo24_raw"] = sigmoid(s_elo_base * feats["elo24_diff"][test_slice])
    preds["elo32_raw"] = sigmoid(s_elo_base * feats["elo_std_diff"][test_slice])
    preds["mov_elo_raw"] = sigmoid(s_elo_base * feats["elo_mov_diff"][test_slice])
    preds["mov_elo_dec_raw"] = sigmoid(s_elo_base * feats["elo_dec_diff"][test_slice])
    if is_intl:
        preds["mov_elo_t10only_raw"] = sigmoid(s_elo_base * feats["elo_t10_diff"][test_slice])

    # Walk-forward calibrated (expanding-window refit every 25 matches)
    p_mov_cal = np.zeros(len(test_slice))
    p_elo24_cal = np.zeros(len(test_slice))
    p_nrr_only = np.zeros(len(test_slice))
    p_form_only = np.zeros(len(test_slice))
    p_ens_elo_nrr = np.zeros(len(test_slice))
    p_ens_full = np.zeros(len(test_slice))

    step = 20
    for start in range(0, len(test_slice), step):
        end = min(start + step, len(test_slice))
        cutoff = burn + start
        tr = np.arange(max(10, 0), cutoff)
        te = test_slice[start:end]

        s24 = _fit_temp_scale(feats["elo24_diff"][tr], y[tr])
        p_elo24_cal[start:end] = sigmoid(s24 * feats["elo24_diff"][te])

        sm = _fit_temp_scale(feats["elo_dec_diff"][tr], y[tr])
        p_mov_cal[start:end] = sigmoid(sm * feats["elo_dec_diff"][te])

        # Feature scaling strictly on train slice
        def _std_pair(col: str) -> tuple[np.ndarray, np.ndarray]:
            sc = max(float(np.std(feats[col][tr])), 1e-4)
            return feats[col][tr] / sc, feats[col][te] / sc

        x_elo_tr, x_elo_te = _std_pair("elo_dec_diff")
        x_nrr_tr, x_nrr_te = _std_pair("nrr_diff")
        x_frm_tr, x_frm_te = _std_pair("form_diff")
        x_h2h_tr, x_h2h_te = _std_pair("h2h_diff")
        x_ven_tr, x_ven_te = _std_pair("venue_aff_diff")

        w_nrr = _fit_logreg_zero_intercept(x_nrr_tr[:, None], y[tr], l2=2.0)
        p_nrr_only[start:end] = sigmoid(x_nrr_te[:, None] @ w_nrr)

        w_frm = _fit_logreg_zero_intercept(x_frm_tr[:, None], y[tr], l2=2.0)
        p_form_only[start:end] = sigmoid(x_frm_te[:, None] @ w_frm)

        X_en_tr = np.column_stack([x_elo_tr, x_nrr_tr])
        X_en_te = np.column_stack([x_elo_te, x_nrr_te])
        w_en = _fit_logreg_zero_intercept(X_en_tr, y[tr], l2=5.0)
        p_ens_elo_nrr[start:end] = sigmoid(X_en_te @ w_en)

        X_f_tr = np.column_stack([x_elo_tr, x_nrr_tr, x_frm_tr, x_h2h_tr, x_ven_tr])
        X_f_te = np.column_stack([x_elo_te, x_nrr_te, x_frm_te, x_h2h_te, x_ven_te])
        w_f = _fit_logreg_zero_intercept(X_f_tr, y[tr], l2=10.0)
        p_ens_full[start:end] = sigmoid(X_f_te @ w_f)

    preds["elo24_cal"] = p_elo24_cal
    preds["mov_elo_dec_cal"] = p_mov_cal
    preds["nrr_only"] = p_nrr_only
    preds["form_only"] = p_form_only
    preds["ens_elo_nrr"] = p_ens_elo_nrr
    preds["ens_full"] = p_ens_full

    metrics: dict[str, dict[str, float]] = {}
    for mname, p in preds.items():
        metrics[mname] = {
            "log_loss": round(log_loss(y_test, p), 4),
            "brier": round(brier_score(y_test, p), 4),
            "acc": round(100.0 * accuracy(y_test, p), 1),
            "auc": round(roc_auc(y_test, p), 4),
            "ece": round(ece_score(y_test, p), 4),
        }

    p_best_name = min(
        [k for k in metrics if k != "coin_flip"],
        key=lambda k: metrics[k]["log_loss"],
    )
    pval_vs_coin = bootstrap_logloss_pvalue(y_test, preds[p_best_name], preds["coin_flip"])
    pval_vs_elo24 = bootstrap_logloss_pvalue(y_test, preds[p_best_name], preds["elo24_raw"])

    return {
        "comp_id": comp_id,
        "total_eval_n": int(n),
        "test_n": int(len(test_slice)),
        "test_date_from": rows_eval[burn].date_str,
        "test_date_to": rows_eval[-1].date_str,
        "best_model": p_best_name,
        "p_vs_coin": round(pval_vs_coin, 4),
        "p_vs_elo24": round(pval_vs_elo24, 4),
        "metrics": metrics,
    }


def main() -> None:
    results = {}
    print(f"{'COMP':14s} {'TEST_N':>6s} {'MODEL':20s} {'LOGLOSS':>8s} {'BRIER':>7s} {'ACC%':>6s} {'AUC':>6s} {'ECE':>6s}")
    print("-" * 82)
    for comp_id, zip_name, is_intl in COMPS:
        res = eval_competition(comp_id, zip_name, is_intl)
        results[comp_id] = res
        print(f"\n=== {comp_id} (test n={res['test_n']}, {res['test_date_from']}..{res['test_date_to']}) "
              f"| best={res['best_model']} (p_vs_coin={res['p_vs_coin']}, p_vs_elo24={res['p_vs_elo24']}) ===")
        for mname, m in sorted(res["metrics"].items(), key=lambda kv: kv[1]["log_loss"]):
            mark = " *" if mname == res["best_model"] else ""
            print(f"{comp_id:14s} {res['test_n']:6d} {mname:20s} {m['log_loss']:8.4f} {m['brier']:7.4f} "
                  f"{m['acc']:6.1f} {m['auc']:6.4f} {m['ece']:6.4f}{mark}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()
