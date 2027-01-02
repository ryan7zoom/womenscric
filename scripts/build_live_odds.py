"""Fetch & normalize OddsPortal live cricket odds into `docs/men/live_odds.json` and `docs/live_odds.json`.

Uses the existing `scripts/fetch_oddsportal_cricket.py` scraper without modifying it.
Maps OddsPortal tournament & mascot team names cleanly onto our predictor's `comp_id`
and canonical team names so the HTML apps can display today's/tomorrow's odds and
compute instant model edge on every match.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
FETCH_SCRIPT = ROOT_DIR / "scripts" / "fetch_oddsportal_cricket.py"
ODDS_DIR = ROOT_DIR / "data" / "oddsportal"
MEN_OUT = ROOT_DIR / "docs" / "men" / "live_odds.json"
WOMEN_OUT = ROOT_DIR / "docs" / "live_odds.json"

TEAM_NAME_MAP: dict[str, str] = {
    # New Zealand Super Smash (Men's & Women's mascots -> Cricsheet canonical names)
    "Central Stags": "Central Districts",
    "Central Hinds W": "Central Districts",
    "Canterbury Kings": "Canterbury",
    "Canterbury Magicians W": "Canterbury",
    "Northern Brave": "Northern Districts",
    "Northern Brave W": "Northern Districts",
    "Auckland Aces": "Auckland",
    "Auckland Hearts W": "Auckland",
    "Wellington Firebirds": "Wellington",
    "Wellington Blaze W": "Wellington",
    "Otago Volts": "Otago",
    "Otago Sparks W": "Otago",
    # Franchise aliases
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Kings XI Punjab": "Punjab Kings",
    "Delhi Daredevils": "Delhi Capitals",
    "Oval Invincibles": "MI London",
    "Oval Invincibles W": "MI London",
}


def _norm_team(raw: str) -> str:
    t = raw.strip()
    if t in TEAM_NAME_MAP:
        return TEAM_NAME_MAP[t]
    if t.endswith(" W"):
        stripped = t[:-2].strip()
        return TEAM_NAME_MAP.get(stripped, stripped)
    return t


def _map_comp_id(tournament: str, is_womens: bool) -> str | None:
    tl = (tournament or "").lower()
    if is_womens:
        if "big bash" in tl or "wbbl" in tl:
            return "wbbl"
        if "super smash" in tl:
            return "w_super_smash"
        if "premier league" in tl and "caribbean" in tl:
            return "wcpl"
        if "premier league" in tl or "wpl" in tl:
            return "wpl"
        if "hundred" in tl:
            return "w_hundred"
        if "t20 blast" in tl or "blast" in tl:
            return "w_t20_blast"
        if "one day international" in tl or "odi" in tl:
            return "odi"
        if "t20" in tl and "international" in tl:
            return "t20i"
        return None
    else:
        if "big bash" in tl or "bbl" in tl:
            return "m_bbl"
        if "indian premier" in tl or "ipl" in tl:
            return "m_ipl"
        if "sa20" in tl:
            return "m_sa20"
        if "super smash" in tl:
            return "m_super_smash"
        if "hundred" in tl:
            return "m_hundred"
        if "pakistan super" in tl or "psl" in tl:
            return "m_psl"
        if "caribbean premier" in tl or "cpl" in tl:
            return "m_cpl"
        if "ilt20" in tl or "international league t20" in tl:
            return "m_ilt20"
        if "one day international" in tl or "odi" in tl:
            return "m_odi"
        if "t20" in tl and "international" in tl:
            return "m_t20i"
        return None


def _normalize_match(m: dict[str, Any], known_teams: dict[str, set[str]]) -> dict[str, Any]:
    is_womens = bool(m.get("is_womens"))
    comp_id = _map_comp_id(str(m.get("tournament", "")), is_womens)
    home_raw = str(m.get("home_team", ""))
    away_raw = str(m.get("away_team", ""))
    home_norm = _norm_team(home_raw)
    away_norm = _norm_team(away_raw)

    matched = False
    if comp_id and comp_id in known_teams:
        kt = known_teams[comp_id]
        if home_norm in kt and away_norm in kt:
            matched = True

    odds_obj: dict[str, Any] | None = None
    markets = m.get("markets") or []
    if m.get("has_odds") and markets and len(markets[0].get("outcomes", [])) == 2:
        ho, ao = markets[0]["outcomes"]
        odds_obj = {
            "home_best": ho.get("best_odds"),
            "away_best": ao.get("best_odds"),
            "home_avg": ho.get("average_odds"),
            "away_avg": ao.get("average_odds"),
            "home_book": ho.get("best_bookmaker") or "",
            "away_book": ao.get("best_bookmaker") or "",
            "home_open": ho.get("opening_best_odds"),
            "away_open": ao.get("opening_best_odds"),
            "home_move": ho.get("movement") or "",
            "away_move": ao.get("movement") or "",
            "books": markets[0].get("bookmaker_count") or 0,
        }

    status_tag = "scheduled"
    if m.get("is_live"):
        status_tag = "live"
    elif m.get("is_finished"):
        status_tag = "finished"
    elif m.get("is_abandoned"):
        status_tag = "abandoned"

    return {
        "event_key": m.get("event_key"),
        "url": m.get("url"),
        "start_time_utc": m.get("start_time_utc"),
        "tournament": m.get("tournament"),
        "country": m.get("country"),
        "status": status_tag,
        "result": m.get("result") or "",
        "is_womens": is_womens,
        "comp_id": comp_id,
        "home_raw": home_raw,
        "away_raw": away_raw,
        "home_team": home_norm,
        "away_team": away_norm,
        "matched": matched,
        "odds": odds_obj,
    }


def _load_known_teams(data_json_path: Path) -> dict[str, set[str]]:
    if not data_json_path.exists():
        return {}
    payload = json.loads(data_json_path.read_text(encoding="utf-8"))
    return {cid: set(c.get("teams", [])) for cid, c in payload.get("competitions", {}).items()}


def _run_fetch(day_arg: str, out_path: Path) -> dict[str, Any]:
    cmd = [sys.executable, str(FETCH_SCRIPT), "--date", day_arg, "--out", str(out_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"OddsPortal fetch ({day_arg}) failed: {proc.stderr.strip() or proc.stdout.strip()}")
    return json.loads(out_path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build live OddsPortal JSON payloads for GitHub Pages.")
    parser.add_argument("--from-cache", action="store_true", help="Reuse cached data/oddsportal/*.json instead of fetching live.")
    args = parser.parse_args()

    ODDS_DIR.mkdir(parents=True, exist_ok=True)
    today_path = ODDS_DIR / "cricket_odds_latest.json"
    tomorrow_path = ODDS_DIR / "cricket_odds_tomorrow.json"

    if args.from_cache:
        raw_payloads = [json.loads(p.read_text(encoding="utf-8")) for p in (today_path, tomorrow_path) if p.exists()]
    else:
        raw_payloads = [
            _run_fetch("today", today_path),
            _run_fetch("tomorrow", tomorrow_path),
        ]

    men_known = _load_known_teams(ROOT_DIR / "docs" / "men" / "data.json")
    women_known = _load_known_teams(ROOT_DIR / "docs" / "data.json")

    seen: set[str] = set()
    men_matches: list[dict[str, Any]] = []
    women_matches: list[dict[str, Any]] = []
    scraped_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    for pl in raw_payloads:
        for m in pl.get("matches", []):
            ek = str(m.get("event_key") or "")
            if ek and ek in seen:
                continue
            if ek:
                seen.add(ek)
            if m.get("is_womens"):
                women_matches.append(_normalize_match(m, women_known))
            else:
                men_matches.append(_normalize_match(m, men_known))

    # Sort: scheduled first, then live, then finished/abandoned; within each by start_time_utc
    order_rank = {"scheduled": 0, "live": 1, "finished": 2, "abandoned": 3}
    for arr in (men_matches, women_matches):
        arr.sort(key=lambda x: (0 if x["matched"] else 1, order_rank.get(x["status"], 9), x["start_time_utc"] or ""))

    MEN_OUT.parent.mkdir(parents=True, exist_ok=True)
    MEN_OUT.write_text(
        json.dumps({"scraped_at_utc": scraped_at, "source": "OddsPortal", "matches": men_matches}, separators=(",", ":")),
        encoding="utf-8",
    )
    WOMEN_OUT.parent.mkdir(parents=True, exist_ok=True)
    WOMEN_OUT.write_text(
        json.dumps({"scraped_at_utc": scraped_at, "source": "OddsPortal", "matches": women_matches}, separators=(",", ":")),
        encoding="utf-8",
    )
    print(
        f"Wrote {MEN_OUT} ({len(men_matches)} matches, {sum(1 for m in men_matches if m['matched'])} matched) "
        f"and {WOMEN_OUT} ({len(women_matches)} matches, {sum(1 for m in women_matches if m['matched'])} matched)"
    )


if __name__ == "__main__":
    main()
