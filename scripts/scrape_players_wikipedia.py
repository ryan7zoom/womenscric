"""Scrape batting_hand, bowling_style, and primary_role for active Top-10 Women's
cricketers using the free Wikipedia API (no API key, no anti-bot bypass).

Preserves all existing manual tags in `data/seeds/players_meta.csv`.
"""

from __future__ import annotations

import csv
import json
import re
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import requests

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from wcm.config import load_config  # noqa: E402
from wcm.features.team_scope import TeamScopeConfig  # noqa: E402

WIKI_API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "womenscric-metadata-enricher/1.0 (https://github.com/ryan7zoom/womenscric)"}


def _collect_active_players(raw_dir: Path, top_teams: set[str], since: str = "2023-01-01") -> dict[str, str]:
    """Return mapping: Cricsheet short player name -> most frequent country."""
    country_counts: dict[str, Counter[str]] = {}
    for fname in ("w_t20i.zip", "w_odi.zip"):
        zpath = raw_dir / fname
        if not zpath.exists():
            continue
        with zipfile.ZipFile(zpath, "r") as zf:
            for n in zf.namelist():
                if not n.endswith(".json"):
                    continue
                d = json.load(zf.open(n))
                info = d.get("info") or {}
                mdate = str((info.get("dates") or [""])[0])
                if mdate < since:
                    continue
                teams = info.get("teams") or []
                if len(teams) != 2 or not all(t in top_teams for t in teams):
                    continue
                reg = ((info.get("registry") or {}).get("people")) or {}
                for team, plist in (info.get("players") or {}).items():
                    for p in plist:
                        pid = str(reg.get(p) or "")
                        key = f"{p}||{pid}"
                        country_counts.setdefault(key, Counter())[team] += 1
    return {k: c.most_common(1)[0][0] for k, c in country_counts.items()}


def _load_people_csv(path: Path) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    if not path.exists():
        return out
    with open(path, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            pid = (row.get("identifier") or "").strip()
            if pid:
                out[pid] = row
    return out


def _normalize_hand(raw: str) -> str:
    s = raw.lower()
    if "left" in s:
        return "LHB"
    if "right" in s:
        return "RHB"
    return ""


def _normalize_bowling_style(raw: str) -> str:
    s = raw.lower()
    if not s or s in ("—", "-", "n/a", "none", "does not bowl"):
        return "none"
    is_left = "left" in s
    if "leg" in s and ("break" in s or "spin" in s):
        return "LB" if not is_left else "LWS"
    if "off" in s and ("break" in s or "spin" in s):
        return "OB" if not is_left else "SLA"
    if "orthodox" in s or "slow left-arm" in s or "sla" in s:
        return "SLA"
    if "chinaman" in s or "wrist" in s:
        return "LWS" if is_left else "LB"
    if "fast-medium" in s or "medium-fast" in s:
        return "LMF" if is_left else "RMF"
    if "fast" in s:
        return "LF" if is_left else "RF"
    if "medium" in s:
        return "LM" if is_left else "RM"
    if "spin" in s:
        return "LS" if is_left else "RS"
    return ""


def _normalize_role(raw: str, bowl_style: str) -> str:
    s = raw.lower()
    if "wicket-keeper" in s or "wicketkeeper" in s or "wk" in s:
        return "WK_BAT"
    if "all-rounder" in s or "allrounder" in s:
        return "ALL"
    if "bowler" in s:
        return "BOWL"
    if "batter" in s or "batsman" in s or "batswoman" in s:
        return "BAT"
    return "ALL" if (bowl_style and bowl_style != "none") else "BAT"


def _parse_infobox(wikitext: str) -> tuple[str, str, str]:
    """Extract (batting_hand, bowling_style, primary_role) from Wikipedia cricketer infobox."""
    def _field(name: str) -> str:
        m = re.search(rf"^\s*\|\s*{name}\s*=\s*(.+)$", wikitext, flags=re.IGNORECASE | re.MULTILINE)
        if not m:
            return ""
        val = m.group(1)
        val = re.sub(r"\{\{[^}]*\}\}", " ", val)
        val = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", val)
        val = re.sub(r"<[^>]+>", " ", val)
        return val.replace("'''", "").replace("''", "").strip()

    bat_raw = _field("batting")
    bowl_raw = _field("bowling")
    role_raw = _field("role")
    hand = _normalize_hand(bat_raw)
    bstyle = _normalize_bowling_style(bowl_raw)
    role = _normalize_role(role_raw, bstyle)
    return hand, bstyle, role


def _search_wiki_title(full_name: str, country: str, session: requests.Session) -> str | None:
    parts = [p for p in full_name.replace(".", " ").split() if p]
    if not parts:
        return None
    fn_last = parts[-1].lower()
    first_init = parts[0][0].lower()
    # If name is abbreviated (e.g., "EL Lamb"), search by last name + country + women cricketer
    is_abbrev = len(parts) >= 2 and len(parts[0]) <= 3 and parts[0].isupper()
    query = f"{parts[-1]} {country} women cricketer" if is_abbrev else f"{full_name} {country} cricketer"
    try:
        r = session.get(
            WIKI_API,
            params={"action": "query", "list": "search", "srsearch": query, "srlimit": 5, "format": "json"},
            timeout=15,
        )
        r.raise_for_status()
        hits = ((r.json().get("query") or {}).get("search")) or []
        if not hits:
            return None
        for h in hits:
            title = str(h.get("title") or "")
            snippet = str(h.get("snippet") or "").lower()
            t_parts = title.lower().split()
            if fn_last in title.lower() and t_parts and t_parts[0].startswith(first_init):
                if "cricket" in snippet or "cricketer" in title.lower() or "women" in snippet or "international" in snippet:
                    return title
        return None
    except Exception:
        return None


def _fetch_wikitexts(titles: list[str], session: requests.Session) -> dict[str, str]:
    out: dict[str, str] = {}
    for i in range(0, len(titles), 20):
        batch = titles[i : i + 20]
        try:
            r = session.get(
                WIKI_API,
                params={
                    "action": "query",
                    "prop": "revisions",
                    "rvprop": "content",
                    "rvslots": "main",
                    "titles": "|".join(batch),
                    "redirects": 1,
                    "format": "json",
                },
                timeout=20,
            )
            r.raise_for_status()
            data = r.json()
            pages = (data.get("query") or {}).get("pages") or {}
            # Handle redirects map
            redir_map = {x["to"]: x["from"] for x in ((data.get("query") or {}).get("redirects") or [])}
            for _pid, pinfo in pages.items():
                title = str(pinfo.get("title") or "")
                revs = pinfo.get("revisions") or []
                if not revs:
                    continue
                content = str(((revs[0].get("slots") or {}).get("main") or {}).get("*") or "")
                if "infobox cricketer" not in content.lower():
                    continue
                out[title] = content
                if title in redir_map:
                    out[redir_map[title]] = content
        except Exception:
            continue
        time.sleep(0.15)
    return out


def main() -> None:
    cfg = load_config()
    scope = TeamScopeConfig.from_config(cfg)
    raw_dir = cfg.resolve_path("raw_dir")
    meta_path = cfg.resolve_path("players_meta_csv")
    people = _load_people_csv(cfg.resolve_path("cache_dir") / "permanent" / "people.csv")

    # Load existing CSV rows (preserve manual tags)
    existing: dict[str, dict[str, str]] = {}
    comments: list[str] = []
    if meta_path.exists():
        for line in meta_path.read_text(encoding="utf-8").splitlines():
            if line.lstrip().startswith("#"):
                comments.append(line)
        data_lines = [ln for ln in meta_path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        if data_lines:
            for row in csv.DictReader(data_lines):
                pid = (row.get("player_id") or "").strip()
                if pid:
                    existing[pid] = dict(row)

    active = _collect_active_players(raw_dir, set(scope.top_teams), since="2023-01-01")
    print(f"Found {len(active)} active top-10 international player entries (2023+).")

    # Build queue of players missing hand or bowling_style
    to_fetch: list[tuple[str, str, str, str, str]] = []  # (pid, key_cricinfo, short_name, full_name, country)
    seen_pid: set[str] = set()
    for kp, country in sorted(active.items()):
        short_name, pid = kp.split("||", 1)
        if not pid or pid in seen_pid:
            continue
        seen_pid.add(pid)
        cur = existing.get(pid, {})
        if (cur.get("batting_hand") or "").strip() and (cur.get("bowling_style") or "").strip():
            continue
        pinfo = people.get(pid, {})
        full_name = (cur.get("full_name") or pinfo.get("unique_name") or pinfo.get("name") or short_name).strip()
        # Strip trailing "(...)" disambiguator if present
        key_ci = (cur.get("key_cricinfo") or pinfo.get("key_cricinfo") or "").strip()
        to_fetch.append((pid, key_ci, short_name, full_name, country))

    print(f"Need Wikipedia metadata for {len(to_fetch)} players (already tagged: {len(seen_pid) - len(to_fetch)}).")

    sess = requests.Session()
    sess.headers.update(HEADERS)

    # First try exact full_name titles directly (very fast batch!)
    exact_titles = [fn for _, _, _, fn, _ in to_fetch]
    wt_map = _fetch_wikitexts(exact_titles, sess)
    print(f"Exact-title batch matched {len(wt_map)} cricketer infoboxes.")

    # Search only the misses
    misses = [row for row in to_fetch if row[3] not in wt_map]
    search_titles: dict[str, str] = {}
    for idx, (pid, _kci, _sn, fn, country) in enumerate(misses):
        t = _search_wiki_title(fn, country, sess)
        if t:
            search_titles[pid] = t
        if (idx + 1) % 25 == 0:
            print(f"  Searched {idx + 1}/{len(misses)} misses (found {len(search_titles)})...")
        time.sleep(0.08)

    if search_titles:
        wt_search = _fetch_wikitexts(sorted(set(search_titles.values())), sess)
        for pid, t in search_titles.items():
            if t in wt_search:
                for row in misses:
                    if row[0] == pid:
                        wt_map[row[3]] = wt_search[t]

    enriched = 0
    for pid, key_ci, short_name, full_name, country in to_fetch:
        wt = wt_map.get(full_name, "")
        hand, bstyle, role = _parse_infobox(wt) if wt else ("", "", "")
        cur = existing.get(pid, {
            "player_id": pid,
            "key_cricinfo": key_ci,
            "player_name": short_name,
            "full_name": full_name,
            "country": country,
            "batting_hand": "",
            "bowling_style": "",
            "primary_role": "",
        })
        if not cur.get("key_cricinfo"):
            cur["key_cricinfo"] = key_ci
        if not cur.get("player_name"):
            cur["player_name"] = short_name
        if not cur.get("full_name"):
            cur["full_name"] = full_name
        if not cur.get("country"):
            cur["country"] = country
        if hand and not (cur.get("batting_hand") or "").strip():
            cur["batting_hand"] = hand
        if bstyle and not (cur.get("bowling_style") or "").strip():
            cur["bowling_style"] = bstyle
        if role and not (cur.get("primary_role") or "").strip():
            cur["primary_role"] = role
        if hand or bstyle:
            enriched += 1
        existing[pid] = cur

    fieldnames = ["player_id", "key_cricinfo", "player_name", "full_name", "country", "batting_hand", "bowling_style", "primary_role"]
    with open(meta_path, "w", encoding="utf-8", newline="") as fh:
        fh.write(",".join(fieldnames) + "\n")
        for c in comments:
            fh.write(c + "\n")
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        for pid in sorted(existing.keys()):
            writer.writerow({k: existing[pid].get(k, "") for k in fieldnames})

    total_tagged = sum(1 for r in existing.values() if (r.get("batting_hand") or "").strip() or (r.get("bowling_style") or "").strip())
    print(f"DONE: enriched {enriched}/{len(to_fetch)} missing players. Total rows={len(existing)}, tagged={total_tagged}.")


if __name__ == "__main__":
    main()
