"""Configuration, team aliases, venue canonicalization, and home maps for Men's Cricket."""

from __future__ import annotations

TOP12_MEN_TEAMS: frozenset[str] = frozenset({
    "Australia", "England", "India", "New Zealand", "South Africa",
    "West Indies", "Sri Lanka", "Pakistan", "Bangladesh", "Afghanistan",
    "Ireland", "Zimbabwe",
})

# Continuity aliases for rebranded franchise teams
TEAM_ALIASES: dict[str, str] = {
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Kings XI Punjab": "Punjab Kings",
    "Delhi Daredevils": "Delhi Capitals",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
    "Oval Invincibles": "MI London",
    "Northern Superchargers": "Sunrisers Leeds",
    "Manchester Originals": "Manchester Super Giants",
}

# Venue rename canonicalization (merges split sample histories)
VENUE_CANON: dict[str, str] = {
    # BBL
    "Etihad Stadium, Melbourne": "Marvel Stadium, Melbourne",
    "Docklands Stadium, Melbourne": "Marvel Stadium, Melbourne",
    "Sydney Showground Stadium": "ENGIE Stadium, Sydney",
    # IPL
    "Feroz Shah Kotla": "Arun Jaitley Stadium, Delhi",
    "Feroz Shah Kotla, Delhi": "Arun Jaitley Stadium, Delhi",
    "M Chinnaswamy Stadium": "M.Chinnaswamy Stadium, Bengaluru",
    "M Chinnaswamy Stadium, Bengaluru": "M.Chinnaswamy Stadium, Bengaluru",
    "M.Chinnaswamy Stadium": "M.Chinnaswamy Stadium, Bengaluru",
    "MA Chidambaram Stadium, Chepauk": "MA Chidambaram Stadium, Chepauk, Chennai",
    "MA Chidambaram Stadium": "MA Chidambaram Stadium, Chepauk, Chennai",
    "Wankhede Stadium": "Wankhede Stadium, Mumbai",
    "Eden Gardens": "Eden Gardens, Kolkata",
    "Sardar Patel Stadium, Motera": "Narendra Modi Stadium, Ahmedabad",
    "Punjab Cricket Association Stadium, Mohali": "Punjab Cricket Association IS Bindra Stadium, Mohali",
}

# All 13 men's T20 Cricsheet feeds pooled for cross-league time-decayed player ratings
ALL_T20_FEEDS: list[tuple[str, str, float]] = [
    ("m_t20i", "m_t20i.zip", 1.00),
    ("m_ipl", "m_ipl.zip", 1.00),
    ("m_bbl", "m_bbl.zip", 0.92),
    ("m_sa20", "m_sa20.zip", 0.92),
    ("m_hundred", "m_hundred.zip", 0.90),
    ("m_psl", "m_psl.zip", 0.88),
    ("m_mlc", "m_mlc.zip", 0.88),
    ("m_cpl", "m_cpl.zip", 0.85),
    ("m_ilt20", "m_ilt20.zip", 0.85),
    ("m_t20_blast", "m_t20_blast.zip", 0.78),
    ("m_bpl", "m_bpl.zip", 0.78),
    ("m_lpl", "m_lpl.zip", 0.78),
    ("m_super_smash", "m_super_smash.zip", 0.75),
]

# Competitions exported to docs/men/data.json (BBL first — live right now!)
EXPORT_ORDER: list[str] = [
    "m_bbl",
    "m_t20i",
    "m_odi",
    "m_ipl",
    "m_sa20",
    "m_super_smash",
    "m_hundred",
    "m_psl",
    "m_cpl",
    "m_ilt20",
]

COMP_META: dict[str, dict[str, object]] = {
    "m_bbl": {
        "label": "BBL (AUS)",
        "full_label": "Big Bash League (AUS)",
        "category": "league",
        "scale": 1.0,
        "note": "Live season — MOV-Elo (240d decay) + +40 Home Ground bonus beats Elo-24 in 7/9 seasons (p<0.01).",
    },
    "m_t20i": {
        "label": "T20I (Top 12)",
        "full_label": "Men's T20 Internationals",
        "category": "international",
        "scale": 1.0,
        "note": "Top-12 men's international teams — MOV-Elo + Glicko-1 + 15% ODI form + +15 home bonus.",
    },
    "m_odi": {
        "label": "ODI (Top 12)",
        "full_label": "Men's One-Day Internationals",
        "category": "international",
        "scale": 1.0,
        "note": "50-over internationals (Top 12) — MOV-Elo + Glicko-1 + 15% T20I form + +35 home bonus.",
    },
    "m_ipl": {
        "label": "IPL (IND)",
        "full_label": "Indian Premier League (IND)",
        "category": "league",
        "scale": 1.0,
        "note": "1,200+ matches pooled with 240d decay, IPL home venues, and 13-league player ratings.",
    },
    "m_sa20": {
        "label": "SA20 (RSA)",
        "full_label": "SA20 (South Africa)",
        "category": "league",
        "scale": 1.0,
        "note": "South African franchise T20 — fast-decay MOV-Elo + 13-league time-decayed player XI.",
    },
    "m_super_smash": {
        "label": "Super Smash (NZ)",
        "full_label": "Men's Super Smash (NZ)",
        "category": "league",
        "scale": 1.0,
        "note": "Stable NZ domestic cores — 20% off-season reset + NRR + cross-league XI.",
    },
    "m_hundred": {
        "label": "The Hundred (ENG)",
        "full_label": "The Hundred (Men, 100 balls)",
        "category": "league",
        "scale": 100.0 / 120.0,
        "note": "100-ball format — predictions displayed in native 100-ball runs.",
    },
    "m_psl": {
        "label": "PSL (PAK)",
        "full_label": "Pakistan Super League (PAK)",
        "category": "league",
        "scale": 1.0,
        "note": "Pakistani franchise T20 — fast-decay MOV-Elo + NRR + cross-league player XI.",
    },
    "m_cpl": {
        "label": "CPL (WI)",
        "full_label": "Caribbean Premier League (WI)",
        "category": "league",
        "scale": 1.0,
        "note": "Caribbean franchise T20 — fast-decay MOV-Elo + NRR + cross-league player XI.",
    },
    "m_ilt20": {
        "label": "ILT20 (UAE)",
        "full_label": "International League T20 (UAE)",
        "category": "league",
        "scale": 1.0,
        "note": "UAE franchise T20 — heavy international overlap powered by 13-league player ratings.",
    },
}

# Unambiguous BBL home venue keyword -> home franchise
BBL_HOME_MAP: tuple[tuple[str, str], ...] = (
    ("adelaide oval", "Adelaide Strikers"),
    ("bellerive oval", "Hobart Hurricanes"),
    ("ninja stadium", "Hobart Hurricanes"),
    ("launceston", "Hobart Hurricanes"),
    ("sydney cricket ground", "Sydney Sixers"),
    ("coffs harbour", "Sydney Sixers"),
    ("engie stadium", "Sydney Thunder"),
    ("sydney showground", "Sydney Thunder"),
    ("manuka oval", "Sydney Thunder"),
    ("brisbane cricket ground", "Brisbane Heat"),
    ("gabba", "Brisbane Heat"),
    ("carrara", "Brisbane Heat"),
    ("perth stadium", "Perth Scorchers"),
    ("optus stadium", "Perth Scorchers"),
    ("waca", "Perth Scorchers"),
    ("marvel stadium", "Melbourne Renegades"),
    ("etihad stadium", "Melbourne Renegades"),
    ("docklands", "Melbourne Renegades"),
    ("geelong", "Melbourne Renegades"),
    ("gmhba", "Melbourne Renegades"),
    ("melbourne cricket ground", "Melbourne Stars"),
)

# Unambiguous IPL home venue keyword -> home franchise
IPL_HOME_MAP: tuple[tuple[str, str], ...] = (
    ("wankhede", "Mumbai Indians"),
    ("chinnaswamy", "Royal Challengers Bengaluru"),
    ("chidambaram", "Chennai Super Kings"),
    ("chepauk", "Chennai Super Kings"),
    ("eden gardens", "Kolkata Knight Riders"),
    ("narendra modi", "Gujarat Titans"),
    ("motera", "Gujarat Titans"),
    ("arun jaitley", "Delhi Capitals"),
    ("feroz shah kotla", "Delhi Capitals"),
    ("sawai mansingh", "Rajasthan Royals"),
    ("rajiv gandhi international", "Sunrisers Hyderabad"),
    ("uppal", "Sunrisers Hyderabad"),
    ("ekana", "Lucknow Super Giants"),
    ("mullanpur", "Punjab Kings"),
    ("mohali", "Punjab Kings"),
)

# Unambiguous international ground/city keyword -> home country
INTL_HOME_MAP: tuple[tuple[str, str], ...] = (
    ("melbourne", "Australia"), ("sydney", "Australia"), ("brisbane", "Australia"),
    ("perth", "Australia"), ("adelaide", "Australia"), ("hobart", "Australia"),
    ("canberra", "Australia"), ("manuka oval", "Australia"), ("carrara", "Australia"),
    ("gabba", "Australia"), ("mcg", "Australia"), ("scg", "Australia"), ("optus stadium", "Australia"),
    ("lord's", "England"), ("kennington oval", "England"), ("old trafford", "England"),
    ("edgbaston", "England"), ("trent bridge", "England"), ("headingley", "England"),
    ("rose bowl", "England"), ("sophia gardens", "England"), ("cardiff", "England"),
    ("chester-le-street", "England"), ("nottingham", "England"), ("bristol", "England"),
    ("southampton", "England"), ("leeds", "England"), ("taunton", "England"), ("london", "England"),
    ("wankhede", "India"), ("chinnaswamy", "India"), ("eden gardens", "India"),
    ("narendra modi", "India"), ("chepauk", "India"), ("arun jaitley", "India"),
    ("feroz shah kotla", "India"), ("mohali", "India"), ("nagpur", "India"),
    ("lucknow", "India"), ("rajkot", "India"), ("indore", "India"), ("hyderabad", "India"),
    ("ahmedabad", "India"), ("mumbai", "India"), ("kolkata", "India"), ("chennai", "India"),
    ("bengaluru", "India"), ("bangalore", "India"), ("delhi", "India"), ("pune", "India"),
    ("jaipur", "India"), ("dharamsala", "India"), ("ranchi", "India"), ("raipur", "India"),
    ("guwahati", "India"), ("visakhapatnam", "India"), ("thiruvananthapuram", "India"),
    ("basin reserve", "New Zealand"), ("hagley oval", "New Zealand"), ("seddon park", "New Zealand"),
    ("bay oval", "New Zealand"), ("eden park", "New Zealand"), ("university oval", "New Zealand"),
    ("mclean park", "New Zealand"), ("saxton oval", "New Zealand"), ("auckland", "New Zealand"),
    ("wellington", "New Zealand"), ("christchurch", "New Zealand"), ("hamilton", "New Zealand"),
    ("dunedin", "New Zealand"), ("napier", "New Zealand"), ("nelson", "New Zealand"), ("mount maunganui", "New Zealand"),
    ("newlands", "South Africa"), ("wanderers", "South Africa"), ("supersport", "South Africa"),
    ("centurion", "South Africa"), ("kingsmead", "South Africa"), ("st george", "South Africa"),
    ("boland park", "South Africa"), ("paarl", "South Africa"), ("bloemfontein", "South Africa"),
    ("johannesburg", "South Africa"), ("cape town", "South Africa"), ("durban", "South Africa"),
    ("gqeberha", "South Africa"), ("port elizabeth", "South Africa"), ("potchefstroom", "South Africa"),
    ("kensington oval", "West Indies"), ("brian lara", "West Indies"), ("providence", "West Indies"),
    ("queen's park oval", "West Indies"), ("sabina park", "West Indies"), ("sir vivian richards", "West Indies"),
    ("daren sammy", "West Indies"), ("warner park", "West Indies"), ("arnos vale", "West Indies"),
    ("barbados", "West Indies"), ("trinidad", "West Indies"), ("guyana", "West Indies"),
    ("jamaica", "West Indies"), ("st lucia", "West Indies"), ("antigua", "West Indies"),
    ("premadasa", "Sri Lanka"), ("dambulla", "Sri Lanka"), ("pallekele", "Sri Lanka"),
    ("galle", "Sri Lanka"), ("colombo", "Sri Lanka"), ("hambantota", "Sri Lanka"),
    ("gaddafi", "Pakistan"), ("national stadium, karachi", "Pakistan"), ("rawalpindi", "Pakistan"),
    ("multan", "Pakistan"), ("lahore", "Pakistan"), ("karachi", "Pakistan"),
    ("shere bangla", "Bangladesh"), ("sylhet", "Bangladesh"), ("chattogram", "Bangladesh"),
    ("mirpur", "Bangladesh"), ("dhaka", "Bangladesh"), ("chittagong", "Bangladesh"),
    ("malahide", "Ireland"), ("clontarf", "Ireland"), ("stormont", "Ireland"),
    ("bready", "Ireland"), ("dublin", "Ireland"), ("belfast", "Ireland"),
    ("harare", "Zimbabwe"), ("bulawayo", "Zimbabwe"), ("queens sports club", "Zimbabwe"),
)


def canon_team(name: str) -> str:
    return TEAM_ALIASES.get(name, name)


def canon_venue(venue: str) -> str:
    v = venue.strip()
    return VENUE_CANON.get(v, v)


def infer_home_team(comp_id: str, venue: str, city: str = "") -> str | None:
    """Return unambiguous home team for a competition/venue, else None."""
    text = f"{venue} {city}".lower()
    if comp_id == "m_bbl":
        table = BBL_HOME_MAP
    elif comp_id == "m_ipl":
        table = IPL_HOME_MAP
    elif comp_id in ("m_t20i", "m_odi"):
        table = INTL_HOME_MAP
    else:
        return None
    for kw, team in table:
        if kw in text:
            return team
    return None
