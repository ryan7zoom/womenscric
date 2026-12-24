"""Open-Meteo weather forecast client backed by static `venues_geo.csv` + short TTL cache."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from wcm.cache import CacheTier, MultiTierCache


OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"


@dataclass(frozen=True)
class VenueGeo:
    venue_name: str
    country: str
    region: str
    city: str
    latitude: float
    longitude: float
    elevation_m: float
    timezone: str
    is_day_night_common: bool


@dataclass(frozen=True)
class WeatherAdjustment:
    """Weather regime classification and multiplicative scoring adjustments."""

    venue_name: str
    regime: str                  # "sunny_dry" | "overcast_humid" | "wet_damp"
    label: str
    overall_mult: float
    powerplay_mult: float
    rain_delay_warning: bool
    dew_flag: bool
    temperature_c: float | None
    cloud_cover_pct: float | None
    humidity_pct: float | None
    precip_prob_pct: float | None


def load_venues_geo(csv_path: Path | str) -> dict[str, VenueGeo]:
    """Load `venues_geo.csv` indexed by lower-cased venue name."""
    venues: dict[str, VenueGeo] = {}
    with Path(csv_path).open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            geo = VenueGeo(
                venue_name=row["venue_name"].strip(),
                country=row["country"].strip(),
                region=row["region"].strip(),
                city=row["city"].strip(),
                latitude=float(row["latitude"]),
                longitude=float(row["longitude"]),
                elevation_m=float(row["elevation_m"]),
                timezone=row["timezone"].strip(),
                is_day_night_common=row["is_day_night_common"].strip().lower() == "true",
            )
            venues[geo.venue_name.lower()] = geo
    return venues


def classify_weather(
    venue_name: str,
    temperature_c: float | None,
    cloud_cover_pct: float | None,
    humidity_pct: float | None,
    precip_prob_pct: float | None,
    is_day_night_or_night: bool = False,
) -> WeatherAdjustment:
    """Map forecast readings to Sunny/Dry, Overcast/Humid, or Wet/Damp regimes."""
    cloud = cloud_cover_pct if cloud_cover_pct is not None else 30.0
    humidity = humidity_pct if humidity_pct is not None else 55.0
    precip = precip_prob_pct if precip_prob_pct is not None else 10.0

    if precip >= 60.0 or (precip >= 40.0 and humidity >= 85.0):
        return WeatherAdjustment(
            venue_name=venue_name,
            regime="wet_damp",
            label="Wet/Damp",
            overall_mult=0.92,
            powerplay_mult=0.93,
            rain_delay_warning=True,
            dew_flag=is_day_night_or_night,
            temperature_c=temperature_c,
            cloud_cover_pct=cloud_cover_pct,
            humidity_pct=humidity_pct,
            precip_prob_pct=precip_prob_pct,
        )

    if cloud >= 65.0 and humidity >= 70.0:
        return WeatherAdjustment(
            venue_name=venue_name,
            regime="overcast_humid",
            label="Overcast/Humid",
            overall_mult=0.985,
            powerplay_mult=0.95,
            rain_delay_warning=False,
            dew_flag=is_day_night_or_night,
            temperature_c=temperature_c,
            cloud_cover_pct=cloud_cover_pct,
            humidity_pct=humidity_pct,
            precip_prob_pct=precip_prob_pct,
        )

    return WeatherAdjustment(
        venue_name=venue_name,
        regime="sunny_dry",
        label="Sunny/Dry",
        overall_mult=1.00,
        powerplay_mult=1.00,
        rain_delay_warning=False,
        dew_flag=is_day_night_or_night and humidity >= 65.0,
        temperature_c=temperature_c,
        cloud_cover_pct=cloud_cover_pct,
        humidity_pct=humidity_pct,
        precip_prob_pct=precip_prob_pct,
    )


def fetch_venue_forecast(
    venue: VenueGeo,
    cache: MultiTierCache,
    is_day_night_or_night: bool = False,
    timeout_seconds: int = 10,
) -> WeatherAdjustment:
    """Fetch Open-Meteo hourly forecast with short-TTL caching; falls back safely on error."""
    cache_key = f"openmeteo_{venue.venue_name}_{venue.latitude:.3f}_{venue.longitude:.3f}"
    cached = cache.get_json(cache_key, CacheTier.SHORT)
    if cached is not None:
        return classify_weather(
            venue_name=venue.venue_name,
            temperature_c=cached.get("temperature_c"),
            cloud_cover_pct=cached.get("cloud_cover_pct"),
            humidity_pct=cached.get("humidity_pct"),
            precip_prob_pct=cached.get("precip_prob_pct"),
            is_day_night_or_night=is_day_night_or_night,
        )

    params = {
        "latitude": venue.latitude,
        "longitude": venue.longitude,
        "hourly": "temperature_2m,cloud_cover,relative_humidity_2m,precipitation_probability",
        "forecast_days": 1,
        "timezone": venue.timezone,
    }
    try:
        resp = requests.get(OPEN_METEO_URL, params=params, timeout=timeout_seconds)
        resp.raise_for_status()
        hourly = (resp.json() or {}).get("hourly") or {}
        summary: dict[str, Any] = {
            "temperature_c": (hourly.get("temperature_2m") or [None])[0],
            "cloud_cover_pct": (hourly.get("cloud_cover") or [None])[0],
            "humidity_pct": (hourly.get("relative_humidity_2m") or [None])[0],
            "precip_prob_pct": (hourly.get("precipitation_probability") or [None])[0],
        }
        cache.set_json(cache_key, summary, CacheTier.SHORT)
        return classify_weather(
            venue_name=venue.venue_name,
            is_day_night_or_night=is_day_night_or_night,
            **summary,
        )
    except requests.RequestException:
        # Non-fatal fallback to neutral Sunny/Dry
        return classify_weather(
            venue_name=venue.venue_name,
            temperature_c=None,
            cloud_cover_pct=None,
            humidity_pct=None,
            precip_prob_pct=None,
            is_day_night_or_night=is_day_night_or_night,
        )
