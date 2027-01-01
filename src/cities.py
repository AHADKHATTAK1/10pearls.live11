"""Supported city profiles for the public dashboard."""
from __future__ import annotations

from dataclasses import replace
import math
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .config import SETTINGS, Settings


CITY_PROFILES: dict[str, dict[str, float | str]] = {
    "islamabad": {"city": "Islamabad", "lat": 33.6844, "lon": 73.0479},
    "karachi": {"city": "Karachi", "lat": 24.8607, "lon": 67.0011},
    "lahore": {"city": "Lahore", "lat": 31.5497, "lon": 74.3436},
    "peshawar": {"city": "Peshawar", "lat": 34.0151, "lon": 71.5249},
    "quetta": {"city": "Quetta", "lat": 30.1798, "lon": 66.9750},
    "faisalabad": {"city": "Faisalabad", "lat": 31.4504, "lon": 73.1350},
    "multan": {"city": "Multan", "lat": 30.1575, "lon": 71.5249},
}


def settings_for_city(city_id: str) -> Settings | None:
    profile = CITY_PROFILES.get(city_id)
    if profile is None:
        return None
    return replace(
        SETTINGS,
        city=str(profile["city"]),
        lat=float(profile["lat"]),
        lon=float(profile["lon"]),
    )


def settings_for_location(
    name: str,
    latitude: float,
    longitude: float,
    timezone: str,
) -> Settings:
    city = name.strip()
    if not city or len(city) > 120:
        raise ValueError("Choose a valid city name.")
    if not math.isfinite(latitude) or not -90 <= latitude <= 90:
        raise ValueError("Latitude must be between -90 and 90.")
    if not math.isfinite(longitude) or not -180 <= longitude <= 180:
        raise ValueError("Longitude must be between -180 and 180.")
    try:
        ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError("Choose a valid location time zone.") from exc
    return replace(
        SETTINGS,
        city=city,
        lat=latitude,
        lon=longitude,
        timezone=timezone,
    )
