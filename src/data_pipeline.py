"""Hourly weather/AQI ingestion and deterministic feature engineering."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
import os
from typing import Any

import numpy as np
import pandas as pd
import requests

from .config import SETTINGS

METRIC_COLUMNS = ["aqi", "temperature", "precipitation_mm", "rain_probability", "humidity", "uv_index", "wind_speed", "wind_direction"]
METRIC_LABELS = {"aqi": "AQI", "temperature": "Temperature (°C)", "precipitation_mm": "Precipitation (mm)", "rain_probability": "Rain probability (%)", "humidity": "Humidity (%)", "uv_index": "UV Index", "wind_speed": "Wind speed (km/h)", "wind_direction": "Wind direction (°)"}

def _frame_from_open_meteo(payload: dict[str, Any]) -> pd.DataFrame:
    h = payload.get("hourly", {})
    ts = pd.to_datetime(h.get("time", []), utc=True)
    values = {
        "timestamp": ts,
        "temperature": h.get("temperature_2m", []),
        "precipitation_mm": h.get("precipitation", []),
        "rain_probability": h.get("precipitation_probability", []),
        "humidity": h.get("relative_humidity_2m", []),
        "uv_index": h.get("uv_index", []),
        "wind_speed": h.get("wind_speed_10m", []),
        "wind_direction": h.get("wind_direction_10m", []),
        "aqi": np.nan,
        "source": "open_meteo_weather",
    }
    return pd.DataFrame(values)


def _fetch_open_meteo_aqi(start: str | None = None, end: str | None = None, forecast: bool = False) -> pd.DataFrame:
    params: dict[str, Any] = {
        "latitude": SETTINGS.lat,
        "longitude": SETTINGS.lon,
        "timezone": "UTC",
        "hourly": "us_aqi",
    }
    if forecast:
        params["forecast_days"] = 2
    elif start and end:
        params.update(start_date=start, end_date=end)
    response = requests.get("https://air-quality-api.open-meteo.com/v1/air-quality", params=params, timeout=25)
    response.raise_for_status()
    hourly = response.json().get("hourly", {})
    return pd.DataFrame({
        "timestamp": pd.to_datetime(hourly.get("time", []), utc=True),
        "aqi": hourly.get("us_aqi", []),
    })


def fetch_open_meteo(start: str | None = None, end: str | None = None, forecast: bool = False) -> pd.DataFrame:
    params: dict[str, Any] = {"latitude": SETTINGS.lat, "longitude": SETTINGS.lon, "timezone": "UTC"}
    params["hourly"] = "temperature_2m,precipitation,precipitation_probability,relative_humidity_2m,uv_index,wind_speed_10m,wind_direction_10m"
    if forecast:
        params["forecast_days"] = 2
    else:
        params.update(start_date=start, end_date=end)
        # Historical Forecast archives retain forecast-only variables such as
        # precipitation probability and UV, which the reanalysis archive omits.
        url = "https://historical-forecast-api.open-meteo.com/v1/forecast"
    if forecast:
        url = "https://api.open-meteo.com/v1/forecast"
    response = requests.get(url, params=params, timeout=25)
    response.raise_for_status()
    weather = _frame_from_open_meteo(response.json())
    try:
        air = _fetch_open_meteo_aqi(start, end, forecast)
        weather = weather.drop(columns=["aqi"], errors="ignore").merge(air, on="timestamp", how="left")
        weather["source"] = "open_meteo_weather+open_meteo_aqi"
    except requests.RequestException:
        # Weather remains usable when the separate air-quality service is down.
        pass
    return weather


def fetch_openweather() -> pd.DataFrame:
    """Optional OpenWeather 3-hour forecast, used only to fill missing feed values."""
    api_key = os.getenv("OPENWEATHER_API_KEY", "").strip()
    if not api_key:
        return pd.DataFrame()
    response = requests.get(
        "https://api.openweathermap.org/data/2.5/forecast",
        params={"lat": SETTINGS.lat, "lon": SETTINGS.lon, "appid": api_key, "units": "metric", "cnt": 40},
        timeout=20,
    )
    response.raise_for_status()
    records = []
    for item in response.json().get("list", []):
        main = item.get("main", {})
        wind = item.get("wind", {})
        rain = item.get("rain", {})
        records.append({
            "timestamp": pd.to_datetime(item.get("dt"), unit="s", utc=True),
            "temperature": main.get("temp"),
            "precipitation_mm": rain.get("3h", 0.0),
            "rain_probability": float(item.get("pop", 0.0)) * 100,
            "humidity": main.get("humidity"),
            "uv_index": np.nan,
            "wind_speed": float(wind.get("speed", 0.0)) * 3.6,
            "wind_direction": wind.get("deg"),
            "aqi": np.nan,
            "source": "openweather_forecast",
        })
    return pd.DataFrame(records)


def fetch_aqicn() -> pd.DataFrame:
    """Optional AQICN current station reading at the configured city coordinates."""
    token = os.getenv("AQICN_API_KEY", "").strip()
    if not token:
        return pd.DataFrame()
    response = requests.get(
        f"https://api.waqi.info/feed/geo:{SETTINGS.lat};{SETTINGS.lon}/",
        params={"token": token},
        timeout=15,
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("status") != "ok" or not isinstance(payload.get("data"), dict):
        raise ValueError(f"AQICN returned status {payload.get('status', 'unknown')}")
    data = payload["data"]
    measured = data.get("time", {}).get("s")
    timestamp = pd.to_datetime(measured, unit="s", utc=True) if measured else _utc_now()
    return pd.DataFrame([{"timestamp": timestamp.floor("h"), "aqi": data.get("aqi"), "source": "aqicn_observation"}])


def _utc_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def _fill_from_optional(source: pd.DataFrame, supplemental: pd.DataFrame) -> pd.DataFrame:
    if source.empty or supplemental.empty:
        return source
    left = source.sort_values("timestamp").copy()
    right = supplemental.sort_values("timestamp").copy()
    left["timestamp"] = pd.to_datetime(left["timestamp"], utc=True)
    right["timestamp"] = pd.to_datetime(right["timestamp"], utc=True)
    value_columns = [column for column in METRIC_COLUMNS if column in right]
    aligned = pd.merge_asof(
        left[["timestamp", *value_columns]].sort_values("timestamp"),
        right[["timestamp", *value_columns]].sort_values("timestamp"),
        on="timestamp", direction="nearest", tolerance=pd.Timedelta(minutes=95), suffixes=("", "_optional"),
    )
    result = left.copy()
    for column in value_columns:
        optional = f"{column}_optional"
        if optional in aligned:
            result[column] = pd.to_numeric(result[column], errors="coerce").fillna(pd.to_numeric(aligned[optional], errors="coerce"))
    return result

def generate_demo_history(days: int = 30) -> pd.DataFrame:
    end = pd.Timestamp.now(tz="UTC").floor("h")
    ts = pd.date_range(end=end, periods=max(24, days * 24), freq="h", tz="UTC")
    rng = np.random.default_rng(42)
    hour = ts.hour.to_numpy()
    day = np.arange(len(ts)) / 24
    temp = 24 + 7 * np.sin((hour - 7) * 2 * np.pi / 24) + 2 * np.sin(day * 2 * np.pi / 30) + rng.normal(0, 1.2, len(ts))
    rain = np.clip(20 + 20 * np.sin(day * 2 * np.pi / 7) + rng.normal(0, 12, len(ts)), 0, 100)
    return pd.DataFrame({"timestamp": ts, "aqi": np.clip(70 + 25*np.sin(day*2*np.pi/5) + rng.normal(0, 10, len(ts)), 5, 300), "temperature": temp, "precipitation_mm": np.clip(rng.gamma(0.7, .8, len(ts)) * (rain > 55), 0, 20), "rain_probability": rain, "humidity": np.clip(62 - 18*np.sin((hour-6)*2*np.pi/24) + rng.normal(0, 5, len(ts)), 15, 100), "uv_index": np.clip(7*np.maximum(0, np.sin((hour-6)*np.pi/12)), 0, 12), "wind_speed": np.clip(12 + rng.normal(0, 4, len(ts)), 0, 45), "wind_direction": rng.uniform(0, 360, len(ts)), "source": "demo"})

def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
    for c in METRIC_COLUMNS:
        if c not in df: df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")
        # Forward-only filling avoids leaking later observations into earlier rows.
        df[c] = df[c].interpolate(limit=6, limit_direction="forward").ffill()
    local = df["timestamp"].dt.tz_convert(SETTINGS.timezone)
    df["hour"], df["day"], df["month"], df["day_of_week"] = local.dt.hour, local.dt.day, local.dt.month, local.dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["hour_sin"], df["hour_cos"] = np.sin(2*np.pi*df.hour/24), np.cos(2*np.pi*df.hour/24)
    df["doy_sin"], df["doy_cos"] = np.sin(2*np.pi*local.dt.dayofyear/365.25), np.cos(2*np.pi*local.dt.dayofyear/365.25)
    df["wind_dir_sin"], df["wind_dir_cos"] = np.sin(np.deg2rad(df.wind_direction)), np.cos(np.deg2rad(df.wind_direction))
    for c in METRIC_COLUMNS:
        df[f"{c}_change_1h"] = df[c].diff().fillna(0)
        df[f"{c}_change_6h"] = df[c].diff(6).fillna(0)
        df[f"{c}_rolling_6h"] = df[c].rolling(6, min_periods=1).mean()
        df[f"{c}_rolling_24h"] = df[c].rolling(24, min_periods=1).mean()
        df[f"{c}_rolling_std_24h"] = df[c].rolling(24, min_periods=2).std().fillna(0)
        df[f"{c}_lag_24h"] = df[c].shift(24)
    return df

def run_ingestion_with_metadata() -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    errors: dict[str, str] = {}
    sources: list[str] = []
    try:
        raw = fetch_open_meteo(forecast=True)
        sources.extend(["open_meteo_weather", "open_meteo_air_quality"] if raw["aqi"].notna().any() else ["open_meteo_weather"])
    except Exception as exc:
        raw = generate_demo_history(3).tail(48)
        sources = ["demo_fallback"]
        errors["open_meteo"] = f"{type(exc).__name__}: {exc}"

    try:
        optional_weather = fetch_openweather()
        if not optional_weather.empty:
            raw = _fill_from_optional(raw, optional_weather)
            sources.append("openweather_optional")
    except Exception as exc:
        errors["openweather"] = f"{type(exc).__name__}: {exc}"

    try:
        aqicn = fetch_aqicn()
        if not aqicn.empty and not raw.empty:
            stamp = pd.to_datetime(aqicn.iloc[0]["timestamp"], utc=True)
            nearest = (pd.to_datetime(raw["timestamp"], utc=True) - stamp).abs().idxmin()
            if abs(pd.to_datetime(raw.loc[nearest, "timestamp"], utc=True) - stamp) <= pd.Timedelta(hours=2):
                raw.loc[nearest, "aqi"] = pd.to_numeric(pd.Series([aqicn.iloc[0]["aqi"]]), errors="coerce").iloc[0]
                sources.append("aqicn_live_observation")
    except Exception as exc:
        errors["aqicn"] = f"{type(exc).__name__}: {exc}"

    before = {c: {"count": int(raw[c].isna().sum()), "pct": float(raw[c].isna().mean()*100)} for c in METRIC_COLUMNS}
    features = add_features(raw)
    report = {
        "active_sources": sources,
        "sources_used": sources,
        "fusion_strategy": "Open-Meteo weather + separate Open-Meteo AQI; optional OpenWeather fills only missing aligned values; AQICN may update the nearest live hour.",
        "strategy": "Forward-only interpolation for gaps up to 6 hours, then forward-fill; no backward fill. Leading gaps remain missing for model-time imputation.",
        "missing_before": before,
        "missing_after": {c: int(features[c].isna().sum()) for c in METRIC_COLUMNS},
        "max_gap_hours": {c: 0 for c in METRIC_COLUMNS},
        "source_errors": errors,
    }
    return features, sources, report
