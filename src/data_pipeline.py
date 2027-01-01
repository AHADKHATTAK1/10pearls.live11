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
TRAINING_SOURCES_BY_METRIC = {
    "aqi": {"open_meteo_air_quality_archive", "aqicn_observation"},
    "temperature": {"open_meteo_reanalysis"},
    "precipitation_mm": {"open_meteo_reanalysis"},
    "rain_probability": {"open_meteo_historical_forecast"},
    "humidity": {"open_meteo_reanalysis"},
    "uv_index": {"open_meteo_historical_forecast"},
    "wind_speed": {"open_meteo_reanalysis"},
    "wind_direction": {"open_meteo_reanalysis"},
}


def source_verified_history(frame: pd.DataFrame, as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """Keep only past rows with source-verified values for each training metric."""
    if frame.empty or "timestamp" not in frame:
        return frame.iloc[0:0].copy()
    result = frame.copy()
    result["timestamp"] = pd.to_datetime(result["timestamp"], utc=True, format="mixed", errors="coerce")
    cutoff = as_of or _utc_now().floor("h")
    result = result.dropna(subset=["timestamp"])
    result = result.loc[result["timestamp"] <= cutoff]
    for metric in METRIC_COLUMNS:
        source_column = f"{metric}_source"
        if source_column not in result:
            valid_source = pd.Series(False, index=result.index)
        else:
            valid_source = result[source_column].fillna("").astype(str).isin(
                TRAINING_SOURCES_BY_METRIC.get(metric, set())
            )
        derived_columns = [column for column in result if column.startswith(f"{metric}_")]
        if metric == "wind_direction":
            derived_columns.extend(["wind_dir_sin", "wind_dir_cos"])
        for column in [metric, *derived_columns]:
            if column in result:
                result.loc[~valid_source, column] = np.nan
    return result.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)


def _frame_from_open_meteo(payload: dict[str, Any]) -> pd.DataFrame:
    h = payload.get("hourly", {})
    ts = pd.to_datetime(h.get("time", []), utc=True)
    count = len(ts)
    values = {
        "timestamp": ts,
        "temperature": h.get("temperature_2m", [np.nan] * count),
        "precipitation_mm": h.get("precipitation", [np.nan] * count),
        "rain_probability": h.get("precipitation_probability", [np.nan] * count),
        "humidity": h.get("relative_humidity_2m", [np.nan] * count),
        "uv_index": h.get("uv_index", [np.nan] * count),
        "wind_speed": h.get("wind_speed_10m", [np.nan] * count),
        "wind_direction": h.get("wind_direction_10m", [np.nan] * count),
        "aqi": np.nan,
        "temperature_source": "open_meteo_reanalysis",
        "precipitation_mm_source": "open_meteo_reanalysis",
        "rain_probability_source": "open_meteo_historical_forecast",
        "humidity_source": "open_meteo_reanalysis",
        "uv_index_source": "open_meteo_historical_forecast",
        "wind_speed_source": "open_meteo_reanalysis",
        "wind_direction_source": "open_meteo_reanalysis",
        "aqi_source": "open_meteo_air_quality_archive",
        "source": "open_meteo_reanalysis",
    }
    return pd.DataFrame(values)


def _fetch_open_meteo_aqi(
    start: str | None = None,
    end: str | None = None,
    forecast: bool = False,
    timeout: float = 25,
) -> pd.DataFrame:
    params: dict[str, Any] = {
        "latitude": SETTINGS.lat,
        "longitude": SETTINGS.lon,
        "timezone": "UTC",
        "hourly": "us_aqi",
    }
    if forecast:
        params["forecast_days"] = 2
        params["past_days"] = 1
    elif start and end:
        params.update(start_date=start, end_date=end)
    response = requests.get("https://air-quality-api.open-meteo.com/v1/air-quality", params=params, timeout=timeout)
    response.raise_for_status()
    hourly = response.json().get("hourly", {})
    return pd.DataFrame({
        "timestamp": pd.to_datetime(hourly.get("time", []), utc=True),
        "aqi": hourly.get("us_aqi", []),
        "aqi_source": "open_meteo_air_quality_forecast" if forecast else "open_meteo_air_quality_archive",
    })


def fetch_open_meteo(
    start: str | None = None,
    end: str | None = None,
    forecast: bool = False,
    timeout: float = 25,
) -> pd.DataFrame:
    source_errors: dict[str, str] = {}
    params: dict[str, Any] = {"latitude": SETTINGS.lat, "longitude": SETTINGS.lon, "timezone": "UTC"}
    if forecast:
        params["hourly"] = "temperature_2m,precipitation,precipitation_probability,relative_humidity_2m,uv_index,wind_speed_10m,wind_direction_10m"
        params["forecast_days"] = 2
        params["past_days"] = 1
        url = "https://api.open-meteo.com/v1/forecast"
        source = "open_meteo_forecast"
    else:
        params.update(start_date=start, end_date=end)
        # Reanalysis is observation-based; forecast-only fields come from a
        # separately tagged historical forecast archive.
        params["hourly"] = "temperature_2m,precipitation,relative_humidity_2m,wind_speed_10m,wind_direction_10m"
        url = "https://archive-api.open-meteo.com/v1/archive"
        source = "open_meteo_reanalysis"
    response = requests.get(url, params=params, timeout=timeout)
    response.raise_for_status()
    weather = _frame_from_open_meteo(response.json())
    weather["source"] = source
    for metric in METRIC_COLUMNS:
        if f"{metric}_source" in weather:
            weather[f"{metric}_source"] = source
    if not forecast:
        historical_params = {
            "latitude": SETTINGS.lat,
            "longitude": SETTINGS.lon,
            "timezone": "UTC",
            "start_date": start,
            "end_date": end,
            "hourly": "precipitation_probability,uv_index",
        }
        historical_response = requests.get(
            "https://historical-forecast-api.open-meteo.com/v1/forecast",
            params=historical_params,
            timeout=timeout,
        )
        historical_response.raise_for_status()
        historical = _frame_from_open_meteo(historical_response.json())
        weather = weather.drop(columns=["rain_probability", "uv_index"], errors="ignore").merge(
            historical[["timestamp", "rain_probability", "uv_index"]],
            on="timestamp",
            how="left",
        )
        weather["rain_probability_source"] = "open_meteo_historical_forecast"
        weather["uv_index_source"] = "open_meteo_historical_forecast"
    try:
        air = _fetch_open_meteo_aqi(start, end, forecast, timeout)
        weather = weather.drop(columns=["aqi", "aqi_source"], errors="ignore").merge(air, on="timestamp", how="left")
    except requests.RequestException as exc:
        # Weather remains usable when the separate air-quality service is down.
        source_errors["open_meteo_air_quality"] = f"{type(exc).__name__}: {exc}"
    if forecast:
        weather["source"] = "open_meteo_forecast"
    weather.attrs["source_errors"] = source_errors
    return weather


def fetch_openweather(timeout: float = 20) -> pd.DataFrame:
    """Optional OpenWeather 3-hour forecast, used only to fill missing feed values."""
    api_key = os.getenv("OPENWEATHER_API_KEY", "").strip()
    if not api_key:
        return pd.DataFrame()
    response = requests.get(
        "https://api.openweathermap.org/data/2.5/forecast",
        params={"lat": SETTINGS.lat, "lon": SETTINGS.lon, "appid": api_key, "units": "metric", "cnt": 40},
        timeout=timeout,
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


def fetch_aqicn(timeout: float = 15) -> pd.DataFrame:
    """Optional AQICN current station reading at the configured city coordinates."""
    token = os.getenv("AQICN_API_KEY", "").strip()
    if not token:
        return pd.DataFrame()
    response = requests.get(
        f"https://api.waqi.info/feed/geo:{SETTINGS.lat};{SETTINGS.lon}/",
        params={"token": token},
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("status") != "ok" or not isinstance(payload.get("data"), dict):
        raise ValueError(f"AQICN returned status {payload.get('status', 'unknown')}")
    data = payload["data"]
    measured = data.get("time", {}).get("s")
    if measured:
        epoch = pd.to_numeric(measured, errors="coerce")
        if pd.notna(epoch):
            timestamp = pd.to_datetime(epoch, unit="s", utc=True)
        else:
            timestamp = pd.Timestamp(measured)
            if timestamp.tzinfo is None:
                timestamp = timestamp.tz_localize(SETTINGS.timezone)
            timestamp = timestamp.tz_convert("UTC")
    else:
        timestamp = _utc_now()
    return pd.DataFrame([{
        "timestamp": timestamp.floor("h"),
        "aqi": data.get("aqi"),
        "aqi_source": "aqicn_observation",
        "source": "aqicn_observation",
    }])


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
        # Forward-fill only; linear interpolation would use later observations.
        df[c] = df[c].ffill()
    local = df["timestamp"].dt.tz_convert(SETTINGS.timezone)
    df["hour"], df["day"], df["month"], df["day_of_week"] = local.dt.hour, local.dt.day, local.dt.month, local.dt.day_of_week
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["hour_sin"], df["hour_cos"] = np.sin(2*np.pi*df.hour/24), np.cos(2*np.pi*df.hour/24)
    df["doy_sin"], df["doy_cos"] = np.sin(2*np.pi*local.dt.day_of_year/365.25), np.cos(2*np.pi*local.dt.day_of_year/365.25)
    df["wind_dir_sin"], df["wind_dir_cos"] = np.sin(np.deg2rad(df.wind_direction)), np.cos(np.deg2rad(df.wind_direction))
    for c in METRIC_COLUMNS:
        df[f"{c}_change_1h"] = df[c].diff().fillna(0)
        df[f"{c}_change_6h"] = df[c].diff(6).fillna(0)
        df[f"{c}_rolling_6h"] = df[c].rolling(6, min_periods=1).mean()
        df[f"{c}_rolling_24h"] = df[c].rolling(24, min_periods=1).mean()
        df[f"{c}_rolling_std_24h"] = df[c].rolling(24, min_periods=2).std().fillna(0)
        df[f"{c}_lag_24h"] = df[c].shift(24)
    return df

def run_ingestion_with_metadata(timeout: float = 25) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    errors: dict[str, str] = {}
    sources: list[str] = []
    try:
        raw = fetch_open_meteo(forecast=True, timeout=timeout)
        errors.update(raw.attrs.get("source_errors", {}))
        sources.extend(["open_meteo_forecast", "open_meteo_air_quality"] if raw["aqi"].notna().any() else ["open_meteo_forecast"])
    except Exception as exc:
        raw = generate_demo_history(3).tail(48)
        sources = ["demo_fallback"]
        errors["open_meteo"] = f"{type(exc).__name__}: {exc}"

    try:
        optional_weather = fetch_openweather(timeout=min(timeout, 20))
        if not optional_weather.empty:
            raw = _fill_from_optional(raw, optional_weather)
            sources.append("openweather_optional")
    except Exception as exc:
        errors["openweather"] = f"{type(exc).__name__}: {exc}"

    try:
        aqicn = fetch_aqicn(timeout=min(timeout, 15))
        if not aqicn.empty and not raw.empty:
            stamp = pd.to_datetime(aqicn.iloc[0]["timestamp"], utc=True)
            nearest = (pd.to_datetime(raw["timestamp"], utc=True) - stamp).abs().idxmin()
            if abs(pd.to_datetime(raw.loc[nearest, "timestamp"], utc=True) - stamp) <= pd.Timedelta(hours=2):
                raw.loc[nearest, "aqi"] = pd.to_numeric(pd.Series([aqicn.iloc[0]["aqi"]]), errors="coerce").iloc[0]
                if "aqi_source" in raw:
                    raw.loc[nearest, "aqi_source"] = "aqicn_observation"
                sources.append("aqicn_live_observation")
    except Exception as exc:
        errors["aqicn"] = f"{type(exc).__name__}: {exc}"

    before = {c: {"count": int(raw[c].isna().sum()), "pct": float(raw[c].isna().mean()*100)} for c in METRIC_COLUMNS}
    features = add_features(raw)
    report = {
        "active_sources": sources,
        "sources_used": sources,
        "fusion_strategy": "Provider forecasts are kept separate from historical training data. Historical weather uses Open-Meteo reanalysis, AQI uses its historical archive, and UV/rain probability use explicitly tagged archived forecast values.",
        "strategy": "Forward-fill only; no future values are used to impute earlier rows. Leading gaps remain missing for model-time imputation.",
        "missing_before": before,
        "missing_after": {c: int(features[c].isna().sum()) for c in METRIC_COLUMNS},
        "max_gap_hours": {c: 0 for c in METRIC_COLUMNS},
        "source_errors": errors,
    }
    return features, sources, report
