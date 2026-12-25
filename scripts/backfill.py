from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import os
import pandas as pd
from src.config import SETTINGS
from src.data_pipeline import add_features, fetch_open_meteo, generate_demo_history
from src.store import LocalStore
from datetime import datetime, timedelta, timezone

days = max(1, int(os.getenv("BACKFILL_DAYS", "120")))
end = datetime.now(timezone.utc).date() - timedelta(days=2)
start = end - timedelta(days=days)
store = LocalStore()
existing = store.read("raw_observations")
source = "open_meteo_historical_forecast"
try:
    raw = fetch_open_meteo(start.isoformat(), end.isoformat())
except Exception as exc:
    if existing.empty:
        raw = generate_demo_history(days)
        source = "demo_fallback"
    else:
        raise SystemExit(f"Backfill request failed and existing raw observations were preserved: {type(exc).__name__}: {exc}")

if "source" not in raw:
    raw["source"] = source
if not existing.empty:
    raw = pd.concat([existing, raw], ignore_index=True)
raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True, errors="coerce")
raw = raw.dropna(subset=["timestamp"]).sort_values("timestamp").drop_duplicates("timestamp", keep="last")
store.write("raw_observations", raw)
features = add_features(raw)
store.write("weather_features", features)
missing = {metric: int(features[metric].isna().sum()) for metric in ["aqi", "temperature", "precipitation_mm", "rain_probability", "humidity", "uv_index", "wind_speed", "wind_direction"] if metric in features}
store.write_json("imputation_report", {
    "active_sources": [source],
    "sources_used": [source],
    "fusion_strategy": "Open-Meteo Historical Forecast weather plus separate AQI endpoint; timestamps joined on UTC hour.",
    "strategy": "Forward-only interpolation for gaps up to 6 hours, then forward-fill; leading gaps remain missing.",
    "missing_after": missing,
})
print(f"backfill: {len(raw)} unique hourly timestamps, {start} through {end}, source={source}")
