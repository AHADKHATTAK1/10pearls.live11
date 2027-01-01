from pathlib import Path
import json
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ROOT
from src.data_pipeline import (
    METRIC_COLUMNS,
    TRAINING_SOURCES_BY_METRIC,
    add_features,
    run_ingestion_with_metadata,
    source_verified_history,
)
from src.store import LocalStore

store = LocalStore()
provider_forecast, sources, report = run_ingestion_with_metadata()
now = pd.Timestamp.now(tz="UTC")
raw = store.read("raw_observations")
if not raw.empty:
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True, format="mixed", errors="coerce")
    # Forecast-hour rows written by older versions are not historical observations.
    raw = raw.dropna(subset=["timestamp"]).loc[lambda frame: frame["timestamp"] <= now.floor("h")]
else:
    existing = source_verified_history(store.read("weather_features"))
    if not existing.empty:
        raw = existing[[
            column for column in ["timestamp", *METRIC_COLUMNS, "source", *[f"{metric}_source" for metric in METRIC_COLUMNS]]
            if column in existing
        ]].copy()
    else:
        snapshot_path = ROOT / "public" / "data.json"
        if snapshot_path.exists():
            snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
            raw = pd.DataFrame(snapshot.get("history", []))
            for metric in METRIC_COLUMNS:
                metric_sources = snapshot.get("training_sources", {}).get(metric) or sorted(TRAINING_SOURCES_BY_METRIC[metric])
                raw[f"{metric}_source"] = metric_sources[0]
            if not raw.empty:
                raw["source"] = "verified_snapshot_fallback"

store.write("raw_observations", raw)
store.write("weather_features", source_verified_history(add_features(raw)) if not raw.empty else pd.DataFrame())
store.write("provider_forecast_features", provider_forecast)
report["active_sources"] = sources
store.write_json("imputation_report", report)
print(
    f"feature pipeline: {len(raw)} historical rows retained; "
    f"{len(provider_forecast)} provider forecast rows stored separately "
    f"from {', '.join(sources)}"
)
