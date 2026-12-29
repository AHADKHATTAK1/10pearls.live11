from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_pipeline import add_features, run_ingestion_with_metadata, source_verified_history
from src.store import LocalStore

store = LocalStore()
provider_forecast, sources, report = run_ingestion_with_metadata()
now = pd.Timestamp.now(tz="UTC")
raw = store.read("raw_observations")
if not raw.empty:
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True, format="mixed", errors="coerce")
    # Forecast-hour rows written by older versions are not historical observations.
    raw = raw.dropna(subset=["timestamp"]).loc[lambda frame: frame["timestamp"] <= now.floor("h")]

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
