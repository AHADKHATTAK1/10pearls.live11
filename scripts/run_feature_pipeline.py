from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_pipeline import METRIC_COLUMNS, add_features, run_ingestion_with_metadata
from src.store import LocalStore
import pandas as pd

store = LocalStore()
features, sources, report = run_ingestion_with_metadata()
raw_columns = [column for column in ["timestamp", *METRIC_COLUMNS, "source"] if column in features]
raw = store.read("raw_observations")
combined = pd.concat([raw, features[raw_columns]], ignore_index=True)
combined["timestamp"] = pd.to_datetime(combined["timestamp"], utc=True, errors="coerce")
combined = combined.dropna(subset=["timestamp"]).sort_values("timestamp").drop_duplicates("timestamp", keep="last")
store.write("raw_observations", combined)
store.write("weather_features", add_features(combined))
report["active_sources"] = sources
store.write_json("imputation_report", report)
print(f"feature pipeline: {len(features)} hourly rows; {len(combined)} stored timestamps from {', '.join(sources)}")
