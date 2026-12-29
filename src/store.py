from pathlib import Path
import json
import pandas as pd
from .config import DATA_DIR

FORECAST_LEDGER_RETENTION_DAYS = 120


class LocalStore:
    def __init__(self, root: Path = DATA_DIR):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
    def _csv(self, name): return self.root / f"{name}.csv"
    def _json(self, name): return self.root / f"{name}.json"
    def _jsonl(self, name): return self.root / f"{name}.jsonl"
    def read(self, name):
        path = self._csv(name)
        if path.exists():
            return pd.read_csv(path)
        try:
            from .hopsworks_store import read_feature_group
            cloud = read_feature_group(name)
            return cloud if cloud is not None else pd.DataFrame()
        except Exception:
            return pd.DataFrame()
    def write(self, name, frame):
        frame.to_csv(self._csv(name), index=False)
        if name in {"raw_observations", "weather_features", "forecast_ledger_rows"}:
            try:
                from .hopsworks_store import sync_frame
                sync_frame(name, frame)
            except Exception:
                pass
    def append(self, name, frame):
        combined = pd.concat([self.read(name), frame], ignore_index=True)
        if name == "forecast_ledger_rows" and "timestamp" in combined:
            timestamps = pd.to_datetime(combined["timestamp"], utc=True, format="mixed", errors="coerce")
            cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=FORECAST_LEDGER_RETENTION_DAYS)
            combined = combined.loc[timestamps.isna() | (timestamps >= cutoff)].reset_index(drop=True)
        self.write(name, combined)
    def read_json(self, name):
        path = self._json(name)
        if not path.exists(): return {}
        try: return json.loads(path.read_text(encoding="utf-8"))
        except Exception: return {}
    def write_json(self, name, value): self._json(name).write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
    def read_jsonl(self, name):
        path = self._jsonl(name)
        if not path.exists(): return []
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            try: rows.append(json.loads(line))
            except Exception: pass
        return rows
    def append_jsonl(self, name, value):
        with self._jsonl(name).open("a", encoding="utf-8") as f:
            f.write(json.dumps(value, default=str) + "\n")
        try:
            from .hopsworks_store import sync_log
            sync_log(name, value)
        except Exception:
            pass
