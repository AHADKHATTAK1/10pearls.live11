from pathlib import Path
import json
import logging
import pandas as pd
from .config import DATA_DIR

FORECAST_LEDGER_RETENTION_DAYS = 120
LOGGER = logging.getLogger(__name__)


class LocalStore:
    def __init__(self, root: Path = DATA_DIR):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.frame_root = self.root / "local_frames"
    def _frame_json(self, name): return self.frame_root / f"{name}.json"
    def _legacy_csv(self, name): return self.root / f"{name}.csv"
    def _json(self, name): return self.root / f"{name}.json"
    def _jsonl(self, name): return self.root / f"{name}.jsonl"

    def _read_local_frame(self, name):
        frame_path = self._frame_json(name)
        legacy_path = self._legacy_csv(name)
        if frame_path.exists():
            frame = pd.read_json(frame_path, orient="table")
            if legacy_path.exists():
                legacy_path.unlink()
            return frame
        if legacy_path.exists():
            frame = pd.read_csv(legacy_path)
            self._write_local_frame(name, frame)
            return frame
        return pd.DataFrame()

    def _write_local_frame(self, name, frame):
        self.frame_root.mkdir(parents=True, exist_ok=True)
        frame.to_json(self._frame_json(name), orient="table", date_format="iso")
        legacy_path = self._legacy_csv(name)
        if legacy_path.exists():
            legacy_path.unlink()

    def read(self, name):
        if name == "provider_forecast_features":
            # Use this run's freshly ingested provider window instead of an eventually consistent cloud copy.
            local = self._read_local_frame(name)
            if not local.empty:
                return local
        cloud = None
        try:
            from .hopsworks_store import is_configured, read_feature_group
            if is_configured():
                cloud = read_feature_group(name)
                if cloud is not None and not cloud.empty:
                    if self._legacy_csv(name).exists():
                        self._read_local_frame(name)
                    return cloud
                from .hopsworks_store import last_error
                if last_error():
                    self._record_persistence_failure("read", name, last_error())
        except Exception as exc:
            self._record_persistence_failure("read", name, f"{type(exc).__name__}: {exc}")
        local = self._read_local_frame(name)
        if not local.empty:
            return local
        return cloud if cloud is not None else pd.DataFrame()

    def _record_persistence_failure(self, operation, name, error):
        LOGGER.warning("Hopsworks %s failed for %s; using the local fallback: %s", operation, name, error)
        record = {
            "timestamp": pd.Timestamp.now(tz="UTC").isoformat(),
            "operation": operation,
            "name": name,
            "error": error,
        }
        with self._jsonl("persistence_failures").open("a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")

    def write(self, name, frame):
        self._write_local_frame(name, frame)
        if name in {"raw_observations", "weather_features", "provider_forecast_features", "forecast_ledger_rows"}:
            try:
                from .hopsworks_store import is_configured, last_error, sync_frame
                if is_configured() and not frame.empty and not sync_frame(name, frame):
                    self._record_persistence_failure("write", name, last_error() or "sync_frame returned false")
            except Exception as exc:
                self._record_persistence_failure("write", name, f"{type(exc).__name__}: {exc}")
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
            from .hopsworks_store import is_configured, last_error
            if is_configured() and not sync_log(name, value):
                self._record_persistence_failure("write_log", name, last_error() or "sync_log returned false")
        except Exception as exc:
            self._record_persistence_failure("write_log", name, f"{type(exc).__name__}: {exc}")
