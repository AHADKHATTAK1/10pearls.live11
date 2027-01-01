"""Optional Hopsworks Feature Store and Model Registry adapter.

Local CSV/JSONL persistence remains the offline fallback. Cloud failures never
discard local writes, and Hopsworks is only contacted when credentials exist.
"""
from __future__ import annotations

import json
import os
import uuid
from typing import Any

import pandas as pd

_PROJECT: Any = None
_LAST_ERROR = ""


def is_configured() -> bool:
    return bool(os.getenv("HOPSWORKS_API_KEY", "").strip() and os.getenv("HOPSWORKS_PROJECT", "").strip())


def last_error() -> str:
    return _LAST_ERROR


def _project() -> Any:
    global _PROJECT, _LAST_ERROR
    if _PROJECT is not None:
        return _PROJECT
    if not is_configured():
        raise RuntimeError("HOPSWORKS_API_KEY and HOPSWORKS_PROJECT are required.")
    try:
        import hopsworks
    except ImportError as exc:
        _LAST_ERROR = "Hopsworks SDK is not installed."
        raise RuntimeError(_LAST_ERROR) from exc
    _PROJECT = hopsworks.login(
        api_key_value=os.environ["HOPSWORKS_API_KEY"],
        project=os.environ["HOPSWORKS_PROJECT"],
        host=os.getenv("HOPSWORKS_HOST", "eu-west.cloud.hopsworks.ai"),
        port=int(os.getenv("HOPSWORKS_PORT", "443")),
    )
    return _PROJECT


def sync_frame(name: str, frame: pd.DataFrame, primary_key: list[str] | None = None, event_time: str = "timestamp") -> bool:
    global _LAST_ERROR
    if not is_configured() or frame.empty:
        return False
    try:
        data = frame.copy()
        if event_time in data:
            data[event_time] = pd.to_datetime(data[event_time], utc=True, format="mixed", errors="coerce")
        keys = primary_key or ([event_time] if event_time in data else [])
        if not keys:
            raise ValueError(f"Feature group {name} requires a primary key.")
        fs = _project().get_feature_store()
        group = fs.get_or_create_feature_group(
            name=name.lower().replace("-", "_")[:63],
            version=1,
            primary_key=keys,
            event_time=event_time if event_time in data else None,
            online_enabled=False,
            description=f"AgentWeather {name} mirror",
        )
        group.insert(data)
        _LAST_ERROR = ""
        return True
    except Exception as exc:
        _LAST_ERROR = f"{type(exc).__name__}: {exc}"
        return False


def sync_log(record_type: str, value: dict[str, Any]) -> bool:
    row = {
        "id": uuid.uuid4().hex,
        "timestamp": pd.Timestamp.now(tz="UTC"),
        "record_type": record_type[:80],
        "payload": json.dumps(value, ensure_ascii=False, default=str)[:12000],
    }
    return sync_frame("agentweather_logs", pd.DataFrame([row]), primary_key=["id"])


def read_feature_group(name: str, version: int = 1) -> pd.DataFrame | None:
    global _LAST_ERROR
    if not is_configured():
        return None
    try:
        group = _project().get_feature_store().get_feature_group(name=name, version=version)
        if group is None:
            _LAST_ERROR = f"Feature group {name} version {version} was not found."
            return None
        data = group.read()
        if isinstance(data, pd.DataFrame):
            _LAST_ERROR = ""
            return data
        _LAST_ERROR = ""
        return pd.DataFrame(data)
    except Exception as exc:
        _LAST_ERROR = f"{type(exc).__name__}: {exc}"
        return None


def register_model(model_dir: str, metrics: dict[str, Any], model_name: str = "agentweather_forecast") -> bool:
    global _LAST_ERROR
    if not is_configured():
        return False
    try:
        registry = _project().get_model_registry()
        model = registry.python.create_model(
            name=model_name,
            metrics=metrics,
            description="Per-metric 24-hour weather forecasting model bundle.",
        )
        model.save(model_dir)
        _LAST_ERROR = ""
        return True
    except Exception as exc:
        _LAST_ERROR = f"{type(exc).__name__}: {exc}"
        return False
