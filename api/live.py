"""Vercel endpoint for on-demand Islamabad model inference."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from http.server import BaseHTTPRequestHandler
from typing import Any

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents import (  # noqa: E402
    _alert_node,
    _deterministic_report,
    _forecast_node,
    _now,
    _recent_provider_window,
)
from src.config import SETTINGS  # noqa: E402
from src.data_pipeline import (  # noqa: E402
    METRIC_COLUMNS,
    TRAINING_SOURCES_BY_METRIC,
    add_features,
    run_ingestion_with_metadata,
    source_verified_history,
)
from src.store import LocalStore  # noqa: E402


def _clean(value: Any) -> Any:
    if value is None or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    return value


def _metric_snapshot(forecast: pd.DataFrame) -> dict[str, Any]:
    values = {
        metric: pd.to_numeric(forecast.get(metric, pd.Series(dtype=float)), errors="coerce").dropna()
        for metric in METRIC_COLUMNS
    }
    temperature = values["temperature"]
    precipitation = values["precipitation_mm"]
    rain = values["rain_probability"]
    return {
        "aqi": {"value": float(values["aqi"].max()) if not values["aqi"].empty else None, "unit": "US AQI", "label": "Air quality"},
        "temperature": {
            "value": float(temperature.iloc[0]) if not temperature.empty else None,
            "unit": "°C",
            "label": "Temperature",
            "low": float(temperature.min()) if not temperature.empty else None,
            "high": float(temperature.max()) if not temperature.empty else None,
        },
        "rain": {
            "value": float(precipitation.sum()) if not precipitation.empty else None,
            "unit": "mm",
            "probability": float(rain.max()) if not rain.empty else None,
            "label": "Precipitation",
        },
        "humidity": {"value": float(values["humidity"].iloc[0]) if not values["humidity"].empty else None, "unit": "%", "label": "Humidity"},
        "uv_index": {"value": float(values["uv_index"].max()) if not values["uv_index"].empty else None, "unit": "", "label": "UV index"},
        "wind": {
            "value": float(values["wind_speed"].iloc[0]) if not values["wind_speed"].empty else None,
            "unit": "km/h",
            "direction": float(values["wind_direction"].iloc[0]) if not values["wind_direction"].empty else None,
            "label": "Wind",
        },
    }


def _history_from_snapshot() -> pd.DataFrame:
    snapshot_path = ROOT / "public" / "data.json"
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    history = pd.DataFrame(snapshot.get("history", []))
    if "timestamp" not in history:
        return pd.DataFrame(columns=["timestamp", *METRIC_COLUMNS])
    for metric in METRIC_COLUMNS:
        sources = snapshot.get("training_sources", {}).get(metric) or sorted(TRAINING_SOURCES_BY_METRIC[metric])
        history[f"{metric}_source"] = sources[0]
    return source_verified_history(add_features(history))


class handler(BaseHTTPRequestHandler):
    def _respond(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(_clean(payload), ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        self._respond(405, {"error": "Use POST to request live inference."})

    def do_POST(self) -> None:
        try:
            features = _history_from_snapshot()
            provider, _, _ = run_ingestion_with_metadata()
            now = _now().floor("h")
            if _recent_provider_window(provider, now).empty:
                self._respond(503, {"error": "A complete recent 24-hour provider input window is unavailable."})
                return

            with TemporaryDirectory(prefix="agentweather-live-") as directory:
                store = LocalStore(Path(directory))
                store.write("weather_features", features)
                store.write("provider_forecast_features", provider)
                forecast_result = _forecast_node({"features": features, "store": store})
                alert_result = _alert_node({"forecast": forecast_result.get("forecast", []), "store": store})
                forecast = pd.DataFrame(forecast_result.get("forecast", []))
                if forecast.empty:
                    self._respond(503, {"error": "Live inference returned no forecast rows."})
                    return

                wide = forecast.pivot_table(index="timestamp", columns="metric", values="forecast", aggfunc="last")
                for source, suffix in (("lower", "interval_low"), ("upper", "interval_high"), ("model", "model")):
                    if source in forecast:
                        expanded = forecast.pivot_table(index="timestamp", columns="metric", values=source, aggfunc="last")
                        expanded.columns = [f"{metric}_{suffix}" for metric in expanded.columns]
                        wide = wide.join(expanded, how="left")
                wide = wide.reset_index().sort_values("timestamp")
                if "input_timestamp" in forecast:
                    input_times = forecast[["timestamp", "input_timestamp"]].drop_duplicates("timestamp")
                    wide = wide.merge(input_times, on="timestamp", how="left")
                alerts = alert_result.get("alerts", [])
                payload = {
                    "generated_at": _now().isoformat(),
                    "city": SETTINGS.city,
                    "timezone": SETTINGS.timezone,
                    "source": "Live model inference",
                    "model": "Per-metric trained models / labeled persistence fallback",
                    "forecast_input_source": "Latest 24-hour provider input window (inference only)",
                    "forecast": wide.to_dict(orient="records"),
                    "metrics": _metric_snapshot(wide),
                    "alerts": alerts,
                    "audience_advisories": alert_result.get("audience_advisories", {}),
                    "agent_decisions": store.read_jsonl("agent_decisions"),
                    "report": _deterministic_report(forecast, alerts),
                }
                self._respond(200, payload)
        except (OSError, ValueError, requests.RequestException) as exc:
            self._respond(503, {"error": f"Live inference unavailable: {type(exc).__name__}: {exc}"})
        except Exception as exc:
            self._respond(500, {"error": f"Live inference failed: {type(exc).__name__}: {exc}"})


if __name__ == "__main__":
    from http.server import HTTPServer

    HTTPServer(("127.0.0.1", 8000), handler).serve_forever()
