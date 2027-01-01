"""Vercel endpoint for on-demand city-specific model inference."""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from http.server import BaseHTTPRequestHandler
import threading
from typing import Any

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents import (  # noqa: E402
    _report_node,
    _alert_node,
    _forecast_node,
    _now,
    _recent_provider_window,
)
from src.config import Settings  # noqa: E402
from src import agents as agents_module  # noqa: E402
from src import data_pipeline as data_pipeline_module  # noqa: E402
from src.cities import CITY_PROFILES, settings_for_city, settings_for_location  # noqa: E402
from src.data_pipeline import (  # noqa: E402
    METRIC_COLUMNS,
    TRAINING_SOURCES_BY_METRIC,
    add_features,
    fetch_open_meteo,
    run_ingestion_with_metadata,
    source_verified_history,
)
from src.explain import compute_lime_explanation, compute_shap_explanation  # noqa: E402
from src.models import load_best  # noqa: E402
from src.store import LocalStore  # noqa: E402

_CITY_SETTINGS_LOCK = threading.RLock()


@contextmanager
def _city_settings(settings):
    with _CITY_SETTINGS_LOCK:
        original_agent_settings = agents_module.SETTINGS
        original_pipeline_settings = data_pipeline_module.SETTINGS
        agents_module.SETTINGS = settings
        data_pipeline_module.SETTINGS = settings
        try:
            yield
        finally:
            agents_module.SETTINGS = original_agent_settings
            data_pipeline_module.SETTINGS = original_pipeline_settings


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


def _history_for_city(city_id: str) -> tuple[pd.DataFrame, str | None]:
    if city_id == "islamabad":
        return _history_from_snapshot(), None
    now = _now().floor("h")
    start = (now - pd.Timedelta(days=30)).date().isoformat()
    end = now.date().isoformat()
    try:
        history = fetch_open_meteo(start=start, end=end, forecast=False, timeout=5)
        return source_verified_history(add_features(history)), None
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        return pd.DataFrame(columns=["timestamp", *METRIC_COLUMNS]), f"{type(exc).__name__}: {exc}"


def _history_payload(features: pd.DataFrame, now: pd.Timestamp) -> list[dict[str, Any]]:
    if features.empty or "timestamp" not in features:
        return []
    recent = features.loc[
        (features["timestamp"] >= now - pd.Timedelta(days=14))
        & (features["timestamp"] <= now)
    ].tail(336)
    return [
        {
            "timestamp": row["timestamp"],
            **{
                metric: float(row[metric]) if pd.notna(row.get(metric)) else None
                for metric in METRIC_COLUMNS
            },
        }
        for _, row in recent.iterrows()
    ]


def _eda_payload(features: pd.DataFrame, now: pd.Timestamp) -> dict[str, Any]:
    if features.empty or "timestamp" not in features:
        return {"stats": {}}
    recent = features.loc[
        (features["timestamp"] >= now - pd.Timedelta(days=30))
        & (features["timestamp"] <= now)
    ]
    stats: dict[str, Any] = {}
    for metric in METRIC_COLUMNS:
        values = pd.to_numeric(recent.get(metric, pd.Series(dtype=float)), errors="coerce").dropna()
        if not values.empty:
            stats[metric] = {
                "count": int(values.count()),
                "mean": float(values.mean()),
                "median": float(values.median()),
                "std": float(values.std()) if len(values) > 1 else None,
                "min": float(values.min()),
                "max": float(values.max()),
            }
    return {"stats": stats}


def _sources_payload(features: pd.DataFrame) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for metric in METRIC_COLUMNS:
        column = f"{metric}_source"
        sources = (
            sorted(features[column].dropna().astype(str).unique().tolist())
            if column in features
            else []
        )
        if sources:
            result[metric] = sources
    return result


def _request_city(handler: BaseHTTPRequestHandler) -> tuple[str, Settings]:
    headers = getattr(handler, "headers", {})
    content_length = int(headers.get("Content-Length", "0") or "0")
    if content_length < 0:
        raise ValueError("Content-Length cannot be negative.")
    if content_length > 2048:
        raise ValueError("Request body is too large.")
    body = handler.rfile.read(content_length) if content_length else b""
    if not body:
        default_settings = settings_for_city("islamabad")
        if default_settings is None:
            raise ValueError("Default city configuration is unavailable.")
        return "islamabad", default_settings
    payload = json.loads(body)
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object.")
    location = payload.get("location")
    if location is not None:
        if not isinstance(location, dict):
            raise ValueError("Location must be a JSON object.")
        name = str(location.get("name") or "").strip()
        try:
            latitude = float(location.get("latitude"))
            longitude = float(location.get("longitude"))
        except (TypeError, ValueError) as exc:
            raise ValueError("Location coordinates must be numbers.") from exc
        timezone = str(location.get("timezone") or "")
        try:
            settings = settings_for_location(name, latitude, longitude, timezone)
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        return "worldwide", settings
    city_id = str(payload.get("city_id") or "islamabad").strip().lower()
    if city_id not in CITY_PROFILES:
        raise ValueError("Choose a supported city.")
    settings = settings_for_city(city_id)
    if settings is None:
        raise ValueError("Choose a supported city.")
    return city_id, settings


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
            try:
                city_id, city_settings = _request_city(self)
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                self._respond(400, {"error": f"Invalid city request: {exc}"})
                return

            with _city_settings(city_settings):
                features, history_error = _history_for_city(city_id)
                provider, _, ingestion_report = run_ingestion_with_metadata(timeout=5)
                now = _now().floor("h")
                if _recent_provider_window(provider, now).empty:
                    self._respond(503, {"error": f"A complete recent 24-hour provider input window is unavailable for {city_settings.city}."})
                    return

                with TemporaryDirectory(prefix="agentweather-live-") as directory:
                    store = LocalStore(Path(directory))
                    store.write("weather_features", features)
                    store.write("provider_forecast_features", provider)
                    forecast_result = _forecast_node({"features": features, "store": store})
                    alert_result = _alert_node({"forecast": forecast_result.get("forecast", []), "store": store})
                    forecast = pd.DataFrame(forecast_result.get("forecast", []))
                    if forecast.empty:
                        self._respond(503, {"error": f"Live inference returned no forecast rows for {city_settings.city}."})
                        return

                    report_result = _report_node({
                        "store": store,
                        "forecast": forecast_result.get("forecast", []),
                        "alerts": alert_result.get("alerts", []),
                        "audience_advisories": alert_result.get("audience_advisories", {}),
                        "force_report": True,
                        "groq_timeout": 10,
                    })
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

                    model_bundle, model_metadata = load_best()
                    shap_result, shap_status = compute_shap_explanation(
                        model_bundle, model_metadata, features.tail(168), "temperature"
                    )
                    lime_result, lime_status = compute_lime_explanation(
                        model_bundle, model_metadata, features.tail(168), "temperature"
                    )
                    shap_payload: dict[str, Any] = {"metric": "temperature", "status": "ok" if shap_result else shap_status}
                    if shap_result:
                        shap_payload.update({
                            "method": shap_result["method"],
                            "base_value": shap_result["base_value"],
                            "predicted_value": shap_result["predicted_value"],
                            "top_feature": shap_result["top_feature"],
                            "global_importance": shap_result["global_importance"].to_dict(orient="records"),
                            "local_explanation": shap_result["local_explanation"].to_dict(orient="records"),
                        })
                    lime_payload: dict[str, Any] = {"metric": "temperature", "status": "ok" if lime_result else lime_status}
                    if lime_result:
                        lime_payload.update({
                            "method": lime_result["method"],
                            "predicted_value": lime_result["predicted_value"],
                            "local_explanation": lime_result["local_explanation"].to_dict(orient="records"),
                        })

                    report_records = store.read_jsonl("weather_reports")
                    report_status = report_records[-1].get("status", "unavailable") if report_records else "unavailable"
                    model_metrics = {
                        family: {
                            "status": details.get("status", "available"),
                            "per_metric": details.get("per_metric", {}),
                        }
                        for family, details in model_metadata.get("metrics", {}).items()
                    }
                    drift = {
                        "checked_at": _now().isoformat(),
                        "events_count": 0,
                        "triggered_training": False,
                        "matched_forecast_target_pairs": 0,
                        "stale": True,
                        "data_drift": {},
                        "model_drift": {},
                    }
                    payload = {
                        "generated_at": _now().isoformat(),
                        "city": city_settings.city,
                        "city_id": city_id,
                        "city_live": True,
                        "timezone": city_settings.timezone,
                        "source": "Live Open-Meteo inputs and model inference",
                        "model": "Per-metric models / labeled persistence fallback",
                        "model_note": (
                            "Model scores are validated on Islamabad history; this city uses the shared model and is not locally calibrated."
                            if city_id != "islamabad"
                            else "Model scores are validated on Islamabad history."
                        ),
                        "forecast_input_source": "Latest 24-hour provider input window (inference only)",
                        "forecast": wide.to_dict(orient="records"),
                        "metrics": _metric_snapshot(wide),
                        "alerts": alert_result.get("alerts", []),
                        "audience_advisories": alert_result.get("audience_advisories", {}),
                        "report": report_result.get("report", ""),
                        "report_status": report_status,
                        "history": _history_payload(features, now),
                        "history_status": "source_verified" if not features.empty else "unavailable",
                        "eda": _eda_payload(features, now),
                        "training_sources": _sources_payload(features),
                        "agent_decisions": store.read_jsonl("agent_decisions"),
                        "agent_calls": [
                            {key: call.get(key) for key in ("timestamp", "agent", "status", "latency_ms")}
                            for call in store.read_jsonl("agent_calls")
                        ],
                        "failed_calls": [
                            {key: call.get(key) for key in ("timestamp", "agent")}
                            for call in store.read_jsonl("failed_agent_calls")
                        ],
                        "model_metrics": model_metrics,
                        "naive_baseline": model_metadata.get("validation_summary", {}).get("naive_baseline", {}),
                        "selected_models": {
                            metric: details.get("family")
                            for metric, details in model_metadata.get("per_metric", {}).items()
                        },
                        "prediction_intervals": model_metadata.get("prediction_intervals", {}),
                        "model_artifact_available": bool(model_metadata.get("artifact_path")),
                        "shap_explanation": shap_payload,
                        "lime_explanation": lime_payload,
                        "drift": drift,
                        "drift_events": [],
                        "api_failures": [
                            {
                                "service": service,
                                "timestamp": _now().isoformat(),
                                "error_type": str(error).split(":", 1)[0],
                                "fallback": "Open-Meteo remains available as the primary source.",
                            }
                            for service, error in ingestion_report.get("source_errors", {}).items()
                        ] + (
                            [{
                                "service": "historical_archive",
                                "timestamp": _now().isoformat(),
                                "error_type": history_error.split(":", 1)[0],
                                "fallback": "Live forecast remains available; history is omitted.",
                            }]
                            if history_error
                            else []
                        ),
                    }
                    self._respond(200, payload)
        except (OSError, ValueError, requests.RequestException) as exc:
            self._respond(503, {"error": f"Live inference unavailable: {type(exc).__name__}: {exc}"})
        except Exception as exc:
            self._respond(500, {"error": f"Live inference failed: {type(exc).__name__}: {exc}"})


if __name__ == "__main__":
    from http.server import HTTPServer

    HTTPServer(("127.0.0.1", 8000), handler).serve_forever()
