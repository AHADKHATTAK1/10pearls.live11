"""Export the local forecast ledger and monitoring data for the Vercel static site."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import MODELS_DIR, ROOT, SETTINGS
from src.data_pipeline import METRIC_COLUMNS, METRIC_LABELS, source_verified_history
from src.store import LocalStore


PUBLIC_DIR = ROOT / "public"
PUBLIC_DIR.mkdir(exist_ok=True)


def _number(value: object, digits: int = 2) -> float | None:
    try:
        result = float(value)  # type: ignore[arg-type]
        return round(result, digits) if np.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _json_safe(value: object) -> object:
    if value is None or value is pd.NaT:
        return None
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _public_drift(summary: dict[str, Any]) -> dict[str, Any]:
    data_drift = summary.get("data_drift") or {}
    model_drift = summary.get("model_drift") or {}
    data_threshold = SETTINGS.drift_data_threshold
    model_threshold = SETTINGS.drift_model_ratio_threshold
    return {
        "checked_at": summary.get("checked_at"),
        "events_count": summary.get("events_count", 0),
        "triggered_training": summary.get("triggered_training", False),
        "matched_forecast_target_pairs": summary.get("matched_forecast_target_pairs", summary.get("matched_forecast_actual_pairs", 0)),
        "data_drift": {
            metric: {
                "score": _number(values.get("score")),
                "threshold": data_threshold,
                "flagged": float(values.get("score", 0) or 0) >= data_threshold,
            }
            for metric, values in data_drift.items()
        },
        "model_drift": {
            metric: {
                "score": _number(values.get("ratio")),
                "threshold": model_threshold,
                "flagged": float(values.get("ratio", 0) or 0) >= model_threshold,
            }
            for metric, values in model_drift.items()
        },
    }


def _wide_forecast(store: LocalStore, features: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    now = pd.Timestamp.now(tz="UTC").floor("h")
    ledger = store.read("forecast_ledger_rows")
    if not ledger.empty and {"timestamp", "metric", "forecast"}.issubset(ledger.columns):
        ledger["timestamp"] = pd.to_datetime(ledger["timestamp"], utc=True, format="mixed", errors="coerce")
        ledger["forecast"] = pd.to_numeric(ledger["forecast"], errors="coerce")
        ledger = ledger.dropna(subset=["timestamp", "forecast"])
        if "forecast_created_at" in ledger:
            ledger["forecast_created_at"] = pd.to_datetime(ledger["forecast_created_at"], utc=True, format="mixed", errors="coerce")
            newest = ledger["forecast_created_at"].max()
            if pd.notna(newest):
                ledger = ledger.loc[ledger["forecast_created_at"] >= newest - pd.Timedelta(seconds=60)]
        ledger = ledger.loc[(ledger["timestamp"] >= now) & (ledger["timestamp"] <= now + pd.Timedelta(hours=24))]
        if not ledger.empty:
            forecast = ledger.pivot_table(index="timestamp", columns="metric", values="forecast", aggfunc="last")
            for value_column in ("lower", "upper", "model", "input_source"):
                if value_column in ledger:
                    suffix = {
                        "lower": "interval_low",
                        "upper": "interval_high",
                        "model": "model",
                        "input_source": "input_source",
                    }[value_column]
                    values = ledger.pivot_table(index="timestamp", columns="metric", values=value_column, aggfunc="last")
                    values.columns = [f"{metric}_{suffix}" for metric in values.columns]
                    forecast = forecast.join(values, how="left")
            return forecast.reset_index().sort_values("timestamp"), "Forecast Ledger"
    return pd.DataFrame(columns=["timestamp", *METRIC_COLUMNS]), "No current forecast snapshot"


def build_snapshot() -> dict[str, object]:
    store = LocalStore()
    features = source_verified_history(store.read("weather_features"))
    forecast, forecast_source = _wide_forecast(store, features)
    input_source_columns = [column for column in forecast if column.endswith("_input_source")]
    forecast_input_source = (
        str(forecast[input_source_columns].stack().dropna().iloc[-1])
        if input_source_columns and not forecast[input_source_columns].stack().dropna().empty
        else "source-verified historical inputs"
    )
    for metric in METRIC_COLUMNS:
        if metric not in forecast:
            forecast[metric] = np.nan

    latest = forecast.iloc[0] if not forecast.empty else pd.Series(dtype=object)
    temperature = pd.to_numeric(forecast["temperature"], errors="coerce").dropna()
    precipitation = pd.to_numeric(forecast["precipitation_mm"], errors="coerce").dropna()
    humidity = pd.to_numeric(forecast["humidity"], errors="coerce").dropna()
    uv = pd.to_numeric(forecast["uv_index"], errors="coerce").dropna()
    wind_speed = pd.to_numeric(forecast["wind_speed"], errors="coerce").dropna()
    rain_probability = pd.to_numeric(forecast["rain_probability"], errors="coerce").dropna()
    aqi = pd.to_numeric(forecast["aqi"], errors="coerce").dropna()
    wind_direction = pd.to_numeric(forecast["wind_direction"], errors="coerce").dropna()

    metric_cards = {
        "aqi": {"value": _number(aqi.max()) if not aqi.empty else None, "unit": "US AQI", "label": "Air quality"},
        "temperature": {"value": _number(temperature.iloc[0]) if not temperature.empty else None, "unit": "°C", "label": "Temperature", "low": _number(temperature.min()), "high": _number(temperature.max())},
        "rain": {"value": _number(precipitation.sum()), "unit": "mm", "probability": _number(rain_probability.max()), "label": "Precipitation"},
        "humidity": {"value": _number(humidity.iloc[0]) if not humidity.empty else None, "unit": "%", "label": "Humidity"},
        "uv_index": {"value": _number(uv.max()), "unit": "", "label": "UV index"},
        "wind": {"value": _number(wind_speed.iloc[0]) if not wind_speed.empty else None, "unit": "km/h", "direction": _number(wind_direction.iloc[0]) if not wind_direction.empty else None, "label": "Wind"},
    }

    history: list[dict[str, object]] = []
    if not features.empty:
        now = pd.Timestamp.now(tz="UTC")
        recent = features.loc[
            (features["timestamp"] >= now - pd.Timedelta(days=14))
            & (features["timestamp"] <= now)
        ]
        for _, row in recent.tail(336).iterrows():
            history.append({
                "timestamp": row["timestamp"],
                **{metric: _number(row.get(metric)) for metric in METRIC_COLUMNS},
            })

    stats: dict[str, object] = {}
    if not features.empty:
        now = pd.Timestamp.now(tz="UTC")
        sample = features.loc[
            (features["timestamp"] >= now - pd.Timedelta(days=30))
            & (features["timestamp"] <= now)
        ]
        for metric in METRIC_COLUMNS:
            values = pd.to_numeric(sample.get(metric, pd.Series(dtype=float)), errors="coerce").dropna()
            if not values.empty:
                stats[metric] = {
                    "count": int(values.count()),
                    "mean": _number(values.mean()),
                    "median": _number(values.median()),
                    "std": _number(values.std()),
                    "min": _number(values.min()),
                    "max": _number(values.max()),
                }

    alerts_log = store.read_jsonl("alerts")
    reports = store.read_jsonl("weather_reports")
    agent_decisions = store.read_jsonl("agent_decisions")
    agent_calls = [
        call for call in store.read_jsonl("agent_calls")
        if call.get("provider") or call.get("prompt")
    ]
    failed_calls = [
        call for call in store.read_jsonl("failed_agent_calls")
        if call.get("provider") or call.get("prompt")
    ]
    drift_events = store.read_jsonl("drift_events")
    drift_summary = store.read_json("latest_drift_summary")
    metadata_path = MODELS_DIR / "model_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    model_metrics = {
        family: {
            "status": details.get("status", "available"),
            "per_metric": details.get("per_metric", {}),
        }
        for family, details in metadata.get("metrics", {}).items()
    }
    model_metrics.setdefault("attention", {"status": "pending_validation"})
    report = reports[-1] if reports else {}
    latest_alert = alerts_log[-1] if alerts_log else {}

    return _json_safe({
        "generated_at": pd.Timestamp.now(tz="UTC"),
        "city": SETTINGS.city,
        "timezone": SETTINGS.timezone,
        "source": forecast_source,
        "forecast_input_source": forecast_input_source,
        "model": "Naive persistence fallback" if not metadata.get("artifact_path") else "Per-metric trained models / naive baseline",
        "metrics": metric_cards,
        "forecast": forecast.to_dict(orient="records"),
        "alerts": latest_alert.get("alerts", []),
        "audience_advisories": latest_alert.get("audience_advisories", {}),
        "report": report.get("report", "The weather report will appear after the first agent run."),
        "history": history,
        "eda": {"labels": METRIC_LABELS, "stats": stats},
        "agent_calls": [
            {key: call.get(key) for key in ("timestamp", "agent", "status", "latency_ms")}
            for call in agent_calls[-80:]
        ],
        "agent_decisions": [
            {key: decision.get(key) for key in ("timestamp", "agent", "action", "details")}
            for decision in agent_decisions[-80:]
        ],
        "failed_calls": [
            {key: call.get(key) for key in ("timestamp", "agent")}
            for call in failed_calls[-40:]
        ],
        "drift": _public_drift(drift_summary),
        "drift_events": [
            {key: event.get(key) for key in ("timestamp", "time", "metric", "drift_type", "action", "score", "threshold")}
            for event in drift_events[-50:]
        ],
        "model_metrics": model_metrics,
        "naive_baseline": metadata.get("validation_summary", {}).get("naive_baseline", {}),
        "selected_models": {
            metric: details.get("family")
            for metric, details in metadata.get("per_metric", {}).items()
        },
        "training_sources": metadata.get("training_sources", {}),
        "prediction_intervals": metadata.get("prediction_intervals", {}),
        "model_artifact_available": bool(metadata.get("artifact_path")),
    })


def main() -> None:
    snapshot = build_snapshot()
    destination = PUBLIC_DIR / "data.json"
    destination.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Vercel dashboard data exported: {destination} ({len(snapshot.get('forecast', []))} forecast hours)")


if __name__ == "__main__":
    main()
