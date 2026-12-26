"""Four-node LangGraph forecasting and monitoring workflow.

The local CSV/JSONL ledger is the durable source of truth. LangGraph is used
when installed; a sequential fallback keeps the dashboard usable offline.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
import time
from typing import Any, TypedDict

import numpy as np
import pandas as pd
import requests

from .config import SETTINGS
from .data_pipeline import METRIC_COLUMNS
from .models import load_best
from .store import LocalStore

HORIZON = 24


class AgentState(TypedDict, total=False):
    features: pd.DataFrame
    force_report: bool
    previous_state: dict[str, Any]
    forecast: list[dict[str, Any]]
    alerts: list[dict[str, Any]]
    audience_advisories: dict[str, list[str]]
    report: str
    new_alert: bool
    drift: dict[str, Any]
    triggered_training: bool
    engine: str


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def _log_decision(store: LocalStore, agent: str, action: str, details: dict[str, Any]) -> None:
    store.append_jsonl("agent_decisions", {
        "timestamp": _now().isoformat(),
        "agent": agent,
        "action": action,
        "details": details,
    })


def _normalise_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    if "timestamp" not in result:
        return pd.DataFrame()
    result["timestamp"] = pd.to_datetime(result["timestamp"], utc=True, errors="coerce")
    result = result.dropna(subset=["timestamp"]).sort_values("timestamp").drop_duplicates("timestamp", keep="last")
    return result.reset_index(drop=True)


def _bounded(metric: str, value: float) -> float:
    if not math.isfinite(value):
        return value
    if metric == "aqi":
        return float(np.clip(value, 0, 500))
    if metric in {"rain_probability", "humidity"}:
        return float(np.clip(value, 0, 100))
    if metric == "uv_index":
        return float(np.clip(value, 0, 20))
    if metric in {"precipitation_mm", "wind_speed"}:
        return max(0.0, value)
    if metric == "wind_direction":
        return value % 360.0
    if metric == "temperature":
        return float(np.clip(value, -80, 65))
    return value


def _future_model_predictions(
    metric: str,
    observed: pd.DataFrame,
    bundle: dict[str, Any] | None,
) -> tuple[list[float], str]:
    values = pd.to_numeric(observed.get(metric, pd.Series(dtype=float)), errors="coerce").dropna()
    if bundle and len(observed) >= 24:
        entry = bundle.get("models", {}).get(metric, {})
        family, estimator = entry.get("family"), entry.get("estimator")
        feature_cols = bundle.get("feature_cols", [])
        try:
            if family in {"ridge", "random_forest"} and estimator is not None:
                matrix = observed.reindex(columns=feature_cols).apply(pd.to_numeric, errors="coerce")
                matrix = matrix.replace([np.inf, -np.inf], np.nan).fillna(matrix.median()).fillna(0.0)
                prediction = np.asarray(estimator.predict(matrix.tail(HORIZON).to_numpy(dtype=float)), dtype=float).reshape(-1)
                if len(prediction) == HORIZON:
                    return [_bounded(metric, float(item)) for item in prediction], str(family)
            if family == "sarimax" and estimator is not None:
                prediction = np.asarray(estimator.forecast(steps=HORIZON), dtype=float).reshape(-1)
                if len(prediction) == HORIZON:
                    return [_bounded(metric, float(item)) for item in prediction], str(family)
            if family in {"lstm", "attention"} and estimator is not None:
                matrix = observed.reindex(columns=feature_cols).apply(pd.to_numeric, errors="coerce")
                matrix = matrix.replace([np.inf, -np.inf], np.nan).fillna(matrix.median()).fillna(0.0).to_numpy(dtype=float)
                if len(matrix) >= 2 * HORIZON - 1:
                    sequences = np.stack([matrix[i - HORIZON + 1:i + 1] for i in range(len(matrix) - HORIZON, len(matrix))])
                    prediction = np.asarray(estimator.predict_sequences(sequences), dtype=float).reshape(-1)
                    if len(prediction) == HORIZON:
                        return [_bounded(metric, float(item)) for item in prediction], str(family)
        except Exception:
            pass
    if values.empty:
        return [float("nan")] * HORIZON, "unavailable"
    # A same-hour persistence baseline keeps the fallback transparent and stable.
    history = values.tail(HORIZON).to_numpy(dtype=float)
    if len(history) < HORIZON:
        history = np.pad(history, (HORIZON - len(history), 0), mode="edge")
    return [_bounded(metric, float(item)) for item in history], "naive_24h"


def _forecast_node(state: AgentState) -> dict[str, Any]:
    store = LocalStore()
    all_features = _normalise_features(state.get("features", pd.DataFrame()))
    if all_features.empty:
        all_features = _normalise_features(store.read("weather_features"))
    now = _now().floor("h")
    observed = all_features.loc[all_features["timestamp"] <= now].copy()
    provider_future = all_features.loc[(all_features["timestamp"] > now) & (all_features["timestamp"] <= now + pd.Timedelta(hours=HORIZON))].copy()
    bundle, _ = load_best()
    model_predictions: dict[str, list[float]] = {}
    model_names: dict[str, str] = {}
    for metric in METRIC_COLUMNS:
        model_predictions[metric], model_names[metric] = _future_model_predictions(metric, observed, bundle)

    next_hours = pd.date_range(now + pd.Timedelta(hours=1), periods=HORIZON, freq="h", tz="UTC")
    provider_future = provider_future.set_index("timestamp") if not provider_future.empty else pd.DataFrame()
    created_at = _now().isoformat()
    rows: list[dict[str, Any]] = []
    for index, timestamp in enumerate(next_hours):
        for metric in METRIC_COLUMNS:
            prediction = model_predictions[metric][index]
            family = model_names[metric]
            if (not math.isfinite(prediction) or family == "naive_24h") and not provider_future.empty and timestamp in provider_future.index:
                raw_value = pd.to_numeric(pd.Series([provider_future.loc[timestamp].get(metric)]), errors="coerce").iloc[0]
                if pd.notna(raw_value):
                    prediction, family = _bounded(metric, float(raw_value)), "open_meteo_forecast"
            if not math.isfinite(prediction):
                values = pd.to_numeric(observed.get(metric, pd.Series(dtype=float)), errors="coerce").dropna()
                prediction = _bounded(metric, float(values.iloc[-1])) if not values.empty else float("nan")
                family = "last_observation_fallback"
            rows.append({
                "timestamp": timestamp.isoformat(),
                "forecast_created_at": created_at,
                "metric": metric,
                "forecast": prediction,
                "model": family,
            })

    forecast_frame = pd.DataFrame(rows)
    store.append("forecast_ledger_rows", forecast_frame)
    forecast = forecast_frame.to_dict(orient="records")
    _log_decision(store, "forecast", "forecast_written", {
        "created_at": created_at,
        "rows": len(forecast),
        "models": model_names,
        "observations": len(observed),
    })
    return {"forecast": forecast, "engine": "langgraph"}


def _alert_rules(forecast: pd.DataFrame) -> list[dict[str, Any]]:
    if forecast.empty:
        return []
    forecast = forecast.copy()
    forecast["forecast"] = pd.to_numeric(forecast["forecast"], errors="coerce")
    rules: list[tuple[str, str, str, float, str, str]] = [
        ("aqi", "critical", "Air quality hazardous", 200, "US AQI reaches {value:.0f}; reduce exposure and avoid strenuous outdoor activity.", "general"),
        ("aqi", "high", "Air quality unhealthy for sensitive groups", 151, "US AQI reaches {value:.0f}; sensitive groups should limit prolonged outdoor exertion.", "sensitive"),
        ("temperature", "critical", "Extreme heat", 40, "Temperature reaches {value:.1f} °C; hydrate, seek shade and schedule outdoor work carefully.", "general"),
        ("temperature", "high", "Cold conditions", -5, "Temperature falls to {value:.1f} °C; dress warmly and protect vulnerable people.", "cold"),
        ("precipitation_mm", "high", "Heavy rain possible", 10, "Hourly precipitation reaches {value:.1f} mm; watch for waterlogging and slippery roads.", "rain"),
        ("rain_probability", "advisory", "High rain probability", 70, "Rain probability reaches {value:.0f}%; carry rain protection and plan travel accordingly.", "rain"),
        ("humidity", "advisory", "Very high humidity", 90, "Humidity reaches {value:.0f}%; take rest breaks and stay hydrated during outdoor work.", "humid"),
        ("humidity", "advisory", "Very low humidity", 20, "Humidity falls to {value:.0f}%; drink water and consider skin/eye irritation precautions.", "dry"),
        ("uv_index", "high", "High UV exposure", 8, "UV index reaches {value:.1f}; use shade, protective clothing and sunscreen.", "uv"),
        ("wind_speed", "high", "Strong winds", 40, "Wind reaches {value:.1f} km/h; secure loose items and use care outdoors.", "wind"),
    ]
    alerts: list[dict[str, Any]] = []
    for metric, severity, title, threshold, message, kind in rules:
        values = forecast.loc[forecast["metric"] == metric, "forecast"].dropna()
        if values.empty:
            continue
        if kind == "cold":
            matching = values[values <= threshold]
            value = matching.min() if not matching.empty else None
        elif kind in {"humid", "dry"}:
            matching = values[values >= threshold] if kind == "humid" else values[values <= threshold]
            value = matching.max() if kind == "humid" and not matching.empty else (matching.min() if not matching.empty else None)
        else:
            matching = values[values >= threshold]
            value = matching.max() if not matching.empty else None
        if value is None:
            continue
        alerts.append({
            "metric": metric,
            "severity": severity,
            "title": title,
            "threshold": threshold,
            "value": float(value),
            "message": message.format(value=float(value)),
            "audience": "sensitive groups" if kind == "sensitive" else "general public",
        })
    return alerts


def _alert_node(state: AgentState) -> dict[str, Any]:
    store = LocalStore()
    forecast = pd.DataFrame(state.get("forecast", []))
    alerts = _alert_rules(forecast)
    advisories = {
        "general_public": [a["message"] for a in alerts if a["severity"] in {"critical", "high"}],
        "sensitive_groups": [a["message"] for a in alerts if a["metric"] == "aqi" or a["metric"] == "temperature" or a["metric"] == "uv_index"],
        "outdoor_workers": [a["message"] for a in alerts if a["metric"] in {"temperature", "precipitation_mm", "rain_probability", "humidity", "uv_index", "wind_speed", "aqi"}],
    }
    signature = sorted((item["metric"], item["title"], item["severity"]) for item in alerts)
    previous = store.read_jsonl("alerts")
    previous_signature = previous[-1].get("signature", []) if previous else []
    new_alert = signature != previous_signature or not previous
    record = {
        "timestamp": _now().isoformat(),
        "alerts": alerts,
        "audience_advisories": advisories,
        "signature": signature,
        "new_alert": new_alert,
    }
    store.append_jsonl("alerts", record)
    _log_decision(store, "alert", "alert_set_evaluated", {
        "alert_count": len(alerts),
        "new_alert": new_alert,
        "audience_counts": {key: len(value) for key, value in advisories.items()},
    })
    return {"alerts": alerts, "audience_advisories": advisories, "new_alert": new_alert}


def _call_groq(prompt: str, store: LocalStore) -> str | None:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        return None
    model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
    started = time.perf_counter()
    record: dict[str, Any] = {
        "timestamp": _now().isoformat(),
        "agent": "weather_report",
        "provider": "groq",
        "model": model,
        "prompt": prompt,
        "response": "",
    }
    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": "Write a concise, factual weather news bulletin. Do not invent observations; label forecasts as forecasts. Mention alerts and practical advice."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.35,
                "max_tokens": 420,
            },
            timeout=25,
        )
        response.raise_for_status()
        text = response.json()["choices"][0]["message"]["content"].strip()
        record.update(response=text, status="success", latency_ms=round((time.perf_counter() - started) * 1000))
        store.append_jsonl("agent_calls", record)
        return text or None
    except Exception as exc:
        record.update(status="failed", latency_ms=round((time.perf_counter() - started) * 1000), error=f"{type(exc).__name__}: {exc}")
        store.append_jsonl("agent_calls", record)
        store.append_jsonl("failed_agent_calls", record)
        return None


def _deterministic_report(forecast: pd.DataFrame, alerts: list[dict[str, Any]]) -> str:
    forecast = forecast.copy()
    forecast["forecast"] = pd.to_numeric(forecast["forecast"], errors="coerce")
    def value(metric: str, which: str = "first") -> float | None:
        values = forecast.loc[forecast["metric"] == metric, "forecast"].dropna()
        if values.empty:
            return None
        return float(values.iloc[0] if which == "first" else values.max())
    temp, aqi = value("temperature"), value("aqi", "max")
    rain, pop = value("precipitation_mm", "max"), value("rain_probability", "max")
    humidity, uv = value("humidity"), value("uv_index", "max")
    wind = value("wind_speed", "max")
    parts = [f"The 24-hour outlook for {SETTINGS.city} points to changing local conditions."]
    if temp is not None: parts.append(f"Temperatures are forecast near {temp:.1f} °C in the first hour.")
    if aqi is not None: parts.append(f"Forecast US AQI peaks near {aqi:.0f}.")
    if rain is not None or pop is not None: parts.append(f"Rainfall may reach {rain or 0:.1f} mm in an hour, with precipitation probability up to {pop or 0:.0f}%.")
    if humidity is not None: parts.append(f"Humidity starts near {humidity:.0f}%.")
    if uv is not None: parts.append(f"UV index may peak near {uv:.1f}.")
    if wind is not None: parts.append(f"Winds may reach {wind:.1f} km/h.")
    if alerts:
        parts.append("Advisory: " + "; ".join(item["message"] for item in alerts[:3]))
    else:
        parts.append("No configured hazard thresholds were crossed in this forecast window.")
    return " ".join(parts)


def _report_node(state: AgentState) -> dict[str, Any]:
    store = LocalStore()
    should_write = bool(state.get("force_report") or state.get("new_alert"))
    reports = store.read_jsonl("weather_reports")
    if not should_write and reports:
        return {"report": str(reports[-1].get("report", ""))}
    forecast = pd.DataFrame(state.get("forecast", []))
    compact = forecast.groupby("metric", as_index=False)["forecast"].agg(["min", "max", "mean"]).reset_index().to_dict(orient="records") if not forecast.empty else []
    prompt = json.dumps({
        "city": SETTINGS.city,
        "forecast_metrics_min_max_average": compact,
        "alerts": state.get("alerts", []),
        "audience_advisories": state.get("audience_advisories", {}),
        "instruction": "Create a short news-style weather report for the next 24 hours, with clear source uncertainty and useful advice.",
    }, ensure_ascii=False)
    report = _call_groq(prompt, store)
    status = "llm" if report else "deterministic_fallback"
    report = report or _deterministic_report(forecast, state.get("alerts", []))
    record = {"timestamp": _now().isoformat(), "report": report, "status": status, "alerts": state.get("alerts", [])}
    store.append_jsonl("weather_reports", record)
    _log_decision(store, "weather_report", "report_written", {"status": status, "alert_count": len(state.get("alerts", []))})
    return {"report": report}


def _ks_statistic(reference: np.ndarray, live: np.ndarray) -> float:
    if not len(reference) or not len(live):
        return 0.0
    points = np.sort(np.unique(np.concatenate([reference, live])))
    ref_cdf = np.searchsorted(np.sort(reference), points, side="right") / len(reference)
    live_cdf = np.searchsorted(np.sort(live), points, side="right") / len(live)
    return float(np.max(np.abs(ref_cdf - live_cdf)))


def _data_drift(frame: pd.DataFrame, metadata: dict[str, Any]) -> dict[str, dict[str, float]]:
    if len(frame) < 48:
        return {}
    baseline = metadata.get("data_baseline", {})
    reference_frame = frame.iloc[:-24]
    live_frame = frame.tail(24)
    result: dict[str, dict[str, float]] = {}
    for metric in METRIC_COLUMNS:
        live = pd.to_numeric(live_frame.get(metric, pd.Series(dtype=float)), errors="coerce").dropna().to_numpy(dtype=float)
        hist = pd.to_numeric(reference_frame.get(metric, pd.Series(dtype=float)), errors="coerce").dropna().tail(720).to_numpy(dtype=float)
        if len(live) < 6 or len(hist) < 24:
            continue
        stats = baseline.get(metric, {})
        mean = float(stats.get("mean", np.mean(hist)))
        std = max(float(stats.get("std", np.std(hist))), 1e-6)
        z_shift = float((np.mean(live) - mean) / std)
        ks = _ks_statistic(hist, live)
        result[metric] = {
            "z_shift": z_shift,
            "ks_stat": ks,
            "train_mean": mean,
            "live_mean": float(np.mean(live)),
            "score": max(abs(z_shift), ks),
        }
    return result


def _model_drift(store: LocalStore, frame: pd.DataFrame, metadata: dict[str, Any]) -> tuple[dict[str, dict[str, float]], int]:
    ledger = store.read("forecast_ledger_rows")
    if ledger.empty or not {"timestamp", "metric", "forecast"}.issubset(ledger.columns):
        return {}, 0
    actual = frame.copy()
    actual["timestamp"] = pd.to_datetime(actual["timestamp"], utc=True, errors="coerce").dt.floor("h")
    actual = actual.dropna(subset=["timestamp"]).drop_duplicates("timestamp", keep="last").set_index("timestamp")
    ledger["timestamp"] = pd.to_datetime(ledger["timestamp"], utc=True, errors="coerce").dt.floor("h")
    ledger["forecast"] = pd.to_numeric(ledger["forecast"], errors="coerce")
    if "forecast_created_at" in ledger:
        ledger["forecast_created_at"] = pd.to_datetime(ledger["forecast_created_at"], utc=True, errors="coerce")
    now = _now().floor("h")
    ledger = ledger.dropna(subset=["timestamp", "forecast"])
    ledger = ledger.loc[ledger["timestamp"] <= now]
    validation = metadata.get("per_metric", {})
    if not validation:
        validation = metadata.get("validation_summary", {}).get("per_metric", {})
    output: dict[str, dict[str, float]] = {}
    pairs = 0
    for metric in METRIC_COLUMNS:
        if metric not in actual:
            continue
        rows = ledger.loc[ledger["metric"] == metric].copy()
        if rows.empty:
            continue
        if "forecast_created_at" in rows:
            rows = rows.loc[rows["forecast_created_at"] <= rows["timestamp"]]
            rows = rows.sort_values("forecast_created_at").groupby("timestamp", as_index=False).tail(1)
        rows = rows.tail(48)
        observed: list[float] = []
        predicted: list[float] = []
        for _, row in rows.iterrows():
            timestamp = row["timestamp"]
            actual_value = pd.to_numeric(pd.Series([actual.loc[timestamp, metric] if timestamp in actual.index else np.nan]), errors="coerce").iloc[0]
            if pd.notna(actual_value):
                observed.append(float(actual_value))
                predicted.append(float(row["forecast"]))
        if len(observed) < 6:
            continue
        errors = np.asarray(predicted) - np.asarray(observed)
        if metric == "wind_direction":
            errors = (errors + 180) % 360 - 180
        recent_rmse = float(np.sqrt(np.mean(errors**2)))
        ref = validation.get(metric, {})
        validation_rmse = float(ref.get("rmse", ref.get("validation_rmse", 0)) or 0)
        if validation_rmse <= 1e-6:
            continue
        ratio = recent_rmse / validation_rmse
        output[metric] = {"recent_rmse": recent_rmse, "validation_rmse": validation_rmse, "ratio": ratio, "pairs": len(observed)}
        pairs += len(observed)
    return output, pairs


def _drift_node(state: AgentState) -> dict[str, Any]:
    store = LocalStore()
    frame = _normalise_features(state.get("features", pd.DataFrame()))
    now = _now().floor("h")
    observed = frame.loc[frame["timestamp"] <= now] if not frame.empty else frame
    _, metadata = load_best()
    data_drift = _data_drift(observed, metadata)
    model_drift, matched_pairs = _model_drift(store, observed, metadata)
    events: list[dict[str, Any]] = []
    data_threshold = SETTINGS.drift_data_threshold
    for metric, values in data_drift.items():
        if values["score"] >= data_threshold:
            events.append({
                "timestamp": _now().isoformat(), "metric": metric, "drift_type": "data",
                "score": values["score"], "threshold": data_threshold,
                "action": "request_training",
            })
    model_threshold = SETTINGS.drift_model_ratio_threshold
    for metric, values in model_drift.items():
        if values["ratio"] >= model_threshold:
            events.append({
                "timestamp": _now().isoformat(), "metric": metric, "drift_type": "model",
                "score": values["ratio"], "threshold": model_threshold,
                "action": "request_training",
            })
    for event in events:
        store.append_jsonl("drift_events", event)
    summary = {
        "checked_at": _now().isoformat(),
        "events_count": len(events),
        "triggered_training": bool(events),
        "matched_forecast_actual_pairs": matched_pairs,
        "data_drift": data_drift,
        "model_drift": model_drift,
        "events": events,
    }
    store.write_json("latest_drift_summary", summary)
    _log_decision(store, "drift", "drift_checked", {
        "data_metrics_checked": len(data_drift),
        "model_metrics_checked": len(model_drift),
        "event_count": len(events),
        "triggered_training": bool(events),
    })
    return {"drift": summary, "triggered_training": bool(events)}


def _build_graph() -> Any:
    from langgraph.graph import END, START, StateGraph

    graph = StateGraph(AgentState)
    graph.add_node("forecast", _forecast_node)
    graph.add_node("alert", _alert_node)
    graph.add_node("weather_report", _report_node)
    graph.add_node("drift", _drift_node)
    graph.add_edge(START, "forecast")
    graph.add_edge("forecast", "alert")
    graph.add_edge("alert", "weather_report")
    graph.add_edge("weather_report", "drift")
    graph.add_edge("drift", END)
    return graph.compile()


def run_agent_graph(features: pd.DataFrame, force_report: bool = False) -> dict[str, Any]:
    store = LocalStore()
    previous_state = store.read_json("forecast_state")
    initial: AgentState = {
        "features": features,
        "force_report": force_report,
        "previous_state": previous_state,
    }
    try:
        graph = _build_graph()
    except ImportError:
        state = dict(initial)
        for node in (_forecast_node, _alert_node, _report_node, _drift_node):
            state.update(node(state))
        result = state
        engine = "sequential_fallback"
    else:
        result = graph.invoke(initial)
        engine = "langgraph"
    result["engine"] = engine
    store.write_json("forecast_state", {
        "updated_at": _now().isoformat(),
        "engine": engine,
        "forecast_created_at": result.get("forecast", [{}])[0].get("forecast_created_at") if result.get("forecast") else None,
        "alert_count": len(result.get("alerts", [])),
        "report": result.get("report", ""),
        "drift": result.get("drift", {}),
        "previous_run_at": previous_state.get("updated_at"),
    })
    return result
