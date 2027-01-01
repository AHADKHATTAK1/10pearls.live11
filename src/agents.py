"""Four-node LangGraph forecasting and monitoring workflow.

The local CSV/JSONL ledger is the durable source of truth. LangGraph is used
when installed; a sequential fallback keeps the dashboard usable offline.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import math
import os
import time
from typing import Any, TypedDict

import numpy as np
import pandas as pd
import requests

from .config import SETTINGS
from .data_pipeline import METRIC_COLUMNS, add_features, source_verified_history
from .models import load_best
from .store import LocalStore

HORIZON = 24
LOGGER = logging.getLogger(__name__)
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"


class AgentState(TypedDict, total=False):
    features: pd.DataFrame
    store: LocalStore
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
    return source_verified_history(frame)


def _current_provider_inputs(provider: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    if provider.empty or not {"timestamp", "source"}.issubset(provider.columns):
        return provider.iloc[0:0].copy()
    current = provider.copy()
    current["timestamp"] = pd.to_datetime(current["timestamp"], utc=True, format="mixed", errors="coerce")
    current = current.dropna(subset=["timestamp"])
    current = current.loc[
        (current["timestamp"] <= now)
        & (current["timestamp"] >= now - pd.Timedelta(hours=1))
        & current["source"].fillna("").astype(str).isin({"open_meteo_forecast", "openweather_forecast"})
    ]
    return current.sort_values("timestamp")


def _recent_provider_window(provider: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    if provider.empty or not {"timestamp", "source"}.issubset(provider.columns):
        return provider.iloc[0:0].copy()
    current = provider.copy()
    current["timestamp"] = pd.to_datetime(current["timestamp"], utc=True, format="mixed", errors="coerce")
    current = current.dropna(subset=["timestamp"])
    current = current.loc[
        current["timestamp"].between(now - pd.Timedelta(hours=HORIZON - 1), now)
        & current["source"].fillna("").astype(str).isin({"open_meteo_forecast", "openweather_forecast"})
    ].sort_values("timestamp").drop_duplicates("timestamp", keep="last")
    expected = pd.date_range(end=now, periods=HORIZON, freq="h", tz="UTC")
    actual_ns = [pd.Timestamp(value).value for value in current["timestamp"]]
    expected_ns = [timestamp.value for timestamp in expected]
    if actual_ns != expected_ns:
        return current.iloc[0:0].copy()
    return current.reset_index(drop=True)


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


def _inference_matrix(
    metric: str,
    observed: pd.DataFrame,
    feature_cols: list[str],
    estimator: Any,
) -> pd.DataFrame:
    matrix = observed.reindex(columns=feature_cols).apply(pd.to_numeric, errors="coerce")
    matrix = matrix.replace([np.inf, -np.inf], np.nan).astype(float)
    named_steps = getattr(estimator, "named_steps", {})
    scaler = named_steps.get("standardscaler") if hasattr(named_steps, "get") else None
    means = getattr(scaler, "mean_", None)
    if means is not None and len(means) == len(feature_cols):
        matrix = matrix.fillna(pd.Series(means, index=feature_cols))
        unrelated_metrics = [name for name in METRIC_COLUMNS if name != metric]
        for index, column in enumerate(feature_cols):
            if any(column == name or column.startswith(f"{name}_") for name in unrelated_metrics):
                matrix.iloc[:, index] = means[index]
    return matrix.fillna(matrix.median()).fillna(0.0)


def _validated_predictions(
    metric: str,
    prediction: np.ndarray,
    values: pd.Series,
    family: str,
) -> tuple[list[float], str]:
    if metric == "humidity":
        recent = values.tail(HORIZON).to_numpy(dtype=float)
        if len(recent) == HORIZON:
            margin = 20.0
            lower, upper = max(0.0, float(recent.min()) - margin), min(100.0, float(recent.max()) + margin)
            if np.any((prediction < lower) | (prediction > upper)):
                LOGGER.warning("Humidity model %s left the recent input range; using the labeled 24-hour persistence fallback.", family)
                return [_bounded(metric, float(value)) for value in recent], f"naive_24h_fallback_after_{family}"
    return [_bounded(metric, float(item)) for item in prediction], family


def _future_model_predictions(
    metric: str,
    observed: pd.DataFrame,
    bundle: dict[str, Any] | None,
    allow_sarimax: bool = True,
) -> tuple[list[float], str]:
    values = pd.to_numeric(observed.get(metric, pd.Series(dtype=float)), errors="coerce").dropna()
    family = "unavailable"
    if bundle and len(observed) >= 24:
        entry = bundle.get("models", {}).get(metric, {})
        family, estimator = entry.get("family", "unavailable"), entry.get("estimator")
        feature_cols = bundle.get("feature_cols", [])
        try:
            if family in {"ridge", "random_forest"} and estimator is not None:
                matrix = _inference_matrix(metric, observed, feature_cols, estimator)
                prediction = np.asarray(estimator.predict(matrix.tail(HORIZON).to_numpy(dtype=float)), dtype=float).reshape(-1)
                if len(prediction) == HORIZON:
                    return _validated_predictions(metric, prediction, values, str(family))
            if family == "sarimax" and estimator is not None and allow_sarimax:
                prediction = np.asarray(estimator.forecast(steps=HORIZON), dtype=float).reshape(-1)
                if len(prediction) == HORIZON:
                    return _validated_predictions(metric, prediction, values, str(family))
            if family in {"lstm", "attention"} and estimator is not None:
                matrix = _inference_matrix(metric, observed, feature_cols, estimator).to_numpy(dtype=float)
                if len(matrix) >= 2 * HORIZON - 1:
                    sequences = np.stack([matrix[i - HORIZON + 1:i + 1] for i in range(len(matrix) - HORIZON, len(matrix))])
                    prediction = np.asarray(estimator.predict_sequences(sequences), dtype=float).reshape(-1)
                    if len(prediction) == HORIZON:
                        return _validated_predictions(metric, prediction, values, str(family))
        except Exception:
            LOGGER.exception("Inference failed for %s model %s; using the labeled 24-hour persistence fallback.", metric, family)
    if values.empty:
        return [float("nan")] * HORIZON, "unavailable"
    # A same-hour persistence baseline keeps the fallback transparent and stable.
    history = values.tail(HORIZON).to_numpy(dtype=float)
    if len(history) < HORIZON:
        history = np.pad(history, (HORIZON - len(history), 0), mode="edge")
    fallback = f"naive_24h_fallback_after_{family}" if family != "unavailable" else "naive_24h"
    return [_bounded(metric, float(item)) for item in history], fallback


def _forecast_node(state: AgentState) -> dict[str, Any]:
    store = state.get("store") or LocalStore()
    all_features = _normalise_features(state.get("features", pd.DataFrame()))
    if all_features.empty:
        all_features = _normalise_features(store.read("weather_features"))
    now = _now().floor("h")
    observed = all_features.loc[all_features["timestamp"] <= now].copy()
    inference_source = "source-verified historical inputs"
    provider = store.read("provider_forecast_features")
    current_window = _recent_provider_window(provider, now)
    if not current_window.empty:
        observed = add_features(current_window)
        inference_source = "latest 24-hour provider input window (inference only)"
    observed = observed.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
    input_rows = observed.tail(HORIZON).copy()
    if len(input_rows) < HORIZON:
        _log_decision(store, "forecast", "forecast_skipped", {
            "reason": "Fewer than 24 timestamped inputs are available.",
            "history_rows": len(input_rows),
        })
        return {"forecast": [], "engine": "langgraph"}
    input_timestamps = pd.to_datetime(input_rows["timestamp"], utc=True, format="mixed", errors="coerce")
    expected_inputs = pd.date_range(end=input_timestamps.iloc[-1], periods=HORIZON, freq="h", tz="UTC")
    if (
        not pd.DatetimeIndex(input_timestamps).equals(expected_inputs)
        or input_timestamps.iloc[-1] < now - pd.Timedelta(hours=1)
    ):
        _log_decision(store, "forecast", "forecast_skipped", {
            "reason": "A complete, recent 24-hour input window is not available.",
            "history_rows": len(input_rows),
            "latest_input_timestamp": input_timestamps.iloc[-1].isoformat(),
        })
        return {"forecast": [], "engine": "langgraph"}
    target_timestamps = input_timestamps + pd.Timedelta(hours=HORIZON)
    bundle, metadata = load_best()
    model_predictions: dict[str, list[float]] = {}
    model_names: dict[str, str] = {}
    for metric in METRIC_COLUMNS:
        model_predictions[metric], model_names[metric] = _future_model_predictions(
            metric, observed, bundle, allow_sarimax=current_window.empty
        )

    intervals = metadata.get("prediction_intervals", {})
    created_at = _now().isoformat()
    rows: list[dict[str, Any]] = []
    for index, timestamp in enumerate(target_timestamps):
        for metric in METRIC_COLUMNS:
            prediction = model_predictions[metric][index]
            family = model_names[metric]
            if not math.isfinite(prediction):
                values = pd.to_numeric(observed.get(metric, pd.Series(dtype=float)), errors="coerce").dropna()
                prediction = _bounded(metric, float(values.iloc[-1])) if not values.empty else float("nan")
                family = "last_verified_history_fallback"
            interval = intervals.get(metric, {})
            lower = prediction + float(interval.get("lower_error", 0.0)) if math.isfinite(prediction) else float("nan")
            upper = prediction + float(interval.get("upper_error", 0.0)) if math.isfinite(prediction) else float("nan")
            rows.append({
                "timestamp": timestamp.isoformat(),
                "input_timestamp": input_timestamps.iloc[index].isoformat(),
                "forecast_created_at": created_at,
                "metric": metric,
                "forecast": prediction,
                "lower": _bounded(metric, lower),
                "upper": _bounded(metric, upper),
                "interval_coverage": interval.get("coverage", 0.90),
                "model": family,
                "input_source": inference_source,
            })

    forecast_frame = pd.DataFrame(rows)
    store.append("forecast_ledger_rows", forecast_frame)
    forecast = forecast_frame.to_dict(orient="records")
    _log_decision(store, "forecast", "forecast_written", {
        "created_at": created_at,
        "rows": len(forecast),
        "models": model_names,
        "history_rows": len(observed),
        "input_source": inference_source,
        "input_window_start": input_timestamps.iloc[0].isoformat(),
        "input_window_end": input_timestamps.iloc[-1].isoformat(),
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
    store = state.get("store") or LocalStore()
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


def _call_groq(prompt: str, store: LocalStore, timeout: float = 25) -> str | None:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        return None
    model = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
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
                    {
                        "role": "system",
                        "content": (
                            "You are a careful local weather-desk editor. Write a polished, concise "
                            "news bulletin with a one-line headline and two short paragraphs. Lead "
                            "with the most useful outlook, then cover the forecast dayparts and "
                            "practical advice. Use only facts and values in the supplied data; do "
                            "not invent current conditions, causes, events, or source details. "
                            "Clearly identify the local forecast window and describe values as "
                            "forecasts, not observations. Mention uncertainty, omit unavailable "
                            "metrics, and prioritize any supplied hazard alerts and audience advice."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.35,
                "max_tokens": 1024,
            },
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
        choices = payload.get("choices", [])
        choice = choices[0] if choices else {}
        text = str(choice.get("message", {}).get("content") or "").strip()
        finish_reason = choice.get("finish_reason")
        terminal_text = text.rstrip().rstrip("*_`\"'”’)]}").rstrip()
        if not terminal_text.endswith((".", "!", "?")) or finish_reason not in (None, "stop"):
            raise ValueError(
                f"Groq returned an incomplete completion (finish_reason={finish_reason or 'unknown'})."
            )
        record.update(
            response=text,
            finish_reason=finish_reason,
            status="success",
            latency_ms=round((time.perf_counter() - started) * 1000),
        )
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
    forecast["timestamp"] = pd.to_datetime(forecast["timestamp"], utc=True, format="mixed", errors="coerce")
    local = forecast.dropna(subset=["timestamp"]).copy()
    local["local_hour"] = local["timestamp"].dt.tz_convert(SETTINGS.timezone).dt.hour
    periods = [
        ("morning", 6, 12),
        ("afternoon", 12, 18),
        ("evening and overnight", 18, 30),
    ]
    outlook: list[str] = []
    for label, start, end in periods:
        hours = local.loc[local["local_hour"].between(start % 24, (end - 1) % 24)] if end <= 24 else local.loc[
            (local["local_hour"] >= start) | (local["local_hour"] < end - 24)
        ]
        temperature = pd.to_numeric(hours.loc[hours["metric"] == "temperature", "forecast"], errors="coerce").dropna()
        rain = pd.to_numeric(hours.loc[hours["metric"] == "rain_probability", "forecast"], errors="coerce").dropna()
        if temperature.empty and rain.empty:
            continue
        parts = []
        if not temperature.empty:
            low, high = float(temperature.min()), float(temperature.max())
            if round(low) == round(high):
                parts.append(f"temperatures near {low:.0f} °C")
            else:
                parts.append(f"temperatures from {low:.0f} to {high:.0f} °C")
        if not rain.empty:
            peak_rain = float(rain.max())
            parts.append("showers are possible" if peak_rain >= 40 else "rain chances remain low")
        outlook.append(f"{label.capitalize()}: " + " and ".join(parts) + ".")
    def peak(metric: str) -> float | None:
        values = pd.to_numeric(forecast.loc[forecast["metric"] == metric, "forecast"], errors="coerce").dropna()
        return float(values.max()) if not values.empty else None
    aqi, uv, wind = peak("aqi"), peak("uv_index"), peak("wind_speed")
    rain_peak = peak("rain_probability")
    if rain_peak is None:
        opening = f"Here is the 24-hour weather outlook for {SETTINGS.city}."
    elif rain_peak < 40:
        opening = f"{SETTINGS.city} is likely to stay mostly dry over the next 24 hours."
    else:
        opening = f"Showers may affect {SETTINGS.city} over the next 24 hours."
    parts = [opening]
    parts.extend(outlook)
    if aqi is not None:
        parts.append(f"Air quality may reach a US AQI of {aqi:.0f}.")
    if uv is not None and uv >= 3:
        parts.append(f"UV exposure peaks near {uv:.0f}, so shade and sun protection are sensible around midday.")
    if wind is not None and wind >= 25:
        parts.append(f"Winds could reach {wind:.0f} km/h.")
    if alerts:
        parts.append("Advisory: " + "; ".join(item["message"] for item in alerts[:3]))
    else:
        parts.append("No configured hazard thresholds are currently crossed.")
    return " ".join(parts)


def _report_node(state: AgentState) -> dict[str, Any]:
    store = state.get("store") or LocalStore()
    forecast = pd.DataFrame(state.get("forecast", []))
    if forecast.empty:
        report = f"The {SETTINGS.city} forecast is unavailable because fresh hourly input data is not available."
        store.append_jsonl("weather_reports", {
            "timestamp": _now().isoformat(),
            "report": report,
            "status": "unavailable",
            "alerts": [],
        })
        _log_decision(store, "weather_report", "report_unavailable", {
            "reason": "No current 24-hour forecast is available.",
        })
        return {"report": report}
    should_write = bool(state.get("force_report") or state.get("new_alert"))
    reports = store.read_jsonl("weather_reports")
    if not should_write and reports:
        return {"report": str(reports[-1].get("report", ""))}
    compact = forecast.groupby("metric", as_index=False)["forecast"].agg(["min", "max", "mean"]).reset_index().to_dict(orient="records") if not forecast.empty else []
    timestamps = pd.to_datetime(forecast.get("timestamp", pd.Series(dtype=object)), utc=True, format="mixed", errors="coerce").dropna()
    forecast_window = None
    if not timestamps.empty:
        local_times = timestamps.dt.tz_convert(SETTINGS.timezone)
        forecast_window = {
            "start_local": local_times.min().strftime("%Y-%m-%d %H:%M %Z"),
            "end_local": local_times.max().strftime("%Y-%m-%d %H:%M %Z"),
        }
    prompt = json.dumps({
        "city": SETTINGS.city,
        "timezone": SETTINGS.timezone,
        "forecast_window": forecast_window,
        "forecast_metrics_min_max_average": compact,
        "daypart_briefing": _deterministic_report(forecast, state.get("alerts", [])),
        "alerts": state.get("alerts", []),
        "audience_advisories": state.get("audience_advisories", {}),
        "instruction": (
            "Write about this forecast window only. Include a clear headline, a concise "
            "morning/afternoon/evening outlook, practical advice, and relevant alerts. "
            "Do not imply that forecast values are current observations."
        ),
    }, ensure_ascii=False)
    report = _call_groq(prompt, store, timeout=float(state.get("groq_timeout", 25)))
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


def _has_fresh_history(frame: pd.DataFrame, now: pd.Timestamp | None = None) -> bool:
    if frame.empty or "timestamp" not in frame:
        return False
    timestamps = pd.to_datetime(frame["timestamp"], utc=True, format="mixed", errors="coerce").dropna()
    cutoff = (now or _now()).floor("h") - pd.Timedelta(hours=36)
    return not timestamps.empty and timestamps.max() >= cutoff


def _data_drift(frame: pd.DataFrame, metadata: dict[str, Any]) -> dict[str, dict[str, float]]:
    if len(frame) < 48:
        return {}
    if not _has_fresh_history(frame):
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
    now = _now().floor("h")
    ledger = store.read("forecast_ledger_rows")
    if ledger.empty or not {"timestamp", "metric", "forecast"}.issubset(ledger.columns):
        return {}, 0
    actual = frame.copy()
    actual["timestamp"] = pd.to_datetime(actual["timestamp"], utc=True, format="mixed", errors="coerce").dt.floor("h")
    actual = actual.dropna(subset=["timestamp"]).drop_duplicates("timestamp", keep="last").set_index("timestamp")
    ledger["timestamp"] = pd.to_datetime(ledger["timestamp"], utc=True, format="mixed", errors="coerce").dt.floor("h")
    ledger["forecast"] = pd.to_numeric(ledger["forecast"], errors="coerce")
    if "forecast_created_at" in ledger:
        ledger["forecast_created_at"] = pd.to_datetime(ledger["forecast_created_at"], utc=True, format="mixed", errors="coerce")
    ledger = ledger.dropna(subset=["timestamp", "forecast"])
    # Historical archive values are delayed; compare the latest available overlap, not only the last 36 hours.
    ledger = ledger.loc[
        ledger["timestamp"].between(now - pd.Timedelta(days=14), now)
    ]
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
    store = state.get("store") or LocalStore()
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
    decisions = store.read_jsonl("agent_decisions")
    completed = [
        pd.to_datetime(record.get("timestamp"), utc=True, format="mixed", errors="coerce")
        for record in decisions
        if record.get("agent") == "drift"
        and record.get("action") == "training_run_finished"
        and record.get("details", {}).get("success")
    ]
    completed.extend(
        pd.to_datetime(record.get("trained_at"), utc=True, format="mixed", errors="coerce")
        for record in store.read_jsonl("training_runs")
    )
    latest_training = max((value for value in completed if pd.notna(value)), default=None)
    cooldown_active = (
        latest_training is not None
        and _now() - latest_training < pd.Timedelta(hours=24)
    )
    triggered_training = bool(events) and not cooldown_active
    for event in events:
        if cooldown_active:
            event["action"] = "suppressed_training_cooldown"
        store.append_jsonl("drift_events", event)
    summary = {
        "checked_at": _now().isoformat(),
        "events_count": len(events),
        "triggered_training": triggered_training,
        "training_cooldown_active": cooldown_active,
        "matched_forecast_target_pairs": matched_pairs,
        "matched_forecast_actual_pairs": matched_pairs,
        "source_history_fresh": _has_fresh_history(observed, now),
        "data_drift": data_drift,
        "model_drift": model_drift,
        "events": events,
    }
    store.write_json("latest_drift_summary", summary)
    _log_decision(store, "drift", "drift_checked", {
        "data_metrics_checked": len(data_drift),
        "model_metrics_checked": len(model_drift),
        "event_count": len(events),
        "triggered_training": triggered_training,
        "training_cooldown_active": cooldown_active,
    })
    return {"drift": summary, "triggered_training": triggered_training}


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


def run_agent_graph(
    features: pd.DataFrame,
    force_report: bool = False,
    store: LocalStore | None = None,
) -> dict[str, Any]:
    store = store or LocalStore()
    previous_state = store.read_json("forecast_state")
    initial: AgentState = {
        "features": features,
        "store": store,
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
    result.pop("store", None)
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
