"""Plain-language summaries for dashboard activity and monitoring."""
from __future__ import annotations

from typing import Any

import pandas as pd

from .data_pipeline import METRIC_LABELS


_AGENT_NAMES = {
    "forecast": "Forecast",
    "alert": "Weather alerts",
    "weather_report": "Weather report",
    "drift": "Forecast health",
}

_FEATURE_SUFFIXES = {
    "_change_1h": "change over the last hour",
    "_change_6h": "change over the last six hours",
    "_rolling_6h": "six-hour average",
    "_rolling_24h": "24-hour average",
    "_rolling_std_24h": "24-hour variation",
    "_lag_24h": "value 24 hours earlier",
}


def _time(value: Any, timezone: str) -> str:
    timestamp = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(timestamp):
        return "—"
    return timestamp.tz_convert(timezone).strftime("%d %b, %H:%M")


def feature_label(feature: str) -> str:
    if feature in {"hour_sin", "hour_cos"}:
        return "Time of day"
    if feature in {"doy_sin", "doy_cos"}:
        return "Time of year"
    if feature in {"wind_dir_sin", "wind_dir_cos"}:
        return "Wind direction"
    for suffix, description in _FEATURE_SUFFIXES.items():
        if feature.endswith(suffix):
            metric = feature[:-len(suffix)]
            label = METRIC_LABELS.get(metric, metric.replace("_", " ").title())
            return f"{label} · {description}"
    return METRIC_LABELS.get(feature, feature.replace("_", " ").title())


def decision_table(records: list[dict[str, Any]], timezone: str) -> pd.DataFrame:
    rows = []
    for record in reversed(records[-50:]):
        agent = str(record.get("agent", ""))
        action = record.get("action")
        details = record.get("details") or {}
        if action == "forecast_written":
            summary = f"Prepared {details.get('rows', 0)} hourly forecast values."
        elif action == "alert_set_evaluated":
            count = details.get("alert_count", 0)
            summary = f"{count} active alert{'s' if count != 1 else ''} checked."
        elif action == "report_written":
            summary = "Weather report updated."
        elif action == "drift_checked":
            summary = (
                "A model update may be needed."
                if details.get("triggered_training")
                else "Forecast health check completed."
            )
        else:
            summary = "Activity recorded."
        rows.append({
            "Time": _time(record.get("timestamp"), timezone),
            "Activity": _AGENT_NAMES.get(agent, "Weather update"),
            "What happened": summary,
        })
    return pd.DataFrame(rows, columns=["Time", "Activity", "What happened"])


def call_table(records: list[dict[str, Any]], timezone: str) -> pd.DataFrame:
    rows = []
    for record in reversed(records[-30:]):
        rows.append({
            "Time": _time(record.get("timestamp"), timezone),
            "Service": "Weather report",
            "Status": "Completed" if record.get("status") == "success" else "Unavailable",
            "Response time": (
                f"{float(record['latency_ms']):.0f} ms"
                if pd.to_numeric(pd.Series([record.get("latency_ms")]), errors="coerce").notna().iloc[0]
                else "—"
            ),
        })
    return pd.DataFrame(rows, columns=["Time", "Service", "Status", "Response time"])


def drift_table(
    values: dict[str, dict[str, Any]],
    kind: str,
    threshold: float,
) -> pd.DataFrame:
    rows = []
    for metric, details in values.items():
        flagged = float(details.get("score" if kind == "data" else "ratio", 0) or 0) >= threshold
        if kind == "data":
            note = "Recent readings differ from the usual pattern." if flagged else "Recent readings look consistent."
        else:
            note = "Forecast error is above its usual level." if flagged else "Forecast error is within its usual range."
        score = float(details.get("score" if kind == "data" else "ratio", 0) or 0)
        rows.append({
            "Weather measure": METRIC_LABELS.get(metric, metric.replace("_", " ").title()),
            "Status": "Needs attention" if flagged else "Looking normal",
            "Score": round(score, 3),
            "Threshold": round(float(threshold), 3),
            "Summary": note,
        })
    return pd.DataFrame(rows, columns=["Weather measure", "Status", "Score", "Threshold", "Summary"])


def drift_event_table(records: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for record in reversed(records[-30:]):
        event_type = record.get("drift_type")
        rows.append({
            "Time": _time(record.get("timestamp") or record.get("time"), "UTC"),
            "Weather measure": METRIC_LABELS.get(
                record.get("metric", ""),
                str(record.get("metric", "")).replace("_", " ").title() or "Weather",
            ),
            "What changed": (
                "Recent readings changed"
                if event_type == "data"
                else "Forecast accuracy changed"
                if event_type == "model"
                else "Forecast health signal"
            ),
            "Score": round(float(record.get("score", 0) or 0), 3),
            "Threshold": round(float(record.get("threshold", 0) or 0), 3),
            "Next step": "Reviewing forecast model" if record.get("action") == "request_training" else "Monitoring",
        })
    return pd.DataFrame(rows, columns=["Time", "Weather measure", "What changed", "Score", "Threshold", "Next step"])


def training_table(records: list[dict[str, Any]], timezone: str) -> pd.DataFrame:
    rows = []
    for record in reversed(records[-20:]):
        rows.append({
            "Time": _time(record.get("trained_at"), timezone),
            "Result": "Forecast model updated" if record.get("promoted") else "Current model kept",
            "History reviewed": f"{record.get('rows', 0):,} hourly records",
        })
    return pd.DataFrame(rows, columns=["Time", "Result", "History reviewed"])


def failure_table(records: list[dict[str, Any]], timezone: str) -> pd.DataFrame:
    rows = []
    for record in reversed(records[-20:]):
        rows.append({
            "Time": _time(record.get("timestamp"), timezone),
            "Service": "Weather report",
            "Message": "The report service is temporarily unavailable. Please try again later.",
        })
    return pd.DataFrame(rows, columns=["Time", "Service", "Message"])
