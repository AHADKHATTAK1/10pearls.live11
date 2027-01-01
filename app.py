"""AgentWeather Streamlit dashboard."""
from __future__ import annotations

from html import escape
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.agents import run_agent_graph
from src.config import MODELS_DIR, SETTINGS
from src.data_pipeline import METRIC_COLUMNS, METRIC_LABELS, run_ingestion_with_metadata, source_verified_history
from src.explain import compute_lime_explanation, compute_shap_explanation
from src.hopsworks_store import is_configured as hopsworks_configured
from src.models import load_best
from src.presentation import call_table, decision_table, drift_event_table, drift_table, failure_table, feature_label, training_table
from src.store import LocalStore

st.set_page_config(page_title=f"{SETTINGS.city} · Weather & Air Quality", page_icon="🌦️", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
:root{--ink:#102235;--muted:#61758a;--line:#dce6ef;--surface:#fff;--blue:#1769aa;--sky:#e8f4fc;--radius:18px}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;color:var(--ink)}
.stApp{background:radial-gradient(ellipse at 8% 0,#f6fbff 0,#edf3f8 45%,#e7eff6 100%)}
.block-container{max-width:1360px;padding-top:1.2rem;padding-bottom:2rem}
[data-testid="stHeader"]{background:transparent} #MainMenu,footer{visibility:hidden}
.brand{display:flex;align-items:center;gap:13px;margin:4px 0 16px}.brand-icon{width:42px;height:42px;border-radius:14px;background:#e1f2fd;color:#1769aa;display:grid;place-items:center;font-size:23px}.brand-name{font:800 21px Manrope,sans-serif;letter-spacing:-.4px}.brand-sub{font-size:10px;letter-spacing:1.6px;color:#63809a;font-weight:700}.brand-meta{margin-left:auto;color:#58748c;font-size:12px}
.hero{border-radius:24px;padding:24px 28px;color:white;background:linear-gradient(115deg,#12527f,#167bb0 58%,#46a9d0);box-shadow:0 16px 35px #1344672b;margin-bottom:15px}.hero-kicker{font-size:11px;letter-spacing:1.3px;text-transform:uppercase;opacity:.85;font-weight:700}.hero-title{font:800 clamp(24px,3vw,36px) Manrope,sans-serif;margin:6px 0}.hero-note{opacity:.88;font-size:14px}.hero-meta{display:flex;gap:18px;flex-wrap:wrap;margin-top:18px;font-size:12px;opacity:.9}
.section-title{font:800 20px Manrope,sans-serif;letter-spacing:-.3px;margin:20px 0 4px}.section-note{color:var(--muted);font-size:13px;margin-bottom:13px}
div[data-testid="stMetric"]{background:white;border:1px solid var(--line);padding:15px 16px;border-radius:16px;box-shadow:0 5px 17px #17324a0a;min-height:112px}div[data-testid="stMetricLabel"]{color:#536c81;font-weight:700}div[data-testid="stMetricValue"]{font:800 25px Manrope,sans-serif;color:#132b40}
.card{background:white;border:1px solid var(--line);border-radius:18px;padding:18px;box-shadow:0 6px 18px #17324a0a}
[data-baseweb="tab-list"]{gap:8px;background:#e5edf4;border:1px solid #dce5ec;border-radius:15px;padding:6px;overflow-x:auto}
[data-baseweb="tab"]{border-radius:10px;color:#35516b;font-weight:700;white-space:nowrap}
[data-baseweb="tab"][aria-selected="true"]{background:#fff;color:#135e93;box-shadow:0 2px 8px #17324a12}
.alert-box{border-left:5px solid #d35332;background:#fff5f1;border-radius:12px;padding:13px 15px;margin:8px 0;color:#542519}.good-box{border-left-color:#2c9665;background:#effaf4;color:#174e35}
.stDataFrame{border-radius:12px;overflow:hidden}.stButton>button{border-radius:10px;font-weight:700}.stCaption{color:var(--muted)}
@media(max-width:700px){.block-container{padding-left:1rem;padding-right:1rem}.hero{padding:20px}.brand-meta{display:none}div[data-testid="stMetric"]{min-height:100px}}
:root{--ink:#12263a;--muted:#61758a;--line:#d8e3ec;--blue:#12668a;--sky:#eaf5f7;--radius:20px}
.stApp{background:radial-gradient(ellipse at 2% 2%,rgba(38,185,190,.12),transparent 28%),radial-gradient(ellipse at 98% 0,rgba(65,132,205,.1),transparent 30%),linear-gradient(180deg,#f6f9fc,#edf3f8)}
.block-container{max-width:1440px;padding-top:1.5rem;padding-bottom:3rem}
.brand{gap:14px;margin:6px 0 20px}.brand-icon{width:46px;height:46px;border-radius:15px;background:linear-gradient(145deg,#dff5f4,#dceefa);color:#087f8c;box-shadow:0 6px 16px rgba(8,127,140,.1)}
.brand-name{font-size:23px;letter-spacing:-.7px}.brand-sub{letter-spacing:1.8px}.brand-meta{padding:9px 13px;border:1px solid #dbe6ed;border-radius:999px;background:rgba(255,255,255,.8)}
.hero{position:relative;overflow:hidden;border:1px solid rgba(255,255,255,.25);border-radius:28px;padding:30px 34px;background:radial-gradient(ellipse at 85% 0,rgba(73,224,220,.24),transparent 28%),linear-gradient(120deg,#102b47 0%,#124263 54%,#087f8c 115%);box-shadow:0 20px 46px rgba(16,49,77,.18);margin-bottom:20px}
.hero:after{position:absolute;top:-150px;right:26%;width:320px;height:320px;border:1px solid rgba(255,255,255,.12);border-radius:50%;content:"";pointer-events:none}
.hero-kicker,.hero-title,.hero-note,.hero-meta{position:relative;z-index:1}.hero-title{font-size:clamp(26px,3.2vw,40px);line-height:1.15;letter-spacing:-1px}.hero-note{max-width:650px;line-height:1.55}.hero-meta{gap:9px;margin-top:20px}
.hero-meta span{padding:8px 11px;border:1px solid rgba(255,255,255,.14);border-radius:11px;background:rgba(5,27,45,.18)}
.section-title{font-size:21px;letter-spacing:-.55px;margin:24px 0 5px}.section-note{font-size:13px;line-height:1.55;margin-bottom:15px}
div[data-testid="stMetric"]{min-height:122px;padding:17px;border-color:#dbe5ed;border-radius:19px;background:linear-gradient(165deg,#fff,#fbfdff);box-shadow:0 8px 22px rgba(24,56,82,.055);transition:transform .18s ease,box-shadow .18s ease,border-color .18s ease}
div[data-testid="stMetric"]:hover{transform:translateY(-3px);border-color:#b9d1df;box-shadow:0 14px 28px rgba(24,56,82,.1)}
div[data-testid="stMetricLabel"]{font-size:13px;letter-spacing:.02em}div[data-testid="stMetricValue"]{font:800 27px Manrope,sans-serif;letter-spacing:-.6px;font-variant-numeric:tabular-nums}
.card{border-color:#dce6ee;border-radius:20px;padding:21px;box-shadow:0 9px 26px rgba(24,56,82,.055)}
.stDataFrame td,.stDataFrame th{font-variant-numeric:tabular-nums}
[data-baseweb="tab-list"]{gap:6px;background:rgba(231,239,245,.86);border-color:#d8e3ec;border-radius:16px;padding:7px}
[data-baseweb="tab"]{border-radius:11px;padding:9px 14px;transition:background .16s ease,color .16s ease}
[data-baseweb="tab"][aria-selected="true"]{color:#087f8c;box-shadow:0 4px 12px rgba(24,56,82,.09)}
.alert-box{border-radius:14px;padding:15px 17px;box-shadow:0 5px 15px rgba(24,56,82,.04)}
.stButton>button{min-height:42px;border:1px solid #d3e0e9;border-radius:12px;background:#fff;color:#29465e;transition:transform .16s ease,box-shadow .16s ease}
.stButton>button:hover{transform:translateY(-1px);border-color:#9fcbd0;box-shadow:0 7px 16px rgba(22,57,79,.1);color:#087f8c}
.stDataFrame{border:1px solid #dce6ee;border-radius:14px;overflow:hidden}
[data-testid="stPlotlyChart"]{border:1px solid rgba(216,227,236,.75);border-radius:16px;background:rgba(255,255,255,.72);padding:5px}
div[data-testid="stSidebar"]{background:linear-gradient(180deg,#f8fbfd,#eef4f7)}
@media(max-width:900px){.block-container{padding-top:1rem}.hero{padding:25px}.hero-meta{gap:7px}.card{padding:18px}}
@media(max-width:700px){.block-container{padding-left:1rem;padding-right:1rem;padding-top:.75rem}.brand{margin-bottom:14px}.brand-icon{width:40px;height:40px}.brand-name{font-size:20px}.hero{padding:22px;border-radius:22px}.hero:after{right:-85px}.hero-meta{display:grid;grid-template-columns:1fr;gap:6px}.hero-meta span{display:block}.section-title{font-size:19px}div[data-testid="stMetric"]{min-height:108px;padding:13px;border-radius:15px}div[data-testid="stMetricValue"]{font-size:22px}.card{padding:15px;border-radius:16px}}
</style>
""", unsafe_allow_html=True)

store = LocalStore()
features = source_verified_history(store.read("weather_features"))
if features.empty:
    features = pd.DataFrame(columns=["timestamp", *METRIC_COLUMNS])
now_hour = pd.Timestamp.now(tz="UTC").floor("h")
forecasts = store.read("forecast_ledger_rows")
if not forecasts.empty and {"timestamp", "metric", "forecast"}.issubset(forecasts.columns):
    forecasts["timestamp"] = pd.to_datetime(forecasts["timestamp"], utc=True, format="mixed", errors="coerce")
    forecasts["forecast"] = pd.to_numeric(forecasts["forecast"], errors="coerce")
    forecasts = forecasts.dropna(subset=["timestamp", "forecast"])
    if "forecast_created_at" in forecasts:
        forecasts["forecast_created_at"] = pd.to_datetime(forecasts["forecast_created_at"], utc=True, format="mixed", errors="coerce")
        newest = forecasts["forecast_created_at"].max()
        if pd.notna(newest):
            # Old versions stamped each row separately; group by a 60-second run window.
            forecasts = forecasts.loc[forecasts["forecast_created_at"] >= newest - pd.Timedelta(seconds=60)]
    forecasts = forecasts.loc[(forecasts["timestamp"] >= now_hour) & (forecasts["timestamp"] <= now_hour + pd.Timedelta(hours=24))]
    forecasts = forecasts.sort_values(["timestamp", "metric"]).drop_duplicates(["timestamp", "metric"], keep="last")
else:
    forecasts = pd.DataFrame()

if forecasts.empty:
    forecasts = pd.DataFrame(columns=["timestamp", "metric", "forecast", "model"])
forecasts["timestamp"] = pd.to_datetime(forecasts["timestamp"], utc=True, format="mixed", errors="coerce")
forecasts["forecast"] = pd.to_numeric(forecasts["forecast"], errors="coerce")
for column in ("lower", "upper"):
    forecasts[column] = pd.to_numeric(
        forecasts.get(column, pd.Series(index=forecasts.index, dtype=float)),
        errors="coerce",
    )
forecasts = forecasts.dropna(subset=["timestamp", "forecast"]).sort_values(["timestamp", "metric"])
forecast_pivot = forecasts.pivot_table(index="timestamp", columns="metric", values="forecast", aggfunc="last").reset_index().sort_values("timestamp")
forecast_pivot = forecast_pivot.head(24)

meta_path = MODELS_DIR / "model_metadata.json"
try:
    metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
except (OSError, json.JSONDecodeError):
    metadata = {}
model_bundle, model_metadata = load_best()
model_label = "Per-metric trained models / naive baseline" if model_bundle else "Naive persistence fallback"
imputation_report = store.read_json("imputation_report")
reports = store.read_jsonl("weather_reports")
alerts_log = store.read_jsonl("alerts")
agent_calls = [
    call for call in store.read_jsonl("agent_calls")
    if call.get("provider") or call.get("prompt")
]
failed_calls = [
    call for call in store.read_jsonl("failed_agent_calls")
    if call.get("provider") or call.get("prompt")
]
decisions = store.read_jsonl("agent_decisions")
drift_summary = store.read_json("latest_drift_summary")
drift_events = store.read_jsonl("drift_events")
training_runs = store.read_jsonl("training_runs")
latest_alert_record = alerts_log[-1] if alerts_log else {}
active_alerts = latest_alert_record.get("alerts", [])
report_text = reports[-1].get("report", "") if reports else "A news-style weather report will appear after the first agent run."

def first_or_none(values: pd.Series) -> float | None:
    return float(values.iloc[0]) if not values.empty else None
def maximum_or_none(values: pd.Series) -> float | None:
    return float(values.max()) if not values.empty else None
def display(value: float | None, suffix: str = "", digits: int = 1) -> str:
    return "Unavailable" if value is None or not np.isfinite(value) else f"{value:.{digits}f}{suffix}"


created = "Not recorded"
if "forecast_created_at" in forecasts:
    values = pd.to_datetime(forecasts["forecast_created_at"], utc=True, format="mixed", errors="coerce").dropna()
    if not values.empty:
        created = values.max().tz_convert(SETTINGS.timezone).strftime("%d %b, %H:%M %Z")
source_label = "Source-verified historical targets"
if "input_source" in forecasts:
    input_sources = forecasts["input_source"].dropna().astype(str)
    if not input_sources.empty:
        source_label = input_sources.iloc[-1]
source_html = escape(source_label)
model_html = escape(str(model_label))

st.markdown('<div class="brand"><div class="brand-icon">☀</div><div><div class="brand-name">AgentWeather</div><div class="brand-sub">WEATHER INTELLIGENCE</div></div><div class="brand-meta">Single-station model-backed view</div></div>', unsafe_allow_html=True)
city_name = SETTINGS.city
active_timezone = SETTINGS.timezone

def metric_values(name: str) -> pd.Series:
    if name not in forecast_pivot:
        return pd.Series(dtype=float)
    return pd.to_numeric(forecast_pivot[name], errors="coerce").dropna()

temp, aqi, rain, pop = (metric_values("temperature"), metric_values("aqi"), metric_values("precipitation_mm"), metric_values("rain_probability"))
humidity, uv, wind, direction = (metric_values("humidity"), metric_values("uv_index"), metric_values("wind_speed"), metric_values("wind_direction"))
city_html = escape(city_name)
source_html = escape(source_label)
model_html = escape(str(model_label))

st.markdown(f'<section class="hero"><div class="hero-kicker">24-hour weather & air-quality outlook</div><div class="hero-title">{city_html} · 24-hour outlook</div><div class="hero-note">One supported station, with its own trained forecasts, history, alerts, reports, and monitoring.</div><div class="hero-meta"><span>Forecast created · {created}</span><span>Feed · {source_html}</span><span>Model · {model_html}</span></div></section>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### Station controls")
    st.caption(f"{SETTINGS.city} · {SETTINGS.lat:.3f}°N, {SETTINGS.lon:.3f}°E")
    if st.button("Run live inference now", type="primary", width="stretch"):
        try:
            result = run_agent_graph(features, force_report=True)
            st.success(f"Live inference and agents completed · {len(result.get('forecast', []))} metric-hour predictions")
        except Exception as exc:
            st.error(f"Live inference failed: {type(exc).__name__}: {exc}")
        st.rerun()
    if st.button("Refresh provider forecast feed", width="stretch"):
        try:
            fresh, sources, report = run_ingestion_with_metadata()
            store.write("provider_forecast_features", fresh)
            report["active_sources"] = sources
            store.write_json("imputation_report", report)
            st.success("Provider forecast refreshed separately; historical training data was not changed.")
        except Exception as exc:
            st.error(f"Refresh failed: {type(exc).__name__}: {exc}")
        st.rerun()
    st.markdown("---")
    st.caption(f"History · {len(features):,} timestamps")
    st.caption(f"Registry · {'Hopsworks + local mirror' if hopsworks_configured() else 'Local mirror'}")

st.markdown('<div class="section-title">Your 24-hour snapshot</div><div class="section-note">Six key conditions, ready to scan at a glance.</div>', unsafe_allow_html=True)
kpis = st.columns(6)
kpis[0].metric("Air quality · US AQI", display(maximum_or_none(aqi), "", 0), "Peak next 24h" if not aqi.empty else "No AQI forecast")
kpis[1].metric("Temperature", display(first_or_none(temp), " °C"), f"High {display(maximum_or_none(temp), '°')}" if not temp.empty else "No temperature")
kpis[2].metric("Precipitation", display(float(rain.sum()) if not rain.empty else None, " mm"), f"Rain chance up to {display(maximum_or_none(pop), '%', 0)}")
kpis[3].metric("Humidity", display(first_or_none(humidity), "%", 0), "Forecast hourly level")
kpis[4].metric("UV index", display(maximum_or_none(uv)), "Peak forecast index")
wind_card = display(first_or_none(wind), " km/h")
wind_dir = int(round(first_or_none(direction))) % 360 if not direction.empty else None
compass = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
kpis[5].metric("Wind", wind_card, f"From {compass[round(wind_dir / 45) % 8]}" if wind_dir is not None else "Direction unavailable")

tabs = st.tabs(["Forecast", "Station & Sources", "Bulletin & Alerts", "Data Analysis", "Forecast Insights", "Operations Log", "Drift & Health"])

with tabs[0]:
    high_alerts = [item for item in active_alerts if item.get("severity") in {"critical", "high", "medium"}]
    if high_alerts:
        item = high_alerts[0]
        title = escape(str(item.get("title", "Weather alert")))
        message = escape(str(item.get("message", "")))
        st.markdown(f'<div class="alert-box"><strong>{title}</strong> · {message}</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.markdown('<div class="section-title">Temperature and rain probability</div>', unsafe_allow_html=True)
        chart = forecast_pivot.copy()
        if "temperature" in chart or "rain_probability" in chart:
            fig = go.Figure()
            if "temperature" in chart:
                fig.add_trace(go.Scatter(x=chart.timestamp, y=chart.temperature, name="Temperature °C", mode="lines+markers", line={"color": "#e7833d", "width": 3}))
            if "rain_probability" in chart:
                fig.add_trace(go.Scatter(x=chart.timestamp, y=chart.rain_probability, name="Rain probability %", mode="lines", line={"color": "#3888bd", "width": 2}, yaxis="y2"))
            fig.update_layout(height=350, margin={"l": 8,"r": 8,"t": 15,"b": 8}, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", yaxis={"title": "°C", "gridcolor": "#e5edf3"}, yaxis2={"title": "%", "overlaying": "y", "side": "right", "range": [0,100]}, legend={"orientation":"h","y":1.12})
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("No forecast data available yet.")
    with c2:
        st.markdown('<div class="section-title">Hourly forecast schedule</div>', unsafe_allow_html=True)
        table = forecast_pivot.copy()
        forecast_lower = forecasts.pivot_table(index="timestamp", columns="metric", values="lower", aggfunc="last")
        forecast_upper = forecasts.pivot_table(index="timestamp", columns="metric", values="upper", aggfunc="last")
        for metric in [name for name in METRIC_COLUMNS if name in table]:
            if not table.empty and metric in forecast_lower and metric in forecast_upper:
                lows = forecast_lower[metric].to_dict()
                highs = forecast_upper[metric].to_dict()
                table[metric] = table.apply(
                    lambda row: (
                        f"{row[metric]:.1f} ({lows.get(row['timestamp'], np.nan):.1f}–{highs.get(row['timestamp'], np.nan):.1f})"
                        if pd.notna(row[metric]) and pd.notna(lows.get(row["timestamp"])) and pd.notna(highs.get(row["timestamp"]))
                        else (f"{row[metric]:.1f}" if pd.notna(row[metric]) else "—")
                    ),
                    axis=1,
                )
        if "timestamp" in table:
            table["timestamp"] = table["timestamp"].dt.tz_convert(active_timezone).dt.strftime("%a %H:%M")
        table = table.rename(columns={"timestamp": "Local time", **{
            metric: METRIC_LABELS.get(metric, metric.replace("_", " ").title())
            for metric in table.columns if metric != "timestamp"
        }})
        st.caption("Forecast values include empirical 90% validation-error ranges where available.")
        st.dataframe(table, width="stretch", hide_index=True, height=350)
        st.download_button("Download 24-hour forecast CSV", table.to_csv(index=False), file_name="agentweather-forecast.csv", mime="text/csv")
        if "model" in forecasts:
            model_by_metric = forecasts.groupby("metric")["model"].last().to_dict()
            st.dataframe(
                pd.DataFrame([
                    {
                        "Metric": METRIC_LABELS.get(metric, metric),
                        "Forecast model": model_by_metric.get(metric, "Unavailable"),
                        "Training target source": ", ".join(metadata.get("training_sources", {}).get(metric, [])) or "Not verified",
                        "Inference input": forecasts.loc[forecasts["metric"] == metric, "input_source"].iloc[-1]
                        if "input_source" in forecasts and not forecasts.loc[forecasts["metric"] == metric, "input_source"].empty
                        else "Verified history",
                    }
                    for metric in [name for name in METRIC_COLUMNS if name in model_by_metric]
                ]),
                width="stretch",
                hide_index=True,
            )
    if not aqi.empty:
        st.info(f"Peak US AQI in the forecast: {aqi.max():.0f}. This is a model estimate, not a station guarantee.")
    else:
        st.info("AQI is unavailable in this forecast batch. No AQI category is inferred.")
    with st.expander("Model validation leaderboard"):
        validation = metadata.get("metrics", {})
        validation.setdefault("attention", {"status": "pending_validation", "per_metric": {}})
        if validation:
            family_names = {"ridge": "Trend model", "random_forest": "Pattern model", "sarimax": "Seasonal model", "lstm": "Learning model", "attention": "Attention-based AI model"}
            naive_scores = metadata.get("validation_summary", {}).get("naive_baseline", {})
            summary = []
            for family, values in validation.items():
                for metric, score in values.get("per_metric", {}).items():
                    if "rmse" not in score:
                        continue
                    baseline = naive_scores.get(metric, {})
                    summary.append({
                        "Model": family_names.get(family, family),
                        "Metric": METRIC_LABELS.get(metric, metric),
                        "Target source": ", ".join(metadata.get("training_sources", {}).get(metric, [])) or "Not verified",
                        "RMSE": score.get("rmse"),
                        "MAE": score.get("mae"),
                        "R²": score.get("r2"),
                        "Naive RMSE": baseline.get("rmse"),
                        "Naive MAE": baseline.get("mae"),
                        "Naive R²": baseline.get("r2"),
                    })
            if summary:
                st.caption("Time-ordered holdout scores, compared with the same metric's 24-hour naive baseline.")
                st.dataframe(pd.DataFrame(summary).round(3), width="stretch", hide_index=True)
        else:
            st.caption("Model checks will appear after the first scheduled forecast update.")

with tabs[1]:
    st.markdown('<div class="section-title">Supported station</div><div class="section-note">This release provides the complete trained-model experience for one configured station rather than showing incomplete live-only city pages.</div>', unsafe_allow_html=True)
    st.info(f"{SETTINGS.city} · {SETTINGS.lat:.3f}°N, {SETTINGS.lon:.3f}°E · {SETTINGS.timezone}")
    st.markdown("Historical weather values are sourced from Open-Meteo reanalysis. UV and rain-probability targets use separately tagged historical forecast archives, while AQI uses the air-quality archive. Live provider forecasts are stored separately and excluded from model training.")

with tabs[2]:
    st.markdown('<div class="section-title">Weather desk report</div>', unsafe_allow_html=True)
    st.caption(f"{SETTINGS.city.upper()} WEATHER DESK · {reports[-1].get('timestamp', 'Not recorded') if reports else 'Not recorded'}")
    st.markdown(report_text)
    st.markdown('<div class="section-title">Active hazard rules</div>', unsafe_allow_html=True)
    if active_alerts:
        for alert in active_alerts:
            title = escape(str(alert.get("title", "Weather alert")))
            message = escape(str(alert.get("message", "")))
            st.markdown(f'<div class="alert-box"><strong>{title}</strong><br>{message}</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="alert-box good-box">No weather alert conditions were reached in the latest forecast.</div>', unsafe_allow_html=True)
    advisories = latest_alert_record.get("audience_advisories", {})
    if advisories:
        c1,c2,c3=st.columns(3)
        for col,label,key,legacy in [(c1,"General public","general_public","General public"),(c2,"Sensitive groups","sensitive_groups","Sensitive groups"),(c3,"Outdoor workers","outdoor_workers","Outdoor workers")]:
            advice=advisories.get(key,advisories.get(legacy,""))
            if isinstance(advice,list): advice="; ".join(advice)
            with col:
                st.markdown(f"**{label}**")
                st.write(advice or "No specific advisory.")

with tabs[3]:
    analysis_features = features
    analysis_note = "Source-verified historical values; live and future provider forecasts are excluded."
    st.markdown(f'<div class="section-title">Weather data analysis</div><div class="section-note">{analysis_note}</div>', unsafe_allow_html=True)
    available_metrics = [metric for metric in METRIC_COLUMNS if metric in analysis_features and pd.to_numeric(analysis_features[metric], errors="coerce").notna().any()]
    eda_rows = []
    for metric in METRIC_COLUMNS:
        values = pd.to_numeric(analysis_features.get(metric, pd.Series(dtype=float)), errors="coerce").dropna()
        if not values.empty:
            eda_rows.append({
                "Metric": METRIC_LABELS.get(metric, metric),
                "Source": ", ".join(metadata.get("training_sources", {}).get(metric, [])) or "Not verified",
                "Count": int(values.count()),
                "Mean": values.mean(),
                "Median": values.median(),
                "Std dev": values.std(),
                "Min": values.min(),
                "Max": values.max(),
            })
    st.dataframe(pd.DataFrame(eda_rows).round(2), width="stretch", hide_index=True)
    selected = st.selectbox("Metric", available_metrics or METRIC_COLUMNS, format_func=lambda name: METRIC_LABELS.get(name, name))
    if selected in analysis_features:
        series = pd.to_numeric(analysis_features[selected], errors="coerce").dropna()
        c1,c2=st.columns(2)
        with c1:
            fig=px.histogram(x=series, nbins=30, labels={"x":METRIC_LABELS.get(selected,selected),"y":"Hours"}, title=f"Distribution · {METRIC_LABELS.get(selected,selected)}", color_discrete_sequence=["#3789b8"])
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",height=330)
            st.plotly_chart(fig,width="stretch")
        with c2:
            trend=analysis_features[["timestamp",selected]].copy().tail(24*14)
            fig=px.line(trend,x="timestamp",y=selected,title="Recent 14-day trend",labels={selected:METRIC_LABELS.get(selected,selected)},color_discrete_sequence=["#1b79aa"])
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",height=330)
            st.plotly_chart(fig,width="stretch")
        st.dataframe(series.describe().to_frame("Value").round(2),width="stretch")
    if imputation_report:
        with st.expander("Data quality & imputation report"):
            st.write(imputation_report.get("fusion_strategy", "Source strategy not recorded."))
            st.write(imputation_report.get("strategy", "Imputation strategy not recorded."))
            before=imputation_report.get("missing_before",{}); after=imputation_report.get("missing_after",{})
            rows=[]
            for metric in METRIC_COLUMNS:
                value=before.get(metric,{})
                rows.append({"Metric":METRIC_LABELS.get(metric,metric),"Missing before":value.get("count",0),"Missing %":value.get("pct",0),"Missing after":after.get(metric,0)})
            st.dataframe(pd.DataFrame(rows),width="stretch",hide_index=True)

with tabs[4]:
    st.markdown('<div class="section-title">What influences the forecast?</div><div class="section-note">These are weather patterns that affected the latest estimate, not guarantees of future conditions.</div>', unsafe_allow_html=True)
    if model_bundle:
        metric=st.selectbox("Explain forecast metric",METRIC_COLUMNS,format_func=lambda name:METRIC_LABELS.get(name,name),key="explain_metric")
        unit = {"temperature": " °C", "aqi": " AQI", "precipitation_mm": " mm", "rain_probability": "%", "humidity": "%", "uv_index": "", "wind_speed": " km/h", "wind_direction": "°"}.get(metric, "")
        with st.spinner("Calculating feature impact..."):
            explanation,status=compute_shap_explanation(model_bundle,model_metadata,features,target_metric=metric)
            lime_explanation,lime_status=compute_lime_explanation(model_bundle,model_metadata,features,target_metric=metric)
        if explanation:
            st.caption(explanation.get("method","Permutation impact"))
            x1,x2,x3=st.columns(3)
            x1.metric("Typical recent estimate",f"{explanation['base_value']:.2f}{unit}")
            x2.metric("Latest estimate",f"{explanation['predicted_value']:.2f}{unit}")
            x3.metric("Strongest influence",feature_label(str(explanation["top_feature"])))
            imp=explanation["global_importance"].copy()
            imp["Weather pattern"] = imp["feature"].map(feature_label)
            imp=imp.sort_values("mean_abs_shap",ascending=True)
            fig=px.bar(imp,x="mean_abs_shap",y="Weather pattern",orientation="h",title="Weather patterns that matter most",labels={"mean_abs_shap":"Relative influence","Weather pattern":"Weather pattern"},color_discrete_sequence=["#3189b8"])
            fig.update_layout(height=460,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig,width="stretch")
            local = explanation["local_explanation"][["feature", "shap_value"]].copy()
            local["feature"] = local["feature"].map(feature_label)
            local = local.rename(columns={"feature": "Weather pattern", "shap_value": f"Effect on estimate ({unit.strip() or 'index'})"})
            st.dataframe(local,width="stretch",hide_index=True)
        else:
            st.info(status)
        st.markdown("#### LIME local explanation")
        if lime_explanation:
            st.caption(f"{lime_explanation['method']} · estimate {lime_explanation['predicted_value']:.2f}{unit}")
            lime_local = lime_explanation["local_explanation"].copy()
            lime_local["feature"] = lime_local["feature"].map(feature_label)
            lime_local = lime_local.rename(columns={
                "feature": "Weather pattern",
                "lime_weight": "Local contribution",
            })
            st.dataframe(lime_local,width="stretch",hide_index=True)
        else:
            st.info(lime_status)
    else:
        st.info("No fitted estimator is currently available to explain. Train a model and rerun this tab.")

with tabs[5]:
    st.markdown('<div class="section-title">Agent activity</div>', unsafe_allow_html=True)
    st.caption(f"System activity for the configured station · {SETTINGS.city}")
    llm_success=sum(1 for call in agent_calls if call.get("status")=="success")
    latencies=[float(call.get("latency_ms",0)) for call in agent_calls if str(call.get("latency_ms","")).replace(".","",1).isdigit()]
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Reports requested",len(agent_calls))
    c2.metric("Reports completed",llm_success)
    c3.metric("Average response time",f"{np.mean(latencies):.0f} ms" if latencies else "—")
    c4.metric("Reports unavailable",len(failed_calls))
    st.markdown("**Recent weather activity**")
    st.dataframe(decision_table(decisions, SETTINGS.timezone),width="stretch",hide_index=True)
    c1,c2=st.columns(2)
    with c1:
        st.markdown("**Report service activity**")
        st.dataframe(call_table(agent_calls, SETTINGS.timezone),width="stretch",hide_index=True)
    with c2:
        st.markdown("**Recent service issues**")
        st.dataframe(failure_table(failed_calls, SETTINGS.timezone),width="stretch",hide_index=True)

with tabs[6]:
    st.markdown('<div class="section-title">Drift & system health</div>', unsafe_allow_html=True)
    if drift_summary:
        d1,d2,d3,d4=st.columns(4)
        d1.metric("Last checked",str(drift_summary.get("checked_at","Not recorded"))[:16].replace("T"," "))
        d2.metric("Changes to review",drift_summary.get("events_count",0))
        d3.metric("Model update","Recommended" if drift_summary.get("triggered_training") else "Not needed")
        d4.metric("Forecasts matched to historical targets", drift_summary.get("matched_forecast_target_pairs", drift_summary.get("matched_forecast_actual_pairs", 0)))
        data_drift=drift_summary.get("data_drift",{})
        model_drift=drift_summary.get("model_drift",{})
        c1,c2=st.columns(2)
        with c1:
            st.markdown("**Recent weather patterns**")
            st.dataframe(drift_table(data_drift, "data", SETTINGS.drift_data_threshold),width="stretch",hide_index=True)
        with c2:
            st.markdown("**Forecast accuracy**")
            st.dataframe(drift_table(model_drift, "model", SETTINGS.drift_model_ratio_threshold),width="stretch",hide_index=True)
    else:
        st.info("Drift statistics will appear after the next agent run.")
    st.markdown("**Recent changes**")
    st.dataframe(drift_event_table(drift_events),width="stretch",hide_index=True)
    st.markdown("**Forecast updates**")
    st.dataframe(training_table(training_runs, SETTINGS.timezone),width="stretch",hide_index=True)

st.caption("Forecast guidance only—not an official emergency warning. Follow local authorities for urgent weather and air-quality advice.")
