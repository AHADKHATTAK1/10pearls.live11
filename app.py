"""AgentWeather Streamlit dashboard."""
from __future__ import annotations

from html import escape
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

from src.agents import run_agent_graph
from src.config import MODELS_DIR, SETTINGS
from src.data_pipeline import METRIC_COLUMNS, METRIC_LABELS, add_features, generate_demo_history, run_ingestion_with_metadata
from src.explain import compute_shap_explanation
from src.hopsworks_store import is_configured as hopsworks_configured
from src.models import load_best
from src.presentation import call_table, decision_table, drift_event_table, drift_table, failure_table, feature_label, training_table
from src.store import LocalStore

QUICK_CITIES = [
    "Islamabad, Pakistan",
    "Karachi, Pakistan",
    "Lahore, Pakistan",
    "Rawalpindi, Pakistan",
    "Peshawar, Pakistan",
    "Quetta, Pakistan",
    "Faisalabad, Pakistan",
    "Multan, Pakistan",
    "Gilgit, Pakistan",
    "Skardu, Pakistan",
    "Delhi, India",
    "Dubai, UAE",
    "London, United Kingdom",
    "New York, USA",
    "Tokyo, Japan",
    "Sydney, Australia",
]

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
</style>
""", unsafe_allow_html=True)

store = LocalStore()
features = store.read("weather_features")
if features.empty:
    try:
        features, sources, report = run_ingestion_with_metadata()
        store.write("weather_features", features)
        store.write("imputation_report", report)
    except Exception:
        features = add_features(generate_demo_history(days=30))
features = features.copy()
if "timestamp" in features:
    features["timestamp"] = pd.to_datetime(features["timestamp"], utc=True, format="mixed", errors="coerce")
    features = features.dropna(subset=["timestamp"]).sort_values("timestamp").drop_duplicates("timestamp", keep="last")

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
    forecasts = forecasts.loc[(forecasts["timestamp"] >= now_hour) & (forecasts["timestamp"] <= now_hour + pd.Timedelta(hours=23))]
    forecasts = forecasts.sort_values(["timestamp", "metric"]).drop_duplicates(["timestamp", "metric"], keep="last")
else:
    forecasts = pd.DataFrame()

if forecasts.empty and not features.empty:
    provider = features.loc[(features["timestamp"] >= now_hour) & (features["timestamp"] <= now_hour + pd.Timedelta(hours=23))]
    cols = [metric for metric in METRIC_COLUMNS if metric in provider]
    if not provider.empty and cols:
        forecasts = provider[["timestamp", *cols]].drop_duplicates("timestamp", keep="last").melt(
            id_vars="timestamp", var_name="metric", value_name="forecast"
        )
        forecasts["model"] = "open_meteo_forecast"

if forecasts.empty:
    observed = features.loc[features["timestamp"] <= now_hour] if not features.empty else features
    last = observed.iloc[-1] if not observed.empty else pd.Series(dtype=float)
    forecasts = pd.DataFrame([
        {"timestamp": now_hour + pd.Timedelta(hours=step), "metric": metric,
         "forecast": pd.to_numeric(pd.Series([last.get(metric)]), errors="coerce").iloc[0], "model": "last_observation_fallback"}
        for step in range(24) for metric in METRIC_COLUMNS
    ])
forecasts["timestamp"] = pd.to_datetime(forecasts["timestamp"], utc=True, errors="coerce")
forecasts["forecast"] = pd.to_numeric(forecasts["forecast"], errors="coerce")
forecasts = forecasts.dropna(subset=["timestamp", "forecast"]).sort_values(["timestamp", "metric"])
forecast_pivot = forecasts.pivot_table(index="timestamp", columns="metric", values="forecast", aggfunc="last").reset_index().sort_values("timestamp")
forecast_pivot = forecast_pivot.head(24)

meta_path = MODELS_DIR / "model_metadata.json"
try:
    metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
except (OSError, json.JSONDecodeError):
    metadata = {}
model_bundle, model_metadata = load_best()
model_label = "Selected forecasting models" if model_bundle else "Open-Meteo forecast / local baseline"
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

def metric_values(name: str) -> pd.Series:
    if name not in forecast_pivot:
        return pd.Series(dtype=float)
    return pd.to_numeric(forecast_pivot[name], errors="coerce").dropna()

temp, aqi, rain, pop = (metric_values("temperature"), metric_values("aqi"), metric_values("precipitation_mm"), metric_values("rain_probability"))
humidity, uv, wind, direction = (metric_values("humidity"), metric_values("uv_index"), metric_values("wind_speed"), metric_values("wind_direction"))
def first_or_none(values: pd.Series) -> float | None:
    return float(values.iloc[0]) if not values.empty else None
def maximum_or_none(values: pd.Series) -> float | None:
    return float(values.max()) if not values.empty else None
def display(value: float | None, suffix: str = "", digits: int = 1) -> str:
    return "Unavailable" if value is None or not np.isfinite(value) else f"{value:.{digits}f}{suffix}"


def fetch_city_forecast(city_name: str) -> tuple[dict[str, Any], pd.DataFrame]:
    geocoding = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city_name, "count": 1, "language": "en", "format": "json"},
        timeout=15,
    )
    geocoding.raise_for_status()
    places = geocoding.json().get("results", [])
    if not places:
        raise ValueError("We couldn't find that city. Try a nearby larger city.")

    place = places[0]
    coordinates = {"latitude": place["latitude"], "longitude": place["longitude"]}
    params = {
        **coordinates,
        "timezone": "UTC",
        "forecast_days": 2,
        "hourly": "temperature_2m,precipitation,precipitation_probability,relative_humidity_2m,uv_index,wind_speed_10m,wind_direction_10m",
    }
    weather_response = requests.get("https://api.open-meteo.com/v1/forecast", params=params, timeout=20)
    weather_response.raise_for_status()
    hourly = weather_response.json().get("hourly", {})
    city_rows = pd.DataFrame({
        "timestamp": pd.to_datetime(hourly.get("time", []), utc=True),
        "Temperature °C": hourly.get("temperature_2m", []),
        "Rain chance %": hourly.get("precipitation_probability", []),
        "Humidity %": hourly.get("relative_humidity_2m", []),
        "UV index": hourly.get("uv_index", []),
        "Wind km/h": hourly.get("wind_speed_10m", []),
    })
    try:
        air_response = requests.get(
            "https://air-quality-api.open-meteo.com/v1/air-quality",
            params={**coordinates, "timezone": "UTC", "forecast_days": 2, "hourly": "us_aqi"},
            timeout=20,
        )
        air_response.raise_for_status()
        air_hourly = air_response.json().get("hourly", {})
        air_by_time = dict(zip(pd.to_datetime(air_hourly.get("time", []), utc=True), air_hourly.get("us_aqi", [])))
    except requests.RequestException:
        air_by_time = {}
    city_rows["US AQI"] = city_rows["timestamp"].map(air_by_time)
    city_rows = city_rows.loc[city_rows["timestamp"] >= pd.Timestamp.now(tz="UTC")].head(24).copy()
    city_timezone = place.get("timezone") or SETTINGS.timezone
    city_rows["Time"] = city_rows["timestamp"].dt.tz_convert(city_timezone).dt.strftime("%a %H:%M")
    city_rows = city_rows.drop(columns="timestamp")
    return place, city_rows[["Time", "Temperature °C", "Rain chance %", "Humidity %", "UV index", "Wind km/h", "US AQI"]]


def choose_city(city_name: str) -> None:
    st.session_state["global_city_query"] = city_name


created = "Not recorded"
if "forecast_created_at" in forecasts:
    values = pd.to_datetime(forecasts["forecast_created_at"], utc=True, errors="coerce").dropna()
    if not values.empty:
        created = values.max().tz_convert(SETTINGS.timezone).strftime("%d %b, %H:%M %Z")
source_list = imputation_report.get("active_sources", [])
source_label = "Open-Meteo" if any("open_meteo" in str(source) for source in source_list) else ", ".join(source_list) or "Local forecast"
city_html = escape(SETTINGS.city)
source_html = escape(source_label)
model_html = escape(str(model_label))

st.markdown(f'<div class="brand"><div class="brand-icon">☀</div><div><div class="brand-name">AgentWeather</div><div class="brand-sub">WEATHER INTELLIGENCE</div></div><div class="brand-meta">{city_html} · Live outlook · Hourly updates</div></div>', unsafe_allow_html=True)
saved_city = st.query_params.get("default_city", SETTINGS.city)
if "global_city_query" not in st.session_state:
    st.session_state["global_city_query"] = saved_city
with st.form("global_city_search"):
    search_col, button_col, save_col = st.columns([5, 1, 1])
    with search_col:
        searched_city = st.text_input("Search any city", key="global_city_query", placeholder="Type any city name — for example, Karachi or London")
    with button_col:
        find_city = st.form_submit_button("Find city", type="primary", width="stretch")
    with save_col:
        save_city_default = st.form_submit_button("Set as default", width="stretch")
if save_city_default:
    if searched_city.strip():
        st.query_params["default_city"] = searched_city.strip()
        st.success(f"{searched_city.strip()} is saved as your default city in this link.")
    else:
        st.warning("Enter a city name before saving it as your default.")
if find_city:
    if not searched_city.strip():
        st.warning("Enter a city name to see its forecast.")
    else:
        try:
            place, city_forecast = fetch_city_forecast(searched_city.strip())
            st.markdown(f"#### Live forecast · {place['name']}, {place.get('admin1', place.get('country', ''))}")
            if city_forecast.empty:
                st.info("No upcoming forecast hours are available for this city.")
            else:
                c1, c2, c3 = st.columns(3)
                c1.metric("Temperature", f"{city_forecast.iloc[0]['Temperature °C']:.1f} °C")
                c2.metric("Rain chance", f"{city_forecast['Rain chance %'].max():.0f}%")
                aqi_values = pd.to_numeric(city_forecast["US AQI"], errors="coerce").dropna()
                c3.metric("Air quality · US AQI", f"{aqi_values.max():.0f}" if not aqi_values.empty else "Unavailable")
                st.dataframe(city_forecast, width="stretch", hide_index=True, height=300)
        except (requests.RequestException, ValueError, KeyError) as exc:
            st.error(str(exc) if isinstance(exc, ValueError) else "The city forecast is temporarily unavailable. Please try again.")
st.markdown(f'<section class="hero"><div class="hero-kicker">24-hour weather & air-quality outlook</div><div class="hero-title">{city_html}, Pakistan</div><div class="hero-note">Clear forecasts, practical alerts, and data health—together in one view.</div><div class="hero-meta"><span>Forecast created · {created}</span><span>Feed · {source_html}</span><span>Model · {model_html}</span></div></section>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### Station controls")
    st.caption(f"{SETTINGS.city} · {SETTINGS.lat:.3f}°N, {SETTINGS.lon:.3f}°E")
    if st.button("Refresh live observations", width="stretch"):
        try:
            fresh, sources, report = run_ingestion_with_metadata()
            old = store.read("raw_observations")
            columns = ["timestamp", *[metric for metric in METRIC_COLUMNS if metric in fresh], "source"]
            raw = pd.concat([old, fresh[columns]], ignore_index=True)
            raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True, errors="coerce")
            raw = raw.dropna(subset=["timestamp"]).drop_duplicates("timestamp", keep="last")
            store.write("raw_observations", raw)
            store.write("weather_features", add_features(raw))
            report["active_sources"] = sources
            store.write_json("imputation_report", report)
            st.success("Weather and AQI ingestion completed.")
        except Exception as exc:
            st.error(f"Refresh failed: {type(exc).__name__}: {exc}")
        st.rerun()
    if st.button("Regenerate 24-hour forecast", width="stretch"):
        try:
            result = run_agent_graph(features, force_report=False)
            st.success(f"Agent graph completed · {len(result.get('forecast', []))} forecast values")
        except Exception as exc:
            st.error(f"Forecast run failed: {type(exc).__name__}: {exc}")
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

tabs = st.tabs(["Forecast", "City Guide", "Bulletin & Alerts", "Data Analysis", "Forecast Insights", "Operations Log", "Drift & Health"])

with tabs[0]:
    high_alerts = [item for item in active_alerts if item.get("severity") in {"critical", "high", "medium"}]
    if high_alerts:
        item = high_alerts[0]
        st.markdown(f'<div class="alert-box"><strong>{item.get("title", "Weather alert")}</strong> · {item.get("message", "")}</div>', unsafe_allow_html=True)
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
        show_cols = [column for column in ["timestamp", *METRIC_COLUMNS, "model"] if column in forecasts]
        table = forecasts[show_cols].copy()
        if "timestamp" in table:
            table["timestamp"] = table["timestamp"].dt.tz_convert(SETTINGS.timezone).dt.strftime("%a %H:%M")
        st.dataframe(table, width="stretch", hide_index=True, height=350)
        st.download_button("Download 24-hour forecast CSV", forecasts.to_csv(index=False), file_name="agentweather-forecast.csv", mime="text/csv")
    if not aqi.empty:
        st.info(f"Peak US AQI in the forecast: {aqi.max():.0f}. Air-quality data is a modelled forecast, not a station guarantee.")
    else:
        st.info("AQI is unavailable in this forecast batch. No AQI category is inferred.")
    with st.expander("Model validation leaderboard"):
        validation = metadata.get("metrics", {})
        if validation:
            family_names = {"ridge": "Trend model", "random_forest": "Pattern model", "sarimax": "Seasonal model", "lstm": "Learning model"}
            summary = [{
                "Forecast approach": family_names.get(family, "Forecast model"),
                "Availability": "Ready for comparison" if values.get("status") == "available" else "Optional model unavailable",
                "Weather measures checked": len([score for score in values.get("per_metric", {}).values() if "rmse" in score]),
            } for family, values in validation.items()]
            st.dataframe(pd.DataFrame(summary), width="stretch", hide_index=True)
        else:
            st.caption("Model checks will appear after the first scheduled forecast update.")

with tabs[1]:
    st.markdown('<div class="section-title">Explore cities</div><div class="section-note">Your live city search is always available at the top of the dashboard.</div>', unsafe_allow_html=True)
    st.info("Type any city name in the search bar above. Your saved city is remembered in the page link.")
    city_columns = st.columns(4)
    for index, city_name in enumerate(QUICK_CITIES):
        city_columns[index % len(city_columns)].button(
            city_name,
            key=f"city_guide_{index}",
            width="stretch",
            on_click=choose_city,
            args=(city_name,),
        )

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
    st.markdown('<div class="section-title">Exploratory data analysis</div><div class="section-note">Recent observations, distributions, and data-quality context.</div>', unsafe_allow_html=True)
    available_metrics = [metric for metric in METRIC_COLUMNS if metric in features and pd.to_numeric(features[metric], errors="coerce").notna().any()]
    selected = st.selectbox("Metric", available_metrics or METRIC_COLUMNS, format_func=lambda name: METRIC_LABELS.get(name, name))
    if selected in features:
        series = pd.to_numeric(features[selected], errors="coerce").dropna()
        c1,c2=st.columns(2)
        with c1:
            fig=px.histogram(x=series, nbins=30, labels={"x":METRIC_LABELS.get(selected,selected),"y":"Hours"}, title=f"Distribution · {METRIC_LABELS.get(selected,selected)}", color_discrete_sequence=["#3789b8"])
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",height=330)
            st.plotly_chart(fig,width="stretch")
        with c2:
            trend=features[["timestamp",selected]].copy().tail(24*14)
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
        with st.spinner("Calculating feature impact..."):
            explanation,status=compute_shap_explanation(model_bundle,model_metadata,features,target_metric=metric)
        if explanation:
            st.caption(explanation.get("method","Permutation impact"))
            x1,x2,x3=st.columns(3)
            unit = {"temperature": " °C", "aqi": " AQI", "precipitation_mm": " mm", "rain_probability": "%", "humidity": "%", "uv_index": "", "wind_speed": " km/h", "wind_direction": "°"}.get(metric, "")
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
    else:
        st.info("No fitted estimator is currently available to explain. Train a model and rerun this tab.")

with tabs[5]:
    st.markdown('<div class="section-title">Agent activity</div>', unsafe_allow_html=True)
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
        d4.metric("Forecasts compared",drift_summary.get("matched_forecast_actual_pairs",0))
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
