# 10pearls.live

**AgentWeather — Islamabad Weather & Air Quality**

AgentWeather collects weather and air-quality data, engineers hourly features, compares forecasting models, records forecasts and agent decisions, and serves two dashboards:

- **Streamlit** for the interactive local application (`app.py`).
- **Static dashboard for Vercel** (`public/`), refreshed from `public/data.json` by GitHub Actions.

> Vercel serves the static dashboard. The Streamlit process is not deployed as a persistent Vercel server. Public deployment still requires connecting this project to a GitHub repository and importing that repository into Vercel.

## Pipeline

```mermaid
flowchart LR
  OMW[Open-Meteo weather] --> ING[Hourly ingestion and feature engineering]
  OAQ[Open-Meteo air quality] --> ING
  OW[Optional OpenWeather] --> ING
  AQ[Optional AQICN observation] --> ING
  ING --> LOCAL[Local CSV and JSONL ledger]
  LOCAL --> HOP[Optional Hopsworks Feature Store]
  LOCAL --> TRAIN[Daily and drift-triggered training]
  TRAIN --> REG[Local artifact and optional Hopsworks Model Registry]
  LOCAL --> GRAPH[LangGraph: forecast, alert, report, drift]
  REG --> GRAPH
  GRAPH --> SNAP[public/data.json]
  SNAP --> WEB[Vercel static dashboard]
  GRAPH --> APP[Streamlit dashboard]
```

## Run locally

Use Python 3.12 or newer. In PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python scripts/backfill.py
python scripts/run_feature_pipeline.py
python scripts/train.py
python scripts/run_agents.py --force-report
python scripts/export_static.py
streamlit run app.py
```

Streamlit opens at `http://localhost:8501`. To preview the Vercel files without deployment:

```powershell
python -m http.server 8502 --directory public
```

## Tests

Run the Python regression and attention-model tests with:

```powershell
python -m unittest discover -s tests
```

## Data sources and fusion

- **Weather:** Open-Meteo Forecast API for live/future hours and Historical Forecast API for backfill; the optional OpenWeather 3-hour feed fills only missing aligned values.
- **AQI:** Open-Meteo Air Quality API (`us_aqi`) is requested separately from weather and joined by UTC hour. Optional AQICN contributes a current station reading; it does not provide the full forecast horizon.
- **Missing values:** documented in `data/imputation_report.json`. Feature engineering uses forward-only interpolation for gaps up to six hours, then forward-fill. Leading gaps are left missing for model-time imputation; no backward fill is used.
- **History:** `scripts/backfill.py` uses the Historical Forecast API (including historical UV and precipitation probability) plus the separate AQI endpoint, and retains the existing local dataset if the request fails.

API keys are optional for Open-Meteo. Create keys at [OpenWeather](https://openweathermap.org/appid), [AQICN](https://aqicn.org/data-platform/token/), and [Groq](https://console.groq.com/keys). Hopsworks project and API-key setup are documented [here](https://docs.hopsworks.ai/4.2/user_guides/projects/api_key/create_api_key/).

Put local credentials in `.env` (never commit that file). For GitHub Actions, add repository secrets `OPENWEATHER_API_KEY`, `AQICN_API_KEY`, `GROQ_API_KEY`, and `HOPSWORKS_API_KEY`; add repository variables `GROQ_MODEL` and `HOPSWORKS_PROJECT`. Optional drift variables are `DRIFT_DATA_THRESHOLD` and `DRIFT_MODEL_RATIO_THRESHOLD`.

## Training and promotion

`scripts/train.py` builds 24-hour targets and performs a time-ordered 80/20 validation split. It compares Ridge, Random Forest, SARIMAX, an LSTM, and (when PyTorch is installed) a compact attention-based Transformer against a 24-hour persistence baseline. RMSE, MAE, R² and normalized RMSE are recorded by metric and family. A new per-metric estimator is promoted only if it beats the naive baseline and the previously promoted estimator on validation. Artifacts and metadata are written under `models/`.

## Agent graph and logs

The LangGraph workflow in `src/agents.py` runs four ordered nodes:

1. **Forecast:** writes a 24-hour forecast ledger.
2. **Alert:** evaluates fixed hazard rules and writes audience guidance.
3. **Weather report:** calls Groq when `GROQ_API_KEY` is configured; a deterministic report is used otherwise.
4. **Drift:** compares the recent data window with its historical baseline and compares realized forecast error with validation error when enough actual/forecast pairs exist. A threshold crossing requests one training run.

Agent decisions, calls, LLM prompts/responses/latencies, failures, alerts, forecasts, drift events and training runs are persisted in `data/`. When Hopsworks credentials and the SDK are available, feature/log writes and promoted models are also synced to Hopsworks. Without credentials, local storage remains active.

## Dashboards

The Streamlit app includes the forecast, worldwide city explorer, report and alerts, EDA, model drivers, agent activity, and drift/health panels. Searching for a city updates the hero, metrics, chart, and hourly schedule together; city-specific history, reports, and trained-model explanations are not presented as if they belonged to that city when unavailable. Model-driver attribution uses model-agnostic permutation impact for fitted Ridge/Random Forest estimators; it is explicitly not labelled as SHAP values.

The Vercel static site contains `public/index.html`, the exported `public/data.json`, and a server-side streaming `/api/chat` endpoint. The weather assistant streams replies from Groq using the selected-city forecast when `GROQ_API_KEY` is configured in Vercel's environment; otherwise, it uses built-in forecast guidance. The key must remain server-side and must never be embedded in browser code. Browser speech input and spoken replies are available when supported. The root `vercel.json` selects `public` as the output directory. After the GitHub repository is connected to Vercel, pushes—including hourly snapshot commits—can trigger a Vercel deployment. No public dashboard URL exists until that external deployment is completed.

## Automation

- `.github/workflows/hourly.yml`: hourly ingestion, agent run, JSON export, and generated-data commit.
- `.github/workflows/daily-training.yml`: daily validation/training, forecast refresh, report generation, export, and generated-data commit.
- Drift-triggered training can also run inside the hourly agent workflow.

GitHub Actions needs repository `contents: write` permission. Vercel’s Output Directory should remain `public`.

## Project report

See [`report/AgentWeather_Report.md`](report/AgentWeather_Report.md) for sources, imputation, model choices, current integration status, issues/fixes, and agent/drift limitations.
# 10pearls.live11
