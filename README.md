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

## Data sources and provenance

- **Historical weather inputs:** Open-Meteo Historical Weather reanalysis supplies estimated temperature, precipitation, humidity, and wind. Historical AQI is fetched separately from the Open-Meteo Air Quality archive and joined by UTC hour; these archive values are not represented as station observations.
- **Forecast-only targets:** UV index and rain probability are sourced from the Historical Forecast archive and tagged per metric. These are archived forecast products, not observations. Validation scores for those metrics therefore measure forecast-archive targets; the dashboard identifies the source.
- **Live forecasts:** the provider's future feed is written to `data/provider_forecast_features.csv`, never appended to `raw_observations.csv` or used as a training target. Training only accepts explicitly tagged historical sources and timestamps no later than the current UTC hour.
- **Missing values:** documented in `data/imputation_report.json`. Feature engineering uses forward-fill only, so later observations are never used to impute earlier rows. Leading gaps are left missing. Unverified legacy rows and provider forecasts are masked from history, EDA, drift, and training.
- **Backfill:** `scripts/backfill.py` refreshes the configured historical window, replaces overlapping legacy rows with provenance-tagged data, and excludes the six-day period not yet available from reanalysis.

API keys are optional for Open-Meteo. Create keys at [OpenWeather](https://openweathermap.org/appid), [AQICN](https://aqicn.org/data-platform/token/), and [Groq](https://console.groq.com/keys). Hopsworks project and API-key setup are documented [here](https://docs.hopsworks.ai/4.2/user_guides/projects/api_key/create_api_key/).

Put local credentials in `.env` (never commit that file). For GitHub Actions, add repository secrets `OPENWEATHER_API_KEY`, `AQICN_API_KEY`, `GROQ_API_KEY`, and `HOPSWORKS_API_KEY`; add repository variables `GROQ_MODEL` and `HOPSWORKS_PROJECT`. Optional drift variables are `DRIFT_DATA_THRESHOLD` and `DRIFT_MODEL_RATIO_THRESHOLD`.

## Training and promotion

`scripts/train.py` builds 24-hour targets and performs a time-ordered 80/20 validation split. It compares Ridge, Random Forest, SARIMAX, an LSTM, and (when PyTorch is installed) a compact attention-based Transformer against a 24-hour persistence baseline. RMSE, MAE, R², normalized RMSE, training source, and empirical 90% validation-residual intervals are recorded by metric and family. A new per-metric estimator is promoted only if it beats the naive baseline and the previously promoted estimator on validation. Artifacts and metadata are written under `models/`.

## Agent graph and logs

The LangGraph workflow in `src/agents.py` runs four ordered nodes:

1. **Forecast:** writes a 24-hour forecast ledger.
2. **Alert:** evaluates fixed hazard rules and writes audience guidance.
3. **Weather report:** calls Groq when `GROQ_API_KEY` is configured; a deterministic report is used otherwise.
4. **Drift:** compares the recent data window with its historical baseline and compares realized forecast error with validation error when enough actual/forecast pairs exist. A threshold crossing requests one training run.

Agent decisions, calls, LLM prompts/responses/latencies, failures, alerts, forecasts, drift events and training runs are persisted in `data/`. When Hopsworks credentials and the SDK are available, feature/log writes and promoted models are also synced to Hopsworks. Without credentials, local storage remains active.

## Dashboards

The Streamlit app provides the model-backed view for the single configured station (Islamabad by default). The Vercel static dashboard also supports live provider forecasts for cities worldwide; those views do not have Islamabad's trained models, historical analytics, agent alerts, or drift monitoring. The Islamabad view shows per-metric model selection, naive-baseline comparisons, forecast ranges, all-metric EDA, drift scores and thresholds, and current agent decisions. Streamlit includes SHAP permutation explanations for supported fitted models. The “Run live inference now” control regenerates predictions, alerts, the weather report, and drift checks.

The Vercel static site contains `public/index.html`, styles/scripts, and the exported Islamabad `public/data.json` snapshot. City search uses Open-Meteo's public geocoding, weather, and air-quality APIs from the browser. The root `vercel.json` selects `public` as the output directory. The Vercel site is `https://10pearlslive11.vercel.app`; pushes—including hourly snapshot commits—can trigger redeployments when the repository is connected. Vercel does not host the persistent Streamlit server.

## Automation

- `.github/workflows/hourly.yml`: hourly provider-feed refresh kept separate from historical archives, agent run/report, JSON export, and generated-data commit.
- `.github/workflows/daily-training.yml`: daily validation/training, forecast refresh, report generation, export, and generated-data commit.
- `.github/workflows/tests.yml`: Python compilation and unit tests on pushes to `main` and pull requests.
- Drift-triggered training can also run inside the hourly agent workflow.

GitHub Actions needs repository `contents: write` permission. Vercel’s Output Directory should remain `public`.

The local forecast ledger keeps the latest 120 days, matching the default historical backfill window. The static dashboard only exports the current 24-hour forecast snapshot.

## Project report

See [`report/AgentWeather_Report.md`](report/AgentWeather_Report.md) for sources, imputation, model choices, current integration status, issues/fixes, and agent/drift limitations.
# 10pearls.live11
