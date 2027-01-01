# 10pearls.live

**AgentWeather — Pakistan City Weather & Air Quality**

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
  ING -->   HOP[Hopsworks Feature Store when configured]
  HOP -->|offline fallback| LOCAL[Local ignored JSON frames and JSONL ledger]
  LOCAL --> TRAIN[Daily and drift-triggered training]
  HOP --> TRAIN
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
python -m pip install -r requirements-app.txt
Copy-Item .env.example .env
python scripts/backfill.py
python scripts/run_feature_pipeline.py
python scripts/train.py
python scripts/run_agents.py --force-report
python scripts/export_static.py
streamlit run app.py
```

`requirements.txt` stays lean for the Vercel inference function; `requirements-app.txt`, `requirements-pipeline.txt`, and `requirements-train.txt` add the local UI, automation, and training dependencies respectively.

Streamlit opens at `http://localhost:8501`. For the complete local dashboard, including API-backed worldwide search and live inference:

```powershell
python scripts/dev_server.py
```

The server opens at `http://127.0.0.1:8765`. `python -m http.server --directory public` is only a static visual preview; it cannot handle the API POST routes.

## Tests

Run the Python regression and attention-model tests with:

```powershell
python -m unittest discover -s tests
```

## Data sources and provenance

- **Historical weather inputs:** Open-Meteo Historical Weather reanalysis supplies estimated temperature, precipitation, humidity, and wind. Historical AQI is fetched separately from the Open-Meteo Air Quality archive and joined by UTC hour; these archive values are not represented as station observations.
- **Forecast-only targets:** UV index and rain probability are sourced from the Historical Forecast archive and tagged per metric. These are archived forecast products, not observations. Validation scores for those metrics therefore measure forecast-archive targets; the dashboard identifies the source.
- **Live forecasts:** the provider feed is stored separately from historical observations and is never used as a training target. On-demand inference uses a complete recent 24-hour provider input window and timestamps every prediction at its input time plus 24 hours.
- **Missing values:** documented in `data/imputation_report.json`. Feature engineering uses forward-fill only, so later observations are never used to impute earlier rows. Leading gaps are left missing. Unverified legacy rows and provider forecasts are masked from history, EDA, drift, and training.
- **Backfill:** `scripts/backfill.py` refreshes the configured historical window, replaces overlapping legacy rows with provenance-tagged data, and excludes the six-day period not yet available from reanalysis.

Open-Meteo needs no key. Create optional keys at [OpenWeather](https://openweathermap.org/appid) and [AQICN](https://aqicn.org/data-platform/token/), and a Groq key at [Groq](https://console.groq.com/keys). Hopsworks project and API-key setup are documented [here](https://docs.hopsworks.ai/4.2/user_guides/projects/api_key/create_api_key/).

Put local credentials in `.env` (never commit that file). GitHub Actions reads API secrets from the `groq api` environment; add `GROQ_API_KEY` and `HOPSWORKS_API_KEY` there, plus optional `OPENWEATHER_API_KEY` and `AQICN_API_KEY`. Add `HOPSWORKS_PROJECT` as a variable at repository or environment scope; workflows also accept that name as an environment secret when a project name was previously entered there. The variable is preferred, while the API key must always remain a secret. `GROQ_MODEL` defaults to Groq's supported `openai/gpt-oss-20b`; `HOPSWORKS_HOST` defaults to `eu-west.cloud.hopsworks.ai` and `HOPSWORKS_PORT` to `443`. Optional drift variables are `DRIFT_DATA_THRESHOLD` and `DRIFT_MODEL_RATIO_THRESHOLD`. Configure `GROQ_API_KEY` in Vercel's server-side project environment too if live city reports should use Groq; the key is never sent to the browser. Reports fall back to deterministic prose when Groq is missing or unavailable, and Hopsworks failures are logged while local storage remains the fallback.

There is no separate SQL database: the cloud data layer is Hopsworks Feature Store feature groups, accessed with the `hopsworks` Python client; model versions go to the Hopsworks Model Registry. Historical features, provider feeds, and forecast ledgers use ignored local JSON frames as an offline fallback and are not committed to Git. Existing ignored CSV frames are migrated to JSON frames on first access. Cloud feature groups persist data across ephemeral runners; within a run, the just-ingested provider window takes precedence over an eventually consistent cloud copy. The pipeline installs PyArrow explicitly for Hopsworks reads. The daily backfill can rebuild history if a runner has no local copy and Hopsworks is unavailable.

## Training and promotion

`scripts/train.py` joins each target by its exact `input_timestamp + 24 hours`, so missing hours cannot silently shift the horizon. Provider forecasts and future/unverified values are excluded from historical training. It performs a time-ordered 80/20 validation split and compares Ridge, Random Forest, SARIMAX, an LSTM, and (when PyTorch is installed) a compact attention-based Transformer against a 24-hour persistence baseline. RMSE, MAE, R², normalized RMSE, training source, and empirical 90% validation-residual intervals are recorded by metric and family. A new per-metric estimator is promoted only if it beats the naive baseline and the previously promoted estimator on validation. Artifacts and metadata are written under `models/`.

## Agent graph and logs

The LangGraph workflow in `src/agents.py` runs four ordered nodes:

1. **Forecast:** writes a 24-hour forecast ledger.
2. **Alert:** evaluates fixed hazard rules and writes audience guidance.
3. **Weather report:** calls Groq when `GROQ_API_KEY` is configured for a concise headline, local forecast-window/daypart outlook and hazard advice. The prompt forbids unsupported observations or invented details; a deterministic report is used otherwise.
4. **Drift:** compares the recent data window with its historical baseline and compares realized forecast error with validation error when enough actual/forecast pairs exist. A threshold crossing requests one training run.

Agent decisions, calls, LLM prompts/responses/latencies, failures, alerts, forecasts, drift events and training runs are persisted in `data/`. Hopsworks feature reads/writes are used when configured; failures are logged and local files remain an offline fallback. Model-registration status and errors are recorded in metadata. Data-drift scores require fresh source-verified observations. Forecast accuracy instead matches predictions to their exact realized target timestamps over a 14-day overlap window to account for archive latency; only forecasts created before their targets are eligible. Retraining has a 24-hour cooldown.

## Dashboards

The Streamlit app remains limited to the configured station (Islamabad by default). The Vercel dashboard searches worldwide locations using Open-Meteo geocoding and provides location-specific forecasts, recent source-verified archive history, EDA, alerts, reports, and live SHAP/LIME explanations when a promoted model artifact is available. Seven Pakistani cities remain available as quick picks. The shared model and its validation scores are based on Islamabad training history; the dashboard labels this instead of implying city-specific calibration. The city picker and “Refresh selected city” button call `/api/live`, which fetches the latest provider input window, runs inference and alert/report agents, and updates the activity tracker. Feature availability depends on Open-Meteo coverage for the selected coordinates.

The Vercel deployment serves `public/` plus the Python serverless function in `api/live.py`; the static JSON snapshot is refreshed by GitHub Actions. Vercel does not host the persistent Streamlit server. Automated GitHub pushes can trigger a Vercel redeployment when the repository is connected.

## Automation

- `.github/workflows/hourly.yml`: hourly provider-feed refresh kept separate from historical archives, agent run/report, export, and generated-metadata commit. Local feature frames are JSON and are not added to Git.
- `.github/workflows/daily-training.yml`: daily historical backfill and model promotion, followed by a fresh provider-input ingestion for inference, report generation, export, and generated-data commit.
- `.github/workflows/tests.yml`: Python compilation and unit tests on pushes to `main` and pull requests.
- Fresh, source-verified drift creates or updates a GitHub issue from the hourly and daily workflows. The workflow token needs `issues: write`; stale or unverified drift is ignored by the notifier.
- Drift-triggered training can also run inside the hourly agent workflow.

The static export includes sanitized provider, Groq, Hopsworks persistence, and Model Registry failures with their active fallbacks. Raw exception text is omitted from the public snapshot; the System health dashboard displays the summarized failures.

GitHub Actions needs repository `contents: write` permission. Vercel’s Output Directory should remain `public`.

The local forecast ledger keeps the latest 120 days, matching the default historical backfill window. The static dashboard only exports the current 24-hour forecast snapshot.

## Project report

See [`report/AgentWeather_Report.md`](report/AgentWeather_Report.md) for sources, imputation, model choices, current integration status, issues/fixes, and agent/drift limitations.
# 10pearls.live11
