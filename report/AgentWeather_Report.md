# AgentWeather Project Report

**Historical validation snapshot:** 25 December 2026<br>
**City:** Islamabad, Pakistan<br>
**Forecast horizon:** 24 hours<br>
**Validation data:** 2,925 hourly rows

> The metrics and run counts below describe the dated experiment, not the current dashboard snapshot. Current model scores, intervals, and activity are generated from the source-verified pipeline and published dashboard data.

## Project summary

AgentWeather collects and aligns historical weather and air-quality archive values, engineers time-based and rolling features, evaluates statistical, classical-ML and deep-learning forecasters, and runs a four-node LangGraph workflow. It writes a forecast ledger, rule-based alerts, a weather bulletin and drift events. Streamlit runs locally; Vercel serves an exported Islamabad dashboard plus an on-demand Python inference function.

## Data sources and preparation

- **Live/future weather:** Open-Meteo Forecast API.
- **Historical weather inputs:** Open-Meteo Historical Weather reanalysis estimates for temperature, precipitation, humidity, and wind; they are not station observations.
- **Forecast-only targets:** UV and rain probability come from the separately tagged Historical Forecast archive; validation against these targets measures archived forecast products, not observations.
- **Air quality:** Open-Meteo Air Quality archive (`us_aqi`), requested separately and joined to weather by UTC hour.
- **Optional sources:** OpenWeather (3-hour forecast) and AQICN (current station reading) are supported, but their keys were not configured for this local run.
- **Historical coverage:** The historical backfill contains 2,904 unique hourly timestamps, ending six days before the training run to respect reanalysis availability. Weather and AQI archive values are identified by source; UV and rain-probability coverage is separately source-tagged.
- **Fusion:** UTC-hour alignment; optional feeds fill missing values only. AQICN can replace the nearest live AQI hour.
- **Imputation:** Forward-fill only. Leading gaps are left missing, and later observations are never used to impute earlier values.
- **Leakage control:** Live provider forecast rows are stored separately and excluded from historical target archives/training. Source-aware training masks reject unverified rows and timestamps after the current UTC hour. The 80/20 time split purges the 24-hour target horizon between training and validation origins.

## Model selection and validation

The reported experiment evaluated Ridge, Random Forest, SARIMAX and LSTM against a 24-hour persistence baseline. The selected estimator is per metric. Promotion requires beating the naive baseline and the incumbent validation score. RMSE and MAE use each metric's native units; wind-direction errors are circular. R² and NRMSE are best interpreted per metric, not as a cross-unit aggregate. A compact attention-based Transformer candidate has since been added to the training pipeline; its score will be recorded on the next training run, and it will only be promoted if it beats both comparison baselines.

| Metric | Selected family | RMSE | MAE | R² |
|---|---|---:|---:|---:|
| AQI | Random Forest | 22.207 AQI | 17.532 AQI | 0.195 |
| Temperature | Ridge | 1.584 °C | 1.263 °C | 0.754 |
| Precipitation | SARIMAX | 0.399 mm | 0.066 mm | -0.028 |
| Rain probability | LSTM | 27.054 percentage points | 12.961 percentage points | -0.246 |
| Humidity | Ridge | 11.434 percentage points | 8.432 percentage points | 0.242 |
| UV index | Ridge | 0.600 | 0.355 | 0.649 |
| Wind speed | Random Forest | 3.015 km/h | 2.347 km/h | 0.050 |
| Wind direction | SARIMAX | 63.168° | 54.856° | -0.157 |

The selected bundle is approximately 5.5 MB. SARIMAX is serialized as observed values and fitted parameters rather than retaining large state covariance histories. LSTM inference uses NumPy; a local parity check against PyTorch produced a maximum absolute difference of about `7.5e-9`.

## Agent workflow and alert quality

The final local LangGraph run produced 192 forecast rows (24 hours × 8 metrics), then evaluated alerts, wrote the report and checked drift. Two public-facing rules fired:

- **AQI:** “Air quality unhealthy for sensitive groups” at approximately 153 US AQI (threshold 151).
- **Humidity:** “Very high humidity” at approximately 94% (threshold 90%).

Rules also cover extreme/cold temperatures, heavy rain and rain probability, low humidity, UV and strong wind. Alerts include general-public, sensitive-group and outdoor-worker guidance. The report is deterministic when Groq is not configured; the latest local report used this fallback. The log retains eight historical provider-call records and has no recorded provider failures; no new LLM call was made in the final run.

## Drift and monitoring

The historical snapshot below recorded repeated data-drift events while the source history was stale and **zero matched forecast/actual pairs**. That is not valid evidence for model retraining or model drift. The current implementation skips data-drift evaluation when source-verified observations are more than 36 hours old, only scores forecasts that were created before their target timestamps, and applies a 24-hour retraining cooldown. Logs are stored locally as JSON/JSONL; dataset CSVs are now local-only and ignored by Git.

## Storage decision

Historical features and forecast ledgers belong in Hopsworks Feature Store rather than versioned CSVs so that multiple ephemeral GitHub Actions runs can share history and revisions. The Hopsworks Model Registry keeps promoted model versions for reproducibility; the local model bundle remains a fallback for offline development and the Vercel inference function. Local CSV files are ignored by Git, cloud reads take precedence when available, failures are logged, and daily backfill can rebuild history if cloud access is unavailable. Neither GitHub Actions nor this environment currently has the required Hopsworks credentials, so external persistence must be activated by configuring the documented secret and project variable.

## Issues found and fixes

1. Weather and AQI were separated into independent API requests and aligned by UTC timestamp.
2. Historical archive rows lacked usable UV/rain-probability targets; backfill now uses the Historical Forecast API, which returned 1,586 rows for each field in this run.
3. Backward filling and validation-horizon overlap were removed; live forecast rows are kept out of observed history and training.
4. Full SARIMAX result objects created a very large duplicate artifact; compact serialization reduced the active bundle to about 5.5 MB, and the duplicate registry staging artifact is excluded from Git.
5. Drift-triggered training now runs in-process and completed successfully in the final run.
6. Streamlit dataframe display normalizes nested log fields, the dashboard uses current Streamlit sizing arguments, and model explanations use SHAP permutation values when the declared SHAP dependency is installed.
7. Both dashboards now remain scoped to the configured station, avoiding unsupported provider-only city views without trained models or monitoring.
8. Forecast target timestamps now derive from each of the most recent 24 input timestamps plus the 24-hour horizon. A complete recent provider input window is used for on-demand inference; stale history is not relabeled as a current forecast.
9. The Vercel UI is restricted to Islamabad, includes a live-inference button backed by `api/live.py`, and publishes a precomputed temperature SHAP summary in `public/data.json`.
10. Hopsworks reads are preferred when credentials are configured; local files remain an offline fallback, and failed cloud operations are recorded. Daily backfill can rebuild history on an ephemeral runner.

## Deployment and integration status

- **Submission readiness:** Most requested components are implemented in the repository, but the complete system is not yet active in production. Python, scikit-learn, PyTorch LSTM, SARIMAX, feature engineering/backfill, time-based validation, naive-baseline comparisons, model promotion, the four-node LangGraph workflow, alerts, reports, drift checks, local fallbacks, SHAP/EDA, Streamlit, and GitHub Actions workflows are present.
- **External integrations:** Hopsworks Feature Store feature groups and Model Registry adapters are implemented with the `hopsworks` Python client; this is not a separate SQL database. The login endpoint defaults to `eu-west.cloud.hopsworks.ai:443` and can be overridden with `HOPSWORKS_HOST` and `HOPSWORKS_PORT`. Cloud persistence and registration remain inactive until `HOPSWORKS_API_KEY` and `HOPSWORKS_PROJECT` are configured. OpenWeather and AQICN are optional; Open-Meteo remains the primary source. The static snapshot now includes sanitized provider, Groq, Hopsworks persistence, and registry failure summaries with the active fallback, and the dashboard displays them without exposing raw error text or credentials.
- **Drift notifications:** Fresh source-verified drift now creates or updates a GitHub issue from both scheduled workflows, using the workflow token and `issues: write` permission. Stale or unverified drift does not create an issue. Repository Actions policy must permit the workflow token to write issues.
- **Public deployment:** A check of `https://10pearlslive11.vercel.app` on 1 January 2027 showed the older worldwide-city interface, not the current Islamabad-only dashboard. The repository's live-inference button and SHAP changes therefore are not verified on the public URL; deployment and a post-deployment check are still required.
- **Credential handling:** The Groq key shared in chat must be revoked and replaced. Add the replacement directly as the GitHub Actions secret `GROQ_API_KEY`; do not store credentials in this report or repository.
- **Local Streamlit:** `http://127.0.0.1:8501`
- **Local static/Vercel preview:** `http://127.0.0.1:8502`
- **Vercel:** `vercel.json` selects `public/` and bundles `api/live.py` with the model and snapshot files. The live endpoint does not make Groq calls; the news-style snapshot report is generated by the GitHub Actions pipeline. The code changes require a Vercel deployment before the public URL reflects them. Public URL: `https://10pearlslive11.vercel.app`.
- **GitHub Actions:** Hourly ingestion/agent/export and daily training workflows are included. Non-secret variables `HOPSWORKS_HOST`, `HOPSWORKS_PORT`, `GROQ_MODEL`, `DRIFT_DATA_THRESHOLD`, and `DRIFT_MODEL_RATIO_THRESHOLD` are configured. `GROQ_API_KEY`, `HOPSWORKS_API_KEY`, and `HOPSWORKS_PROJECT` are still missing; OpenWeather and AQICN keys are optional. The exposed Groq key shared in chat was not used and must be revoked and replaced through GitHub repository settings.
- **Hopsworks:** The adapter supports Feature Store writes/reads and Model Registry registration, but credentials are not configured in this environment. Local persistence/backfill remains the fallback; registry registration status and errors are recorded in model metadata.
