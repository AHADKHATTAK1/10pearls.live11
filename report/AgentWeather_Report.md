# AgentWeather Project Report

**Historical validation snapshot:** 25 December 2026<br>
**City:** Islamabad, Pakistan<br>
**Forecast horizon:** 24 hours<br>
**Validation data:** 2,925 hourly rows

> The metrics and run counts below describe the dated experiment, not the current dashboard snapshot. Current model scores, intervals, and activity are generated from the source-verified pipeline and published dashboard data.

## Project summary

AgentWeather collects and aligns historical weather and air-quality archive values, engineers time-based and rolling features, evaluates statistical, classical-ML and deep-learning forecasters, and runs a four-node LangGraph workflow. It writes a forecast ledger, rule-based alerts, a weather bulletin and drift events. Streamlit runs locally; Vercel serves an exported Islamabad dashboard plus an on-demand Python inference function.

## Latest forecast snapshot

The latest snapshot available on the draft branch was generated at **2027-01-01 14:15 UTC**. It contains 24 forecast hours (192 metric predictions) from the latest 24-hour provider input window. These are model forecasts, not observed values; the snapshot is not yet deployed to the production URL.

| Dashboard card | Forecast summary |
|---|---:|
| Air quality | 143.18 US AQI |
| Temperature | 8.37 °C; range 5.89–15.93 °C |
| Precipitation | 0.0 mm; 0% rain probability |
| Humidity | 72.39% |
| UV index | 2.51 |
| Wind | 6.34 km/h; direction 320° |

**Groq weather bulletin:** “Islamabad Forecast: Mild, Mostly Dry with Moderate Air Pollution.” From 20:00 PKT on 1 January to 19:00 PKT on 2 January, temperatures are forecast between 6 and 16 °C, humidity between 54% and 75%, light winds around 5.6–6.9 km/h, and UV below 3. Air quality is forecast around 130–143 US AQI, with no precipitation. The outlook advises dressing in layers, staying hydrated, and respiratory-sensitive people limiting prolonged outdoor exposure during higher pollution.

**Hourly forecast (Asia/Karachi):**

| Time | AQI | Temp °C | Rain mm | Humidity % | UV | Wind km/h |
|---|---:|---:|---:|---:|---:|---:|
| Jan 1, 20:00 | 142 | 8.4 | 0.0 | 72 | 0.0 | 6.3 |
| Jan 1, 21:00 | 143 | 7.8 | 0.0 | 73 | 0.0 | 6.1 |
| Jan 1, 22:00 | 143 | 7.3 | 0.0 | 73 | 0.0 | 6.1 |
| Jan 1, 23:00 | 143 | 6.8 | 0.0 | 73 | 0.0 | 5.9 |
| Jan 2, 00:00 | 130 | 7.6 | 0.0 | 74 | 0.0 | 6.3 |
| Jan 2, 01:00 | 130 | 7.1 | 0.0 | 75 | 0.0 | 5.9 |
| Jan 2, 02:00 | 131 | 6.6 | 0.0 | 75 | 0.0 | 5.8 |
| Jan 2, 03:00 | 131 | 6.3 | 0.0 | 75 | 0.0 | 5.9 |
| Jan 2, 04:00 | 131 | 6.1 | 0.0 | 75 | 0.0 | 5.7 |
| Jan 2, 05:00 | 131 | 6.1 | 0.0 | 74 | 0.0 | 5.7 |
| Jan 2, 06:00 | 131 | 5.9 | 0.0 | 75 | 0.0 | 6.0 |
| Jan 2, 07:00 | 131 | 6.0 | 0.0 | 75 | 0.0 | 6.1 |
| Jan 2, 08:00 | 131 | 6.6 | 0.0 | 75 | 0.1 | 5.6 |
| Jan 2, 09:00 | 131 | 8.3 | 0.0 | 74 | 0.8 | 5.8 |
| Jan 2, 10:00 | 132 | 10.4 | 0.0 | 66 | 1.6 | 6.0 |
| Jan 2, 11:00 | 132 | 12.2 | 0.0 | 61 | 2.4 | 6.6 |
| Jan 2, 12:00 | 138 | 14.0 | 0.0 | 59 | 2.5 | 6.9 |
| Jan 2, 13:00 | 138 | 15.2 | 0.0 | 55 | 2.5 | 6.5 |
| Jan 2, 14:00 | 136 | 15.9 | 0.0 | 54 | 2.5 | 6.1 |
| Jan 2, 15:00 | 136 | 15.6 | 0.0 | 54 | 2.0 | 6.3 |
| Jan 2, 16:00 | 137 | 14.7 | 0.0 | 55 | 1.2 | 6.4 |
| Jan 2, 17:00 | 136 | 13.2 | 0.0 | 62 | 0.2 | 6.1 |
| Jan 2, 18:00 | 135 | 11.9 | 0.0 | 67 | 0.0 | 5.7 |
| Jan 2, 19:00 | 137 | 11.1 | 0.0 | 70 | 0.0 | 5.6 |

The latest snapshot recorded zero alerts. The report was generated successfully by Groq using `openai/gpt-oss-20b`; an earlier request using the retired `llama-3.1-8b-instant` model returned HTTP 404. AQICN failed with a value error, so Open-Meteo air-quality data remained the fallback.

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

Rules also cover extreme/cold temperatures, heavy rain and rain probability, low humidity, UV and strong wind. Alerts include general-public, sensitive-group and outdoor-worker guidance. The historical local validation used the deterministic report fallback. In the latest hourly workflow, the Groq report call succeeded with `openai/gpt-oss-20b` in about 1.1 seconds; the earlier retired-model 404 remains in the historical failure log.

## Drift and monitoring

The historical snapshot below recorded repeated data-drift events while the source history was stale and **zero matched forecast/actual pairs**. That is not valid evidence for model retraining or model drift. The current implementation skips data-drift evaluation when source-verified observations are more than 36 hours old, only scores forecasts that were created before their target timestamps, and applies a 24-hour retraining cooldown. Logs are stored locally as JSON/JSONL; dataset CSVs are now local-only and ignored by Git.

## Storage decision

Historical features and forecast ledgers belong in Hopsworks Feature Store rather than versioned CSVs so that multiple ephemeral GitHub Actions runs can share history and revisions. The Hopsworks Model Registry keeps promoted model versions for reproducibility; the local model bundle remains a fallback for offline development and the Vercel inference function. Local CSV files are ignored by Git, cloud reads take precedence when available, failures are logged, and daily backfill can rebuild history if cloud access is unavailable. The latest workflow received `HOPSWORKS_API_KEY`, but `HOPSWORKS_PROJECT` was empty; cloud persistence and registry use therefore remain inactive, with local storage as the fallback.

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
- **External integrations:** Hopsworks Feature Store feature groups and Model Registry adapters are implemented with the `hopsworks` Python client; this is not a separate SQL database. The login endpoint defaults to `eu-west.cloud.hopsworks.ai:443` and can be overridden with `HOPSWORKS_HOST` and `HOPSWORKS_PORT`. The latest workflow had `HOPSWORKS_API_KEY` but an empty `HOPSWORKS_PROJECT`, so cloud persistence/registration were not active. OpenWeather and AQICN are optional; Open-Meteo remains the primary source. The snapshot records sanitized Groq/AQICN failure types and their fallbacks without exposing credentials.
- **Drift notifications:** Fresh source-verified drift now creates or updates a GitHub issue from both scheduled workflows, using the workflow token and `issues: write` permission. Stale or unverified drift does not create an issue. Repository Actions policy must permit the workflow token to write issues.
- **Public deployment:** The Vercel Preview initially failed because `functions.api/live.py.includeFiles` was an array instead of the required string glob. The configuration was corrected, and the Preview check passed for the latest forecast snapshot commit `a2d53fd`. Draft PR #2 is still conflicted with the advanced `main` branch, so the current production URL has not been updated or verified.
- **Credential handling:** The GitHub Actions environment provides `GROQ_API_KEY`; the latest request succeeded using `openai/gpt-oss-20b`. The previous HTTP 404 was caused by the retired `llama-3.1-8b-instant` model, not the credential. Rotate any key previously shared in chat; never store credentials in this report or repository.
- **Local Streamlit:** `http://127.0.0.1:8501` (`streamlit run app.py` from the repository root). No listener was running on port 8501 at the time of this report update.
- **Local static/Vercel preview:** `http://127.0.0.1:8502` (`python -m http.server 8502 --directory public`). No listener was running on port 8502 at the time of this report update.
- **Vercel:** `vercel.json` selects `public/`; the `api/live.py` function uses the string glob `{public/data.json,models/**}` to bundle the dashboard snapshot and model files. The corrected Preview deployment passed. The live endpoint does not make Groq calls; the news-style snapshot report is generated by the GitHub Actions pipeline. The public URL will reflect these changes only after the PR conflict is resolved, the PR is merged, and production deployment succeeds. Public URL: `https://10pearlslive11.vercel.app`.
- **GitHub Actions:** Hourly ingestion/agent/export and daily training workflows are included. The `groq api` environment provides `GROQ_API_KEY` and `HOPSWORKS_API_KEY`; `GROQ_MODEL` is now `openai/gpt-oss-20b`, and host/port and drift thresholds are configured. The latest report call succeeded; the previous retired-model failure remains in the historical failure log. AQICN still failed with `ValueError`, and `HOPSWORKS_PROJECT` was empty.
- **Hopsworks:** The adapter supports Feature Store writes/reads and Model Registry registration, but the latest workflow did not have a project name, so cloud access was not active. Local persistence/backfill remains the fallback; registry registration status and errors are recorded in model metadata.
