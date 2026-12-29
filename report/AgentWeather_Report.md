# AgentWeather Project Report

**Historical validation snapshot:** 25 December 2026<br>
**City:** Islamabad, Pakistan<br>
**Forecast horizon:** 24 hours<br>
**Validation data:** 2,925 hourly rows

> The metrics and run counts below describe the dated experiment, not the current dashboard snapshot. Current model scores, intervals, and activity are generated from the source-verified pipeline and published dashboard data.

## Project summary

AgentWeather collects and aligns historical weather and air-quality archive values, engineers time-based and rolling features, evaluates statistical, classical-ML and deep-learning forecasters, and runs a four-node LangGraph workflow. It writes a forecast ledger, rule-based alerts, a weather bulletin and drift events. The Streamlit application runs locally; the Vercel build is a static dashboard backed by an exported JSON snapshot.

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

Data drift compares the latest 24 hours with the historical baseline using z-shift and a two-sample KS statistic. The current threshold is 0.5. The latest check recorded five data-drift events (AQI, temperature, rain probability, wind speed and wind direction) and requested training; the drift-triggered training run completed successfully. Model drift compares recent forecast errors with validation RMSE, but there were **zero matched forecast/actual pairs** at this snapshot, so model drift could not yet be assessed. Logs are stored locally as CSV/JSONL and include forecasts, decisions, alerts, reports, calls, failures, drift events and training runs.

## Issues found and fixes

1. Weather and AQI were separated into independent API requests and aligned by UTC timestamp.
2. Historical archive rows lacked usable UV/rain-probability targets; backfill now uses the Historical Forecast API, which returned 1,586 rows for each field in this run.
3. Backward filling and validation-horizon overlap were removed; live forecast rows are kept out of observed history and training.
4. Full SARIMAX result objects created a very large duplicate artifact; compact serialization reduced the active bundle to about 5.5 MB, and the duplicate registry staging artifact is excluded from Git.
5. Drift-triggered training now runs in-process and completed successfully in the final run.
6. Streamlit dataframe display normalizes nested log fields, the dashboard uses current Streamlit sizing arguments, and model explanations use SHAP permutation values when the declared SHAP dependency is installed.
7. The model-backed experience remains scoped to the configured station; the Vercel dashboard can also show worldwide provider-only live forecasts without claiming per-city training or monitoring.

## Deployment and integration status

- **Local Streamlit:** `http://127.0.0.1:8501`
- **Local static/Vercel preview:** `http://127.0.0.1:8502`
- **Vercel:** `vercel.json` selects `public/`; `public/data.json` contains the Islamabad 24-hour snapshot. The static dashboard supports live worldwide city forecasts through Open-Meteo. Vercel serves the static dashboard, not the persistent Streamlit process. Public URL: `https://10pearlslive11.vercel.app`.
- **GitHub Actions:** Hourly ingestion/agent/export and daily training workflows are included. Add repository secrets `OPENWEATHER_API_KEY`, `AQICN_API_KEY`, `GROQ_API_KEY`, `HOPSWORKS_API_KEY`; add variables `GROQ_MODEL` and `HOPSWORKS_PROJECT`. Open-Meteo does not need a key for this use.
- **Hopsworks:** Not connected in this run (`hopsworks_registered=false`) because project credentials were not configured. Local persistence remained active.
