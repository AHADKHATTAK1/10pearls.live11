import unittest
from unittest.mock import patch
from types import SimpleNamespace

import pandas as pd
import requests

from src import data_pipeline
from src.data_pipeline import add_features, fetch_aqicn, fetch_open_meteo, source_verified_history


class DataPipelineProvenanceTests(unittest.TestCase):
    def test_feature_imputation_does_not_use_later_values(self):
        timestamps = pd.date_range("2026-12-10T00:00:00Z", periods=3, freq="h")
        frame = pd.DataFrame({
            "timestamp": timestamps,
            "temperature": [10.0, float("nan"), 30.0],
        })

        result = add_features(frame)

        self.assertEqual(result.loc[1, "temperature"], 10.0)

    def test_historical_weather_and_forecast_only_targets_keep_separate_sources(self):
        payloads = [
            {
                "hourly": {
                    "time": ["2026-12-10T00:00", "2026-12-10T01:00"],
                    "temperature_2m": [4.0, 5.0],
                    "precipitation": [0.0, 0.2],
                    "relative_humidity_2m": [70, 72],
                    "wind_speed_10m": [8, 9],
                    "wind_direction_10m": [180, 190],
                }
            },
            {
                "hourly": {
                    "time": ["2026-12-10T00:00", "2026-12-10T01:00"],
                    "precipitation_probability": [10, 20],
                    "uv_index": [0.0, 0.0],
                }
            },
            {
                "hourly": {
                    "time": ["2026-12-10T00:00", "2026-12-10T01:00"],
                    "us_aqi": [45, 50],
                }
            },
        ]

        class Response:
            def __init__(self, value):
                self.value = value

            def raise_for_status(self):
                return None

            def json(self):
                return self.value

        with patch("src.data_pipeline.requests.get", side_effect=[Response(value) for value in payloads]) as get:
            frame = fetch_open_meteo("2026-12-10", "2026-12-10")

        self.assertIn("archive-api.open-meteo.com", get.call_args_list[0].args[0])
        self.assertIn("historical-forecast-api.open-meteo.com", get.call_args_list[1].args[0])
        self.assertEqual(frame.loc[0, "temperature_source"], "open_meteo_reanalysis")
        self.assertEqual(frame.loc[0, "rain_probability_source"], "open_meteo_historical_forecast")
        self.assertEqual(frame.loc[0, "aqi_source"], "open_meteo_air_quality_archive")
        self.assertEqual(frame.loc[1, "uv_index"], 0.0)

    def test_open_meteo_air_quality_failure_is_recorded_while_weather_survives(self):
        payloads = [
            {
                "hourly": {
                    "time": ["2026-12-10T00:00"],
                    "temperature_2m": [4.0],
                    "precipitation": [0.0],
                    "relative_humidity_2m": [70],
                    "wind_speed_10m": [8],
                    "wind_direction_10m": [180],
                }
            },
            {
                "hourly": {
                    "time": ["2026-12-10T00:00"],
                    "precipitation_probability": [10],
                    "uv_index": [0.0],
                }
            },
        ]

        class Response:
            def __init__(self, value):
                self.value = value

            def raise_for_status(self):
                return None

            def json(self):
                return self.value

        with patch(
            "src.data_pipeline.requests.get",
            side_effect=[Response(value) for value in payloads] + [requests.Timeout("AQI timeout")],
        ):
            frame = fetch_open_meteo("2026-12-10", "2026-12-10")

        self.assertEqual(frame.loc[0, "temperature"], 4.0)
        self.assertEqual(frame.attrs["source_errors"]["open_meteo_air_quality"], "Timeout: AQI timeout")

    def test_aqicn_local_timestamp_is_converted_using_station_timezone(self):
        class Response:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "status": "ok",
                    "data": {"time": {"s": "2027-01-01 21:00:00"}, "aqi": 42},
                }

        with patch.dict("os.environ", {"AQICN_API_KEY": "test-key"}), patch.object(
            data_pipeline, "SETTINGS",
            SimpleNamespace(lat=33.6844, lon=73.0479, timezone="Asia/Karachi"),
        ), patch("src.data_pipeline.requests.get", return_value=Response()):
            frame = fetch_aqicn()

        self.assertEqual(frame.loc[0, "timestamp"], pd.Timestamp("2027-01-01T16:00:00Z"))
        self.assertEqual(frame.loc[0, "aqi"], 42)

    def test_source_verified_history_excludes_future_and_unverified_values_by_metric(self):
        now = pd.Timestamp.now(tz="UTC").floor("h")
        frame = pd.DataFrame({
            "timestamp": [now - pd.Timedelta(hours=1), now + pd.Timedelta(hours=1)],
            "temperature": [12.0, 13.0],
            "temperature_source": ["open_meteo_reanalysis", "open_meteo_forecast"],
            "rain_probability": [20.0, 80.0],
            "rain_probability_source": [
                "open_meteo_historical_forecast",
                "open_meteo_forecast",
            ],
            "wind_direction": [180.0, 90.0],
            "wind_direction_source": ["legacy_unknown", "open_meteo_forecast"],
            "wind_dir_sin": [0.0, 1.0],
        })

        result = source_verified_history(frame, as_of=now)

        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["temperature"], 12.0)
        self.assertEqual(result.iloc[0]["rain_probability"], 20.0)
        self.assertTrue(pd.isna(result.iloc[0]["wind_direction"]))
        self.assertTrue(pd.isna(result.iloc[0]["wind_dir_sin"]))


if __name__ == "__main__":
    unittest.main()
