import importlib.util
import io
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import requests

from src import agents
from src.data_pipeline import METRIC_COLUMNS


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("vercel_live", ROOT / "api" / "live.py")
LIVE_API = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LIVE_API)


class LiveInferenceEndpointTests(unittest.TestCase):
    class MemoryStore:
        def __init__(self):
            self.frames = {}
            self.logs = {}

        def write(self, name, frame):
            self.frames[name] = frame.copy()

        def read(self, name):
            return self.frames.get(name, pd.DataFrame()).copy()

        def append(self, name, frame):
            previous = self.read(name)
            self.frames[name] = pd.concat([previous, frame], ignore_index=True)

        def read_jsonl(self, name):
            return list(self.logs.get(name, []))

        def append_jsonl(self, name, value):
            self.logs.setdefault(name, []).append(value)

    @staticmethod
    def _request(payload=None):
        body = json.dumps(payload).encode("utf-8") if payload is not None else b""
        request = object.__new__(LIVE_API.handler)
        request.headers = {"Content-Length": str(len(body))}
        request.rfile = io.BytesIO(body)
        request.wfile = io.BytesIO()
        request.send_response = Mock()
        request.send_header = Mock()
        request.end_headers = Mock()
        return request

    def test_post_returns_forecasts_aligned_to_recent_provider_inputs(self):
        now = agents._now().floor("h")
        input_times = pd.date_range(end=now, periods=24, freq="h")
        provider = pd.DataFrame({
            "timestamp": input_times,
            "source": "open_meteo_forecast",
            **{metric: np.arange(24, dtype=float) for metric in METRIC_COLUMNS},
        })
        request = self._request()

        with patch.object(LIVE_API, "run_ingestion_with_metadata", return_value=(provider, [], {})), patch.object(
            agents, "load_best", return_value=(None, {})
        ), patch.object(LIVE_API, "load_best", return_value=(None, {})), patch.object(
            LIVE_API, "compute_shap_explanation", return_value=(None, "No model artifact")
        ), patch.object(LIVE_API, "compute_lime_explanation", return_value=(None, "No model artifact")):
            with patch.object(agents, "_call_groq", return_value=None):
                request.do_POST()

        request.send_response.assert_called_once_with(200)
        payload = json.loads(request.wfile.getvalue())
        forecast = payload["forecast"]
        actual = pd.to_datetime([row["timestamp"] for row in forecast], utc=True)
        inputs = pd.to_datetime([row["input_timestamp"] for row in forecast], utc=True)
        expected = input_times + pd.Timedelta(hours=24)

        self.assertEqual(len(forecast), 24)
        self.assertEqual(actual.tolist(), expected.tolist())
        self.assertEqual(actual.tolist(), (inputs + pd.Timedelta(hours=24)).tolist())
        self.assertEqual(payload["city"], "Islamabad")
        self.assertIn("24-hour provider input", payload["forecast_input_source"])
        self.assertEqual(
            {record["action"] for record in payload["agent_decisions"]},
            {"forecast_written", "alert_set_evaluated", "report_written"},
        )
        self.assertEqual(payload["report_status"], "deterministic_fallback")

    def test_live_request_returns_city_specific_view_with_shared_model_note(self):
        now = agents._now().floor("h")
        input_times = pd.date_range(end=now, periods=24, freq="h")
        provider = pd.DataFrame({
            "timestamp": input_times,
            "source": "open_meteo_forecast",
            **{metric: np.arange(24, dtype=float) for metric in METRIC_COLUMNS},
        })
        history_times = pd.date_range(end=now, periods=72, freq="h")
        history = pd.DataFrame({"timestamp": history_times})
        for metric in METRIC_COLUMNS:
            history[metric] = np.arange(72, dtype=float)
            history[f"{metric}_source"] = sorted(LIVE_API.TRAINING_SOURCES_BY_METRIC[metric])[0]
        store = self.MemoryStore()
        request = self._request({"city_id": "lahore"})

        with patch.object(LIVE_API, "_history_for_city", return_value=(history, None)), patch.object(
            LIVE_API, "run_ingestion_with_metadata", return_value=(provider, [], {})
        ), patch.object(LIVE_API, "LocalStore", return_value=store), patch.object(
            agents, "load_best", return_value=(None, {})
        ), patch.object(LIVE_API, "load_best", return_value=(None, {})), patch.object(
            LIVE_API, "compute_shap_explanation", return_value=(None, "No model artifact")
        ), patch.object(LIVE_API, "compute_lime_explanation", return_value=(None, "No model artifact")), patch.object(
            agents, "_call_groq", return_value=None
        ):
            request.do_POST()

        request.send_response.assert_called_once_with(200)
        payload = json.loads(request.wfile.getvalue())
        self.assertEqual(payload["city"], "Lahore")
        self.assertEqual(payload["city_id"], "lahore")
        self.assertTrue(payload["city_live"])
        self.assertIn("Islamabad", payload["model_note"])
        self.assertEqual(len(payload["history"]), 72)
        self.assertEqual(payload["report_status"], "deterministic_fallback")
        actual = pd.to_datetime([row["timestamp"] for row in payload["forecast"]], utc=True)
        inputs = pd.to_datetime([row["input_timestamp"] for row in payload["forecast"]], utc=True)
        self.assertEqual(actual.tolist(), (inputs + pd.Timedelta(hours=24)).tolist())

    def test_live_request_rejects_unknown_city(self):
        request = self._request({"city_id": "not-a-city"})

        request.do_POST()

        request.send_response.assert_called_once_with(400)
        payload = json.loads(request.wfile.getvalue())
        self.assertIn("supported city", payload["error"])

    def test_global_location_uses_geocoded_coordinates_and_timezone(self):
        request = self._request({
            "location": {
                "name": "London, England, United Kingdom",
                "latitude": 51.5072,
                "longitude": -0.1276,
                "timezone": "Europe/London",
            }
        })

        city_id, settings = LIVE_API._request_city(request)

        self.assertEqual(city_id, "worldwide")
        self.assertEqual(settings.city, "London, England, United Kingdom")
        self.assertEqual((settings.lat, settings.lon), (51.5072, -0.1276))
        self.assertEqual(settings.timezone, "Europe/London")

    def test_global_location_rejects_invalid_coordinates_or_timezone(self):
        invalid_locations = [
            {"name": "Somewhere", "latitude": 91, "longitude": 0, "timezone": "UTC"},
            {"name": "Somewhere", "latitude": 0, "longitude": 0, "timezone": "Not/AZone"},
        ]
        for location in invalid_locations:
            with self.subTest(location=location):
                request = self._request({"location": location})
                with self.assertRaises(ValueError):
                    LIVE_API._request_city(request)

    def test_city_history_failure_is_nonfatal_and_uses_bounded_timeout(self):
        with patch.object(
            LIVE_API, "fetch_open_meteo", side_effect=requests.Timeout("archive timed out")
        ) as fetch:
            history, error = LIVE_API._history_for_city("lahore")

        self.assertTrue(history.empty)
        self.assertIn("archive timed out", error)
        self.assertEqual(fetch.call_args.kwargs["timeout"], 5)


if __name__ == "__main__":
    unittest.main()
