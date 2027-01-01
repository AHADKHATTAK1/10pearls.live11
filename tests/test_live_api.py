import importlib.util
import io
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src import agents
from src.data_pipeline import METRIC_COLUMNS


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("vercel_live", ROOT / "api" / "live.py")
LIVE_API = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LIVE_API)


class LiveInferenceEndpointTests(unittest.TestCase):
    def test_post_returns_forecasts_aligned_to_recent_provider_inputs(self):
        now = agents._now().floor("h")
        input_times = pd.date_range(end=now, periods=24, freq="h")
        provider = pd.DataFrame({
            "timestamp": input_times,
            "source": "open_meteo_forecast",
            **{metric: np.arange(24, dtype=float) for metric in METRIC_COLUMNS},
        })
        request = object.__new__(LIVE_API.handler)
        request.wfile = io.BytesIO()
        request.send_response = Mock()
        request.send_header = Mock()
        request.end_headers = Mock()

        with patch.object(LIVE_API, "run_ingestion_with_metadata", return_value=(provider, [], {})), patch.object(
            agents, "load_best", return_value=(None, {})
        ):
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
            {"forecast_written", "alert_set_evaluated"},
        )


if __name__ == "__main__":
    unittest.main()
