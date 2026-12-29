import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src import agents


class FakeStore:
    def __init__(self):
        self.saved_state = None

    def read_json(self, name):
        return {}

    def write_json(self, name, value):
        self.saved_state = value


class AgentGraphFallbackTests(unittest.TestCase):
    def setUp(self):
        self.store = FakeStore()
        self.store_patch = patch.object(agents, "LocalStore", return_value=self.store)
        self.store_patch.start()
        self.addCleanup(self.store_patch.stop)

    def test_missing_langgraph_uses_sequential_fallback(self):
        forecast = patch.object(agents, "_forecast_node", return_value={"forecast": []})
        alert = patch.object(agents, "_alert_node", return_value={"alerts": []})
        report = patch.object(agents, "_report_node", return_value={"report": "ok"})
        drift = patch.object(agents, "_drift_node", return_value={"drift": {}})
        node_patches = [forecast, alert, report, drift]
        mocks = [item.start() for item in node_patches]
        for item in node_patches:
            self.addCleanup(item.stop)

        with patch.object(agents, "_build_graph", side_effect=ImportError("langgraph missing")):
            result = agents.run_agent_graph(pd.DataFrame())

        self.assertEqual(result["engine"], "sequential_fallback")
        for node in mocks:
            node.assert_called_once()

    def test_import_error_during_graph_execution_is_not_replayed_as_fallback(self):
        fallback = patch.object(agents, "_forecast_node")
        forecast = fallback.start()
        self.addCleanup(fallback.stop)
        graph = Mock()
        graph.invoke.side_effect = ImportError("node dependency missing")

        with patch.object(agents, "_build_graph", return_value=graph):
            with self.assertRaisesRegex(ImportError, "node dependency missing"):
                agents.run_agent_graph(pd.DataFrame())

        forecast.assert_not_called()

    def test_attention_model_family_is_used_for_future_predictions(self):
        class FakeAttention:
            def predict_sequences(self, sequences):
                self.sequence_shape = sequences.shape
                return np.arange(len(sequences), dtype=float)

        estimator = FakeAttention()
        observed = pd.DataFrame({
            "temperature": np.arange(48, dtype=float),
            "hour_sin": np.zeros(48),
        })
        bundle = {
            "feature_cols": ["temperature", "hour_sin"],
            "models": {"temperature": {"family": "attention", "estimator": estimator}},
        }

        with patch.object(agents, "load_best", return_value=(bundle, {})):
            prediction, family = agents._future_model_predictions("temperature", observed, bundle)

        self.assertEqual(family, "attention")
        self.assertEqual(len(prediction), 24)
        self.assertEqual(estimator.sequence_shape, (24, 24, 2))
        self.assertEqual(prediction, list(map(float, range(24))))

    def test_deterministic_weather_report_has_daypart_outlook(self):
        times = pd.date_range("2026-12-25T00:00:00Z", periods=24, freq="h")
        forecast = pd.DataFrame([
            {
                "timestamp": timestamp,
                "metric": metric,
                "forecast": value,
            }
            for timestamp in times
            for metric, value in (("temperature", 18.0), ("rain_probability", 25.0))
        ])

        report = agents._deterministic_report(forecast, [])

        self.assertIn("Morning:", report)
        self.assertIn("Afternoon:", report)
        self.assertIn("Evening and overnight:", report)


class ProviderForecastProvenanceTests(unittest.TestCase):
    def test_demo_fallback_is_not_used_as_a_current_provider_input(self):
        now = pd.Timestamp.now(tz="UTC").floor("h")
        provider = pd.DataFrame({
            "timestamp": [now, now],
            "temperature": [99.0, 10.0],
            "source": ["demo_fallback", "open_meteo_forecast"],
        })

        result = agents._current_provider_inputs(provider, now)

        self.assertEqual(result["source"].tolist(), ["open_meteo_forecast"])
        self.assertEqual(result["temperature"].tolist(), [10.0])


if __name__ == "__main__":
    unittest.main()
