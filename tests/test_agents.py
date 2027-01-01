import json
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src import agents
from src.data_pipeline import METRIC_COLUMNS, TRAINING_SOURCES_BY_METRIC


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

    def test_ridge_inference_ignores_unrelated_metric_distribution_shift(self):
        class FakeScaler:
            mean_ = np.array([10.0, 0.0, 8.0])

        class FakeRidge:
            named_steps = {"standardscaler": FakeScaler()}

            def predict(self, matrix):
                self.received_aqi = matrix[:, 1].copy()
                self.received_temperature_lag = matrix[:, 2].copy()
                return 15.0 + matrix[:, 1] + matrix[:, 2]

        estimator = FakeRidge()
        observed = pd.DataFrame({
            "temperature": np.full(24, 10.0),
            "aqi": np.full(24, 150, dtype=int),
            "temperature_lag_24h": np.full(24, np.nan),
        })
        bundle = {
            "feature_cols": ["temperature", "aqi", "temperature_lag_24h"],
            "models": {"temperature": {"family": "ridge", "estimator": estimator}},
        }

        with patch.object(agents, "load_best", return_value=(bundle, {})):
            prediction, family = agents._future_model_predictions("temperature", observed, bundle)

        self.assertEqual(family, "ridge")
        self.assertEqual(prediction, [23.0] * 24)
        np.testing.assert_array_equal(estimator.received_aqi, np.zeros(24))
        np.testing.assert_array_equal(estimator.received_temperature_lag, np.full(24, 8.0))

    def test_implausible_humidity_model_output_uses_labeled_persistence_fallback(self):
        class FakeScaler:
            mean_ = np.array([55.0])

        class FakeRidge:
            named_steps = {"standardscaler": FakeScaler()}

            def predict(self, matrix):
                return np.full(len(matrix), -25.0)

        values = np.linspace(40.0, 70.0, 24)
        observed = pd.DataFrame({"humidity": values})
        bundle = {
            "feature_cols": ["humidity"],
            "models": {"humidity": {"family": "ridge", "estimator": FakeRidge()}},
        }

        with patch.object(agents, "load_best", return_value=(bundle, {})):
            prediction, family = agents._future_model_predictions("humidity", observed, bundle)

        self.assertEqual(family, "naive_24h_fallback_after_ridge")
        self.assertEqual(prediction, values.tolist())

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

    def test_groq_report_prompt_includes_local_window_and_editorial_guardrails(self):
        class ReportStore:
            def __init__(self):
                self.records = {}

            def read_jsonl(self, name):
                return self.records.get(name, [])

            def append_jsonl(self, name, record):
                self.records.setdefault(name, []).append(record)

        forecast = [
            {"timestamp": "2026-12-25T00:00:00Z", "metric": "temperature", "forecast": 18.0},
            {"timestamp": "2026-12-25T01:00:00Z", "metric": "temperature", "forecast": 19.0},
        ]
        response = Mock()
        response.json.return_value = {"choices": [{"message": {"content": "Forecast headline and bulletin."}}]}
        expected_start = pd.Timestamp(forecast[0]["timestamp"]).tz_convert(agents.SETTINGS.timezone).strftime("%Y-%m-%d %H:%M %Z")
        store = ReportStore()

        with patch.dict("os.environ", {"GROQ_API_KEY": "test-key"}, clear=True):
            with patch.object(agents.requests, "post", return_value=response) as post:
                result = agents._report_node({
                    "store": store,
                    "forecast": forecast,
                    "alerts": [],
                    "audience_advisories": {},
                    "force_report": True,
                })

        request = post.call_args.kwargs["json"]
        user_payload = json.loads(request["messages"][1]["content"])
        system_prompt = request["messages"][0]["content"].lower()
        self.assertEqual(result["report"], "Forecast headline and bulletin.")
        self.assertEqual(request["model"], agents.DEFAULT_GROQ_MODEL)
        self.assertEqual(user_payload["forecast_window"]["start_local"], expected_start)
        self.assertIn("one-line headline", system_prompt)
        self.assertIn("do not invent current conditions", system_prompt)
        self.assertGreaterEqual(request["max_tokens"], 1000)

    def test_empty_groq_completion_is_logged_as_a_failure(self):
        class CallStore:
            def __init__(self):
                self.records = {}

            def append_jsonl(self, name, record):
                self.records.setdefault(name, []).append(record)

        response = Mock()
        response.json.return_value = {
            "choices": [{"message": {"content": ""}, "finish_reason": "length"}],
        }
        store = CallStore()

        with patch.dict("os.environ", {"GROQ_API_KEY": "test-key"}, clear=True):
            with patch.object(agents.requests, "post", return_value=response):
                result = agents._call_groq("report prompt", store)

        self.assertIsNone(result)
        self.assertEqual(store.records["agent_calls"][0]["status"], "failed")
        self.assertEqual(store.records["failed_agent_calls"][0]["status"], "failed")
        self.assertIn("finish_reason=length", store.records["failed_agent_calls"][0]["error"])

    def test_truncated_groq_completion_is_logged_as_a_failure(self):
        class CallStore:
            def __init__(self):
                self.records = {}

            def append_jsonl(self, name, record):
                self.records.setdefault(name, []).append(record)

        response = Mock()
        response.json.return_value = {
            "choices": [{
                "message": {"content": "From 9 p.m. tonight through tomorrow evening, the forecast is"},
                "finish_reason": "length",
            }],
        }
        store = CallStore()

        with patch.dict("os.environ", {"GROQ_API_KEY": "test-key"}, clear=True):
            with patch.object(agents.requests, "post", return_value=response):
                result = agents._call_groq("report prompt", store)

        self.assertIsNone(result)
        self.assertEqual(store.records["failed_agent_calls"][0]["status"], "failed")
        self.assertIn("finish_reason=length", store.records["failed_agent_calls"][0]["error"])

    def test_empty_forecast_does_not_reuse_or_generate_a_news_report(self):
        class ReportStore:
            def __init__(self):
                self.records = {"weather_reports": [{"report": "Stale report", "status": "llm"}]}

            def read_jsonl(self, name):
                return self.records.get(name, [])

            def append_jsonl(self, name, record):
                self.records.setdefault(name, []).append(record)

        store = ReportStore()
        with patch.object(agents, "_call_groq") as call_groq:
            result = agents._report_node({
                "store": store,
                "forecast": [],
                "alerts": [],
                "force_report": True,
            })

        self.assertIn("unavailable", result["report"])
        self.assertEqual(store.records["weather_reports"][-1]["status"], "unavailable")
        call_groq.assert_not_called()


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

    def test_recent_provider_window_requires_a_complete_consecutive_day(self):
        now = agents._now().floor("h")
        timestamps = pd.date_range(end=now, periods=24, freq="h")
        provider = pd.DataFrame({
            "timestamp": timestamps,
            "temperature": np.arange(24, dtype=float),
            "source": "open_meteo_forecast",
        })

        result = agents._recent_provider_window(provider, now)
        incomplete = agents._recent_provider_window(provider.iloc[1:], now)

        self.assertEqual(len(result), 24)
        self.assertTrue(incomplete.empty)


class ForecastTimingAndDriftTests(unittest.TestCase):
    class Store:
        def __init__(self, features=None, training_runs=None):
            self.features = features if features is not None else pd.DataFrame()
            self.training_runs = training_runs or []
            self.saved_forecast = pd.DataFrame()
            self.saved_events = []
            self.saved_decisions = []
            self.saved_json = {}

        def read(self, name):
            if name == "weather_features":
                return self.features
            return pd.DataFrame()

        def append(self, name, frame):
            if name == "forecast_ledger_rows":
                self.saved_forecast = frame

        def read_jsonl(self, name):
            if name == "training_runs":
                return self.training_runs
            return []

        def append_jsonl(self, name, value):
            if name == "drift_events":
                self.saved_events.append(value)
            elif name == "agent_decisions":
                self.saved_decisions.append(value)

        def write_json(self, name, value):
            self.saved_json[name] = value

    def test_forecast_targets_are_each_input_timestamp_plus_24_hours(self):
        timestamps = pd.date_range(end=agents._now().floor("h"), periods=48, freq="h")
        features = pd.DataFrame({"timestamp": timestamps})
        for metric in METRIC_COLUMNS:
            features[metric] = np.arange(len(timestamps), dtype=float)
            features[f"{metric}_source"] = sorted(TRAINING_SOURCES_BY_METRIC[metric])[0]
        store = self.Store(features)

        with patch.object(agents, "LocalStore", return_value=store), patch.object(
            agents, "load_best", return_value=(None, {})
        ):
            agents._forecast_node({"features": features, "store": store})

        actual = pd.to_datetime(store.saved_forecast["timestamp"], utc=True).drop_duplicates().tolist()
        expected = (timestamps[-24:] + pd.Timedelta(hours=24)).tolist()
        self.assertEqual(actual, expected)
        input_times = pd.to_datetime(store.saved_forecast["input_timestamp"], utc=True).drop_duplicates().tolist()
        self.assertEqual(actual, (pd.DatetimeIndex(input_times) + pd.Timedelta(hours=24)).tolist())

    def test_stale_history_is_not_used_for_a_current_forecast(self):
        now = agents._now().floor("h")
        timestamps = pd.date_range(end=now - pd.Timedelta(hours=5), periods=48, freq="h")
        features = pd.DataFrame({"timestamp": timestamps})
        for metric in METRIC_COLUMNS:
            features[metric] = np.arange(len(timestamps), dtype=float)
            features[f"{metric}_source"] = sorted(TRAINING_SOURCES_BY_METRIC[metric])[0]
        store = self.Store(features)

        with patch.object(agents, "LocalStore", return_value=store), patch.object(
            agents, "load_best"
        ) as load_best:
            result = agents._forecast_node({"features": features, "store": store})

        self.assertEqual(result["forecast"], [])
        self.assertTrue(store.saved_forecast.empty)
        self.assertEqual(store.saved_decisions[-1]["action"], "forecast_skipped")
        load_best.assert_not_called()

    def test_recent_training_suppresses_repeated_drift_retraining(self):
        now = agents._now()
        store = self.Store(training_runs=[{"trained_at": (now - pd.Timedelta(hours=2)).isoformat()}])
        features = pd.DataFrame({
            "timestamp": pd.date_range(end=now.floor("h"), periods=48, freq="h"),
            "temperature": np.arange(48, dtype=float),
        })

        with patch.object(agents, "LocalStore", return_value=store), patch.object(
            agents, "load_best", return_value=(None, {})
        ), patch.object(
            agents, "_data_drift", return_value={"temperature": {"score": 1.0}}
        ), patch.object(agents, "_model_drift", return_value=({}, 0)):
            result = agents._drift_node({"features": features, "store": store})

        self.assertFalse(result["triggered_training"])
        self.assertEqual(store.saved_events[0]["action"], "suppressed_training_cooldown")

    def test_stale_history_is_not_classified_as_live_data_drift(self):
        now = agents._now()
        stale = pd.DataFrame({
            "timestamp": pd.date_range(end=now - pd.Timedelta(days=5), periods=72, freq="h"),
            "temperature": np.arange(72, dtype=float),
        })

        self.assertEqual(agents._data_drift(stale, {}), {})

    def test_archive_delayed_actuals_match_forecasts_within_lookback(self):
        now = agents._now().floor("h")
        stale_times = pd.date_range(end=now - pd.Timedelta(days=5), periods=72, freq="h")
        frame = pd.DataFrame({"timestamp": stale_times, "temperature": np.arange(72, dtype=float)})
        ledger = pd.DataFrame({
            "timestamp": stale_times[-6:],
            "forecast_created_at": stale_times[-6:] - pd.Timedelta(hours=24),
            "metric": "temperature",
            "forecast": np.arange(66, 72, dtype=float),
        })

        class LedgerStore:
            def read(self, name):
                return ledger if name == "forecast_ledger_rows" else pd.DataFrame()

        result, pairs = agents._model_drift(
            LedgerStore(),
            frame,
            {"per_metric": {"temperature": {"rmse": 1.0}}},
        )

        self.assertEqual(pairs, 6)
        self.assertEqual(result["temperature"]["pairs"], 6)
        self.assertEqual(result["temperature"]["recent_rmse"], 0.0)

    def test_recent_forecasts_are_matched_to_actuals_by_target_timestamp(self):
        now = agents._now().floor("h")
        target_times = pd.date_range(end=now, periods=6, freq="h")
        actual_values = np.arange(6, dtype=float) + 10
        frame = pd.DataFrame({"timestamp": target_times, "temperature": actual_values})
        ledger = pd.DataFrame({
            "timestamp": target_times,
            "forecast_created_at": target_times - pd.Timedelta(hours=24),
            "metric": "temperature",
            "forecast": actual_values + 1,
        })

        class LedgerStore:
            def read(self, name):
                return ledger if name == "forecast_ledger_rows" else pd.DataFrame()

        result, pairs = agents._model_drift(
            LedgerStore(),
            frame,
            {"per_metric": {"temperature": {"rmse": 1.0}}},
        )

        self.assertEqual(pairs, 6)
        self.assertEqual(result["temperature"]["pairs"], 6)
        self.assertEqual(result["temperature"]["recent_rmse"], 1.0)


if __name__ == "__main__":
    unittest.main()
