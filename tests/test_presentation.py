import unittest

import pandas as pd

from src.presentation import (
    call_table,
    decision_table,
    drift_event_table,
    drift_table,
    feature_label,
    failure_table,
    training_table,
)
from scripts.export_static import _api_failure_snapshot, _public_drift, _public_drift_events


class PresentationTests(unittest.TestCase):
    def test_decisions_show_plain_language_without_nested_details(self):
        table = decision_table([{
            "timestamp": "2026-12-25T18:00:00Z",
            "agent": "drift",
            "action": "drift_checked",
            "details": {"triggered_training": True, "score": {"aqi": 0.9}},
        }], "Asia/Karachi")

        self.assertEqual(table.iloc[0]["Activity"], "Forecast health")
        self.assertEqual(table.iloc[0]["What happened"], "A model update may be needed.")
        self.assertNotIn("score", " ".join(table.iloc[0].astype(str)))

    def test_monitoring_tables_expose_scores_and_thresholds_without_internal_actions(self):
        data = drift_table({"aqi": {"score": 0.8}}, "data", 0.5)
        event = drift_event_table([{
            "timestamp": "2026-12-25T18:00:00Z",
            "metric": "wind_speed",
            "drift_type": "model",
            "score": 2.0,
            "threshold": 1.25,
            "action": "request_training",
        }])

        self.assertEqual(data.iloc[0]["Status"], "Needs attention")
        self.assertEqual(data.iloc[0]["Score"], 0.8)
        self.assertEqual(data.iloc[0]["Threshold"], 0.5)
        self.assertEqual(event.iloc[0]["Weather measure"], "Wind speed (km/h)")
        self.assertEqual(event.iloc[0]["Score"], 2.0)
        self.assertEqual(event.iloc[0]["Threshold"], 1.25)
        self.assertEqual(event.iloc[0]["Next step"], "Reviewing forecast model")
        self.assertNotIn("request_training", " ".join(event.iloc[0].astype(str)))

    def test_calls_failures_and_training_use_readable_statuses(self):
        call = call_table([{"timestamp": "2026-12-25T18:00:00Z", "status": "failed", "error": "HTTP 500"}], "UTC")
        failure = failure_table([{"timestamp": "2026-12-25T18:00:00Z", "error": "HTTP 500"}], "UTC")
        training = training_table([{"trained_at": "2026-12-25T18:00:00Z", "promoted": False, "rows": 120}], "UTC")

        self.assertEqual(call.iloc[0]["Status"], "Unavailable")
        self.assertNotIn("HTTP 500", failure.iloc[0]["Message"])
        self.assertEqual(training.iloc[0]["Result"], "Current model kept")
        self.assertEqual(training.iloc[0]["History reviewed"], "120 hourly records")

    def test_feature_names_are_plain_language(self):
        self.assertEqual(feature_label("temperature_lag_24h"), "Temperature (°C) · value 24 hours earlier")
        self.assertEqual(feature_label("hour_sin"), "Time of day")

    def test_public_drift_export_includes_scores_thresholds_and_status(self):
        drift = _public_drift({
            "source_history_fresh": True,
            "data_drift": {"aqi": {"score": 0.9}},
            "model_drift": {"temperature": {"ratio": 1.0}},
        })

        self.assertEqual(drift["data_drift"], {"aqi": {"score": 0.9, "threshold": 0.5, "flagged": True}})
        self.assertEqual(drift["model_drift"], {"temperature": {"score": 1.0, "threshold": 1.25, "flagged": False}})

    def test_public_drift_hides_stale_data_and_training_recommendations(self):
        drift = _public_drift({
            "checked_at": "2026-12-01T00:00:00Z",
            "events_count": 3,
            "triggered_training": True,
            "matched_forecast_target_pairs": 12,
            "data_drift": {"aqi": {"score": 1.2}},
        })

        self.assertTrue(drift["stale"])
        self.assertEqual(drift["events_count"], 0)
        self.assertFalse(drift["triggered_training"])
        self.assertEqual(drift["matched_forecast_target_pairs"], 0)
        self.assertEqual(drift["data_drift"], {})

    def test_public_drift_keeps_matched_model_scores_when_archive_history_is_delayed(self):
        drift = _public_drift({
            "checked_at": pd.Timestamp.now(tz="UTC").isoformat(),
            "source_history_fresh": False,
            "events_count": 1,
            "triggered_training": False,
            "matched_forecast_target_pairs": 12,
            "data_drift": {"aqi": {"score": 1.2}},
            "model_drift": {"temperature": {"ratio": 1.5}},
        })

        self.assertFalse(drift["stale"])
        self.assertFalse(drift["source_history_fresh"])
        self.assertEqual(drift["matched_forecast_target_pairs"], 12)
        self.assertEqual(drift["data_drift"], {})
        self.assertEqual(drift["model_drift"]["temperature"]["score"], 1.5)

    def test_public_drift_events_hide_legacy_events_when_source_history_is_stale(self):
        events = [{
            "timestamp": "2026-12-01T00:00:00Z",
            "metric": "temperature",
            "drift_type": "data",
            "action": "request_training",
            "score": 0.8,
            "threshold": 0.5,
        }]

        self.assertEqual(_public_drift_events(events, {"checked_at": "2026-12-01T00:00:00Z"}), [])
        self.assertEqual(len(_public_drift_events(events, {"source_history_fresh": True})), 1)

    def test_api_failure_snapshot_lists_fallbacks_without_raw_errors(self):
        failures = _api_failure_snapshot(
            {"openweather": "HTTPError: request failed with appid=secret-value"},
            [{
                "provider": "groq",
                "timestamp": "2026-12-25T18:00:00Z",
                "error": "ConnectTimeout: authorization=secret-value",
            }],
            [{
                "operation": "write",
                "name": "weather_features",
                "timestamp": "2026-12-25T18:00:00Z",
                "error": "Timeout: private endpoint details",
            }],
            {"hopsworks_error": "RuntimeError: registry credentials invalid"},
        )

        self.assertEqual(
            [failure["service"] for failure in failures],
            ["openweather", "groq", "hopsworks_write", "hopsworks_model_registry"],
        )
        self.assertEqual(failures[0]["error_type"], "HTTPError")
        self.assertIn("Open-Meteo", failures[0]["fallback"])
        self.assertEqual(failures[1]["error_type"], "ConnectTimeout")
        self.assertIn("Local", failures[2]["fallback"])
        self.assertNotIn("secret-value", str(failures))
        self.assertNotIn("private endpoint", str(failures))


if __name__ == "__main__":
    unittest.main()
