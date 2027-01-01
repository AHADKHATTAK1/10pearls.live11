import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd

from src import hopsworks_store
from src.store import FORECAST_LEDGER_RETENTION_DAYS, LocalStore


class LocalStoreRetentionTests(unittest.TestCase):
    def test_hopsworks_login_uses_project_host_and_port_configuration(self):
        project = object()
        login = Mock(return_value=project)
        fake_hopsworks = SimpleNamespace(login=login)
        with patch.dict("os.environ", {
            "HOPSWORKS_API_KEY": "test-key",
            "HOPSWORKS_PROJECT": "weather-project",
            "HOPSWORKS_HOST": "eu-west.cloud.hopsworks.ai",
            "HOPSWORKS_PORT": "443",
        }), patch.dict("sys.modules", {"hopsworks": fake_hopsworks}), patch.object(
            hopsworks_store, "_PROJECT", None
        ):
            result = hopsworks_store._project()

        self.assertIs(result, project)
        login.assert_called_once_with(
            api_key_value="test-key",
            project="weather-project",
            host="eu-west.cloud.hopsworks.ai",
            port=443,
        )

    def test_forecast_append_prunes_rows_older_than_retention_window(self):
        now = pd.Timestamp.now(tz="UTC")
        with tempfile.TemporaryDirectory() as directory:
            store = LocalStore(Path(directory))
            store.write("forecast_ledger_rows", pd.DataFrame({
                "timestamp": [
                    now - pd.Timedelta(days=FORECAST_LEDGER_RETENTION_DAYS + 1),
                    now - pd.Timedelta(days=FORECAST_LEDGER_RETENTION_DAYS - 1),
                ],
                "forecast": [1.0, 2.0],
            }))

            store.append("forecast_ledger_rows", pd.DataFrame({
                "timestamp": [now],
                "forecast": [3.0],
            }))

            retained = store.read("forecast_ledger_rows")
            self.assertEqual(retained["forecast"].tolist(), [2.0, 3.0])

    def test_legacy_csv_is_migrated_to_ignored_json_frame_and_removed(self):
            with tempfile.TemporaryDirectory() as directory:
                store = LocalStore(Path(directory))
                legacy = Path(directory) / "weather_features.csv"
                legacy.write_text(
                    "timestamp,temperature\n2026-12-10T00:00:00Z,11.0\n",
                    encoding="utf-8",
                )

                frame = store.read("weather_features")

                self.assertEqual(frame["temperature"].tolist(), [11.0])
                self.assertFalse(legacy.exists())
                self.assertTrue((Path(directory) / "local_frames" / "weather_features.json").exists())

    def test_new_local_frame_fallback_does_not_write_csv(self):
            with tempfile.TemporaryDirectory() as directory:
                store = LocalStore(Path(directory))
                store.write("weather_features", pd.DataFrame({"temperature": [11.0]}))

                self.assertEqual(store.read("weather_features")["temperature"].tolist(), [11.0])
                self.assertFalse((Path(directory) / "weather_features.csv").exists())

    def test_feature_store_is_preferred_when_it_has_data(self):
        remote = pd.DataFrame({"timestamp": ["2026-12-10T00:00:00Z"], "temperature": [11.0]})
        with tempfile.TemporaryDirectory() as directory:
            store = LocalStore(Path(directory))
            store.write("weather_features", pd.DataFrame({"temperature": [5.0]}))
            with patch("src.hopsworks_store.is_configured", return_value=True), patch(
                "src.hopsworks_store.read_feature_group", return_value=remote
            ):
                result = store.read("weather_features")

        self.assertEqual(result["temperature"].tolist(), [11.0])

    def test_fresh_local_provider_inputs_win_over_stale_feature_store_copy(self):
        now = pd.Timestamp.now(tz="UTC").floor("h")
        local = pd.DataFrame({
            "timestamp": pd.date_range(end=now, periods=24, freq="h"),
            "temperature": range(24),
            "source": "open_meteo_forecast",
        })
        remote = pd.DataFrame({
            "timestamp": pd.date_range(end=now - pd.Timedelta(hours=1), periods=24, freq="h"),
            "temperature": range(24),
            "source": "open_meteo_forecast",
        })
        with tempfile.TemporaryDirectory() as directory:
            store = LocalStore(Path(directory))
            store.write("provider_forecast_features", local)
            with patch("src.hopsworks_store.is_configured", return_value=True), patch(
                "src.hopsworks_store.read_feature_group", return_value=remote
            ) as read_remote:
                result = store.read("provider_forecast_features")

        self.assertEqual(pd.to_datetime(result["timestamp"], utc=True).max(), now)
        read_remote.assert_not_called()

    def test_feature_store_write_failure_keeps_local_copy_and_records_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            store = LocalStore(Path(directory))
            frame = pd.DataFrame({"timestamp": ["2026-12-10T00:00:00Z"], "temperature": [11.0]})
            with patch("src.hopsworks_store.is_configured", return_value=True), patch(
                "src.hopsworks_store.sync_frame", return_value=False
            ), patch("src.hopsworks_store.last_error", return_value="connection timeout"):
                store.write("weather_features", frame)

            self.assertEqual(store.read("weather_features")["temperature"].tolist(), [11.0])
            failures = store.read_jsonl("persistence_failures")

        self.assertEqual(failures[0]["operation"], "write")
        self.assertEqual(failures[0]["error"], "connection timeout")

    def test_feature_store_read_failure_falls_back_to_local_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            store = LocalStore(Path(directory))
            store.write("weather_features", pd.DataFrame({"temperature": [11.0]}))
            with patch("src.hopsworks_store.is_configured", return_value=True), patch(
                "src.hopsworks_store.read_feature_group", return_value=None
            ), patch("src.hopsworks_store.last_error", return_value="connection timeout"):
                result = store.read("weather_features")
            failures = store.read_jsonl("persistence_failures")

        self.assertEqual(result["temperature"].tolist(), [11.0])
        self.assertEqual(failures[0]["operation"], "read")
        self.assertEqual(failures[0]["error"], "connection timeout")

    def test_missing_feature_group_is_reported_as_a_fallback(self):
        project = SimpleNamespace(
            get_feature_store=Mock(return_value=SimpleNamespace(
                get_feature_group=Mock(return_value=None),
            )),
        )
        with patch("src.hopsworks_store.is_configured", return_value=True), patch.object(
            hopsworks_store, "_project", return_value=project
        ), patch.object(hopsworks_store, "_LAST_ERROR", ""):
            result = hopsworks_store.read_feature_group("forecast_ledger_rows")
            error = hopsworks_store.last_error()

        self.assertIsNone(result)
        self.assertEqual(error, "Feature group forecast_ledger_rows version 1 was not found.")


if __name__ == "__main__":
    unittest.main()
