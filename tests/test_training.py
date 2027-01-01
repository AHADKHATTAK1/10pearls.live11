from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import train as train_module
from scripts.train import _targets_at_horizon


class HorizonTargetAlignmentTests(unittest.TestCase):
    def test_targets_match_exact_timestamp_after_horizon_even_with_gaps(self):
        timestamps = pd.date_range("2026-12-01T00:00:00Z", periods=60, freq="h")
        keep = np.arange(len(timestamps)) != 25
        timestamps = timestamps[keep]
        values = pd.Series(np.arange(len(keep), dtype=float)[keep])

        targets = _targets_at_horizon(pd.Series(timestamps), values)

        target_by_time = pd.Series(values.to_numpy(), index=timestamps)
        expected = target_by_time.reindex(timestamps + pd.Timedelta(hours=24)).to_numpy()
        np.testing.assert_allclose(targets, expected, equal_nan=True)
        self.assertTrue(np.isnan(targets[np.flatnonzero(timestamps == pd.Timestamp("2026-12-01T01:00:00Z"))[0]]))

    def test_load_previous_discards_bundle_with_mismatched_feature_columns(self):
        bundle = {"feature_cols": ["temperature", "aqi"], "models": {"temperature": {"family": "ridge"}}}
        with TemporaryDirectory() as directory:
            models_dir = Path(directory)
            artifact_path = models_dir / "best_model.joblib"
            artifact_path.touch()
            (models_dir / "model_metadata.json").write_text(
                '{"training_sources": {"temperature": ["open_meteo_reanalysis"]}}',
                encoding="utf-8",
            )
            with patch.object(train_module, "MODELS_DIR", models_dir), \
                 patch.object(train_module, "ARTIFACT_PATH", artifact_path), \
                 patch.object(train_module.joblib, "load", return_value=bundle):
                self.assertEqual(train_module._load_previous(["aqi", "temperature"]), {})
                self.assertEqual(train_module._load_previous(["temperature", "aqi"]), bundle)


if __name__ == "__main__":
    unittest.main()
