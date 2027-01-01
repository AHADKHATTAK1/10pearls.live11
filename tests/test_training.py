import unittest

import numpy as np
import pandas as pd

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


if __name__ == "__main__":
    unittest.main()
