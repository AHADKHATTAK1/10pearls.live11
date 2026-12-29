import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.store import FORECAST_LEDGER_RETENTION_DAYS, LocalStore


class LocalStoreRetentionTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
