import unittest
from datetime import datetime, timedelta, timezone

from scripts.notify_drift import actionable_events, event_fingerprint


class DriftNotificationTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2027, 1, 1, 12, tzinfo=timezone.utc)
        self.summary = {
            "checked_at": self.now.isoformat(),
            "source_history_fresh": True,
            "events": [
                {"drift_type": "data", "metric": "temperature", "score": 0.8, "threshold": 0.5},
            ],
        }

    def test_only_fresh_source_verified_drift_is_actionable(self):
        self.assertEqual(len(actionable_events(self.summary, self.now)), 1)

        stale = dict(self.summary, checked_at=(self.now - timedelta(hours=37)).isoformat())
        unverified = dict(self.summary, source_history_fresh=False)
        self.assertEqual(actionable_events(stale, self.now), [])
        self.assertEqual(actionable_events(unverified, self.now), [])

    def test_fingerprint_is_stable_and_tracks_metric_and_drift_type(self):
        events = [
            {"drift_type": "data", "metric": "temperature", "score": 0.8},
            {"drift_type": "model", "metric": "aqi", "score": 1.6},
        ]
        self.assertEqual(event_fingerprint(events), event_fingerprint(list(reversed(events))))
        self.assertNotEqual(event_fingerprint(events), event_fingerprint(events[:1]))


if __name__ == "__main__":
    unittest.main()
