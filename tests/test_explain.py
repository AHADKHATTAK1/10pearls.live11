import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.explain import compute_lime_explanation


class _Estimator:
    def predict(self, values):
        return np.asarray(values)[:, 0] * 2 + np.asarray(values)[:, 1]


class LimeExplanationTests(unittest.TestCase):
    def test_lime_returns_local_feature_contributions(self):
        class FakeExplanation:
            local_exp = {1: [(0, 0.75), (1, -0.25)]}

        class FakeExplainer:
            def __init__(self, **kwargs):
                self.options = kwargs

            def explain_instance(self, values, predict_fn, **kwargs):
                self.prediction = predict_fn(values.reshape(1, -1))
                return FakeExplanation()

        module = types.ModuleType("lime.lime_tabular")
        module.LimeTabularExplainer = FakeExplainer
        parent = types.ModuleType("lime")
        parent.__path__ = []
        parent.lime_tabular = module
        features = pd.DataFrame({
            "timestamp": pd.date_range(end=pd.Timestamp.now(tz="UTC").floor("h"), periods=4, freq="h"),
            "temperature": [10.0, 11.0, 12.0, 13.0],
            "hour_sin": [0.0, 0.5, 0.0, -0.5],
        })
        model = {
            "feature_cols": ["temperature", "hour_sin"],
            "models": {"temperature": {"family": "ridge", "estimator": _Estimator()}},
        }

        with patch.dict(sys.modules, {"lime": parent, "lime.lime_tabular": module}):
            result, status = compute_lime_explanation(model, {}, features, "temperature")

        self.assertEqual(status, "ok")
        self.assertEqual(result["method"], "LIME tabular explainer")
        self.assertEqual(result["local_explanation"]["feature"].tolist(), ["temperature", "hour_sin"])
        self.assertEqual(result["local_explanation"]["lime_weight"].tolist(), [0.75, -0.25])


if __name__ == "__main__":
    unittest.main()
