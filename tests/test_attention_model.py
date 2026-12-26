import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np

try:
    import torch  # noqa: F401
except ImportError:
    torch = None

from src.attention_model import AttentionArtifact, fit_attention
from scripts.train import _fit_family, _predict


@unittest.skipIf(torch is None, "PyTorch is an optional training dependency")
class AttentionModelTests(unittest.TestCase):
    def test_attention_artifact_predicts_and_survives_serialization(self):
        rng = np.random.default_rng(42)
        sequences = rng.normal(size=(8, 24, 3)).astype(np.float32)
        targets = sequences[:, -1, 0] * 0.6 + sequences[:, -1, 1] * 0.4

        model = fit_attention(sequences, targets, epochs=1, hidden_size=8, heads=2, layers=1)
        predictions = model.predict_sequences(sequences[:3])

        self.assertIsInstance(model, AttentionArtifact)
        self.assertEqual(predictions.shape, (3,))
        self.assertTrue(np.isfinite(predictions).all())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "attention.joblib"
            joblib.dump(model, path)
            restored = joblib.load(path)
        np.testing.assert_allclose(restored.predict_sequences(sequences[:3]), predictions)

    def test_attention_requires_matching_training_batches(self):
        with self.assertRaisesRegex(ValueError, "matching sequence and target"):
            fit_attention(np.ones((2, 24, 1)), np.ones(1), epochs=1, hidden_size=8, heads=2, layers=1)

    def test_training_pipeline_fits_and_predicts_attention_candidate(self):
        rng = np.random.default_rng(7)
        matrix = rng.normal(size=(40, 4))
        targets = matrix[:, 0] * 0.5 + matrix[:, 1]
        origins = np.arange(23, 35)

        model = _fit_family("attention", matrix, targets, targets, origins, len(matrix))
        predictions = _predict("attention", model, matrix, targets, origins[:3])

        self.assertEqual(predictions.shape, (3,))
        self.assertTrue(np.isfinite(predictions).all())


if __name__ == "__main__":
    unittest.main()
