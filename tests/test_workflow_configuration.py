import unittest
from pathlib import Path


class WorkflowConfigurationTests(unittest.TestCase):
    def test_daily_training_refreshes_provider_inputs_before_forecasting(self):
        workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "daily-training.yml"
        content = workflow.read_text(encoding="utf-8")

        training = content.index("- name: Train and validate candidate models")
        ingestion = content.index("- name: Refresh provider inputs for inference")
        forecasting = content.index("- name: Forecast with the promoted model")

        self.assertLess(training, ingestion)
        self.assertLess(ingestion, forecasting)
        self.assertIn("run: python scripts/run_feature_pipeline.py", content[ingestion:forecasting])


if __name__ == "__main__":
    unittest.main()
