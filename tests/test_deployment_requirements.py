import re
import unittest
from pathlib import Path


class DeploymentRequirementsTests(unittest.TestCase):
    def test_vercel_runtime_dependencies_include_live_explainers(self):
        manifest = Path(__file__).resolve().parents[1] / "requirements.txt"
        packages = {
            re.split(r"[<=>~!; ]", line.strip().lower(), maxsplit=1)[0]
            for line in manifest.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }

        self.assertTrue({"shap", "lime"}.issubset(packages))


if __name__ == "__main__":
    unittest.main()
