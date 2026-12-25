import unittest
from unittest.mock import Mock, patch

import pandas as pd

from src import agents


class FakeStore:
    def __init__(self):
        self.saved_state = None

    def read_json(self, name):
        return {}

    def write_json(self, name, value):
        self.saved_state = value


class AgentGraphFallbackTests(unittest.TestCase):
    def setUp(self):
        self.store = FakeStore()
        self.store_patch = patch.object(agents, "LocalStore", return_value=self.store)
        self.store_patch.start()
        self.addCleanup(self.store_patch.stop)

    def test_missing_langgraph_uses_sequential_fallback(self):
        forecast = patch.object(agents, "_forecast_node", return_value={"forecast": []})
        alert = patch.object(agents, "_alert_node", return_value={"alerts": []})
        report = patch.object(agents, "_report_node", return_value={"report": "ok"})
        drift = patch.object(agents, "_drift_node", return_value={"drift": {}})
        node_patches = [forecast, alert, report, drift]
        mocks = [item.start() for item in node_patches]
        for item in node_patches:
            self.addCleanup(item.stop)

        with patch.object(agents, "_build_graph", side_effect=ImportError("langgraph missing")):
            result = agents.run_agent_graph(pd.DataFrame())

        self.assertEqual(result["engine"], "sequential_fallback")
        for node in mocks:
            node.assert_called_once()

    def test_import_error_during_graph_execution_is_not_replayed_as_fallback(self):
        fallback = patch.object(agents, "_forecast_node")
        forecast = fallback.start()
        self.addCleanup(fallback.stop)
        graph = Mock()
        graph.invoke.side_effect = ImportError("node dependency missing")

        with patch.object(agents, "_build_graph", return_value=graph):
            with self.assertRaisesRegex(ImportError, "node dependency missing"):
                agents.run_agent_graph(pd.DataFrame())

        forecast.assert_not_called()


if __name__ == "__main__":
    unittest.main()
