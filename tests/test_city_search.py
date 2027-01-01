import importlib.util
import io
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("vercel_cities", ROOT / "api" / "cities.py")
CITY_API = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CITY_API)


class CitySearchEndpointTests(unittest.TestCase):
    @staticmethod
    def _request(path):
        request = object.__new__(CITY_API.handler)
        request.path = path
        request.wfile = io.BytesIO()
        request.send_response = Mock()
        request.send_header = Mock()
        request.end_headers = Mock()
        return request

    def test_search_returns_safe_location_fields(self):
        request = self._request("/api/cities?q=London")
        upstream = Mock()
        upstream.json.return_value = {
            "results": [{
                "name": "London",
                "admin1": "England",
                "country": "United Kingdom",
                "latitude": 51.5072,
                "longitude": -0.1276,
                "timezone": "Europe/London",
                "population": 8982000,
            }]
        }

        with patch.object(CITY_API.requests, "get", return_value=upstream) as get:
            request.do_GET()

        get.assert_called_once()
        self.assertEqual(get.call_args.kwargs["timeout"], 5)
        request.send_response.assert_called_once_with(200)
        payload = json.loads(request.wfile.getvalue())
        self.assertEqual(payload["results"], [{
            "name": "London",
            "admin1": "England",
            "country": "United Kingdom",
            "latitude": 51.5072,
            "longitude": -0.1276,
            "timezone": "Europe/London",
        }])

    def test_search_rejects_short_queries_without_calling_provider(self):
        request = self._request("/api/cities?q=x")

        with patch.object(CITY_API.requests, "get") as get:
            request.do_GET()

        get.assert_not_called()
        request.send_response.assert_called_once_with(400)
        payload = json.loads(request.wfile.getvalue())
        self.assertIn("2 and 80", payload["error"])


if __name__ == "__main__":
    unittest.main()
