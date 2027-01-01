"""Worldwide city search using the Open-Meteo geocoding service."""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler
from typing import Any
from urllib.parse import parse_qs, urlparse

import requests


class handler(BaseHTTPRequestHandler):
    def _respond(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        query = parse_qs(urlparse(self.path).query).get("q", [""])[0].strip()
        if len(query) < 2 or len(query) > 80:
            self._respond(400, {"error": "Enter a city name between 2 and 80 characters."})
            return
        try:
            response = requests.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": query, "count": 10, "language": "en", "format": "json"},
                timeout=5,
            )
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError("City search returned an invalid response.")
            results = payload.get("results", [])
            if not isinstance(results, list):
                results = []
            locations = [
                {
                    "name": item["name"],
                    "admin1": item.get("admin1"),
                    "country": item.get("country"),
                    "latitude": item["latitude"],
                    "longitude": item["longitude"],
                    "timezone": item.get("timezone") or "UTC",
                }
                for item in results
                if isinstance(item, dict)
                and item.get("name")
                and item.get("latitude") is not None
                and item.get("longitude") is not None
            ]
            self._respond(200, {"results": locations})
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            self._respond(503, {"error": f"City search is temporarily unavailable: {type(exc).__name__}."})

    def do_POST(self) -> None:
        self._respond(405, {"error": "Use GET to search for a city."})
