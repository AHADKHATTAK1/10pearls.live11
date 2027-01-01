"""Serve the dashboard and its Python API functions locally."""
from __future__ import annotations

import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
PUBLIC_DIR = ROOT / "public"
sys.path.insert(0, str(ROOT))

# Keep local inference on the local fallback store instead of writing to Hopsworks.
os.environ["HOPSWORKS_API_KEY"] = ""
os.environ["HOPSWORKS_PROJECT"] = ""

from api.cities import handler as cities_handler  # noqa: E402
from api.live import handler as live_handler  # noqa: E402


class LocalDashboardHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(PUBLIC_DIR), **kwargs)

    def _dispatch_api(self, api_handler, method: str, body: bytes = b"") -> None:
        request = object.__new__(api_handler)
        request.path = self.path
        request.headers = self.headers
        request.rfile = BytesIO(body)
        request.wfile = BytesIO()
        request.status_code = 200
        request.response_headers = []
        request.send_response = lambda status, *args: setattr(request, "status_code", status)
        request.send_header = lambda name, value: request.response_headers.append((name, value))
        request.end_headers = lambda: None
        getattr(api_handler, method)(request)

        self.send_response(request.status_code)
        for name, value in request.response_headers:
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(request.wfile.getvalue())

    def do_GET(self) -> None:
        path = urlsplit(self.path).path.rstrip("/")
        if path == "/api/live":
            self._dispatch_api(live_handler, "do_GET")
        elif path == "/api/cities":
            self._dispatch_api(cities_handler, "do_GET")
        else:
            super().do_GET()

    def do_POST(self) -> None:
        path = urlsplit(self.path).path.rstrip("/")
        if path != "/api/live":
            self.send_error(404, "API route not found")
            return
        try:
            length = int(self.headers.get("Content-Length", "0") or "0")
        except ValueError:
            length = 0
        body = self.rfile.read(length) if 0 < length <= 2048 else b""
        self._dispatch_api(live_handler, "do_POST", body)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), LocalDashboardHandler)
    print(f"AgentWeather local dashboard: http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
