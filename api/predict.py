"""Vercel function: /api/predict (thin wrapper; the logic lives in src/api_core.py)."""
import sys
from http.server import BaseHTTPRequestHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root, so 'src' can be imported

from src import api_core  # noqa: E402


class handler(BaseHTTPRequestHandler):
    def _serve(self):
        api_core.serve_predict(self, self.command)

    do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = _serve

    def log_message(self, *args):           # no request logging (privacy)
        pass
