"""Run the whole web app on your own laptop (module M8a, spec P8-8).

    python -m src.local_server            -> http://127.0.0.1:8000
    python -m src.local_server --port 8001

It serves the built website from public/ and the same API code that Vercel uses
(src/api_core.py). Needs NO Node and NO Vercel account. If public/ is empty, build
the UI once:  cd web ; npm ci ; npm run build

Safety: listens on 127.0.0.1 only; serves files only from public/; request bodies
and patient values are never printed.
"""
from __future__ import annotations

import argparse
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from src import api_core

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "public"

ROUTES = {
    "/api/predict": api_core.serve_predict,
    "/api/info": api_core.serve_info,
    "/api/health": api_core.serve_health,
}


class Handler(BaseHTTPRequestHandler):
    server_version = "TriageNetLocal"

    def _api_or_static(self):
        path = urlparse(self.path).path
        if path in ROUTES:
            ROUTES[path](self, self.command)
        elif path.startswith("/api/"):
            api_core.respond(self, 404, {"error": "Unknown address."})
        elif self.command == "GET":
            self._static(path)
        else:
            api_core.respond(self, 405, {"error": "Method not allowed."})

    do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = _api_or_static

    def _static(self, path: str) -> None:
        if not (PUBLIC / "index.html").is_file():        # the site was never built / copied
            return self._text(503, "The website is not built yet: public/index.html is missing. "
                                   "Copy the public/ folder, or run: cd web ; npm ci ; npm run build")
        rel = unquote(path).lstrip("/") or "index.html"
        target = (PUBLIC / rel).resolve()
        inside = target == PUBLIC.resolve() or PUBLIC.resolve() in target.parents
        if not inside:                                   # blocks ../ tricks
            return self._text(404, "Not found")
        if not target.is_file():
            if Path(rel).suffix:                         # a missing asset
                return self._text(404, "Not found")
            target = PUBLIC / "index.html"               # the app is a single page
        if not target.is_file():
            return self._text(503, "The website is not built yet. Run: cd web ; npm ci ; npm run build")
        data = target.read_bytes()
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", f"{ctype}; charset=utf-8" if ctype.startswith("text/") or ctype.endswith("javascript") else ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def _text(self, status: int, message: str) -> None:
        data = message.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):                        # no request logging (privacy)
        pass


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="TriageNet local web server")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"TriageNet is running at http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
