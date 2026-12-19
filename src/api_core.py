"""Shared request handling for the web API (module M8a).

Used by BOTH the Vercel functions in api/*.py and the local server
(src/local_server.py), so the app behaves the same everywhere.

Routes
------
POST /api/predict -> validate + predict      (200 / 400 / 405 / 413 / 422 / 500)
GET  /api/info    -> facts for "Model & data" (all numbers from model_info.json)
GET  /api/health  -> is the model loaded?     (real status for the UI)

Privacy / safety (spec P8-10)
-----------------------------
* The request body is NEVER logged. On errors only the exception TYPE is logged.
* Replies never contain a Python traceback.
* Body size is limited. Nothing is stored here (database = M8b, src/storage.py).
"""
from __future__ import annotations

import json
import logging

from src import inference
from src.inference import InvalidInput, PredictionError

logger = logging.getLogger(__name__)

MAX_BODY_BYTES = 4096


def handle_predict(method: str, body: bytes | None):
    """Pure function: (HTTP method, raw body) -> (status code, JSON-able dict)."""
    if method != "POST":
        return 405, {"error": "Use POST for this address."}
    body = body or b""
    if len(body) > MAX_BODY_BYTES:
        return 413, {"error": "Request is too large."}
    try:
        data = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return 400, {"error": "Request body must be valid JSON."}
    try:
        result = inference.predict(data)
    except InvalidInput as exc:
        return 400, {"error": "Please check the highlighted values.", "errors": exc.errors}
    except PredictionError as exc:
        return 422, {"error": str(exc)}
    except Exception as exc:                      # never show a traceback to the user
        logger.error("prediction failed: %s", type(exc).__name__)
        return 500, {"error": "Something went wrong on the server. Please try again."}
    # M8b: the anonymous database save will be called here (never allowed to fail the answer).
    return 200, result


def handle_info(method: str):
    if method != "GET":
        return 405, {"error": "Use GET for this address."}
    try:
        return 200, inference.get_app_info()
    except Exception as exc:
        logger.error("info failed: %s", type(exc).__name__)
        return 500, {"error": "Model information is not available."}


def handle_health(method: str):
    if method != "GET":
        return 405, {"error": "Use GET for this address."}
    try:
        bundle = inference.load_bundle()
        return 200, {"status": "ok", "model_loaded": True,
                     "model_version_date": bundle.info["model_version_date"]}
    except Exception as exc:
        logger.error("health failed: %s", type(exc).__name__)
        return 503, {"status": "down", "model_loaded": False}


def respond(handler, status: int, payload: dict) -> None:
    """Write a JSON answer on a http.server style handler."""
    data = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(data)))
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("X-Content-Type-Options", "nosniff")
    if status == 405:
        handler.send_header("Allow", "POST" if "predict" in getattr(handler, "path", "") else "GET")
    handler.end_headers()
    handler.wfile.write(data)


def read_body(handler):
    """Read the request body, or return None if it is too large / unreadable."""
    try:
        length = int(handler.headers.get("Content-Length") or 0)
    except ValueError:
        return b"\x00invalid"
    if length > MAX_BODY_BYTES:
        return None
    return handler.rfile.read(length) if length > 0 else b""


def serve_predict(handler, method: str) -> None:
    body = read_body(handler) if method == "POST" else b""
    if body is None:
        respond(handler, 413, {"error": "Request is too large."})
        return
    status, payload = handle_predict(method, body)
    respond(handler, status, payload)


def serve_info(handler, method: str) -> None:
    respond(handler, *handle_info(method))


def serve_health(handler, method: str) -> None:
    respond(handler, *handle_health(method))
