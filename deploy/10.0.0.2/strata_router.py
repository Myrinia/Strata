#!/usr/bin/env python3
"""strata_router.py â€“ OpenAI-compatible auto-swap reverse proxy for strata LLM services."""

import http.client
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

LISTEN_HOST = "0.0.0.0"
LISTEN_PORT = 8085

IDLE_RETURN_SEC = int(os.environ.get("STRATA_IDLE_RETURN_SEC", "1200"))
PROXY_POST_TIMEOUT_SEC = int(os.environ.get("STRATA_PROXY_TIMEOUT_SEC", "900"))

HOP_BY_HOP = frozenset(
    h.lower()
    for h in (
        "host",
        "connection",
        "keep-alive",
        "proxy-connection",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    )
)

MODEL_ALIASES: dict[str, str] = {
    "qwen4": "qwen4",
    "mistral-5-nano": "mistral-5-nano",
    "nemochonk": "mistral-5-nano",
    "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL": "mistral-5-nano",
}

MODEL_CONFIGS: dict[str, dict] = {
    "qwen4": {
        "unit": "strata-qwen4.service",
        "port": 18085,
        "hugepages": 8324,
        "health_path": "/status",
        "model_id": "qwen4",
        "max_model_len": 262144,
        "context_length": 262144,
        "input_modalities": ["text", "image"],
    },
    "mistral-5-nano": {
        "unit": "strata-nemochonk.service",
        "port": 18086,
        "hugepages": 0,
        "health_path": "/v1/models",
        "model_id": "mistral-5-nano",
        "max_model_len": 131072,
        "context_length": 131072,
        "input_modalities": ["text", "image"],
    },
}

# ---------------------------------------------------------------------------
# Global swap state (thread-safe)
# ---------------------------------------------------------------------------

_state_lock = threading.Lock()
_swapping: bool = False
_active_model: str | None = None
_active_requests: int = 0
_last_request_ts: float = time.time()
_swap_cv = threading.Condition(_state_lock)


def _get_state() -> tuple[bool, str | None, int, float]:
    with _state_lock:
        return _swapping, _active_model, _active_requests, _last_request_ts


# ---------------------------------------------------------------------------
# Systemd helpers
# ---------------------------------------------------------------------------


def _systemctl(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["systemctl", *args], capture_output=True, text=True, timeout=30
    )


def _is_active(unit: str) -> bool:
    r = _systemctl("is-active", unit)
    return r.stdout.strip() == "active"


def _stop_unit(unit: str) -> None:
    _systemctl("stop", unit)
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        r = _systemctl("is-active", unit)
        s = r.stdout.strip()
        if s not in ("active", "activating", "deactivating"):
            return
        time.sleep(0.5)


def _start_unit(unit: str) -> None:
    _systemctl("start", unit)


def _set_hugepages(n: int) -> None:
    subprocess.run(
        ["sysctl", "-w", f"vm.nr_hugepages={n}"],
        capture_output=True,
        text=True,
        timeout=15,
    )


def _wait_health(port: int, path: str, timeout: float = 120.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
            c.request("GET", path)
            r = c.getresponse()
            r.read()
            c.close()
            if r.status == 200:
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


# ---------------------------------------------------------------------------
# Swap logic
# ---------------------------------------------------------------------------


def _perform_swap(target: str) -> bool:
    """Swap to *target* model.  Must be called with _state_lock held."""
    global _swapping, _active_model

    cfg = MODEL_CONFIGS[target]
    other_key = "mistral-5-nano" if target == "qwen4" else "qwen4"
    other_unit = MODEL_CONFIGS[other_key]["unit"]

    _swapping = True
    _swap_cv.notify_all()

    # Wait for in-flight requests to drain (up to 60 s)
    deadline = time.monotonic() + 60.0
    while _active_requests > 0 and time.monotonic() < deadline:
        _swap_cv.wait(timeout=max(0.1, deadline - time.monotonic()))

    # Release _state_lock during slow stop/sysctl/start/health so /status stays non-blocking
    _state_lock.release()
    ok = False
    try:
        # Stop the other service (also stops current model if different)
        if _is_active(other_unit):
            _stop_unit(other_unit)

        # Set hugepages BEFORE starting the target (never raise while qwen4 runs)
        _set_hugepages(cfg["hugepages"])

        # Start target service
        _start_unit(cfg["unit"])

        # Poll health check
        ok = _wait_health(cfg["port"], cfg["health_path"], timeout=120.0)
    finally:
        _state_lock.acquire()
        _active_model = target if ok else None
        _swapping = False
        _swap_cv.notify_all()
    return ok


def ensure_active(target: str) -> bool:
    """Make sure *target* is the active model, swapping if necessary."""
    with _state_lock:
        # Fast path: already active and not mid-swap
        if _active_model == target and not _swapping:
            return True

        # If another swap is in progress, wait for it to finish
        deadline = time.monotonic() + 180.0
        while _swapping and time.monotonic() < deadline:
            _swap_cv.wait(timeout=max(0.1, deadline - time.monotonic()))

        if _active_model == target:
            return True

        return _perform_swap(target)


# ---------------------------------------------------------------------------
# Idle auto-return daemon
# ---------------------------------------------------------------------------


def _idle_loop() -> None:
    while True:
        time.sleep(30)
        with _state_lock:
            if (
                _active_model is not None
                and _active_model != "mistral-5-nano"
                and not _swapping
                and _active_requests == 0
                and (time.time() - _last_request_ts) > IDLE_RETURN_SEC
            ):
                _perform_swap("mistral-5-nano")


# ---------------------------------------------------------------------------
# Startup detection
# ---------------------------------------------------------------------------


def detect_startup() -> str | None:
    """Detect which model is already active; start mistral-5-nano (the default) if none."""
    global _active_model

    for key, cfg in MODEL_CONFIGS.items():
        if _is_active(cfg["unit"]):
            _active_model = key
            return key

    # Neither active - start mistral-5-nano
    _set_hugepages(MODEL_CONFIGS["mistral-5-nano"]["hugepages"])
    _start_unit(MODEL_CONFIGS["mistral-5-nano"]["unit"])
    if _wait_health(
        MODEL_CONFIGS["mistral-5-nano"]["port"],
        MODEL_CONFIGS["mistral-5-nano"]["health_path"],
        timeout=120.0,
    ):
        _active_model = "mistral-5-nano"
        return "mistral-5-nano"

    _active_model = None
    return None


# ---------------------------------------------------------------------------
# HTTP request handler
# ---------------------------------------------------------------------------


class RouterHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: object) -> None:  # noqa: ARG002
        pass  # suppress default logging

    # ---- helpers ----------------------------------------------------------

    def _send_json(self, code: int, obj: dict | list) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header(
            "Access-Control-Allow-Headers",
            "Content-Type, Authorization, Accept",
        )

    def _forward_headers(self) -> dict[str, str]:
        hdrs: dict[str, str] = {}
        for key in self.headers.keys():
            if key.lower() not in HOP_BY_HOP:
                hdrs[key] = self.headers[key]
        return hdrs

    # ---- GET --------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        # A GET is no work for a model: it must not hold back the return to the default model.
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"

        if path == "/router/status":
            self._handle_router_status()
        elif path == "/v1/models":
            self._handle_v1_models()
        elif path == "/status":
            self._handle_status()
        else:
            self._proxy_get(path, parsed.query)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self._cors_headers()
        self.send_header("Access-Control-Max-Age", "86400")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self) -> None:  # noqa: N802
        global _last_request_ts, _active_requests
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"

        with _state_lock:
            _last_request_ts = time.time()

        if not path.startswith("/v1"):
            self._send_json(404, {"error": "not found"})
            return

        # Read body
        try:
            length = int(self.headers.get("Content-Length", 0))
        except (TypeError, ValueError):
            length = 0
        body = self.rfile.read(length) if length > 0 else b""

        # Extract model name
        target = "mistral-5-nano"
        try:
            req_json = json.loads(body)
            raw_model = req_json.get("model", "")
            target = MODEL_ALIASES.get(raw_model, "mistral-5-nano")
        except Exception:
            pass

        # Ensure model is loaded (swap if needed)
        if not ensure_active(target):
            self._send_json(503, {"error": f"model {target} unavailable"})
            return

        # Register in-flight request
        with _state_lock:
            while _swapping:
                _swap_cv.wait(timeout=1.0)
            _active_requests += 1

        try:
            self._proxy_post(path, parsed.query, body)
        finally:
            with _state_lock:
                _active_requests -= 1
                _swap_cv.notify_all()

    # ---- endpoint handlers ------------------------------------------------

    def _handle_router_status(self) -> None:
        sw, am, ar, lrt = _get_state()
        age = round(time.time() - lrt, 1) if lrt else 0.0
        self._send_json(
            200,
            {
                "active_model": am,
                "swapping": sw,
                "active_requests": ar,
                "last_request_age_s": age,
                "idle_return_s": IDLE_RETURN_SEC,
                "proxy_timeout_s": PROXY_POST_TIMEOUT_SEC,
                "models": list(MODEL_CONFIGS.keys()),
            },
        )

    def _handle_v1_models(self) -> None:
        _, am, _, _ = _get_state()
        data: list[dict] = []
        for key, cfg in MODEL_CONFIGS.items():
            status_val = "loaded" if am == key else "unloaded"
            data.append(
                {
                    "id": cfg["model_id"],
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "strata",
                    "max_model_len": cfg["max_model_len"],
                    "context_length": cfg["context_length"],
                    "input_modalities": cfg["input_modalities"],
                    "status": {"value": status_val},
                }
            )
        self._send_json(200, {"object": "list", "data": data})

    def _handle_status(self) -> None:
        sw, am, _, _ = _get_state()

        if sw:
            self._send_json(
                200,
                {
                    "busy": True,
                    "queued": 1,
                    "active_model": am,
                    "swapping": True,
                },
            )
            return

        if am == "qwen4":
            # Proxy to the qwen4 backend /status
            self._proxy_get("/status", "")
            return

        # Non-qwen4 model active â€“ report busy so workers back off
        self._send_json(
            200,
            {
                "busy": True,
                "queued": 1,
                "active_model": am,
                "swapping": False,
            },
        )

    # ---- proxy helpers ----------------------------------------------------

    def _proxy_get(self, path: str, query: str) -> None:
        _, am, _, _ = _get_state()
        if am is None:
            self._send_json(503, {"error": "no model active"})
            return

        cfg = MODEL_CONFIGS[am]
        full_path = path + (f"?{query}" if query else "")

        try:
            conn = http.client.HTTPConnection("127.0.0.1", cfg["port"], timeout=30)
            conn.request("GET", full_path, headers=self._forward_headers())
            resp = conn.getresponse()
            body = resp.read()

            self.send_response(resp.status)
            for hdr in resp.getheaders():
                if hdr[0].lower() not in HOP_BY_HOP | {"content-length"}:
                    self.send_header(hdr[0], hdr[1])
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            conn.close()
        except Exception as exc:
            try:
                self._send_json(502, {"error": str(exc)})
            except Exception:
                pass

    def _proxy_post(self, path: str, query: str, body: bytes) -> None:
        _, am, _, _ = _get_state()
        if am is None:
            self._send_json(503, {"error": "no model active"})
            return

        cfg = MODEL_CONFIGS[am]
        full_path = path + (f"?{query}" if query else "")

        try:
            conn = http.client.HTTPConnection("127.0.0.1", cfg["port"], timeout=PROXY_POST_TIMEOUT_SEC)
            hdrs = self._forward_headers()
            hdrs.pop("content-length", None)
            conn.request(
                "POST",
                full_path,
                body=body,
                headers=hdrs,
            )
            resp = conn.getresponse()

            content_type = resp.getheader("Content-Type", "")
            is_sse = "text/event-stream" in content_type.lower()

            self.send_response(resp.status)
            skip_hdrs = HOP_BY_HOP | ({"content-length"} if is_sse else set())
            for hdr in resp.getheaders():
                if hdr[0].lower() not in skip_hdrs:
                    self.send_header(hdr[0], hdr[1])
            self.send_header("Connection", "close")
            # Ensure streaming works
            if is_sse:
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

            try:
                if is_sse:
                    for raw_line in resp:
                        self.wfile.write(raw_line)
                        self.wfile.flush()
                else:
                    while True:
                        chunk = resp.read(4096)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
            except (ConnectionResetError, BrokenPipeError):
                pass

            conn.close()
        except Exception as exc:
            try:
                self._send_json(502, {"error": str(exc)})
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def main() -> None:
    print(f"[strata-router] detecting active services â€¦", flush=True)
    detected = detect_startup()
    print(
        f"[strata-router] startup complete â€“ active model: {detected}", flush=True
    )

    idle_thread = threading.Thread(target=_idle_loop, daemon=True, name="idle-return")
    idle_thread.start()

    server = ThreadingHTTPServer((LISTEN_HOST, LISTEN_PORT), RouterHandler)
    print(
        f"[strata-router] listening on {LISTEN_HOST}:{LISTEN_PORT}", flush=True
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("[strata-router] shutting down", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
