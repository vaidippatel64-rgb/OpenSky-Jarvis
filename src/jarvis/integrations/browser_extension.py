"""Localhost-only HTTP bridge for the optional Jarvis Chrome/Brave MV3 extension."""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from jarvis.commands.ui_control import is_sensitive_target

logger = logging.getLogger(__name__)

_MAX_RESULT_BODY_BYTES = 2 * 1024 * 1024
_ALLOWED_ORIGIN_PREFIXES = ("chrome-extension://", "moz-extension://")


def _is_allowed_origin(origin: str) -> bool:
    """Allow extension origins only; reject arbitrary web origins."""
    low = (origin or "").strip().lower()
    if not low:
        return True
    return low.startswith(_ALLOWED_ORIGIN_PREFIXES)


def _is_extension_origin(origin: str) -> bool:
    low = (origin or "").strip().lower()
    return low.startswith(_ALLOWED_ORIGIN_PREFIXES)


class BrowserExtensionBridge:
    """Thread-safe localhost polling bridge connecting Jarvis to a lightweight MV3 extension."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8766) -> None:
        if host not in ("127.0.0.1", "localhost"):
            raise ValueError("BrowserExtensionBridge must bind strictly to 127.0.0.1.")
        self._host = "127.0.0.1"
        self._requested_port = int(port)
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._running = False
        self._lock = threading.Lock()
        self._queue: deque[dict[str, Any]] = deque()
        self._waiters: dict[str, tuple[threading.Event, dict[str, Any]]] = {}
        self._last_poll_ts: float = 0.0

    @property
    def port(self) -> int:
        if self._server is not None:
            return int(self._server.server_address[1])
        return self._requested_port

    def is_running(self) -> bool:
        return self._running and self._server is not None

    def is_connected(self, stale_seconds: float = 12.0) -> bool:
        with self._lock:
            last = self._last_poll_ts
        return self._running and last > 0.0 and (time.monotonic() - last) <= stale_seconds

    def _build_handler(self) -> type[BaseHTTPRequestHandler]:
        bridge = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, _format: str, *_args: Any) -> None:
                return

            def _check_origin(self) -> tuple[bool, str]:
                origin = str(self.headers.get("Origin") or "").strip()
                if not _is_allowed_origin(origin):
                    self.send_response(403)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"ok":false,"error":"Origin not allowed."}')
                    return (False, origin)
                return (True, origin)

            def _send_json(self, code: int, payload: dict[str, Any], origin: str = "") -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                if _is_extension_origin(origin):
                    self.send_header("Access-Control-Allow-Origin", origin)
                    self.send_header("Vary", "Origin")
                self.end_headers()
                self.wfile.write(body)

            def do_OPTIONS(self) -> None:  # noqa: N802
                ok, origin = self._check_origin()
                if not ok:
                    return
                self.send_response(204)
                if _is_extension_origin(origin):
                    self.send_header("Access-Control-Allow-Origin", origin)
                    self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                    self.send_header("Access-Control-Allow-Headers", "Content-Type")
                    self.send_header("Vary", "Origin")
                self.end_headers()

            def do_GET(self) -> None:  # noqa: N802
                ok, origin = self._check_origin()
                if not ok:
                    return
                path = self.path.split("?", 1)[0]
                if path == "/health":
                    self._send_json(
                        200,
                        {"ok": True, "connected": bridge.is_connected(), "port": bridge.port},
                        origin=origin,
                    )
                    return
                if path == "/poll":
                    now = time.monotonic()
                    cmd = None
                    with bridge._lock:
                        bridge._last_poll_ts = now
                        while bridge._queue:
                            cand = bridge._queue.popleft()
                            if float(cand.get("expires_at", 0.0)) >= now:
                                cmd = {k: v for k, v in cand.items() if k != "expires_at"}
                                break
                    if cmd is None:
                        self._send_json(200, {"idle": True}, origin=origin)
                    else:
                        self._send_json(200, cmd, origin=origin)
                    return
                self._send_json(404, {"ok": False, "error": "Not found."}, origin=origin)

            def do_POST(self) -> None:  # noqa: N802
                ok, origin = self._check_origin()
                if not ok:
                    return
                path = self.path.split("?", 1)[0]
                if path != "/result":
                    self._send_json(404, {"ok": False, "error": "Not found."}, origin=origin)
                    return
                try:
                    length = int(self.headers.get("Content-Length") or "0")
                except ValueError:
                    length = 0
                if length <= 0 or length > _MAX_RESULT_BODY_BYTES:
                    self._send_json(
                        400,
                        {"ok": False, "error": "Invalid request body size."},
                        origin=origin,
                    )
                    return
                try:
                    raw = self.rfile.read(length)
                    payload = json.loads(raw.decode("utf-8"))
                except Exception:
                    self._send_json(400, {"ok": False, "error": "Invalid JSON."}, origin=origin)
                    return
                if not isinstance(payload, dict):
                    self._send_json(400, {"ok": False, "error": "Expected JSON object."}, origin=origin)
                    return
                req_id = str(payload.get("id") or "").strip()
                result = payload.get("result")
                if not req_id:
                    self._send_json(400, {"ok": False, "error": "Missing command id."}, origin=origin)
                    return
                if not isinstance(result, dict):
                    result = {"ok": False, "error": "Result must be an object.", "value": result}
                with bridge._lock:
                    bridge._last_poll_ts = time.monotonic()
                    waiter = bridge._waiters.get(req_id)
                    if waiter is not None:
                        ev, holder = waiter
                        holder["result"] = result
                        ev.set()
                self._send_json(200, {"ok": True}, origin=origin)

        return _Handler

    def start(self) -> bool:
        if self._running:
            return True
        try:
            self._server = ThreadingHTTPServer(
                (self._host, self._requested_port),
                self._build_handler(),
            )
            self._server.daemon_threads = True
            self._running = True
            self._thread = threading.Thread(
                target=self._server.serve_forever,
                kwargs={"poll_interval": 0.25},
                daemon=True,
                name="jarvis-browser-ext-bridge",
            )
            self._thread.start()
            logger.info("BrowserExtensionBridge listening on http://%s:%d", self._host, self.port)
            return True
        except OSError as exc:
            logger.warning(
                "BrowserExtensionBridge could not bind %s:%d (%s).",
                self._host,
                self._requested_port,
                exc,
            )
            self._server = None
            self._running = False
            return False

    def stop(self) -> None:
        self._running = False
        srv = self._server
        self._server = None
        if srv is not None:
            try:
                srv.shutdown()
            except Exception:
                pass
            try:
                srv.server_close()
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        with self._lock:
            for ev, holder in self._waiters.values():
                holder.setdefault("result", {"ok": False, "engine": "extension", "error": "Bridge stopped."})
                ev.set()
            self._waiters.clear()
            self._queue.clear()

    def dispatch(
        self,
        action: str,
        args: dict[str, Any] | None = None,
        timeout: float = 6.0,
    ) -> dict[str, Any]:
        if not self.is_connected():
            return {
                "ok": False,
                "engine": "extension",
                "error": "Browser extension is not connected.",
            }
        eff_timeout = max(0.2, float(timeout))
        req_id = uuid.uuid4().hex[:12]
        ev = threading.Event()
        holder: dict[str, Any] = {}
        with self._lock:
            self._waiters[req_id] = (ev, holder)
            self._queue.append(
                {
                    "id": req_id,
                    "action": action,
                    "args": args or {},
                    "expires_at": time.monotonic() + eff_timeout,
                }
            )
        try:
            finished = ev.wait(timeout=eff_timeout)
            if not finished:
                return {
                    "ok": False,
                    "engine": "extension",
                    "error": f"Extension timed out waiting for {action}.",
                }
            res = holder.get("result")
            if not isinstance(res, dict):
                return {"ok": False, "engine": "extension", "error": "Empty extension response."}
            if "engine" not in res:
                return {"engine": "extension", **res}
            return res
        finally:
            with self._lock:
                self._waiters.pop(req_id, None)
                if self._queue:
                    self._queue = deque(
                        item for item in self._queue if item.get("id") != req_id
                    )

    def navigate(self, url: str) -> dict[str, Any]:
        norm = url if url.startswith(("http://", "https://")) else f"https://{url}"
        return self.dispatch("navigate", {"url": norm})

    def click_element(self, query: str, *, allow_sensitive: bool = False) -> dict[str, Any]:
        clean = (query or "").strip()
        if not clean:
            return {"ok": False, "clicked": False, "engine": "extension", "error": "Empty query."}
        if is_sensitive_target(clean) and not allow_sensitive:
            return {
                "ok": False,
                "clicked": False,
                "engine": "extension",
                "needs_confirmation": True,
                "text": clean,
            }
        res = self.dispatch(
            "click_element",
            {"query": clean, "allow_sensitive": bool(allow_sensitive)},
        )
        matched_label = str(res.get("text") or "")
        if matched_label and is_sensitive_target(matched_label) and not allow_sensitive:
            return {
                "ok": False,
                "clicked": False,
                "engine": "extension",
                "needs_confirmation": True,
                "text": matched_label,
            }
        return res

    def fill_input(self, query: str, text: str, *, press_enter: bool = False) -> dict[str, Any]:
        return self.dispatch(
            "fill_input",
            {"query": (query or "").strip(), "text": text, "press_enter": bool(press_enter)},
        )

    def read_page(self, query: str = "") -> dict[str, Any]:
        return self.dispatch("read_page", {"query": (query or "").strip()})

    def scroll(self, direction: str = "down", amount: int = 3) -> dict[str, Any]:
        clamped = max(1, min(10, int(amount)))
        return self.dispatch("scroll", {"direction": direction, "amount": clamped})

    def list_tabs(self) -> list[dict[str, Any]]:
        res = self.dispatch("list_tabs", {})
        tabs = res.get("tabs")
        return list(tabs) if isinstance(tabs, list) else []

    def switch_tab(self, query: str) -> dict[str, Any] | None:
        res = self.dispatch("switch_tab", {"query": (query or "").strip()})
        tab = res.get("tab")
        return tab if isinstance(tab, dict) else None

    def close_tab(self, query: str = "") -> dict[str, Any] | None:
        res = self.dispatch("close_tab", {"query": (query or "").strip()})
        tab = res.get("tab")
        return tab if isinstance(tab, dict) else None
