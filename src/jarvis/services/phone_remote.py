"""PIN-protected LAN Phone-to-Laptop Wi-Fi Remote HTTP server (stdlib, OFF by default)."""

from __future__ import annotations

import hmac
import json
import logging
import secrets
import socket
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

logger = logging.getLogger(__name__)

_MOBILE_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>J.A.R.V.I.S. Remote</title>
<style>
body{background:#050a12;color:#d6f5ff;font-family:system-ui,sans-serif;margin:0;padding:24px;display:flex;flex-direction:column;gap:14px;max-width:480px;margin:auto}
h1{font-size:20px;letter-spacing:2px;color:#00e5ff;margin:0}
input,button{padding:12px;border-radius:10px;border:1px solid #0e4a63;background:#0a1624;color:#eafaff;font-size:16px}
button{background:#0099c4;color:#001018;font-weight:700;border:none;cursor:pointer}
#out{background:#08121e;border:1px solid #0d3a4e;border-radius:10px;padding:12px;min-height:60px;white-space:pre-wrap}
</style>
</head>
<body>
<h1>J.A.R.V.I.S. REMOTE</h1>
<input id="pin" placeholder="6-digit PIN" inputmode="numeric" maxlength="12">
<input id="cmd" placeholder="Say or type a command (e.g. open notepad)">
<button onclick="send()">Send Command</button>
<div id="out">Ready.</div>
<script>
async function send(){
  const pin=document.getElementById('pin').value.trim();
  const text=document.getElementById('cmd').value.trim();
  if(!text)return;
  const r=await fetch('/api/command',{method:'POST',headers:{'Content-Type':'application/json','X-Jarvis-Pin':pin},body:JSON.stringify({text})});
  const d=await r.json();
  document.getElementById('out').textContent=d.reply||d.error||JSON.stringify(d);
}
</script>
</body></html>"""


def get_lan_url(port: int) -> str:
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("10.255.255.255", 1))
        ip = sock.getsockname()[0]
        sock.close()
    except Exception:
        ip = "127.0.0.1"
    return f"http://{ip}:{int(port)}"


class PhoneRemoteServer:
    """Thread-safe PIN-protected local HTTP remote routing strictly through HybridCommandRouter."""

    def __init__(
        self,
        command_handler: Callable[[str], dict[str, Any]],
        *,
        host: str = "0.0.0.0",
        port: int = 8765,
        pin: str = "",
        max_failures: int = 5,
        lockout_seconds: float = 60.0,
        status_fn: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        self._handler = command_handler
        self._host = host
        self._port = int(port)
        self._pin = pin.strip() or f"{secrets.randbelow(900000) + 100000}"
        self._max_failures = max(2, int(max_failures))
        self._lockout_seconds = max(5.0, float(lockout_seconds))
        self._status_fn = status_fn

        self._lock = threading.Lock()
        self._failures: dict[str, list[float]] = {}
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._bound_port = self._port

    @property
    def pin(self) -> str:
        return self._pin

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._server is not None

    @property
    def bound_port(self) -> int:
        return self._bound_port

    def _is_locked_out(self, ip: str, now: float) -> bool:
        with self._lock:
            recent = [ts for ts in self._failures.get(ip, []) if now - ts <= self._lockout_seconds]
            self._failures[ip] = recent
            return len(recent) >= self._max_failures

    def _record_failure(self, ip: str, now: float) -> None:
        with self._lock:
            recent = [ts for ts in self._failures.get(ip, []) if now - ts <= self._lockout_seconds]
            recent.append(now)
            self._failures[ip] = recent

    def _clear_failures(self, ip: str) -> None:
        with self._lock:
            self._failures.pop(ip, None)

    def _check_pin(self, ip: str, candidate: str) -> tuple[bool, int, str]:
        now = time.monotonic()
        if self._is_locked_out(ip, now):
            return (False, 429, "Too many wrong PIN attempts. Locked out temporarily.")
        if not candidate or not hmac.compare_digest(candidate.strip(), self._pin):
            self._record_failure(ip, now)
            return (False, 401, "Invalid PIN.")
        self._clear_failures(ip)
        return (True, 200, "")

    def start(self) -> dict[str, Any]:
        with self._lock:
            if self._server is not None:
                return self.status()
            parent = self

            class _Handler(BaseHTTPRequestHandler):
                def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                    logger.debug("PhoneRemote: " + format, *args)

                def _send_json(self, code: int, body: dict[str, Any]) -> None:
                    raw = json.dumps(body).encode("utf-8")
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

                def do_GET(self) -> None:  # noqa: N802
                    if self.path == "/":
                        raw = _MOBILE_HTML.encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "text/html; charset=utf-8")
                        self.send_header("Content-Length", str(len(raw)))
                        self.end_headers()
                        self.wfile.write(raw)
                        return
                    if self.path == "/api/status":
                        info = parent._status_fn() if parent._status_fn else {"online": True}
                        self._send_json(200, info)
                        return
                    self._send_json(404, {"error": "Not found"})

                def do_POST(self) -> None:  # noqa: N802
                    if self.path != "/api/command":
                        self._send_json(404, {"error": "Not found"})
                        return
                    try:
                        length = int(self.headers.get("Content-Length", "0"))
                        raw = self.rfile.read(min(length, 16384))
                        payload = json.loads(raw.decode("utf-8")) if raw else {}
                    except Exception:
                        self._send_json(400, {"error": "Invalid JSON"})
                        return
                    ip = self.client_address[0] if self.client_address else "unknown"
                    pin = str(self.headers.get("X-Jarvis-Pin") or payload.get("pin") or "")
                    ok, code, err = parent._check_pin(ip, pin)
                    if not ok:
                        self._send_json(code, {"error": err})
                        return
                    text = str(payload.get("text") or "").strip()
                    if not text:
                        self._send_json(400, {"error": "Missing command text"})
                        return
                    try:
                        result = parent._handler(text)
                        self._send_json(200, result)
                    except Exception as exc:
                        self._send_json(500, {"error": str(exc)})

            server = ThreadingHTTPServer((self._host, self._port), _Handler)
            self._server = server
            self._bound_port = int(server.server_address[1])
            self._thread = threading.Thread(
                target=server.serve_forever, name="JarvisPhoneRemote", daemon=True
            )
            self._thread.start()
        return self.status()

    def stop(self) -> None:
        with self._lock:
            srv = self._server
            t = self._thread
            self._server = None
            self._thread = None
        if srv is not None:
            try:
                srv.shutdown()
                srv.server_close()
            except Exception:
                pass
        if t is not None:
            t.join(timeout=1.5)

    def status(self) -> dict[str, Any]:
        return {
            "running": self.is_running,
            "url": get_lan_url(self._bound_port) if self.is_running else "",
            "port": self._bound_port,
            "pin": self._pin if self.is_running else "",
        }
