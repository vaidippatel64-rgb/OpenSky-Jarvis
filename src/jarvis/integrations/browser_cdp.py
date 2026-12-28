"""Lightweight Chrome DevTools Protocol (CDP) client for Brave / Edge / Chrome."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

logger = logging.getLogger(__name__)


def find_chromium_browser_exe() -> str | None:
    """Locate Brave, Edge, or Chrome executable without touching running processes."""
    local_app = os.environ.get("LOCALAPPDATA", "")
    candidates = [
        Path(local_app) / "BraveSoftware" / "Brave-Browser" / "Application" / "brave.exe",
        Path(r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe"),
        Path(r"C:\Program Files (x86)\BraveSoftware\Brave-Browser\Application\brave.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    for name in ("brave", "brave.exe", "msedge", "msedge.exe", "chrome", "chrome.exe"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _default_ws_connect(ws_url: str, open_timeout: float = 2.0, close_timeout: float = 1.0):
    from websockets.sync.client import connect

    return connect(ws_url, open_timeout=open_timeout, close_timeout=close_timeout)


class CDPBrowserClient:
    """DOM-level Chromium controller talking to localhost:<port> via HTTP + WebSocket CDP."""

    def __init__(
        self,
        port: int = 9222,
        profile_dir: Path | None = None,
        *,
        http_get: Callable[..., Any] = httpx.get,
        http_put: Callable[..., Any] | None = None,
        ws_connect: Callable[..., Any] | None = None,
        launch_fn: Callable[[list[str]], Any] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._port = int(port)
        self._base_url = f"http://127.0.0.1:{self._port}"
        self._profile_dir = Path(profile_dir) if profile_dir else Path("memory/browser_profile")
        self._http_get = http_get
        self._http_put = http_put
        self._ws_connect = ws_connect or _default_ws_connect
        self._launch_fn = launch_fn
        self._sleep = sleep_fn

    @property
    def port(self) -> int:
        return self._port

    def list_tabs(self) -> list[dict[str, Any]]:
        try:
            resp = self._http_get(f"{self._base_url}/json/list", timeout=0.5)
            resp.raise_for_status()
            items = resp.json()
            if not isinstance(items, list):
                return []
            tabs: list[dict[str, Any]] = []
            for item in items:
                if not isinstance(item, dict) or item.get("type") != "page":
                    continue
                tabs.append(
                    {
                        "id": str(item.get("id") or ""),
                        "title": str(item.get("title") or ""),
                        "url": str(item.get("url") or ""),
                        "ws_url": str(item.get("webSocketDebuggerUrl") or ""),
                    }
                )
            return tabs
        except Exception:
            return []

    def is_connected(self) -> bool:
        try:
            resp = self._http_get(f"{self._base_url}/json/version", timeout=0.35)
            return getattr(resp, "status_code", 0) == 200
        except Exception:
            return bool(self.list_tabs())

    def launch_debug_browser(
        self,
        url: str = "",
        browser_exe: str | None = None,
    ) -> tuple[bool, str]:
        if self.is_connected():
            if url:
                self.navigate(url, new_tab=True)
            return (True, "Already connected to CDP browser.")
        exe = browser_exe or find_chromium_browser_exe()
        if not exe:
            return (False, "No Chromium browser (Brave, Edge, or Chrome) was found.")
        self._profile_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            exe,
            f"--remote-debugging-port={self._port}",
            f"--user-data-dir={self._profile_dir.resolve()}",
            "--no-first-run",
            "--no-default-browser-check",
        ]
        if url:
            norm = url if url.startswith(("http://", "https://")) else f"https://{url}"
            cmd.append(norm)
        try:
            if self._launch_fn is not None:
                self._launch_fn(cmd)
            else:
                subprocess.Popen(
                    cmd,
                    shell=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
        except Exception as exc:
            logger.warning("Failed to launch CDP browser: %s", exc)
            return (False, f"Failed to launch browser: {exc}")
        for _ in range(16):
            self._sleep(0.25)
            if self.is_connected():
                return (True, f"Launched CDP browser on port {self._port}.")
        return (False, f"Browser launched, but CDP port {self._port} did not respond in time.")

    def _cdp_command(
        self,
        ws_url: str,
        method: str,
        params: dict[str, Any] | None = None,
        timeout: float = 4.0,
    ) -> dict[str, Any]:
        payload = json.dumps({"id": 1, "method": method, "params": params or {}})
        deadline = time.monotonic() + max(0.5, timeout)
        with self._ws_connect(ws_url, open_timeout=2.0, close_timeout=1.0) as ws:
            ws.send(payload)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    raw = ws.recv(timeout=max(0.1, remaining))
                except TypeError:
                    raw = ws.recv()
                if not raw:
                    continue
                msg = json.loads(raw)
                if msg.get("id") == 1:
                    return msg
        raise TimeoutError(f"CDP command {method!r} timed out.")

    def _cdp_eval(self, ws_url: str, expression: str, timeout: float = 4.0) -> Any:
        msg = self._cdp_command(
            ws_url,
            "Runtime.evaluate",
            {
                "expression": expression,
                "returnByValue": True,
                "awaitPromise": True,
            },
            timeout=timeout,
        )
        if msg.get("error"):
            err = msg["error"]
            raise RuntimeError(str(err.get("message") if isinstance(err, dict) else err))
        result_container = msg.get("result") or {}
        if result_container.get("exceptionDetails"):
            exc_details = result_container["exceptionDetails"]
            desc = (
                (exc_details.get("exception") or {}).get("description")
                or exc_details.get("text")
                or "CDP evaluation failed"
            )
            raise RuntimeError(str(desc))
        result_obj = result_container.get("result") or {}
        return result_obj.get("value")

    def _resolve_tab(self, query: str = "") -> dict[str, Any] | None:
        tabs = self.list_tabs()
        if not tabs:
            return None
        q = (query or "").strip().lower()
        if not q:
            return tabs[0]
        for tab in tabs:
            if q in tab["title"].lower() or q in tab["url"].lower():
                return tab
        return None

    def switch_tab(self, query: str) -> dict[str, Any] | None:
        tab = self._resolve_tab(query)
        if not tab or not tab.get("id"):
            return None
        try:
            resp = self._http_get(f"{self._base_url}/json/activate/{tab['id']}", timeout=0.6)
            if hasattr(resp, "raise_for_status"):
                resp.raise_for_status()
            return tab
        except Exception:
            return None

    def close_tab(self, query: str = "") -> dict[str, Any] | None:
        tab = self._resolve_tab(query)
        if not tab or not tab.get("id"):
            return None
        try:
            resp = self._http_get(f"{self._base_url}/json/close/{tab['id']}", timeout=0.6)
            if hasattr(resp, "raise_for_status"):
                resp.raise_for_status()
            return tab
        except Exception:
            return None

    def navigate(self, url: str, new_tab: bool = False) -> dict[str, Any]:
        target = (url or "").strip()
        if not target:
            return {"ok": False, "error": "URL is required."}
        if not target.startswith(("http://", "https://")):
            target = f"https://{target}"
        if new_tab or not self.list_tabs():
            new_url = f"{self._base_url}/json/new?{quote(target, safe=':/?&=%')}"
            try:
                # Chromium 111+ requires PUT for /json/new; keep GET fallback for older builds and injected http_get fakes.
                if self._http_put is not None:
                    resp = self._http_put(new_url, timeout=1.5)
                elif self._http_get is httpx.get:
                    resp = httpx.put(new_url, timeout=1.5)
                    if getattr(resp, "status_code", 200) == 405:
                        resp = self._http_get(new_url, timeout=1.5)
                else:
                    resp = self._http_get(new_url, timeout=1.5)
                if hasattr(resp, "raise_for_status"):
                    resp.raise_for_status()
                data = resp.json() if hasattr(resp, "json") else {}
                return {"ok": True, "url": target, "new_tab": True, "id": data.get("id", "")}
            except Exception as exc:
                return {"ok": False, "error": str(exc)}
        tab = self._resolve_tab()
        if not tab or not tab.get("ws_url"):
            return {"ok": False, "error": "No active CDP tab."}
        try:
            self._cdp_command(tab["ws_url"], "Page.navigate", {"url": target})
            return {"ok": True, "url": target, "new_tab": False, "tab": tab["title"]}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def read_page(self, tab_query: str = "") -> dict[str, Any]:
        tab = self._resolve_tab(tab_query)
        if not tab or not tab.get("ws_url"):
            return {"ok": False, "error": "No matching CDP tab found."}
        expr = r"""
        (() => {
            const txt = (document.body ? document.body.innerText : '').replace(/\s+/g, ' ').trim().slice(0, 3500);
            const els = Array.from(document.querySelectorAll('a, button, input, textarea, [role="button"], [role="link"]'));
            const interactive = [];
            for (const el of els) {
                if (interactive.length >= 25) break;
                const r = el.getBoundingClientRect();
                if (r.width < 8 || r.height < 8) continue;
                const label = (el.innerText || el.getAttribute('aria-label') || el.getAttribute('placeholder') || el.value || '').replace(/\s+/g, ' ').trim().slice(0, 80);
                if (!label) continue;
                interactive.push({ tag: el.tagName.toLowerCase(), text: label, href: el.getAttribute('href') || '' });
            }
            return { title: document.title || '', url: location.href || '', text: txt, interactive };
        })()
        """
        try:
            val = self._cdp_eval(tab["ws_url"], expr)
            return {"ok": True, **(val if isinstance(val, dict) else {"text": str(val or "")})}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def click_element(self, query: str, *, allow_sensitive: bool = False, tab_query: str = "") -> dict[str, Any]:
        clean_q = (query or "").strip().lower()
        if not clean_q:
            return {"ok": False, "clicked": False, "error": "Query is required."}
        tab = self._resolve_tab(tab_query)
        if not tab or not tab.get("ws_url"):
            return {"ok": False, "clicked": False, "error": "No matching CDP tab found."}
        q_json = json.dumps(clean_q)
        allow_json = "true" if allow_sensitive else "false"
        expr = f"""
        (() => {{
            const q = {q_json};
            const allowSensitive = {allow_json};
            const allowCart = allowSensitive || q.includes('cart');
            const sensitivePhraseRe = /\\b(?:delete|remove|uninstall|format|wipe|purchase|buy\\s+now|place\\s+(?:your\\s+)?order|proceed\\s+to\\s+(?:buy|checkout)|pay\\s+now|checkout|submit\\s+payment|add\\s+to\\s+cart|send\\s+email|send\\s+message|factory\\s+reset|reset\\s+pc|sign\\s+out|log\\s+out|shut\\s+down|restart)\\b/;
            const sensitiveShortRe = /\\b(?:buy|pay|order)\\b/;
            const isSensitive = (txt) => {{
                const s = (txt || '').trim().toLowerCase();
                if (!s) return false;
                if (sensitivePhraseRe.test(s)) return true;
                return s.length <= 35 && sensitiveShortRe.test(s);
            }};
            const sels = 'a, button, [role="button"], [role="link"], input[type="submit"], [tabindex], h2 a, h3 a';
            const els = Array.from(document.querySelectorAll(sels));
            const scored = [];
            for (const el of els) {{
                const r = el.getBoundingClientRect();
                if (r.width < 8 || r.height < 8) continue;
                const raw = (el.innerText || el.getAttribute('aria-label') || el.value || '').replace(/\\s+/g, ' ').trim();
                if (!raw) continue;
                const low = raw.toLowerCase();
                if (!low.includes(q)) continue;
                let score = 0;
                if (low === q) score = 100;
                else if (low.startsWith(q)) score = 70;
                else score = 40;
                if (!allowCart && low.includes('add to cart')) score -= 60;
                if (el.tagName === 'A' || el.tagName === 'BUTTON') score += 10;
                else if (raw.length > 100) score -= 25;
                scored.push({{ el, text: raw.slice(0, 120), fullText: raw, tag: el.tagName.toLowerCase(), href: el.getAttribute('href') || '', score }});
            }}
            if (!scored.length) {{
                return {{ clicked: false, candidates: [] }};
            }}
            scored.sort((a, b) => b.score - a.score || a.fullText.length - b.fullText.length);
            const best = scored[0];
            if (!allowSensitive && isSensitive(best.fullText)) {{
                return {{ clicked: false, needs_confirmation: true, text: best.text, tag: best.tag, href: best.href, candidates: scored.slice(1, 4).map(x => x.text) }};
            }}
            best.el.scrollIntoView({{ block: 'center', behavior: 'instant' }});
            const rect = best.el.getBoundingClientRect();
            const vw = Math.max(1, window.innerWidth || 1);
            const vh = Math.max(1, window.innerHeight || 1);
            const sw = Math.max(1, (window.screen && window.screen.width) || vw);
            const sh = Math.max(1, (window.screen && window.screen.height) || vh);
            const chromeLeft = Math.max(0, Math.round(((window.outerWidth || vw) - vw) / 2));
            const chromeTop = Math.max(0, (window.outerHeight || vh) - vh - chromeLeft);
            const absX = (window.screenX || 0) + chromeLeft + rect.left + rect.width / 2;
            const absY = (window.screenY || 0) + chromeTop + rect.top + rect.height / 2;
            const nx = Math.max(0, Math.min(1000, Math.round(absX * 1000 / sw)));
            const ny = Math.max(0, Math.min(1000, Math.round(absY * 1000 / sh)));
            best.el.click();
            return {{ clicked: true, text: best.text, tag: best.tag, href: best.href, x: nx, y: ny, candidates: scored.slice(1, 4).map(x => x.text) }};
        }})()
        """
        try:
            val = self._cdp_eval(tab["ws_url"], expr)
            if isinstance(val, dict):
                return {"ok": bool(val.get("clicked")), **val}
            return {"ok": False, "clicked": False, "error": "Unexpected CDP response."}
        except Exception as exc:
            return {"ok": False, "clicked": False, "error": str(exc)}

    def fill_input(
        self,
        query: str,
        text: str,
        *,
        press_enter: bool = False,
        tab_query: str = "",
    ) -> dict[str, Any]:
        tab = self._resolve_tab(tab_query)
        if not tab or not tab.get("ws_url"):
            return {"ok": False, "filled": False, "error": "No matching CDP tab found."}
        q_json = json.dumps((query or "").strip().lower())
        t_json = json.dumps(text or "")
        enter_json = "true" if press_enter else "false"
        expr = f"""
        (() => {{
            const q = {q_json};
            const val = {t_json};
            const submit = {enter_json};
            const els = Array.from(document.querySelectorAll('input, textarea, [contenteditable="true"]'));
            let target = null;
            for (const el of els) {{
                if (el.disabled || el.readOnly) continue;
                const r = el.getBoundingClientRect();
                if (r.width < 12 || r.height < 10) continue;
                const type = (el.getAttribute('type') || '').toLowerCase();
                if (type === 'hidden' || type === 'checkbox' || type === 'radio' || type === 'submit' || type === 'button' || type === 'file' || type === 'image' || type === 'reset') continue;
                const meta = [
                    el.getAttribute('placeholder') || '',
                    el.getAttribute('aria-label') || '',
                    el.getAttribute('name') || '',
                    el.id || '',
                    type
                ].join(' ').toLowerCase();
                if (!q || q === 'search') {{
                    if (type === 'search' || meta.includes('search') || !target) {{
                        target = el;
                        if (type === 'search' || meta.includes('search')) break;
                    }}
                }} else if (meta.includes(q)) {{
                    target = el;
                    break;
                }}
            }}
            if (!target) return {{ filled: false, error: 'No matching input found.' }};
            target.focus();
            if (target.isContentEditable) {{
                let inserted = false;
                try {{
                    const sel = window.getSelection();
                    const range = document.createRange();
                    range.selectNodeContents(target);
                    sel.removeAllRanges();
                    sel.addRange(range);
                    inserted = document.execCommand && document.execCommand('insertText', false, val);
                }} catch (_e) {{}}
                if (!inserted) {{
                    target.innerText = val;
                }}
            }} else {{
                const proto = target.tagName === 'TEXTAREA' ? window.HTMLTextAreaElement.prototype : window.HTMLInputElement.prototype;
                const setter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;
                if (setter) setter.call(target, val);
                else target.value = val;
            }}
            try {{
                target.dispatchEvent(new InputEvent('input', {{ bubbles: true, inputType: 'insertText', data: val }}));
            }} catch (_e) {{
                target.dispatchEvent(new Event('input', {{ bubbles: true }}));
            }}
            target.dispatchEvent(new Event('change', {{ bubbles: true }}));
            if (submit) {{
                const evInit = {{ key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true, cancelable: true }};
                const keyDownEv = new KeyboardEvent('keydown', evInit);
                target.dispatchEvent(keyDownEv);
                target.dispatchEvent(new KeyboardEvent('keypress', evInit));
                target.dispatchEvent(new KeyboardEvent('keyup', evInit));
                if (!keyDownEv.defaultPrevented && target.form && typeof target.form.submit === 'function') {{
                    try {{ target.form.requestSubmit ? target.form.requestSubmit() : target.form.submit(); }} catch (_e) {{}}
                }}
            }}
            return {{ filled: true, tag: target.tagName.toLowerCase(), submitted: submit }};
        }})()
        """
        try:
            val = self._cdp_eval(tab["ws_url"], expr)
            if isinstance(val, dict):
                return {"ok": bool(val.get("filled")), **val}
            return {"ok": False, "filled": False, "error": "Unexpected CDP response."}
        except Exception as exc:
            return {"ok": False, "filled": False, "error": str(exc)}

    def scroll(self, direction: str = "down", amount: int = 3, *, tab_query: str = "") -> dict[str, Any]:
        tab = self._resolve_tab(tab_query)
        if not tab or not tab.get("ws_url"):
            return {"ok": False, "error": "No matching CDP tab found."}
        steps = max(1, min(10, int(amount)))
        delta = steps * 260 * (-1 if direction == "up" else 1)
        try:
            self._cdp_eval(tab["ws_url"], f"window.scrollBy(0, {delta}); true;")
            return {"ok": True, "direction": direction, "delta_px": delta}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
