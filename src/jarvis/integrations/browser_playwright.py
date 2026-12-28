"""Structured Playwright browser automation client with lazy imports and safety checks."""

from __future__ import annotations

import importlib.util
import logging
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from jarvis.commands.ui_control import is_sensitive_target

logger = logging.getLogger(__name__)

INSTALL_HINT = (
    "Playwright is not installed yet. Run: "
    "pip install playwright && playwright install chromium"
)


class PlaywrightBrowserClient:
    """Thread-safe lazy Playwright controller supporting CDP attach or persistent Chromium."""

    def __init__(
        self,
        profile_dir: Path | None = None,
        *,
        headless: bool = False,
        playwright_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._profile_dir = Path(profile_dir) if profile_dir else Path("memory/playwright_profile")
        self._headless = bool(headless)
        self._playwright_factory = playwright_factory
        self._lock = threading.Lock()
        self._pw_cm: Any = None
        self._pw: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._page: Any = None

    def is_available(self) -> bool:
        if self._playwright_factory is not None:
            return True
        try:
            return importlib.util.find_spec("playwright.sync_api") is not None
        except Exception:
            return False

    def is_connected(self) -> bool:
        with self._lock:
            return self._context is not None and self._page is not None

    def _start_pw_unlocked(self) -> Any:
        if self._pw is not None:
            return self._pw
        if self._playwright_factory is not None:
            cm = self._playwright_factory()
            if hasattr(cm, "start"):
                self._pw = cm.start()
                self._pw_cm = cm
            else:
                self._pw = cm
            return self._pw
        if not self.is_available():
            raise RuntimeError(INSTALL_HINT)
        from playwright.sync_api import sync_playwright

        self._pw_cm = sync_playwright()
        self._pw = self._pw_cm.start()
        return self._pw

    def _ensure_page_unlocked(self) -> Any:
        if self._context is None:
            ok, msg = self._connect_or_launch_unlocked()
            if not ok:
                raise RuntimeError(msg)
        pages = list(getattr(self._context, "pages", []) or [])
        if self._page is None or self._page not in pages:
            self._page = pages[0] if pages else self._context.new_page()
        return self._page

    def _connect_or_launch_unlocked(
        self,
        url: str = "",
        cdp_url: str | None = None,
    ) -> tuple[bool, str]:
        try:
            pw = self._start_pw_unlocked()
            if cdp_url:
                browser = pw.chromium.connect_over_cdp(cdp_url)
                self._browser = browser
                contexts = list(getattr(browser, "contexts", []) or [])
                self._context = contexts[0] if contexts else browser.new_context()
            elif self._context is None:
                self._profile_dir.mkdir(parents=True, exist_ok=True)
                self._context = pw.chromium.launch_persistent_context(
                    str(self._profile_dir),
                    headless=self._headless,
                )
            pages = list(getattr(self._context, "pages", []) or [])
            self._page = pages[0] if pages else self._context.new_page()
            if url:
                norm = url if url.startswith(("http://", "https://")) else f"https://{url}"
                self._page.goto(norm, wait_until="domcontentloaded", timeout=15000)
            return (True, "Playwright browser ready.")
        except Exception as exc:
            logger.warning("Playwright launch/connect failed: %s", exc)
            return (False, f"Playwright unavailable: {exc}")

    def connect_or_launch(self, url: str = "", cdp_url: str | None = None) -> tuple[bool, str]:
        with self._lock:
            return self._connect_or_launch_unlocked(url=url, cdp_url=cdp_url)

    def navigate(self, url: str) -> dict[str, Any]:
        norm = url if url.startswith(("http://", "https://")) else f"https://{url}"
        with self._lock:
            page = self._ensure_page_unlocked()
            page.goto(norm, wait_until="domcontentloaded", timeout=15000)
            return {
                "ok": True,
                "engine": "playwright",
                "url": str(getattr(page, "url", norm) or norm),
                "title": str(page.title() or ""),
            }

    def _safe_label(self, locator: Any, fallback: str) -> str:
        for getter in (
            lambda: locator.inner_text(timeout=800),
            lambda: locator.get_attribute("aria-label", timeout=800),
            lambda: locator.get_attribute("title", timeout=800),
        ):
            try:
                val = str(getter() or "").strip()
                if val:
                    return val[:120]
            except Exception:
                continue
        return fallback

    def _resolve_clickable(self, page: Any, query: str) -> Any | None:
        clean = (query or "").strip()
        if not clean:
            return None
        builders = (
            lambda: page.get_by_role("button", name=clean),
            lambda: page.get_by_role("link", name=clean),
            lambda: page.get_by_text(clean, exact=False),
        )
        for make_loc in builders:
            try:
                loc = make_loc().first
                if loc.count() > 0:
                    return loc
            except Exception:
                continue
        return None

    def click_element(self, query: str, *, allow_sensitive: bool = False) -> dict[str, Any]:
        clean = (query or "").strip()
        if not clean:
            return {"ok": False, "clicked": False, "engine": "playwright", "error": "Empty query."}
        with self._lock:
            page = self._ensure_page_unlocked()
            loc = self._resolve_clickable(page, clean)
            if loc is None:
                return {"ok": False, "clicked": False, "engine": "playwright", "query": clean}
            label = self._safe_label(loc, clean)
            if (is_sensitive_target(clean) or is_sensitive_target(label)) and not allow_sensitive:
                return {
                    "ok": False,
                    "clicked": False,
                    "engine": "playwright",
                    "needs_confirmation": True,
                    "text": label,
                }
            loc.click(timeout=5000)
            return {
                "ok": True,
                "clicked": True,
                "engine": "playwright",
                "text": label,
                "url": str(getattr(page, "url", "") or ""),
            }

    def fill_input(self, query: str, text: str, *, press_enter: bool = False) -> dict[str, Any]:
        clean = (query or "").strip()
        with self._lock:
            page = self._ensure_page_unlocked()
            loc = None
            builders = (
                lambda: page.get_by_placeholder(clean),
                lambda: page.get_by_label(clean),
                lambda: page.get_by_role("searchbox"),
                lambda: page.get_by_role("textbox"),
            )
            for idx, make_loc in enumerate(builders):
                if idx < 2 and not clean:
                    continue
                try:
                    cand = make_loc().first
                    if cand.count() > 0:
                        loc = cand
                        break
                except Exception:
                    continue
            if loc is None:
                return {"ok": False, "filled": False, "engine": "playwright", "query": clean}
            loc.fill(text, timeout=5000)
            if press_enter:
                loc.press("Enter", timeout=3000)
            return {
                "ok": True,
                "filled": True,
                "submitted": bool(press_enter),
                "engine": "playwright",
                "query": clean,
            }

    def read_page(self, query: str = "") -> dict[str, Any]:
        with self._lock:
            page = self._ensure_page_unlocked()
            title = str(page.title() or "")
            url = str(getattr(page, "url", "") or "")
            try:
                body_text = str(page.locator("body").inner_text(timeout=3000) or "").strip()
            except Exception:
                body_text = ""
            if query:
                q_low = query.strip().lower()
                matched = [ln.strip() for ln in body_text.splitlines() if q_low in ln.lower()]
                body_text = "\n".join(matched[:25]) or body_text
            return {
                "ok": True,
                "engine": "playwright",
                "title": title,
                "url": url,
                "text": body_text[:3000],
            }

    def scroll(self, direction: str = "down", amount: int = 3) -> dict[str, Any]:
        clamped = max(1, min(10, int(amount)))
        delta_y = clamped * 220 * (-1 if direction.strip().lower() == "up" else 1)
        with self._lock:
            page = self._ensure_page_unlocked()
            page.mouse.wheel(0, delta_y)
            return {
                "ok": True,
                "engine": "playwright",
                "direction": direction,
                "amount": clamped,
            }

    def list_tabs(self) -> list[dict[str, str]]:
        with self._lock:
            if self._context is None:
                return []
            tabs: list[dict[str, str]] = []
            for idx, page in enumerate(list(getattr(self._context, "pages", []) or [])):
                try:
                    title = str(page.title() or "")
                except Exception:
                    title = ""
                tabs.append({"id": str(idx), "title": title, "url": str(getattr(page, "url", "") or "")})
            return tabs

    def switch_tab(self, query: str) -> dict[str, str] | None:
        q_low = (query or "").strip().lower()
        if not q_low:
            return None
        with self._lock:
            if self._context is None:
                return None
            for idx, page in enumerate(list(getattr(self._context, "pages", []) or [])):
                try:
                    title = str(page.title() or "")
                except Exception:
                    title = ""
                url = str(getattr(page, "url", "") or "")
                if q_low in title.lower() or q_low in url.lower():
                    page.bring_to_front()
                    self._page = page
                    return {"id": str(idx), "title": title, "url": url}
            return None

    def close_tab(self, query: str = "") -> dict[str, str] | None:
        q_low = (query or "").strip().lower()
        with self._lock:
            if self._context is None:
                return None
            pages = list(getattr(self._context, "pages", []) or [])
            if not pages:
                return None
            target = None
            target_idx = 0
            if q_low:
                for idx, page in enumerate(pages):
                    try:
                        title = str(page.title() or "")
                    except Exception:
                        title = ""
                    url = str(getattr(page, "url", "") or "")
                    if q_low in title.lower() or q_low in url.lower():
                        target = page
                        target_idx = idx
                        break
            else:
                target = self._page or pages[-1]
                target_idx = pages.index(target) if target in pages else 0
            if target is None:
                return None
            try:
                t_title = str(target.title() or "")
            except Exception:
                t_title = ""
            t_url = str(getattr(target, "url", "") or "")
            target.close()
            remaining = [p for p in pages if p is not target]
            self._page = remaining[-1] if remaining else None
            return {"id": str(target_idx), "title": t_title, "url": t_url}

    def close(self) -> None:
        with self._lock:
            ctx, browser, pw, cm = self._context, self._browser, self._pw, self._pw_cm
            self._page = None
            self._context = None
            self._browser = None
            self._pw = None
            self._pw_cm = None
        for obj, method in ((ctx, "close"), (browser, "close"), (pw, "stop"), (cm, "__exit__")):
            if obj is None:
                continue
            try:
                fn = getattr(obj, method, None)
                if callable(fn):
                    if method == "__exit__":
                        fn(None, None, None)
                    else:
                        fn()
            except Exception:
                pass
