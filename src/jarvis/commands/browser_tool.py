"""DOM-first browser automation plugin using CDP with graceful OCR/webbrowser fallbacks."""

from __future__ import annotations

import logging
import webbrowser
from collections.abc import Callable
from typing import Any

from jarvis.commands.base import (
    CommandPattern,
    CommandPlugin,
    CommandResult,
    CommandSpec,
    RiskLevel,
)
from jarvis.commands.ui_control import (
    UIAutomationGuard,
    emit_click_visual,
    invoke_click_fn,
    is_sensitive_target,
    win32_click,
    win32_scroll,
)
from jarvis.integrations.browser_cdp import CDPBrowserClient
from jarvis.vision.ocr import find_text_matches

logger = logging.getLogger(__name__)


class BrowserActionPlugin(CommandPlugin):
    """Controls Brave/Edge/Chrome via CDP DOM APIs, falling back cleanly when CDP isn't open."""

    def __init__(
        self,
        cdp_client: CDPBrowserClient,
        guard: UIAutomationGuard | None = None,
        *,
        ocr_engine: Any = None,
        playwright_client: Any = None,
        extension_bridge: Any = None,
        url_opener: Callable[[str], Any] = webbrowser.open,
        click_fn: Callable[[float, float, str, bool], None] = win32_click,
        scroll_fn: Callable[[str, int], None] = win32_scroll,
        on_click_visual: Callable[..., None] | None = None,
    ) -> None:
        self._cdp = cdp_client
        self._pw = playwright_client
        self._ext = extension_bridge
        self._guard = guard or UIAutomationGuard(enabled=True)
        self._ocr = ocr_engine
        self._url_opener = url_opener
        self._click_fn = click_fn
        self._scroll_fn = scroll_fn
        self._on_click_visual = on_click_visual
        self._spec = CommandSpec(
            name="browser_action",
            description=(
                "Control Brave/Edge/Chrome accurately via DOM when CDP is connected "
                "(click links/buttons by text, fill inputs, navigate, read page, manage tabs, scroll), "
                "with automatic OCR/browser fallback when CDP is not yet launched."
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "action": "'click_element', 'fill_input', 'navigate', 'read_page', 'list_tabs', 'switch_tab', 'close_tab', 'scroll', or 'launch_cdp'.",
                "query": "Link/button/input/tab text to match (e.g. 'iQOO 15R', 'search', 'Amazon').",
                "text": "Text to fill into an input field (for fill_input).",
                "url": "URL to navigate to (for navigate or launch_cdp).",
                "press_enter": "Boolean; submit/press Enter after fill_input (default false unless user asked to search/submit).",
                "direction": "'down' or 'up' (for scroll).",
                "amount": "Integer scroll steps 1-10 (default 3).",
                "engine": "'auto' (default: Extension -> CDP -> Playwright -> OCR), 'extension', 'cdp', or 'playwright'.",
                "confirmed": "Boolean; required true ONLY after verbal confirmation for sensitive targets (buy, checkout, add to cart, delete, send, pay, sign out).",
            },
            examples=[
                "click iQOO 15R link in browser",
                "list open browser tabs",
                "launch CDP browser",
            ],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return []

    def _cdp_missing_hint(self) -> CommandResult:
        return CommandResult(
            success=False,
            spoken_response="CDP browser mode isn't connected right now, sir. Use launch_cdp or Tray to enable direct DOM control.",
            data={
                "cdp_connected": False,
                "hint": "Call browser_action(action='launch_cdp') or use Tray -> Launch CDP Browser (Brave).",
            },
        )

    def execute(self, args: dict[str, Any]) -> CommandResult:
        action = str(args.get("action") or "list_tabs").strip().lower()
        query = str(args.get("query") or "").strip()
        text = str(args.get("text") or "")
        url = str(args.get("url") or "").strip()
        press_enter = bool(args.get("press_enter", False))
        direction = str(args.get("direction") or "down").strip().lower()
        try:
            amount = max(1, min(10, int(args.get("amount", 3))))
        except (TypeError, ValueError):
            amount = 3
        confirmed = args.get("confirmed") is True

        if action == "launch_cdp":
            ok, msg = self._cdp.launch_debug_browser(url=url)
            return CommandResult(
                success=ok,
                spoken_response=msg if not ok else "CDP browser is ready for DOM control, sir.",
                data={"cdp_connected": ok, "port": self._cdp.port, "message": msg},
            )

        mutating = action in ("click_element", "fill_input", "close_tab", "scroll")
        if mutating and not self._guard.enabled:
            return CommandResult(
                success=False,
                spoken_response="Screen clicks and typing are currently disabled in the tray menu, sir.",
            )

        if action == "click_element" and query and is_sensitive_target(query) and not confirmed:
            prompt = f"Shall I click '{query}' in the browser, sir?"
            return CommandResult(
                success=False,
                spoken_response=prompt,
                data={
                    "needs_confirmation": True,
                    "prompt": prompt,
                    "instruction": "Ask the user for verbal confirmation first, then re-call browser_action with confirmed=true.",
                },
            )

        if mutating and self._guard.dry_run:
            return CommandResult(
                success=True,
                spoken_response=f"Dry-run preview: would run browser {action} on '{query or text}', sir.",
                data={"dry_run": True, "action": action, "query": query},
            )

        engine = str(args.get("engine") or "auto").strip().lower()
        browser_actions = (
            "navigate",
            "scroll",
            "click_element",
            "fill_input",
            "read_page",
            "list_tabs",
            "switch_tab",
            "close_tab",
        )
        if engine == "extension" and (self._ext is None or not self._ext.is_connected()):
            return CommandResult(
                success=False,
                spoken_response="The Jarvis browser extension isn't connected right now, sir.",
                data={"engine": "extension", "ext_connected": False},
            )
        use_extension = self._ext is not None and (
            engine == "extension" or (engine == "auto" and self._ext.is_connected())
        )
        if use_extension and action in browser_actions:
            try:
                if action == "navigate":
                    if not url:
                        return CommandResult(success=False, spoken_response="Which URL should I open, sir?")
                    norm = url if url.startswith(("http://", "https://")) else f"https://{url}"
                    out = self._ext.navigate(norm)
                    if out.get("error"):
                        if engine == "extension":
                            return CommandResult(
                                success=False,
                                spoken_response=f"Browser extension couldn't open {norm}, sir: {out['error']}",
                                data={"engine": "extension", "ext_connected": True, **out},
                            )
                        logger.warning("Extension navigate failed (%s); falling back.", out["error"])
                    else:
                        return CommandResult(
                            success=bool(out.get("ok", True)),
                            spoken_response=f"Opened {out.get('url', norm)}, sir.",
                            data={"cdp_connected": False, "ext_connected": True, "engine": "extension", **out},
                        )
                elif action == "scroll":
                    out = self._ext.scroll(direction=direction, amount=amount)
                    if out.get("error"):
                        if engine == "extension":
                            return CommandResult(
                                success=False,
                                spoken_response=f"Browser extension couldn't scroll, sir: {out['error']}",
                                data={"engine": "extension", "ext_connected": True, **out},
                            )
                        logger.warning("Extension scroll failed (%s); falling back.", out["error"])
                    else:
                        return CommandResult(
                            success=bool(out.get("ok", True)),
                            spoken_response=f"Scrolled {direction}, sir.",
                            data={"cdp_connected": False, "ext_connected": True, "engine": "extension", **out},
                        )
                elif action == "click_element":
                    if not query:
                        return CommandResult(success=False, spoken_response="Which link or button should I click, sir?")
                    out = self._ext.click_element(query, allow_sensitive=confirmed)
                    if out.get("needs_confirmation"):
                        matched_label = str(out.get("text") or query)
                        prompt = f"Shall I click '{matched_label}' in the browser, sir?"
                        return CommandResult(
                            success=False,
                            spoken_response=prompt,
                            data={
                                "cdp_connected": False,
                                "ext_connected": True,
                                "engine": "extension",
                                "needs_confirmation": True,
                                "prompt": prompt,
                                "instruction": "Ask the user for verbal confirmation first, then re-call browser_action with confirmed=true.",
                                "text": matched_label,
                            },
                        )
                    if out.get("clicked"):
                        return CommandResult(
                            success=True,
                            spoken_response=f"Clicked {out.get('text', query)}, sir.",
                            data={"cdp_connected": False, "ext_connected": True, "engine": "extension", **out},
                        )
                    if out.get("error"):
                        if engine == "extension":
                            return CommandResult(
                                success=False,
                                spoken_response=f"Browser extension couldn't click '{query}', sir: {out['error']}",
                                data={"engine": "extension", "ext_connected": True, **out},
                            )
                        logger.warning("Extension click_element failed (%s); falling back.", out["error"])
                    else:
                        return CommandResult(
                            success=False,
                            spoken_response=f"I couldn't find '{query}' on the current tab, sir.",
                            data={"cdp_connected": False, "ext_connected": True, "engine": "extension", **out},
                        )
                elif action == "fill_input":
                    if not text:
                        return CommandResult(success=False, spoken_response="What text should I fill in, sir?")
                    out = self._ext.fill_input(query, text, press_enter=press_enter)
                    if out.get("error"):
                        if engine == "extension":
                            return CommandResult(
                                success=False,
                                spoken_response=f"Browser extension couldn't fill that input, sir: {out['error']}",
                                data={"engine": "extension", "ext_connected": True, **out},
                            )
                        logger.warning("Extension fill_input failed (%s); falling back.", out["error"])
                    elif not out.get("filled"):
                        return CommandResult(
                            success=False,
                            spoken_response=f"I couldn't find an input matching '{query}', sir.",
                            data={"cdp_connected": False, "ext_connected": True, "engine": "extension", **out},
                        )
                    else:
                        return CommandResult(
                            success=True,
                            spoken_response="Filled in the input field, sir.",
                            data={"cdp_connected": False, "ext_connected": True, "engine": "extension", **out},
                        )
                elif action == "read_page":
                    out = self._ext.read_page(query)
                    if out.get("error"):
                        if engine == "extension":
                            return CommandResult(
                                success=False,
                                spoken_response=f"Browser extension couldn't read the page, sir: {out['error']}",
                                data={"engine": "extension", "ext_connected": True, **out},
                            )
                        logger.warning("Extension read_page failed (%s); falling back.", out["error"])
                    else:
                        return CommandResult(
                            success=bool(out.get("ok", True)),
                            spoken_response=f"Read {out.get('title') or 'current page'}, sir.",
                            data={"cdp_connected": False, "ext_connected": True, "engine": "extension", **out},
                        )
                elif action == "list_tabs":
                    tabs = self._ext.list_tabs()
                    titles = [t.get("title") or t.get("url", "") for t in tabs[:8]]
                    return CommandResult(
                        success=True,
                        spoken_response=f"You have {len(tabs)} browser tabs open, sir." if tabs else "No browser tabs detected, sir.",
                        data={
                            "cdp_connected": False,
                            "ext_connected": True,
                            "engine": "extension",
                            "tabs": tabs,
                            "count": len(tabs),
                            "titles": titles,
                        },
                    )
                elif action == "switch_tab":
                    if not query:
                        return CommandResult(success=False, spoken_response="Which tab should I switch to, sir?")
                    tab = self._ext.switch_tab(query)
                    if not tab:
                        return CommandResult(
                            success=False,
                            spoken_response=f"I couldn't find a tab matching '{query}', sir.",
                            data={"cdp_connected": False, "ext_connected": True, "engine": "extension"},
                        )
                    return CommandResult(
                        success=True,
                        spoken_response=f"Switched to {tab.get('title') or query}, sir.",
                        data={"cdp_connected": False, "ext_connected": True, "engine": "extension", "tab": tab},
                    )
                elif action == "close_tab":
                    tab = self._ext.close_tab(query)
                    if not tab:
                        return CommandResult(
                            success=False,
                            spoken_response="I couldn't find a matching tab to close, sir.",
                            data={"cdp_connected": False, "ext_connected": True, "engine": "extension"},
                        )
                    return CommandResult(
                        success=True,
                        spoken_response=f"Closed {tab.get('title') or 'that tab'}, sir.",
                        data={"cdp_connected": False, "ext_connected": True, "engine": "extension", "tab": tab},
                    )
            except Exception as exc:
                logger.warning("Extension action %r failed (%s); falling back.", action, exc)
                if engine == "extension":
                    return CommandResult(
                        success=False,
                        spoken_response=f"Browser extension couldn't complete {action}, sir: {exc}",
                        data={"engine": "extension", "ext_connected": True, "error": str(exc)},
                    )
        if engine == "extension":
            return CommandResult(
                success=False,
                spoken_response="Unknown browser action, sir.",
                data={"engine": "extension"},
            )

        connected = self._cdp.is_connected() if engine not in ("playwright", "extension") else False
        use_playwright = (
            self._pw is not None
            and self._pw.is_available()
            and engine != "extension"
            and (engine == "playwright" or (engine == "auto" and not connected))
        )
        if use_playwright and action in browser_actions:
            try:
                if action == "navigate":
                    if not url:
                        return CommandResult(success=False, spoken_response="Which URL should I open, sir?")
                    out = self._pw.navigate(url)
                    return CommandResult(
                        success=bool(out.get("ok", True)),
                        spoken_response=f"Opened {out.get('url', url)}, sir.",
                        data={"cdp_connected": False, **out},
                    )
                if action == "scroll":
                    out = self._pw.scroll(direction=direction, amount=amount)
                    return CommandResult(
                        success=bool(out.get("ok", True)),
                        spoken_response=f"Scrolled {direction}, sir.",
                        data={"cdp_connected": False, **out},
                    )
                if action == "click_element":
                    if not query:
                        return CommandResult(success=False, spoken_response="Which link or button should I click, sir?")
                    out = self._pw.click_element(query, allow_sensitive=confirmed)
                    if out.get("needs_confirmation"):
                        matched_label = str(out.get("text") or query)
                        prompt = f"Shall I click '{matched_label}' in the browser, sir?"
                        return CommandResult(
                            success=False,
                            spoken_response=prompt,
                            data={
                                "engine": "playwright",
                                "needs_confirmation": True,
                                "prompt": prompt,
                                "instruction": "Ask the user for verbal confirmation first, then re-call browser_action with confirmed=true.",
                                "text": matched_label,
                            },
                        )
                    if out.get("clicked"):
                        return CommandResult(
                            success=True,
                            spoken_response=f"Clicked {out.get('text', query)}, sir.",
                            data={"cdp_connected": False, **out},
                        )
                    return CommandResult(
                        success=False,
                        spoken_response=f"I couldn't find '{query}' on the current tab, sir.",
                        data={"cdp_connected": False, **out},
                    )
                if action == "fill_input":
                    if not text:
                        return CommandResult(success=False, spoken_response="What text should I fill in, sir?")
                    out = self._pw.fill_input(query, text, press_enter=press_enter)
                    if not out.get("filled"):
                        return CommandResult(success=False, spoken_response=f"I couldn't find an input matching '{query}', sir.", data=out)
                    return CommandResult(
                        success=True,
                        spoken_response="Filled in the input field, sir.",
                        data={"cdp_connected": False, **out},
                    )
                if action == "read_page":
                    out = self._pw.read_page(query)
                    return CommandResult(
                        success=bool(out.get("ok", True)),
                        spoken_response=f"Read {out.get('title') or 'current page'}, sir.",
                        data={"cdp_connected": False, **out},
                    )
                if action == "list_tabs":
                    tabs = self._pw.list_tabs()
                    titles = [t.get("title") or t.get("url", "") for t in tabs[:8]]
                    return CommandResult(
                        success=True,
                        spoken_response=f"You have {len(tabs)} browser tabs open, sir." if tabs else "No browser tabs detected, sir.",
                        data={"cdp_connected": False, "engine": "playwright", "tabs": tabs, "count": len(tabs), "titles": titles},
                    )
                if action == "switch_tab":
                    if not query:
                        return CommandResult(success=False, spoken_response="Which tab should I switch to, sir?")
                    tab = self._pw.switch_tab(query)
                    if not tab:
                        return CommandResult(success=False, spoken_response=f"I couldn't find a tab matching '{query}', sir.")
                    return CommandResult(
                        success=True,
                        spoken_response=f"Switched to {tab.get('title') or query}, sir.",
                        data={"cdp_connected": False, "engine": "playwright", "tab": tab},
                    )
                if action == "close_tab":
                    tab = self._pw.close_tab(query)
                    if not tab:
                        return CommandResult(success=False, spoken_response="I couldn't find a matching tab to close, sir.")
                    return CommandResult(
                        success=True,
                        spoken_response=f"Closed {tab.get('title') or 'that tab'}, sir.",
                        data={"cdp_connected": False, "engine": "playwright", "tab": tab},
                    )
            except Exception as exc:
                logger.warning("Playwright action %r failed (%s); falling back.", action, exc)
                if engine == "playwright":
                    return CommandResult(
                        success=False,
                        spoken_response=f"Playwright couldn't complete {action}, sir: {exc}",
                        data={"engine": "playwright", "error": str(exc)},
                    )

        if action == "navigate":
            if not url:
                return CommandResult(success=False, spoken_response="Which URL should I open, sir?")
            norm = url if url.startswith(("http://", "https://")) else f"https://{url}"
            if connected:
                out = self._cdp.navigate(norm)
                if out.get("ok"):
                    return CommandResult(
                        success=True,
                        spoken_response=f"Opened {norm}, sir.",
                        data={"cdp_connected": True, **out},
                    )
            self._url_opener(norm)
            return CommandResult(
                success=True,
                spoken_response=f"Opened {norm} in your browser, sir.",
                data={"cdp_connected": False, "url": norm},
            )

        if action == "scroll":
            if connected:
                out = self._cdp.scroll(direction=direction, amount=amount)
                if out.get("ok"):
                    return CommandResult(
                        success=True,
                        spoken_response=f"Scrolled {direction}, sir.",
                        data={"cdp_connected": True, **out},
                    )
            self._scroll_fn(direction, amount)
            return CommandResult(
                success=True,
                spoken_response=f"Scrolled {direction}, sir.",
                data={"cdp_connected": False, "direction": direction, "amount": amount},
            )

        if action == "click_element":
            if not query:
                return CommandResult(success=False, spoken_response="Which link or button should I click, sir?")
            if connected:
                out = self._cdp.click_element(query, allow_sensitive=confirmed)
                if out.get("needs_confirmation"):
                    matched_label = str(out.get("text") or query)
                    prompt = f"Shall I click '{matched_label}' in the browser, sir?"
                    return CommandResult(
                        success=False,
                        spoken_response=prompt,
                        data={
                            "cdp_connected": True,
                            "needs_confirmation": True,
                            "prompt": prompt,
                            "instruction": "Ask the user for verbal confirmation first, then re-call browser_action with confirmed=true.",
                            "text": matched_label,
                        },
                    )
                if out.get("clicked"):
                    if "x" in out and "y" in out:
                        emit_click_visual(
                            self._on_click_visual,
                            float(out["x"]),
                            float(out["y"]),
                            str(out.get("text") or query),
                        )
                    return CommandResult(
                        success=True,
                        spoken_response=f"Clicked {out.get('text', query)}, sir.",
                        data={"cdp_connected": True, **out},
                    )
                return CommandResult(
                    success=False,
                    spoken_response=f"I couldn't find '{query}' on the current tab, sir.",
                    data={"cdp_connected": True, **out},
                )
            # Graceful OCR fallback when CDP port isn't open.
            if self._ocr is not None:
                try:
                    ocr_res = self._ocr.recognize_screen()
                    matches = find_text_matches(ocr_res, query, max_results=3)
                    if matches:
                        top = matches[0]
                        if is_sensitive_target(top.text) and not confirmed:
                            prompt = f"Shall I click '{top.text}', sir?"
                            return CommandResult(
                                success=False,
                                spoken_response=prompt,
                                data={"needs_confirmation": True, "prompt": prompt},
                            )
                        self._guard.record_bot_cursor(top.x, top.y)
                        emit_click_visual(self._on_click_visual, top.x, top.y, top.text)
                        invoke_click_fn(self._click_fn, self._guard, top.x, top.y, "left", False)
                        return CommandResult(
                            success=True,
                            spoken_response=f"Clicked '{top.text}', sir.",
                            data={"cdp_connected": False, "fallback": "ocr", "text": top.text, "x": top.x, "y": top.y},
                        )
                except Exception as exc:
                    logger.debug("Browser OCR click fallback failed: %s", exc)
            return self._cdp_missing_hint()

        if not connected:
            return self._cdp_missing_hint()

        if action == "list_tabs":
            tabs = self._cdp.list_tabs()
            titles = [t["title"] or t["url"] for t in tabs[:8]]
            return CommandResult(
                success=True,
                spoken_response=f"You have {len(tabs)} browser tabs open, sir." if tabs else "No browser tabs detected, sir.",
                data={"cdp_connected": True, "tabs": tabs, "count": len(tabs), "titles": titles},
            )

        if action == "switch_tab":
            if not query:
                return CommandResult(success=False, spoken_response="Which tab should I switch to, sir?")
            tab = self._cdp.switch_tab(query)
            if not tab:
                return CommandResult(success=False, spoken_response=f"I couldn't find a tab matching '{query}', sir.")
            return CommandResult(
                success=True,
                spoken_response=f"Switched to {tab.get('title') or query}, sir.",
                data={"cdp_connected": True, "tab": tab},
            )

        if action == "close_tab":
            tab = self._cdp.close_tab(query)
            if not tab:
                return CommandResult(success=False, spoken_response="I couldn't find a matching tab to close, sir.")
            return CommandResult(
                success=True,
                spoken_response=f"Closed {tab.get('title') or 'that tab'}, sir.",
                data={"cdp_connected": True, "tab": tab},
            )

        if action == "read_page":
            out = self._cdp.read_page(query)
            if not out.get("ok"):
                return CommandResult(success=False, spoken_response="I couldn't read the current browser page, sir.", data=out)
            title = out.get("title") or "current page"
            return CommandResult(
                success=True,
                spoken_response=f"Read {title}, sir.",
                data={"cdp_connected": True, **out},
            )

        if action == "fill_input":
            if not text:
                return CommandResult(success=False, spoken_response="What text should I fill in, sir?")
            out = self._cdp.fill_input(query, text, press_enter=press_enter)
            if not out.get("filled"):
                return CommandResult(success=False, spoken_response=f"I couldn't find an input matching '{query}', sir.", data=out)
            return CommandResult(
                success=True,
                spoken_response="Filled in the input field, sir.",
                data={"cdp_connected": True, **out},
            )

        return CommandResult(
            success=False,
            spoken_response="Unknown browser action, sir.",
        )
