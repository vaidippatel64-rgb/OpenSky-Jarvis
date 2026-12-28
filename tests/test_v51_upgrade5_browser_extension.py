"""Upgrade 5 tests: Localhost MV3 browser extension bridge, security, and routing."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import httpx

from jarvis.commands.browser_tool import BrowserActionPlugin
from jarvis.commands.registry import create_default_registry
from jarvis.commands.ui_control import UIAutomationGuard
from jarvis.config import JarvisConfig
from jarvis.integrations.browser_extension import BrowserExtensionBridge


def test_extension_bridge_cors_roundtrip_and_stale_pruning() -> None:
    bridge = BrowserExtensionBridge(host="127.0.0.1", port=0)
    assert bridge.start() is True
    try:
        base = f"http://127.0.0.1:{bridge.port}"

        # /health responds 200 and starts disconnected
        health = httpx.get(f"{base}/health", timeout=3.0)
        assert health.status_code == 200
        assert health.json()["connected"] is False

        # Arbitrary web origins are rejected with 403
        bad_poll = httpx.get(
            f"{base}/poll",
            headers={"Origin": "https://evil.example"},
            timeout=3.0,
        )
        assert bad_poll.status_code == 403
        bad_opts = httpx.options(
            f"{base}/poll",
            headers={"Origin": "https://evil.example"},
            timeout=3.0,
        )
        assert bad_opts.status_code == 403

        # Allowed extension origin receives matching CORS header & marks bridge connected
        ext_origin = "chrome-extension://abc123def456"
        ok_poll = httpx.get(
            f"{base}/poll",
            headers={"Origin": ext_origin},
            timeout=3.0,
        )
        assert ok_poll.status_code == 200
        assert ok_poll.headers.get("access-control-allow-origin") == ext_origin
        assert ok_poll.json() == {"idle": True}
        assert bridge.is_connected() is True

        # Full round-trip dispatch("read_page", {"query": "price"})
        worker_out: dict = {}

        def _client_worker() -> None:
            for _ in range(25):
                r = httpx.get(f"{base}/poll", headers={"Origin": ext_origin}, timeout=3.0)
                cmd = r.json()
                if cmd.get("id"):
                    assert cmd["action"] == "read_page"
                    assert cmd["args"] == {"query": "price"}
                    assert "expires_at" not in cmd
                    post = httpx.post(
                        f"{base}/result",
                        headers={"Origin": ext_origin},
                        json={
                            "id": cmd["id"],
                            "result": {"ok": True, "title": "Shop", "text": "Price: $99"},
                        },
                        timeout=3.0,
                    )
                    assert post.status_code == 200
                    worker_out["done"] = True
                    return
                time.sleep(0.05)

        t = threading.Thread(target=_client_worker, daemon=True)
        t.start()
        res = bridge.dispatch("read_page", {"query": "price"}, timeout=3.0)
        t.join(timeout=3.0)
        assert worker_out.get("done") is True
        assert res["ok"] is True
        assert res["engine"] == "extension"
        assert res["text"] == "Price: $99"

        # Timed-out dispatch is pruned so subsequent /poll is idle
        timed = bridge.dispatch("read_page", {"query": "stale"}, timeout=0.25)
        assert timed["ok"] is False
        assert "timed out" in timed["error"].lower()
        after = httpx.get(f"{base}/poll", headers={"Origin": ext_origin}, timeout=3.0)
        assert after.status_code == 200
        assert after.json() == {"idle": True}
    finally:
        bridge.stop()
    assert bridge.is_running() is False


def test_browser_action_extension_priority_safety_and_fallback() -> None:
    guard = UIAutomationGuard(enabled=True)
    cdp = MagicMock()
    cdp.is_connected.return_value = True
    cdp.read_page.return_value = {"ok": True, "title": "CDP Page", "text": "from cdp"}
    cdp.click_element.return_value = {"clicked": True, "text": "CDP Button"}

    pw = MagicMock()
    pw.is_available.return_value = True

    ext = MagicMock()
    ext.is_connected.return_value = True
    ext.read_page.return_value = {"ok": True, "title": "Ext Page", "text": "from ext", "engine": "extension"}
    ext.click_element.return_value = {
        "ok": False,
        "clicked": False,
        "needs_confirmation": True,
        "text": "Delete account",
        "engine": "extension",
    }

    plugin = BrowserActionPlugin(
        cdp,
        guard=guard,
        playwright_client=pw,
        extension_bridge=ext,
    )

    # 1. Connected extension takes priority over CDP and Playwright in auto mode
    res_read = plugin.execute({"action": "read_page", "engine": "auto"})
    assert res_read.success is True
    assert res_read.data["engine"] == "extension"
    assert res_read.data["ext_connected"] is True
    cdp.read_page.assert_not_called()

    # 2. dry_run blocks mutating extension actions
    guard.set_dry_run(True)
    res_dry = plugin.execute({"action": "click_element", "query": "Next"})
    assert res_dry.success is True
    assert res_dry.data["dry_run"] is True
    ext.click_element.assert_not_called()
    guard.set_dry_run(False)

    # 3. Pre-flight sensitive query triggers confirmation without calling extension or CDP
    res_sens_q = plugin.execute({"action": "click_element", "query": "Checkout"})
    assert res_sens_q.success is False
    assert res_sens_q.data["needs_confirmation"] is True
    ext.click_element.assert_not_called()
    cdp.click_element.assert_not_called()

    # 4. Extension-returned sensitive label returns confirmation immediately (no fallthrough)
    res_sens_lbl = plugin.execute({"action": "click_element", "query": "Manage"})
    assert res_sens_lbl.success is False
    assert res_sens_lbl.data["needs_confirmation"] is True
    assert res_sens_lbl.data["text"] == "Delete account"
    cdp.click_element.assert_not_called()

    # 5. Extension error in auto mode falls back cleanly to CDP
    ext.read_page.return_value = {"ok": False, "error": "Cannot access chrome:// page"}
    res_fb = plugin.execute({"action": "read_page", "engine": "auto"})
    assert res_fb.success is True
    assert res_fb.data["cdp_connected"] is True
    assert res_fb.data["title"] == "CDP Page"

    # 6. Disconnected extension falls back to CDP in auto, fails cleanly in explicit extension mode
    ext.is_connected.return_value = False
    res_explicit = plugin.execute({"action": "read_page", "engine": "extension"})
    assert res_explicit.success is False
    assert res_explicit.data["ext_connected"] is False


def test_extension_manifest_and_files_are_strictly_localhost() -> None:
    import re

    ext_dir = Path("extension")
    manifest_path = ext_dir / "manifest.json"
    bg_path = ext_dir / "background.js"
    assert manifest_path.exists()
    assert bg_path.exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["manifest_version"] == 3
    assert "http://127.0.0.1:8766/*" in manifest["host_permissions"]
    assert "http://*/*" in manifest["host_permissions"]
    assert "https://*/*" in manifest["host_permissions"]
    assert "optional_host_permissions" not in manifest
    assert manifest["background"]["service_worker"] == "background.js"

    bg_text = bg_path.read_text(encoding="utf-8")
    assert 'BRIDGE_BASE = "http://127.0.0.1:8766"' in bg_text
    urls = re.findall(r"https?://[^\s\"'`]+", bg_text)
    assert all(u.startswith("http://127.0.0.1:8766") for u in urls)


def test_registry_wires_browser_extension() -> None:
    fake_ext = MagicMock()
    reg = create_default_registry(JarvisConfig(), browser_extension=fake_ext)
    plugin = reg.get("browser_action")
    assert plugin is not None
    assert plugin._ext is fake_ext
