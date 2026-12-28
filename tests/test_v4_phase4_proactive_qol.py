"""Tests for v4.0 Phase 4: Watchers, Focus Guard, Phone Remote, MCP bridge, Dual Ollama, Doctor & Backup."""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import httpx

from jarvis.brain.ollama_client import OllamaClient
from jarvis.commands.focus import FocusModePlugin
from jarvis.commands.maintenance import MaintenancePlugin
from jarvis.commands.mcp_tool import MCPBridgePlugin
from jarvis.commands.phone_remote import PhoneRemotePlugin
from jarvis.commands.registry import create_default_registry
from jarvis.commands.watchers import GuardianWatcherPlugin
from jarvis.config import JarvisConfig, OllamaConfig
from jarvis.integrations.mcp_bridge import MCPBridgeManager
from jarvis.live.gemini_live import build_live_config
from jarvis.services.focus_guard import FocusGuardService
from jarvis.services.maintenance import backup_brain, run_doctor
from jarvis.services.phone_remote import PhoneRemoteServer
from jarvis.services.watchers import GuardianWatcherService


def test_guardian_watchers_all_types_and_one_shot(tmp_path: Path) -> None:
    alerts: list[str] = []
    running = [True]
    ocr_text = ["still downloading"]
    page = ["v1"]
    target_file = tmp_path / "done.txt"

    svc = GuardianWatcherService(
        tmp_path / "watchers.json",
        on_trigger=lambda _r, d: alerts.append(d),
        ocr_text_fn=lambda: ocr_text[0],
        process_running_fn=lambda _n: running[0],
        fetch_url_fn=lambda _u: page[0],
    )
    plugin = GuardianWatcherPlugin(svc)
    assert plugin.execute({"action": "add", "kind": "screen_text", "target": "complete"}).success
    assert plugin.execute({"action": "add", "kind": "process_exit", "target": "build.exe"}).success
    assert plugin.execute({"action": "add", "kind": "web_change", "target": "https://example.com"}).success
    assert plugin.execute({"action": "add", "kind": "file_appear", "target": str(target_file)}).success

    assert svc.check_once() == []  # First web_change hashes baseline.
    ocr_text[0] = "Download COMPLETE!"
    running[0] = False
    page[0] = "v2"
    target_file.write_text("ok", encoding="utf-8")

    fired = svc.check_once()
    assert len(fired) == 4
    assert len(alerts) == 4
    assert svc.list_rules() == []  # All one-shot rules auto-disarmed.


def test_focus_guard_allowlist_strikes_and_minimize() -> None:
    now = [100.0]
    title = ["YouTube - Physics Lecture"]
    nudges: list[str] = []
    minimized: list[bool] = []
    completed: list[int] = []

    svc = FocusGuardService(
        window_title_fn=lambda: title[0],
        minimize_fn=lambda: minimized.append(True),
        on_nudge=nudges.append,
        on_complete=completed.append,
        clock_fn=lambda: now[0],
    )
    plugin = FocusModePlugin(svc)
    assert plugin.execute({"action": "start", "duration_minutes": 10}).success

    # Allowed study keyword must NOT trigger strike.
    assert svc.check_once() is None
    assert svc.status()["strikes"] == 0

    # Distraction strike 1 -> gentle nudge, no minimize.
    title[0] = "Instagram Reels"
    assert svc.check_once() == "nudge:instagram"
    assert len(nudges) == 1 and minimized == []

    # Repeat strike 2 after cooldown -> nudge AND minimize.
    now[0] += 25.0
    assert svc.check_once() == "nudge:instagram"
    assert len(nudges) == 2 and minimized == [True]

    # Finish session.
    now[0] += 700.0
    assert svc.check_once() == "completed"
    assert completed == [10]


def test_phone_remote_pin_auth_and_lockout() -> None:
    seen: list[str] = []
    srv = PhoneRemoteServer(
        lambda text: (seen.append(text), {"reply": f"Ran {text}"})[1],
        host="127.0.0.1",
        port=0,
        pin="482910",
        max_failures=3,
        lockout_seconds=60.0,
    )
    plugin = PhoneRemotePlugin(srv)
    st = plugin.execute({"action": "start"}).data
    url = f"http://127.0.0.1:{st['port']}"
    try:
        assert httpx.get(url + "/").status_code == 200
        assert httpx.post(url + "/api/command", json={"text": "ping"}, headers={"X-Jarvis-Pin": "000000"}).status_code == 401
        ok = httpx.post(url + "/api/command", json={"text": "open notepad"}, headers={"X-Jarvis-Pin": "482910"})
        assert ok.status_code == 200 and ok.json()["reply"] == "Ran open notepad"
        assert seen == ["open notepad"]

        # Trigger lockout after 3 wrong PINs.
        for _ in range(3):
            httpx.post(url + "/api/command", json={"text": "x"}, headers={"X-Jarvis-Pin": "111111"})
        locked = httpx.post(url + "/api/command", json={"text": "x"}, headers={"X-Jarvis-Pin": "482910"})
        assert locked.status_code == 429
    finally:
        plugin.execute({"action": "stop"})


def test_mcp_stdio_bridge_with_mock_server(tmp_path: Path) -> None:
    mock_srv = tmp_path / "mock_mcp.py"
    mock_srv.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    m = req.get('method')\n"
        "    if m == 'initialize':\n"
        "        print(json.dumps({'jsonrpc':'2.0','id':req['id'],'result':{'capabilities':{}}}), flush=True)\n"
        "    elif m == 'tools/list':\n"
        "        print(json.dumps({'jsonrpc':'2.0','id':req['id'],'result':{'tools':[{'name':'echo','description':'Echo'}]}}), flush=True)\n"
        "    elif m == 'tools/call':\n"
        "        txt = req['params']['arguments'].get('msg','')\n"
        "        print(json.dumps({'jsonrpc':'2.0','id':req['id'],'result':{'content':[{'type':'text','text':'echo:'+txt}]}}), flush=True)\n",
        encoding="utf-8",
    )
    cfg_path = tmp_path / "mcp_servers.json"
    cfg_path.write_text(
        json.dumps(
            {
                "servers": {
                    "mock": {
                        "command": sys.executable,
                        "args": [str(mock_srv)],
                        "default_risk": "confirm",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    mgr = MCPBridgeManager(cfg_path)
    plugin = MCPBridgePlugin(mgr)
    try:
        assert plugin.execute({"action": "list_servers"}).data["servers"][0]["name"] == "mock"
        tools = plugin.execute({"action": "list_tools", "server": "mock"}).data["tools"]["mock"]
        assert tools[0]["name"] == "echo"

        # Default confirm risk enforces verbal confirmation first!
        unconf = plugin.execute({"action": "call_tool", "server": "mock", "tool": "echo", "args_json": '{"msg":"hi"}'})
        assert not unconf.success and unconf.data["needs_confirmation"] is True

        done = plugin.execute(
            {"action": "call_tool", "server": "mock", "tool": "echo", "args_json": '{"msg":"hi"}', "confirmed": True}
        )
        assert done.success and done.data["result"]["content"][0]["text"] == "echo:hi"
    finally:
        mgr.close()


def test_dual_ollama_selection_and_byom_openai_compatible() -> None:
    cfg = OllamaConfig(model="qwen2.5:3b", deep_model="qwen3.5:9b", auto_escalate_deep=True)
    client = OllamaClient(cfg)
    assert client.select_model("open notepad", ["qwen2.5:3b", "qwen3.5:9b"]) == "qwen2.5:3b"
    assert client.select_model("explain quantum entanglement step by step", ["qwen2.5:3b", "qwen3.5:9b"]) == "qwen3.5:9b"
    assert client.select_model("explain quantum entanglement step by step", ["qwen2.5:3b"]) == "qwen2.5:3b"

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"action":"reply","args":{},"reply":"BYOM ok, sir."}'}}]},
        )

    byom_cfg = OllamaConfig(
        provider="openai_compatible",
        openai_base_url="http://mock.local/v1",
        openai_model="gpt-mini",
    )
    byom_client = OllamaClient(
        byom_cfg,
        http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
        active_app_fn=lambda: {"process": "Code.exe", "title": "jarvis"},
    )
    decision = byom_client.decide("hello", [])
    assert decision.reply == "BYOM ok, sir." and decision.offline is False


def test_backup_brain_excludes_secrets_and_doctor(tmp_path: Path) -> None:
    mem = tmp_path / "memory"
    (mem / "notes").mkdir(parents=True)
    (mem / "PROFILE.md").write_text("User profile", encoding="utf-8")
    (mem / "notes" / "study.md").write_text("Physics", encoding="utf-8")
    (mem / ".env").write_text("SECRET=1", encoding="utf-8")
    (mem / "secrets").mkdir()
    (mem / "secrets" / "google_token.json").write_text("{}", encoding="utf-8")
    cfg = tmp_path / "config.yaml"
    cfg.write_text("mode: auto\n", encoding="utf-8")

    zpath = backup_brain(memory_dir=mem, config_path=cfg, backups_dir=tmp_path / "backups")
    with zipfile.ZipFile(zpath, "r") as zf:
        names = zf.namelist()
    assert "config.yaml" in names and "memory/PROFILE.md" in names
    assert not any(".env" in n or "secrets" in n for n in names)

    maint = MaintenancePlugin(memory_dir=mem, config_path=cfg, backups_dir=tmp_path / "backups")
    assert maint.execute({"action": "backup_brain"}).success is True
    rep = run_doctor()
    assert rep["total"] >= 8


def test_phase4_live_tool_count_57() -> None:
    cfg = JarvisConfig()
    cfg.gemini_live.slim_toolset = False
    reg = create_default_registry(cfg)
    live_cfg = build_live_config(cfg.gemini_live, reg)
    names = [d.name for d in live_cfg.tools[0].function_declarations]
    assert len(names) >= 57
    for expected in ("guardian_watcher", "focus_mode", "phone_remote", "mcp_bridge", "jarvis_maintenance"):
        assert expected in names
