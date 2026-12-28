"""Unit tests for CommandRegistry normalization and v1 starter plugins."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx

from jarvis.commands.apps import (
    CloseAppPlugin,
    ListInstalledAppsPlugin,
    OpenAppPlugin,
    _default_launcher,
    discover_start_menu_apps,
)
from jarvis.commands.base import RiskLevel
from jarvis.commands.media import MediaControlPlugin, VolumePlugin
from jarvis.commands.registry import create_default_registry, normalize_utterance
from jarvis.commands.system import (
    BatteryPlugin,
    DateTimePlugin,
    LockScreenPlugin,
    PowerControlPlugin,
    ScreenshotPlugin,
)
from jarvis.commands.web import (
    GoogleSearchPlugin,
    OpenWebsitePlugin,
    YouTubePlayPlugin,
    resolve_youtube_video_url,
)
from jarvis.config import JarvisConfig


def test_normalize_utterance_strips_wake_prefix_and_punctuation() -> None:
    assert normalize_utterance("Hey Jarvis, open Notepad.") == "open notepad"
    assert normalize_utterance("Jarvis, volume up!") == "volume up"
    assert normalize_utterance("OK Jarvis:   what time is it??") == "what time is it"
    assert normalize_utterance("hey jarvis, jarvis, mute.") == "mute"
    assert normalize_utterance("Can you open Notepad?") == "open notepad"
    assert normalize_utterance("Please open Settings") == "open settings"
    assert normalize_utterance("Could you turn down the volume please?") == "turn down the volume"


def test_default_registry_matches_every_starter_command(monkeypatch) -> None:
    monkeypatch.setattr(
        "jarvis.commands.apps.discover_start_apps",
        lambda: {
            "visual studio code": r"shell:AppsFolder\Microsoft.VisualStudioCode",
            "brave": r"shell:AppsFolder\Brave.Brave",
            "microsoft edge": r"shell:AppsFolder\MSEdge",
            "notepad": r"shell:AppsFolder\Microsoft.WindowsNotepad",
            "control panel": r"shell:AppsFolder\Microsoft.Windows.ControlPanel",
        },
    )
    monkeypatch.setattr("jarvis.commands.apps.discover_start_menu_apps", lambda: {})
    monkeypatch.setattr("jarvis.commands.apps.discover_registry_app_paths", lambda: {})
    reg = create_default_registry(JarvisConfig())

    cases = [
        ("Hey Jarvis, open Notepad.", "open_app", {"app": "notepad"}),
        ("Can you open Notepad?", "open_app", {"app": "notepad"}),
        ("Please open Settings", "open_app", {"app": "settings"}),
        ("open control panel", "open_app", {"app": "control panel"}),
        ("launch vs code", "open_app", {"app": "vs code"}),
        ("open youtube", "open_website", {"site": "youtube"}),
        ("open you tube", "open_website", {"site": "you tube"}),
        ("Could you play lo-fi on you tube?", "youtube_play", {"query": "lo-fi", "mode": "play"}),
        ("open github", "open_website", {"site": "github"}),
        ("open example.com", "open_website", {"site": "example.com"}),
        ("play lo-fi beats on youtube", "youtube_play", {"query": "lo-fi beats", "mode": "play"}),
        ("search youtube for python tutorials", "youtube_play", {"query": "python tutorials", "mode": "search"}),
        ("search google for weather today", "google_search", {"query": "weather today"}),
        ("google latest space news", "google_search", {"query": "latest space news"}),
        ("close notepad", "close_app", {"app": "notepad"}),
        ("volume up", "volume_control", {"action": "up"}),
        ("raise the volume", "volume_control", {"action": "up"}),
        ("turn down the volume", "volume_control", {"action": "down"}),
        ("reduce the volume", "volume_control", {"action": "down"}),
        ("open brave browser", "open_app", {"app": "brave browser"}),
        ("open microsoft edge", "open_app", {"app": "microsoft edge"}),
        ("set volume to 40 percent", "volume_control", {"action": "set", "level": 40}),
        ("mute", "volume_control", {"action": "mute"}),
        ("unmute", "volume_control", {"action": "unmute"}),
        ("pause music", "media_control", {"action": "play_pause"}),
        ("next track", "media_control", {"action": "next"}),
        ("previous song", "media_control", {"action": "previous"}),
        ("what time is it?", "date_time", {"kind": "time"}),
        ("what's today's date?", "date_time", {"kind": "date"}),
        ("battery status", "battery_status", {}),
        ("take a screenshot", "take_screenshot", {}),
        ("lock my screen", "lock_screen", {}),
        ("shut down the computer", "power_control", {"action": "shutdown"}),
        ("restart", "power_control", {"action": "restart"}),
        ("sleep", "power_control", {"action": "sleep"}),
    ]
    for phrase, expected_name, expected_args in cases:
        hit = reg.match_direct(phrase)
        assert hit is not None, f"Failed to match: {phrase!r}"
        plugin, args = hit
        assert plugin.spec.name == expected_name, f"Wrong plugin for {phrase!r}: {plugin.spec.name}"
        assert args == expected_args, f"Wrong args for {phrase!r}: {args}"


def test_tool_catalog_omits_disabled_power_control() -> None:
    cfg = JarvisConfig()
    cfg.safety.allow_power_commands = False
    reg = create_default_registry(cfg)
    names = [t["name"] for t in reg.tool_catalog_for_llm()]
    assert "open_app" in names
    assert "close_app" in names
    assert "power_control" not in names


def test_open_app_and_close_app_guards() -> None:
    launched: list[str] = []
    opener = OpenAppPlugin({"notepad": "notepad.exe"}, launcher=launched.append)
    res = opener.execute({"app": "notepad"})
    assert res.success is True
    assert launched == ["notepad.exe"]

    # Protected system process must be refused
    closer_sys = CloseAppPlugin(
        {"explorer": "explorer.exe"},
        require_confirm=True,
        process_iter_fn=lambda _attrs: [],
    )
    assert closer_sys.spec.risk == RiskLevel.CONFIRM
    refused = closer_sys.execute({"app": "explorer"})
    assert refused.success is False
    assert "protected" in refused.spoken_response.lower()

    # Regular app closes cleanly
    fake_proc = MagicMock()
    fake_proc.info = {"name": "notepad.exe"}
    closer_user = CloseAppPlugin(
        {"notepad": "notepad.exe"},
        require_confirm=True,
        process_iter_fn=lambda _attrs: [fake_proc],
    )
    closed = closer_user.execute({"app": "notepad"})
    assert closed.success is True
    fake_proc.terminate.assert_called_once()


def test_youtube_video_id_parsing_and_offline_fallback() -> None:
    ok_resp = MagicMock()
    ok_resp.raise_for_status.return_value = None
    ok_resp.text = '{"videoRenderer":{"videoId":"jfKfPfyJRdk"}}'
    url = resolve_youtube_video_url("lo-fi beats", http_get=lambda *a, **k: ok_resp)
    assert url == "https://www.youtube.com/watch?v=jfKfPfyJRdk"

    def _boom(*_a, **_k):
        raise httpx.ConnectError("offline")

    fallback = resolve_youtube_video_url("lo-fi beats", http_get=_boom)
    assert fallback == "https://www.youtube.com/results?search_query=lo-fi+beats"

    opened: list[str] = []
    yt = YouTubePlayPlugin(url_opener=opened.append, http_get=_boom)
    res = yt.execute({"query": "lo-fi beats", "mode": "play"})
    assert res.success is True
    assert opened == ["https://www.youtube.com/results?search_query=lo-fi+beats"]


def test_google_and_website_plugins() -> None:
    opened: list[str] = []
    g = GoogleSearchPlugin(url_opener=opened.append)
    assert g.execute({"query": "python 3.12"}).success is True
    assert opened[-1] == "https://www.google.com/search?q=python+3.12"

    w = OpenWebsitePlugin(url_opener=opened.append)
    assert w.execute({"site": "github"}).success is True
    assert opened[-1] == "https://github.com"
    assert w.execute({"site": "example.org"}).success is True
    assert opened[-1] == "https://example.org"


def test_volume_and_media_plugins_with_fakes() -> None:
    state = {"level": 0.5, "muted": False}

    class FakeVolume:
        def get_percent(self) -> int:
            return round(state["level"] * 100)

        def set_percent(self, pct: int) -> int:
            clamped = max(0, min(100, pct))
            state["level"] = clamped / 100.0
            return clamped

        def set_muted(self, muted: bool) -> None:
            state["muted"] = muted

    vol = VolumePlugin(controller_factory=FakeVolume)
    assert vol.execute({"action": "up"}).success is True
    assert state["level"] == 0.6
    assert vol.execute({"action": "set", "level": 150}).data["level"] == 100
    assert vol.execute({"action": "mute"}).success is True
    assert state["muted"] is True
    assert vol.execute({"action": "unmute"}).success is True
    assert state["muted"] is False

    sent_keys: list[int] = []
    media = MediaControlPlugin(key_sender=sent_keys.append)
    assert media.execute({"action": "play_pause"}).success is True
    assert media.execute({"action": "next"}).success is True
    assert media.execute({"action": "previous"}).success is True
    assert sent_keys == [0xB3, 0xB0, 0xB1]


def test_system_plugins_and_power_guard(tmp_path: Path) -> None:
    fixed_dt = datetime(2026, 12, 20, 9, 5)
    dt = DateTimePlugin(now_fn=lambda: fixed_dt)
    assert "9:05 AM" in dt.execute({"kind": "time"}).spoken_response
    assert "December 20, 2026" in dt.execute({"kind": "date"}).spoken_response

    bat = BatteryPlugin(battery_fn=lambda: SimpleNamespace(percent=82.4, power_plugged=True))
    res_bat = bat.execute({})
    assert res_bat.success is True
    assert "82 percent" in res_bat.spoken_response
    assert "charging" in res_bat.spoken_response

    bat_none = BatteryPlugin(battery_fn=lambda: None)
    assert bat_none.execute({}).success is False

    fake_img = MagicMock()
    shot = ScreenshotPlugin(save_dir=tmp_path / "shots", grab_fn=lambda: fake_img, now_fn=lambda: fixed_dt)
    res_shot = shot.execute({})
    assert res_shot.success is True
    fake_img.save.assert_called_once()

    locked = []
    lock = LockScreenPlugin(lock_fn=lambda: locked.append(True))
    assert lock.execute({}).success is True
    assert locked == [True]

    power = PowerControlPlugin(allow_power_commands=False)
    assert power.spec.risk == RiskLevel.DISABLED
    assert power.execute({"action": "shutdown"}).success is False


def test_start_menu_discovery_and_uri_launch(tmp_path: Path) -> None:
    programs = tmp_path / "Programs"
    programs.mkdir()
    (programs / "Spotify.lnk").write_bytes(b"")
    (programs / "Uninstall Spotify.lnk").write_bytes(b"")
    (programs / "Readme.lnk").write_bytes(b"")
    (programs / "Notepad.lnk").write_bytes(b"")

    discovered = discover_start_menu_apps([programs])
    assert "spotify" in discovered
    assert "notepad" in discovered
    assert "uninstall spotify" not in discovered
    assert "readme" not in discovered

    launched: list[str] = []
    plugin = OpenAppPlugin(
        {"settings": "ms-settings:", "notepad": "notepad.exe"},
        launcher=launched.append,
        discovered_apps=discovered,
    )
    # Explicit config overrides discovered shortcut
    res_np = plugin.execute({"app": "notepad"})
    assert res_np.success is True
    assert launched[-1] == "notepad.exe"
    # URI launch works
    res_set = plugin.execute({"app": "settings"})
    assert res_set.success is True
    assert launched[-1] == "ms-settings:"
    # Discovered app works too
    res_sp = plugin.execute({"app": "spotify"})
    assert res_sp.success is True
    assert launched[-1].endswith("Spotify.lnk")
    # LLM parameter description stays compact (no giant Start Menu dump)
    assert "spotify" not in plugin.spec.parameters["app"].lower()


def test_universal_app_catalog_never_clobbers_verified_targets_and_fuzzy_matches() -> None:
    launched: list[str] = []
    discovered = {
        "brave": r"C:\Apps\Brave\brave.exe",
        "microsoft edge": r"shell:AppsFolder\MSEdge",
        "spotify": r"shell:AppsFolder\SpotifyAB.SpotifyMusic!Spotify",
        "obsidian": r"C:\Users\demo\Obsidian.lnk",
        "visual studio code": r"C:\Users\demo\Code.exe",
    }
    configured = {
        "brave": "brave",  # unverified bare name MUST NOT overwrite brave.exe
        "brave browser": "brave",
        "chrome": "chrome",  # not installed on this fake PC
        "spotify": "spotify",
        "settings": "ms-settings:",
    }

    def fake_verify(t: str) -> bool:
        return t.startswith("shell:AppsFolder\\") or ":" in t

    plugin = OpenAppPlugin(
        configured,
        launcher=launched.append,
        discovered_apps=discovered,
        discover_start_menu=False,
        verifier=fake_verify,
    )

    # Brave and Brave Browser both resolve to the real .exe
    assert plugin.execute({"app": "brave"}).data["target"] == r"C:\Apps\Brave\brave.exe"
    assert plugin.execute({"app": "brave browser"}).data["target"] == r"C:\Apps\Brave\brave.exe"

    # Fuzzy & substring match
    assert plugin.execute({"app": "obsydian"}).data["target"] == r"C:\Users\demo\Obsidian.lnk"
    assert plugin.execute({"app": "visual studio"}).data["target"] == r"C:\Users\demo\Code.exe"

    # Spotify AppsFolder target works
    assert plugin.execute({"app": "spotify"}).data["target"] == r"shell:AppsFolder\SpotifyAB.SpotifyMusic!Spotify"

    # Missing browser suggests installed alternatives honestly
    missing = plugin.execute({"app": "chrome"})
    assert missing.success is False
    assert "doesn't appear to be installed" in missing.spoken_response
    assert "Brave" in missing.spoken_response

    # Website name never hijacked by OpenAppPlugin direct matching
    assert plugin.can_handle_direct({"app": "youtube"}) is False

    # ListInstalledAppsPlugin filters cleanly
    lister = ListInstalledAppsPlugin(plugin)
    res_list = lister.execute({"query": "spot"})
    assert res_list.success is True
    assert "spotify" in res_list.data["apps"]
    res_miss = lister.execute({"query": "nonexistent_xyz"})
    assert res_miss.data["apps"] == []

    # shell:AppsFolder launcher uses explorer.exe
    from unittest.mock import patch

    with patch("jarvis.commands.apps.subprocess.Popen") as popen_mock:
        _default_launcher(r"shell:AppsFolder\SpotifyAB.SpotifyMusic!Spotify")
        popen_mock.assert_called_once()
        assert popen_mock.call_args.args[0] == [
            "explorer.exe",
            r"shell:AppsFolder\SpotifyAB.SpotifyMusic!Spotify",
        ]
