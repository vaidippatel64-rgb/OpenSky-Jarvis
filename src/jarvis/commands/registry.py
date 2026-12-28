"""Command registration, wake-word normalization, and fast direct matching."""

from __future__ import annotations

import re
from typing import Any

from jarvis.commands.base import CommandPlugin, RiskLevel
from jarvis.config import JarvisConfig

_WAKE_PREFIX_RE = re.compile(
    r"^(?:(?:hey|ok|okay|hi|yo)\s+)?jarvis[\s,!.:;-]+", re.IGNORECASE
)
_POLITE_PREFIX_RE = re.compile(
    r"^(?:please|can you|could you|would you|will you|go ahead and|i want you to|just)[\s,]+",
    re.IGNORECASE,
)
_TRAILING_PUNCT_RE = re.compile(r"[.,!?;:]+$")
_TRAILING_PLEASE_RE = re.compile(r"\s+please$", re.IGNORECASE)
_MULTISPACE_RE = re.compile(r"\s+")


def normalize_utterance(text: str) -> str:
    """Lowercase, strip punctuation, wake phrases, and polite lead-ins."""
    cleaned = text.strip()
    while True:
        stripped = _WAKE_PREFIX_RE.sub("", cleaned, count=1)
        if stripped == cleaned:
            break
        cleaned = stripped.strip()
    cleaned = cleaned.lower()
    cleaned = _TRAILING_PUNCT_RE.sub("", cleaned).strip()
    while True:
        stripped = _POLITE_PREFIX_RE.sub("", cleaned, count=1)
        if stripped == cleaned:
            break
        cleaned = stripped.strip()
    cleaned = _TRAILING_PLEASE_RE.sub("", cleaned).strip()
    cleaned = _TRAILING_PUNCT_RE.sub("", cleaned).strip()
    cleaned = _MULTISPACE_RE.sub(" ", cleaned)
    return cleaned


class CommandRegistry:
    """Central registry of command plugins used by direct matching and Ollama."""

    def __init__(self) -> None:
        self._plugins: list[CommandPlugin] = []
        self._by_name: dict[str, CommandPlugin] = {}

    def register(self, plugin: CommandPlugin) -> None:
        name = plugin.spec.name
        if name in self._by_name:
            raise ValueError(f"Duplicate command plugin name: {name!r}")
        self._plugins.append(plugin)
        self._by_name[name] = plugin

    def get(self, name: str) -> CommandPlugin | None:
        return self._by_name.get(name)

    @property
    def plugins(self) -> list[CommandPlugin]:
        return list(self._plugins)

    def match_direct(self, text: str) -> tuple[CommandPlugin, dict[str, Any]] | None:
        """Match normalized user speech against registered plugin regexes (<10 ms)."""
        normalized = normalize_utterance(text)
        if not normalized:
            return None
        for plugin in self._plugins:
            for pattern in plugin.patterns:
                match = pattern.regex.match(normalized)
                if not match:
                    continue
                args = pattern.extractor(match)
                can_handle = getattr(plugin, "can_handle_direct", None)
                if callable(can_handle) and not can_handle(args):
                    continue
                return (plugin, args)
        return None

    def tool_catalog_for_llm(self) -> list[dict[str, Any]]:
        """Export non-disabled commands as compact structured specs for Ollama."""
        catalog: list[dict[str, Any]] = []
        for plugin in self._plugins:
            if plugin.spec.risk == RiskLevel.DISABLED:
                continue
            catalog.append(
                {
                    "name": plugin.spec.name,
                    "description": plugin.spec.description,
                    "parameters": plugin.spec.parameters,
                    "examples": plugin.spec.examples,
                }
            )
        return catalog


def create_default_registry(
    config: JarvisConfig,
    memory_store=None,
    learning_store=None,
    routine_store=None,
    demo_recorder=None,
    reminder_manager=None,
    ui_guard=None,
    ui_locator=None,
    mark_registry=None,
    ocr_engine=None,
    clipboard_history=None,
    dictation_state=None,
    mission_store=None,
    habit_store=None,
    lecture_recorder=None,
    screen_memory=None,
    guardian_watcher=None,
    focus_guard=None,
    phone_remote=None,
    mcp_bridge=None,
    stark_lab_plugin=None,
    on_click_visual=None,
    on_highlight_visual=None,
    on_clear_visual=None,
    on_show_explainer=None,
    takeover_monitor=None,
    google_client=None,
    browser_cdp=None,
    browser_playwright=None,
    browser_extension=None,
    vision_agent=None,
    key_pool=None,
) -> CommandRegistry:
    """Build the default Jarvis command registry from configuration."""
    from pathlib import Path

    from jarvis.commands.apps import (
        CloseAppPlugin,
        ListInstalledAppsPlugin,
        OpenAppPlugin,
    )
    from jarvis.commands.briefing import MorningBriefingPlugin
    from jarvis.commands.browser_tool import BrowserActionPlugin
    from jarvis.commands.clipboard_files import ClipboardAndFilesPlugin
    from jarvis.commands.dictation import DictationModePlugin, DictationState
    from jarvis.commands.explainer import VisualExplainerPlugin
    from jarvis.commands.file_organizer import FileOrganizerPlugin
    from jarvis.commands.focus import FocusModePlugin
    from jarvis.commands.google_ws import (
        CheckCalendarPlugin,
        CheckEmailPlugin,
        CreateCalendarEventPlugin,
        SendEmailPlugin,
    )
    from jarvis.commands.habits import HabitTrackerPlugin
    from jarvis.commands.laptop_controls import SystemControlsPlugin
    from jarvis.commands.learning import (
        ForgetLessonPlugin,
        LearnLessonPlugin,
        ListLearnedLessonsPlugin,
        WatchDemoPlugin,
    )
    from jarvis.commands.lectures import LectureNotesPlugin
    from jarvis.commands.maintenance import MaintenancePlugin
    from jarvis.commands.mcp_tool import MCPBridgePlugin
    from jarvis.commands.media import MediaControlPlugin, VolumePlugin
    from jarvis.commands.memory import (
        ListMemoriesPlugin,
        RememberNotePlugin,
        SearchMemoryPlugin,
    )
    from jarvis.commands.missions import MissionControlPlugin
    from jarvis.commands.ocr_tool import ScreenOCRPlugin
    from jarvis.commands.phone_remote import PhoneRemotePlugin
    from jarvis.commands.python_lab import PythonLabPlugin
    from jarvis.commands.reminders import ReminderControlPlugin
    from jarvis.commands.routines import RoutineControlPlugin
    from jarvis.commands.screen_memory import ScreenMemoryPlugin
    from jarvis.commands.screen_task import DoScreenTaskPlugin
    from jarvis.commands.spotify import SpotifyActionPlugin
    from jarvis.commands.stark_lab import StarkLabPlugin
    from jarvis.commands.study_doctor import StudyAndErrorDoctorPlugin
    from jarvis.commands.system import (
        BatteryPlugin,
        DateTimePlugin,
        LockScreenPlugin,
        PowerControlPlugin,
        ScreenshotPlugin,
    )
    from jarvis.commands.ui_control import (
        ClickMarkPlugin,
        ClickScreenPlugin,
        ClickUIElementPlugin,
        FindUIElementPlugin,
        HighlightScreenPlugin,
        PressKeyPlugin,
        RunUIStepsPlugin,
        ScrollScreenPlugin,
        TypeTextPlugin,
        UIAutomationGuard,
    )
    from jarvis.commands.watchers import GuardianWatcherPlugin
    from jarvis.commands.web import (
        GoogleSearchPlugin,
        OpenWebsitePlugin,
        YouTubePlayPlugin,
    )
    from jarvis.commands.web_intel import (
        LiveWebSearchPlugin,
        SummarizeActivePagePlugin,
    )
    from jarvis.commands.whatsapp import WhatsAppActionPlugin
    from jarvis.commands.windows_mgr import WindowControlPlugin
    from jarvis.integrations.browser_cdp import CDPBrowserClient
    from jarvis.integrations.google_workspace import GoogleWorkspaceClient
    from jarvis.integrations.mcp_bridge import MCPBridgeManager
    from jarvis.memory.demo_recorder import DemoRecorder
    from jarvis.memory.habits import HabitStore
    from jarvis.memory.learner import LearningStore
    from jarvis.memory.routines import RoutineStore
    from jarvis.memory.store import MemoryStore
    from jarvis.security.safety_gate import DisplayFrameFence, SafetyGate
    from jarvis.services.focus_guard import FocusGuardService
    from jarvis.services.lecture_recorder import LectureRecorder
    from jarvis.services.missions import MissionRunner, MissionStore
    from jarvis.services.phone_remote import PhoneRemoteServer
    from jarvis.services.reminders import ReminderManager
    from jarvis.services.screen_memory import ScreenMemoryService
    from jarvis.services.watchers import GuardianWatcherService
    from jarvis.vision.camera_hub import LookAtCameraPlugin
    from jarvis.vision.ocr import ScreenOCREngine
    from jarvis.vision.screen import LookAtScreenPlugin
    from jarvis.vision.som import MarkRegistry
    from jarvis.vision.ui_tree import UIElementLocator
    from jarvis.vision.vision_agent import VisionActionAgent

    mem_root = Path(config.memory.dir)
    store = memory_store or MemoryStore(
        mem_root,
        config.memory.profile_file,
        vault_dir=config.memory.vault_dir,
    )
    learner = learning_store or LearningStore(mem_root)
    routines = routine_store or RoutineStore(mem_root)
    recorder = demo_recorder or DemoRecorder()
    reminders = reminder_manager or ReminderManager(mem_root / "reminders.json")
    guard = ui_guard or UIAutomationGuard(
        enabled=config.safety.allow_ui_automation,
        guide_mode=config.safety.guide_mode,
    )
    safety_gate = SafetyGate(enabled=config.safety.safety_gate_enabled)
    frame_fence = DisplayFrameFence()
    locator = ui_locator or UIElementLocator(
        use_out_of_process=config.safety.use_out_of_process_uia
    )
    marks = mark_registry or MarkRegistry()
    ocr = ocr_engine or ScreenOCREngine()
    dict_state = dictation_state or DictationState()
    m_store = mission_store or MissionStore(mem_root)
    h_store = habit_store or HabitStore(mem_root)
    lec_rec = lecture_recorder or LectureRecorder(mem_root / "lectures")
    scr_mem = screen_memory or ScreenMemoryService(
        mem_root,
        enabled=config.screen_memory.enabled,
        interval_seconds=config.screen_memory.interval_seconds,
        retention_days=config.screen_memory.retention_days,
        save_thumbnails=config.screen_memory.save_thumbnails,
        ocr_engine=ocr,
    )
    watcher_svc = guardian_watcher or GuardianWatcherService(mem_root / "watchers.json")
    focus_svc = focus_guard or FocusGuardService()
    mcp_mgr = mcp_bridge or MCPBridgeManager(Path("mcp_servers.json"))
    remote_srv = phone_remote or PhoneRemoteServer(
        lambda _text: {"reply": "Remote server not attached to router."},
        host=config.phone_remote.host,
        port=config.phone_remote.port,
        pin=config.phone_remote.pin,
    )
    gclient = google_client or GoogleWorkspaceClient(
        Path(config.google.credentials_path), Path(config.google.token_path)
    )
    cdp_client = browser_cdp or CDPBrowserClient(
        port=config.gemini_live.cdp_port,
        profile_dir=mem_root / "browser_profile",
    )
    pw_client = browser_playwright

    registry = CommandRegistry()
    # Order ensures specific web/whatsapp/spotify/routine/briefing/memory queries match before generic open/play commands.
    registry.register(WhatsAppActionPlugin(guard, locator, on_click_visual=on_click_visual))
    registry.register(
        SpotifyActionPlugin(
            guard,
            ocr_engine=ocr,
            locator=locator,
            on_click_visual=on_click_visual,
        )
    )
    registry.register(
        BrowserActionPlugin(
            cdp_client,
            guard=guard,
            ocr_engine=ocr,
            playwright_client=pw_client,
            extension_bridge=browser_extension,
            on_click_visual=on_click_visual,
        )
    )
    registry.register(YouTubePlayPlugin())
    registry.register(LiveWebSearchPlugin())
    registry.register(SummarizeActivePagePlugin())
    registry.register(GoogleSearchPlugin())
    registry.register(RoutineControlPlugin(routines, lambda: registry))
    registry.register(MorningBriefingPlugin(reminder_manager=reminders, google_client=gclient))
    registry.register(ReminderControlPlugin(reminders))
    registry.register(WindowControlPlugin())
    registry.register(ClipboardAndFilesPlugin(clipboard_history=clipboard_history))
    registry.register(
        FileOrganizerPlugin(undo_path=mem_root / "file_organizer_undo.json")
    )
    registry.register(DictationModePlugin(guard, state=dict_state))
    registry.register(PythonLabPlugin(output_dir=mem_root / "lab_outputs"))
    registry.register(
        ScreenOCRPlugin(
            ocr,
            guard=guard,
            on_click_visual=on_click_visual,
            on_highlight_visual=on_highlight_visual,
        )
    )
    m_runner = MissionRunner(m_store, lambda: registry, ui_guard=guard)
    registry.register(MissionControlPlugin(m_store, m_runner))
    registry.register(
        StudyAndErrorDoctorPlugin(
            ocr,
            flashcards_path=mem_root / "study" / "flashcards.json",
        )
    )
    registry.register(HabitTrackerPlugin(h_store))
    registry.register(LectureNotesPlugin(lec_rec))
    registry.register(ScreenMemoryPlugin(scr_mem))
    registry.register(GuardianWatcherPlugin(watcher_svc))
    registry.register(FocusModePlugin(focus_svc))
    registry.register(PhoneRemotePlugin(remote_srv))
    registry.register(MCPBridgePlugin(mcp_mgr))
    registry.register(MaintenancePlugin(memory_dir=mem_root))
    registry.register(stark_lab_plugin or StarkLabPlugin(custom_personas_path=mem_root / "personas.json"))
    registry.register(VisualExplainerPlugin(on_show_explainer=on_show_explainer))
    registry.register(SystemControlsPlugin())
    open_app_plugin = OpenAppPlugin(config.apps)
    registry.register(open_app_plugin)
    registry.register(ListInstalledAppsPlugin(open_app_plugin))
    registry.register(
        OpenWebsitePlugin(
            browser_extension=browser_extension,
            browser_cdp=cdp_client,
        )
    )
    registry.register(
        CloseAppPlugin(config.apps, require_confirm=config.safety.confirm_close_app)
    )
    registry.register(VolumePlugin())
    registry.register(MediaControlPlugin())
    registry.register(DateTimePlugin())
    registry.register(BatteryPlugin())
    registry.register(ScreenshotPlugin())
    registry.register(LookAtScreenPlugin())
    registry.register(LookAtCameraPlugin())
    registry.register(FindUIElementPlugin(locator))
    registry.register(
        HighlightScreenPlugin(
            mark_registry=marks,
            locator=locator,
            on_highlight_visual=on_highlight_visual,
            on_clear_visual=on_clear_visual,
        )
    )
    registry.register(
        ClickMarkPlugin(
            guard,
            marks,
            on_click_visual=on_click_visual,
            on_highlight_visual=on_highlight_visual,
            ocr_engine=ocr,
            browser_cdp=cdp_client,
            locator=locator,
            safety_gate=safety_gate,
        )
    )
    registry.register(
        ClickUIElementPlugin(
            guard,
            locator,
            on_click_visual=on_click_visual,
            on_highlight_visual=on_highlight_visual,
            safety_gate=safety_gate,
        )
    )
    registry.register(
        ClickScreenPlugin(
            guard,
            on_click_visual=on_click_visual,
            on_highlight_visual=on_highlight_visual,
            safety_gate=safety_gate,
        )
    )
    registry.register(TypeTextPlugin(guard, safety_gate=safety_gate))
    registry.register(ScrollScreenPlugin(guard, verify_scroll=True, safety_gate=safety_gate))
    registry.register(PressKeyPlugin(guard, safety_gate=safety_gate))
    registry.register(
        RunUIStepsPlugin(
            guard,
            lambda: registry,
            takeover_monitor=takeover_monitor,
        )
    )
    v_agent = vision_agent or VisionActionAgent(
        lambda: registry,
        guard,
        marks,
        ocr_engine=ocr,
        browser_cdp=cdp_client,
        takeover_monitor=takeover_monitor,
        key_pool=key_pool,
        model=config.gemini_live.vision_model,
        thinking_budget=config.gemini_live.vision_thinking_budget,
        ollama_base_url=config.ollama.base_url,
        local_thinking_model=config.ollama.deep_model,
        local_fast_model=config.ollama.model,
        local_thinking_fallback=config.gemini_live.local_thinking_fallback,
        vision_provider=config.gemini_live.vision_provider,
        openrouter_base_url=config.gemini_live.openrouter_base_url,
        openrouter_model=config.gemini_live.openrouter_model,
        openrouter_api_key_env=config.gemini_live.openrouter_api_key_env,
        stream_dsl=config.gemini_live.stream_dsl,
        safety_gate=safety_gate,
        frame_fence=frame_fence,
    )
    registry.register(DoScreenTaskPlugin(v_agent))
    registry.register(WatchDemoPlugin(recorder, learner))
    registry.register(LearnLessonPlugin(learner))
    registry.register(ListLearnedLessonsPlugin(learner))
    registry.register(ForgetLessonPlugin(learner))
    registry.register(RememberNotePlugin(store))
    registry.register(SearchMemoryPlugin(store))
    registry.register(ListMemoriesPlugin(store))
    registry.register(CheckEmailPlugin(gclient))
    registry.register(SendEmailPlugin(gclient))
    registry.register(CheckCalendarPlugin(gclient))
    registry.register(CreateCalendarEventPlugin(gclient))
    registry.register(LockScreenPlugin())
    registry.register(
        PowerControlPlugin(allow_power_commands=config.safety.allow_power_commands)
    )
    return registry
