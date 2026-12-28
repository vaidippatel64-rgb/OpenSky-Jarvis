"""Application bootstrap and dual-mode dependency wiring for Jarvis / Ultron."""

from __future__ import annotations

import logging
import os
import sys
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path

from PySide6.QtCore import QMetaObject, QObject, Qt, QThread, Signal
from PySide6.QtWidgets import QApplication

from jarvis.audio.chimes import ChimePlayer
from jarvis.audio.mic import MicStream, list_input_devices
from jarvis.audio.stream_player import StreamingAudioPlayer
from jarvis.audio.stt import HybridTranscriber, SpeechRecorder
from jarvis.audio.tts import TTSPlayer
from jarvis.audio.voice_id import VoiceIdentifier
from jarvis.audio.wakeword import WakeWordDetector
from jarvis.brain.ollama_client import OllamaClient
from jarvis.brain.router import HybridCommandRouter
from jarvis.commands.dictation import DictationState
from jarvis.commands.registry import create_default_registry
from jarvis.commands.stark_lab import StarkLabPlugin
from jarvis.commands.ui_control import UIAutomationGuard
from jarvis.config import (
    load_config,
    load_dotenv_if_present,
    resolve_engine_mode,
    save_mic_device,
    save_orb_position,
    save_persona,
    save_voice_id_enabled,
)
from jarvis.controller import JarvisController
from jarvis.integrations.browser_cdp import CDPBrowserClient
from jarvis.integrations.browser_extension import BrowserExtensionBridge
from jarvis.integrations.browser_playwright import PlaywrightBrowserClient
from jarvis.integrations.google_workspace import GoogleWorkspaceClient
from jarvis.integrations.mcp_bridge import MCPBridgeManager
from jarvis.live.gemini_live import GeminiLiveSessionRunner
from jarvis.live.quota import GeminiKeyPool
from jarvis.memory.demo_recorder import DemoRecorder
from jarvis.memory.habits import HabitStore
from jarvis.memory.learner import LearningStore
from jarvis.memory.routines import RoutineStore
from jarvis.memory.store import MemoryStore
from jarvis.personas import build_language_instruction, get_persona
from jarvis.services.autostart import is_autostart_enabled, set_autostart_enabled
from jarvis.services.clipboard_history import ClipboardHistoryService
from jarvis.services.face_shield import FaceShieldService
from jarvis.services.file_drop import extract_dropped_file_context
from jarvis.services.focus_guard import FocusGuardService
from jarvis.services.hand_gestures import HandGestureService
from jarvis.services.lecture_recorder import LectureRecorder
from jarvis.services.missions import MissionStore
from jarvis.services.phone_remote import PhoneRemoteServer
from jarvis.services.reminders import Reminder, ReminderManager
from jarvis.services.screen_memory import ScreenMemoryService
from jarvis.services.takeover import HumanTakeoverMonitor
from jarvis.services.telemetry import find_low_disk_drives
from jarvis.services.watchers import GuardianWatcherService
from jarvis.state_machine import AssistantStateMachine
from jarvis.vision.camera_hub import CameraHub
from jarvis.vision.ocr import ScreenOCREngine
from jarvis.vision.som import MarkRegistry
from jarvis.vision.ui_tree import get_foreground_window_info
from jarvis.ui.click_ripple import ClickRippleOverlay
from jarvis.ui.explainer import VisualExplainerWidget
from jarvis.ui.ghost_cursor import JarvisCursorOverlay
from jarvis.ui.hotkey import WindowsHotkeyFilter
from jarvis.ui.hud import HolographicHUDWidget
from jarvis.ui.orb import JarvisOrbWidget
from jarvis.ui.setup_wizard import SetupWizardDialog, needs_first_run_setup
from jarvis.ui.spotlight import SpotlightOverlay
from jarvis.ui.tray import JarvisTray
from jarvis.ui.voice_enroll_dialog import VoiceEnrollDialog


def _configure_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "jarvis.log"
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()

    file_handler = RotatingFileHandler(
        log_file, maxBytes=2_000_000, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(fmt)
    root.addHandler(file_handler)

    if sys.stdout is not None:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(fmt)
        root.addHandler(console_handler)

    # Silence noisy third-party phonemizer word-count warnings.
    logging.getLogger("phonemizer").setLevel(logging.ERROR)


def _open_memory_folder(memory_dir: Path) -> None:
    memory_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(os, "startfile"):
        os.startfile(str(memory_dir))  # type: ignore[attr-defined]


def _acquire_single_instance_mutex(
    name: str = "Local\\JarvisDesktopAssistant_SingleInstance",
) -> int | None:
    """Acquire a Windows named mutex to prevent duplicate Jarvis instances."""
    if sys.platform != "win32":
        return 0
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = ctypes.c_bool

    handle = kernel32.CreateMutexW(None, False, name)
    if not handle:
        return None
    if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
        kernel32.CloseHandle(handle)
        return None
    return int(handle)


def _release_single_instance_mutex(handle: int | None) -> None:
    if sys.platform != "win32" or not handle:
        return
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = ctypes.c_bool
    kernel32.CloseHandle(ctypes.c_void_p(handle))


def run_app(config_path: str | Path = "config.yaml") -> int:
    cfg_path = Path(config_path)
    _configure_logging(Path("logs"))
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    logger = logging.getLogger(__name__)

    instance_mutex = _acquire_single_instance_mutex()
    if sys.platform == "win32" and instance_mutex is None:
        logger.info("Another Jarvis instance is already running; exiting duplicate.")
        return 0

    load_dotenv_if_present(".env")
    config = load_config(cfg_path)
    persona = get_persona(config.ui.persona)
    key_pool = GeminiKeyPool.from_env()
    api_key = key_pool.active_key
    active_mode = resolve_engine_mode(config)
    logger.info(
        "Starting %s v0.4.0 (mode=%s, live_keys=%d, LLM=%s, TTS=%s/%s).",
        persona.display_name,
        active_mode,
        key_pool.key_count,
        config.ollama.model,
        config.tts.engine,
        persona.kokoro_voice,
    )

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)

    if needs_first_run_setup(Path(".env"), cfg_path) and os.environ.get("JARVIS_SKIP_SETUP") != "1":
        wizard = SetupWizardDialog(
            env_path=Path(".env"),
            config_path=cfg_path,
            devices_fn=list_input_devices,
        )
        if wizard.exec():
            load_dotenv_if_present(".env")
            config = load_config(cfg_path)
            persona = get_persona(config.ui.persona)
            key_pool = GeminiKeyPool.from_env()
            api_key = key_pool.active_key
            active_mode = resolve_engine_mode(config)

    app.setApplicationName(persona.display_name)

    memory_store = MemoryStore(
        Path(config.memory.dir),
        config.memory.profile_file,
        vault_dir=config.memory.vault_dir,
    )
    memory_store.ensure_initialized()
    learning_store = LearningStore(Path(config.memory.dir))
    learning_store.ensure_initialized()
    routine_store = RoutineStore(Path(config.memory.dir))
    routine_store.ensure_initialized()
    demo_recorder = DemoRecorder()
    controller_holder: list[JarvisController] = []

    def _on_reminder_fire(reminder: Reminder) -> None:
        if controller_holder:
            controller_holder[0].announce_proactive(f"Reminder, sir: {reminder.label}.")

    reminder_manager = ReminderManager(
        Path(config.memory.dir) / "reminders.json",
        on_fire=_on_reminder_fire,
    )
    google_client = GoogleWorkspaceClient(
        Path(config.google.credentials_path), Path(config.google.token_path)
    )
    browser_cdp = CDPBrowserClient(
        port=config.gemini_live.cdp_port,
        profile_dir=Path(config.memory.dir) / "browser_profile",
    )
    browser_playwright = PlaywrightBrowserClient(
        profile_dir=Path(config.memory.dir) / "playwright_profile",
    )
    browser_extension = BrowserExtensionBridge(host="127.0.0.1", port=8766)
    voice_id = VoiceIdentifier(config.voice_id)

    state_machine = AssistantStateMachine()
    ui_guard = UIAutomationGuard(
        enabled=config.safety.allow_ui_automation,
        guide_mode=config.safety.guide_mode,
    )
    mark_registry = MarkRegistry()
    ocr_engine = ScreenOCREngine()
    clipboard_history = ClipboardHistoryService(
        Path(config.memory.dir) / "clipboard_history.json"
    )
    dictation_state = DictationState()
    mem_dir = Path(config.memory.dir)
    mission_store = MissionStore(mem_dir)
    habit_store = HabitStore(mem_dir)
    lecture_recorder = LectureRecorder(mem_dir / "lectures")
    screen_memory = ScreenMemoryService(
        mem_dir,
        enabled=config.screen_memory.enabled,
        interval_seconds=config.screen_memory.interval_seconds,
        retention_days=config.screen_memory.retention_days,
        save_thumbnails=config.screen_memory.save_thumbnails,
        ocr_engine=ocr_engine,
    )
    guardian_watcher = GuardianWatcherService(
        mem_dir / "watchers.json",
        on_trigger=lambda rule, detail: (
            controller_holder[0].announce_proactive(f"Guardian alert: {detail}")
            if controller_holder
            else None
        ),
        ocr_text_fn=lambda: ocr_engine.recognize_screen().text,
    )
    focus_guard = FocusGuardService(
        on_nudge=lambda msg: (
            controller_holder[0].announce_proactive(msg)
            if controller_holder
            else None
        ),
        on_complete=lambda mins: (
            controller_holder[0].announce_proactive(
                f"Focus session complete, sir! Great {mins}-minute lock-in."
            )
            if controller_holder
            else None
        ),
    )
    mcp_bridge = MCPBridgeManager(Path("mcp_servers.json"))
    router_holder: list[HybridCommandRouter] = []

    def _handle_remote_cmd(text: str) -> dict:
        if not router_holder:
            return {"reply": "Router initializing, try again."}
        out = router_holder[0].route(text)
        return {
            "reply": out.spoken_response,
            "command": out.executed_command,
            "needs_confirmation": out.request_confirmation is not None,
        }

    phone_remote = PhoneRemoteServer(
        _handle_remote_cmd,
        host=config.phone_remote.host,
        port=config.phone_remote.port,
        pin=config.phone_remote.pin,
        status_fn=lambda: {
            "online": True,
            "mode": controller_holder[0].active_mode if controller_holder else "init",
            "persona": controller_holder[0]._persona.display_name if controller_holder else persona.display_name,
        },
    )
    click_ripple_callback_holder: list = []
    spotlight_callback_holder: list = []
    clear_spotlight_callback_holder: list = []
    explainer_callback_holder: list = []
    hud_holder: list[HolographicHUDWidget] = []
    apply_persona_holder: list = []
    chimes = ChimePlayer(
        enabled=config.ui.chimes_enabled,
        sound_pack=config.stark_lab.sound_pack,
        persona=persona.key,
    )
    camera_hub = CameraHub()

    def _on_hand_gesture(gesture: str) -> None:
        if not controller_holder:
            return
        if gesture == "open_palm":
            controller_holder[0].handle_orb_or_hotkey()
        elif gesture == "peace":
            controller_holder[0].toggle_mute()
        elif gesture == "thumbs_up":
            vol = registry.get("volume_control")
            if vol is not None:
                vol.execute({"direction": "up"})
        elif gesture == "thumbs_down":
            vol = registry.get("volume_control")
            if vol is not None:
                vol.execute({"direction": "down"})
        elif gesture == "pinch":
            med = registry.get("media_control")
            if med is not None:
                med.execute({"action": "play_pause"})

    hand_gestures = HandGestureService(camera_hub, on_gesture=_on_hand_gesture)
    face_shield = FaceShieldService(
        camera_hub,
        away_pause_seconds=config.stark_lab.away_pause_seconds,
        auto_lock_on_snooper=config.stark_lab.auto_lock_on_snooper,
        on_snooper=lambda cnt: (
            (chimes.play_alert(), controller_holder[0].announce_proactive(f"Privacy alert, sir: {cnt} faces detected behind you."))
            if controller_holder
            else None
        ),
        on_away=lambda: (
            controller_holder[0].pause_for_enrollment() if controller_holder else None
        ),
        on_return=lambda: (
            controller_holder[0].resume_after_enrollment() if controller_holder else None
        ),
    )

    def _toggle_hud() -> bool:
        if not hud_holder:
            return False
        hud_widget = hud_holder[0]
        if QThread.currentThread() is app.thread():
            vis = hud_widget.toggle_visibility()
            if vis:
                chimes.play_hud_open()
            return vis
        target_vis = not hud_widget.isVisible()
        method_name = "show" if target_vis else "hide"
        QMetaObject.invokeMethod(hud_widget, method_name, Qt.ConnectionType.QueuedConnection)
        if target_vis:
            chimes.play_hud_open()
        return target_vis

    overdrive_holder: list = []

    stark_lab_plugin = StarkLabPlugin(
        hand_gestures=hand_gestures,
        face_shield=face_shield,
        toggle_hud_fn=_toggle_hud,
        switch_persona_fn=lambda k: controller_holder[0].set_persona(k) if controller_holder else k,
        set_language_fn=lambda m: controller_holder[0].set_language_mode(m) if controller_holder else m,
        set_sound_pack_fn=lambda p: controller_holder[0].set_sound_pack(p) if controller_holder else p,
        set_overdrive_fn=lambda en: overdrive_holder[0](en) if overdrive_holder else bool(en),
        custom_personas_path=mem_dir / "personas.json",
    )

    def _on_click_visual(x_norm: float, y_norm: float, label: str = "") -> None:
        if click_ripple_callback_holder:
            click_ripple_callback_holder[0](x_norm, y_norm, label)

    def _on_highlight_visual(
        left: float,
        top: float,
        right: float,
        bottom: float,
        shape: str = "box",
        label: str = "",
    ) -> None:
        if spotlight_callback_holder:
            spotlight_callback_holder[0](left, top, right, bottom, shape, label)

    def _on_clear_visual() -> None:
        if clear_spotlight_callback_holder:
            clear_spotlight_callback_holder[0]()

    def _on_show_explainer(payload: dict) -> None:
        if explainer_callback_holder:
            explainer_callback_holder[0](payload)

    takeover_monitor = HumanTakeoverMonitor(
        ui_guard,
        on_takeover=lambda reason: (
            controller_holder[0].handle_human_takeover(reason)
            if controller_holder
            else None
        ),
        mouse_override_enabled=config.safety.mouse_override_abort,
        use_low_level_hooks=config.safety.low_level_hooks,
    )

    registry = create_default_registry(
        config,
        memory_store=memory_store,
        learning_store=learning_store,
        routine_store=routine_store,
        demo_recorder=demo_recorder,
        reminder_manager=reminder_manager,
        ui_guard=ui_guard,
        mark_registry=mark_registry,
        ocr_engine=ocr_engine,
        clipboard_history=clipboard_history,
        dictation_state=dictation_state,
        mission_store=mission_store,
        habit_store=habit_store,
        lecture_recorder=lecture_recorder,
        screen_memory=screen_memory,
        guardian_watcher=guardian_watcher,
        focus_guard=focus_guard,
        phone_remote=phone_remote,
        mcp_bridge=mcp_bridge,
        stark_lab_plugin=stark_lab_plugin,
        on_click_visual=_on_click_visual,
        on_highlight_visual=_on_highlight_visual,
        on_clear_visual=_on_clear_visual,
        on_show_explainer=_on_show_explainer,
        takeover_monitor=takeover_monitor,
        google_client=google_client,
        browser_cdp=browser_cdp,
        browser_playwright=browser_playwright,
        browser_extension=browser_extension,
        key_pool=key_pool,
    )
    ollama = OllamaClient(
        config.ollama,
        system_prompt=persona.local_system_prompt,
        learned_context_fn=learning_store.format_for_prompt,
        active_app_fn=get_foreground_window_info,
        language_instruction_fn=lambda: build_language_instruction(config.ui.language_mode),
    )
    router = HybridCommandRouter(
        registry,
        ollama,
        config,
        dictation_state=dictation_state,
    )
    router_holder.append(router)

    mic = MicStream(sample_rate=16000, block_size=1280, device=config.mic.device)
    wakeword: WakeWordDetector | None = None
    try:
        wakeword = WakeWordDetector(config.wakeword)
    except Exception as exc:
        logger.warning(
            "Wake-word engine unavailable (%s). Click the orb or press %s to talk.",
            exc,
            config.ui.hotkey,
        )

    recorder = SpeechRecorder(config.stt)
    transcriber = HybridTranscriber(config.stt)
    tts = TTSPlayer(config.tts)
    tts.set_voice(persona.kokoro_voice, persona.kokoro_lang)

    live_runner: GeminiLiveSessionRunner | None = None
    stream_player: StreamingAudioPlayer | None = None
    if api_key:
        stream_player = StreamingAudioPlayer(sample_rate=24000)
        live_runner = GeminiLiveSessionRunner(
            config=config.gemini_live,
            registry=registry,
            api_key=api_key,
            memory_store=memory_store,
            learning_store=learning_store,
            mark_registry=mark_registry,
            ocr_engine=ocr_engine,
            ui_guard=ui_guard,
            camera_capture_fn=camera_hub.capture_snapshot_jpeg,
            key_pool=key_pool,
            persona=persona.key,
            language_mode=config.ui.language_mode,
        )

    controller = JarvisController(
        config=config,
        state_machine=state_machine,
        mic=mic,
        wakeword=wakeword,
        recorder=recorder,
        transcriber=transcriber,
        router=router,
        tts=tts,
        chimes=chimes,
        live_runner=live_runner,
        stream_player=stream_player,
        ui_guard=ui_guard,
        voice_id=voice_id,
        ollama=ollama,
        screen_memory=screen_memory,
        active_mode=active_mode,
        persona=persona.key,
    )

    if stream_player is not None:
        stream_player._on_level = controller.audio_level_changed.emit
    controller_holder.append(controller)
    click_ripple_callback_holder.append(
        lambda x, y, label="": (
            controller.click_ripple_requested.emit(x, y),
            controller.ghost_cursor_requested.emit(x, y, label),
        )
    )
    spotlight_callback_holder.append(controller.annotation_requested.emit)
    explainer_callback_holder.append(controller.explainer_requested.emit)

    click_ripple = ClickRippleOverlay(persona=persona.key)
    spotlight = SpotlightOverlay(persona=persona.key)
    explainer_widget = VisualExplainerWidget(persona=persona.key)
    hud = HolographicHUDWidget(
        persona=persona.key,
        status_provider=lambda: {
            "mode": controller.active_mode,
            "language": config.ui.language_mode,
            "vision_provider": config.gemini_live.vision_provider,
            "mcp_servers": len(mcp_bridge.list_servers()),
            "cdp": browser_cdp.is_connected(),
            "ext": browser_extension.is_connected(),
            "skills": len(memory_store.list_skills()) if hasattr(memory_store, "list_skills") else 0,
            "dry_run": ui_guard.dry_run,
            "gestures": hand_gestures.enabled,
            "face_shield": face_shield.enabled,
            "focus": focus_guard.status()["active"],
            "screen_memory": screen_memory.enabled,
        },
    )
    hud_holder.append(hud)

    class _HudLogBridge(QObject):
        entry = Signal(str, str)

    hud_log_bridge = _HudLogBridge()
    hud_log_bridge.entry.connect(hud.append_log)

    def _on_hud_command(text: str) -> None:
        hud_log_bridge.entry.emit("You", text)

        def _worker() -> None:
            try:
                out = router.route(text)
                reply = out.spoken_response or ("Done." if out.executed_command else "No response.")
                hud_log_bridge.entry.emit(controller._persona.display_name, reply)
            except Exception as exc:
                logger.warning("HUD command failed: %s", exc)
                hud_log_bridge.entry.emit("Error", str(exc))

        threading.Thread(target=_worker, daemon=True, name="jarvis-hud-cmd").start()

    def _on_hud_file_drop(file_path: str) -> None:
        def _worker() -> None:
            info = extract_dropped_file_context(file_path)
            if not info.get("ok"):
                hud_log_bridge.entry.emit("File", str(info.get("error") or "Could not read dropped file."))
                return
            header = str(info.get("summary_header") or info.get("name") or file_path)
            preview = " ".join(str(info.get("content") or "").splitlines())[:180]
            hud_log_bridge.entry.emit("File", f"{header}" + (f" — {preview}" if preview else ""))

        threading.Thread(target=_worker, daemon=True, name="jarvis-hud-file").start()

    hud.command_submitted.connect(_on_hud_command)
    hud.file_dropped.connect(_on_hud_file_drop)
    hud.wake_requested.connect(controller.handle_orb_or_hotkey)
    hud.toggle_focus_requested.connect(
        lambda: focus_guard.stop_session() if focus_guard.status()["active"] else focus_guard.start_session(25)
    )
    orb = JarvisOrbWidget(
        orb_size=config.ui.orb_size,
        initial_position=config.ui.position,
        persona=persona.key,
    )
    ghost_cursor = JarvisCursorOverlay(
        persona=persona.key,
        home_pos_provider=lambda: (
            float(orb.x() - 54),
            float(orb.y() + 18),
        ),
    )
    class _ClearOverlayBridge(QObject):
        requested = Signal()

    clear_overlay_bridge = _ClearOverlayBridge()
    clear_overlay_bridge.requested.connect(spotlight.clear_annotations)
    clear_spotlight_callback_holder.append(clear_overlay_bridge.requested.emit)

    tray = JarvisTray(
        hotkey_label=config.ui.hotkey,
        has_gemini_key=bool(api_key),
        screen_share_enabled=config.gemini_live.screen_share_enabled,
        ui_automation_enabled=config.safety.allow_ui_automation,
        dry_run_enabled=ui_guard.dry_run,
        guide_mode_enabled=ui_guard.guide_mode,
        rapid_mode_enabled=config.gemini_live.rapid_mode,
        slim_toolset_enabled=config.gemini_live.slim_toolset,
        screen_memory_enabled=screen_memory.enabled,
        persona=persona.key,
        language_mode=config.ui.language_mode,
        voice_id_enabled=voice_id.enabled,
        voice_id_enrolled=voice_id.is_enrolled,
        autostart_enabled=is_autostart_enabled(),
    )
    ghost_cursor.set_dry_run(ui_guard.dry_run)

    def _set_dry_run(enabled: bool) -> None:
        active = controller.set_dry_run(enabled)
        tray.set_dry_run(active)
        ghost_cursor.set_dry_run(active)

    hud.toggle_dry_run_requested.connect(lambda: _set_dry_run(not ui_guard.dry_run))

    def _set_overdrive(enabled: bool) -> bool:
        active = bool(enabled)
        orb.set_overdrive(active)
        hud.set_overdrive(active)
        explainer_widget.set_overdrive(active)
        if active:
            chimes.play_hud_open()
        return active

    overdrive_holder.append(_set_overdrive)

    def _on_vision_provider_changed(provider: str) -> None:
        clean = (provider or "auto").strip().lower()
        config.gemini_live.vision_provider = clean
        do_task = registry.get("do_screen_task")
        agent = getattr(do_task, "_agent", None) if do_task is not None else None
        if agent is not None and hasattr(agent, "_vision_provider"):
            agent._vision_provider = clean

    hud._mouse_abort_chk.setChecked(takeover_monitor.mouse_override_enabled)
    idx_brain = hud._brain_combo.findText(config.gemini_live.vision_provider)
    if idx_brain >= 0:
        hud._brain_combo.setCurrentIndex(idx_brain)
    idx_sound = hud._sound_combo.findText(config.stark_lab.sound_pack)
    if idx_sound >= 0:
        hud._sound_combo.setCurrentIndex(idx_sound)
    hud.toggle_overdrive_requested.connect(_set_overdrive)
    hud.toggle_mouse_override_requested.connect(takeover_monitor.set_mouse_override_enabled)
    hud.vision_provider_changed.connect(_on_vision_provider_changed)
    hud.sound_pack_changed.connect(controller.set_sound_pack)

    def _check_low_disk_async() -> None:
        try:
            low = find_low_disk_drives(20.0)
            if low:
                summary = ", ".join(
                    f"{d['mount']} ({d['free_gb']} GB free)" for d in low
                )
                msg = f"Low disk space warning: {summary}."
                logger.warning(msg)
                hud_log_bridge.entry.emit("System", msg)
        except Exception as exc:
            logger.debug("Startup disk check skipped: %s", exc)

    threading.Thread(target=_check_low_disk_async, daemon=True, name="jarvis-disk-check").start()

    def _apply_persona_ui(active_key: str) -> None:
        orb.set_persona(active_key)
        click_ripple.set_persona(active_key)
        ghost_cursor.set_persona(active_key)
        spotlight.set_persona(active_key)
        explainer_widget.set_persona(active_key)
        hud.set_persona(active_key)
        tray.set_persona(active_key)
        save_persona(cfg_path, active_key)

    def _apply_persona(persona_key: str) -> str:
        return controller.set_persona(persona_key)

    apply_persona_holder.append(_apply_persona)

    def _on_voice_id_toggle(enabled: bool) -> None:
        controller.set_voice_id_enabled(enabled)
        save_voice_id_enabled(cfg_path, enabled)
        tray.set_voice_id_status(voice_id.enabled, voice_id.is_enrolled)

    def _open_enroll_dialog() -> None:
        accent_rgb = get_persona(controller._persona.key).primary_rgb
        accent_hex = f"#{accent_rgb[0]:02x}{accent_rgb[1]:02x}{accent_rgb[2]:02x}"
        dialog = VoiceEnrollDialog(
            voice_id=voice_id,
            mic=mic,
            recorder=recorder,
            accent_hex=accent_hex,
            on_start_pause=controller.pause_for_enrollment,
            on_finish_resume=controller.resume_after_enrollment,
        )
        dialog.enrollment_completed.connect(
            lambda _sim: tray.set_voice_id_status(voice_id.enabled, voice_id.is_enrolled)
        )
        dialog.exec()

    # Wire state & audio reactivity
    controller.state_changed.connect(orb.set_snapshot)
    controller.state_changed.connect(tray.set_snapshot)
    controller.state_changed.connect(ghost_cursor.set_snapshot)
    controller.audio_level_changed.connect(orb.set_audio_level)
    controller.audio_level_changed.connect(hud.set_audio_level)
    controller.mode_changed.connect(tray.set_mode)
    controller.persona_changed.connect(_apply_persona_ui)
    controller.click_ripple_requested.connect(click_ripple.show_at_normalized)
    controller.ghost_cursor_requested.connect(ghost_cursor.move_and_click_normalized)
    controller.spotlight_requested.connect(spotlight.show_box_normalized)
    controller.annotation_requested.connect(
        lambda l, t, r, b, sh, lbl: spotlight.show_annotation_normalized(l, t, r, b, shape=sh, label=lbl)
    )
    controller.explainer_requested.connect(
        lambda payload: explainer_widget.show_topic(
            str(payload.get("title") or "Visual Briefing"),
            str(payload.get("summary") or ""),
            list(payload.get("facts") or []),
            source=str(payload.get("source") or ""),
            image_bytes=payload.get("image_bytes"),
        )
    )

    # Wire orb actions
    orb.orb_clicked.connect(controller.handle_orb_or_hotkey)
    orb.pause_requested.connect(controller.toggle_pause)
    orb.mute_requested.connect(controller.toggle_mute)
    orb.persona_toggle_requested.connect(_apply_persona)
    orb.position_changed.connect(lambda x, y: save_orb_position(cfg_path, x, y))
    orb.reset_position_requested.connect(
        lambda: (orb.apply_clamped_position(None), save_orb_position(cfg_path, orb.x(), orb.y()))
    )
    orb.quit_requested.connect(app.quit)

    # Wire tray actions
    tray.wake_requested.connect(controller.handle_orb_or_hotkey)
    tray.pause_requested.connect(controller.toggle_pause)
    tray.mute_requested.connect(controller.toggle_mute)
    tray.persona_selected.connect(_apply_persona)
    tray.mode_selected.connect(controller.set_mode)
    tray.voice_id_toggled.connect(_on_voice_id_toggle)
    tray.enroll_voice_requested.connect(_open_enroll_dialog)
    tray.screen_share_toggled.connect(controller.set_screen_share)
    tray.ui_automation_toggled.connect(controller.set_ui_automation)
    def _set_guide_mode(enabled: bool) -> None:
        active = ui_guard.set_guide_mode(enabled)
        tray.set_guide_mode(active)

    def _open_setup_wizard() -> None:
        dlg = SetupWizardDialog(
            env_path=Path(".env"),
            config_path=cfg_path,
            devices_fn=list_input_devices,
        )
        if dlg.exec() and dlg.saved_summary:
            load_dotenv_if_present(".env")
            _set_guide_mode(bool(dlg.saved_summary.get("guide_mode", False)))
            takeover_monitor.set_mouse_override_enabled(
                bool(dlg.saved_summary.get("mouse_override_abort", False))
            )
            chosen_persona = str(dlg.saved_summary.get("persona") or "")
            if chosen_persona:
                _apply_persona(chosen_persona)
            logger.info("Setup wizard settings saved (restart for new API keys/mode if changed).")

    tray.dry_run_toggled.connect(_set_dry_run)
    tray.guide_mode_toggled.connect(_set_guide_mode)
    tray.setup_wizard_requested.connect(_open_setup_wizard)
    tray.rapid_mode_toggled.connect(controller.set_rapid_mode)
    tray.slim_toolset_toggled.connect(controller.set_slim_toolset)
    def _launch_cdp_browser() -> None:
        try:
            ok, msg = browser_cdp.launch_debug_browser()
            if ok:
                logger.info("CDP browser launch: %s", msg)
            else:
                logger.warning("CDP browser launch failed: %s", msg)
        except Exception as exc:
            logger.warning("CDP browser launch error: %s", exc)

    tray.launch_cdp_browser_requested.connect(
        lambda: threading.Thread(
            target=_launch_cdp_browser,
            daemon=True,
            name="jarvis-launch-cdp",
        ).start()
    )
    tray.screen_memory_toggled.connect(controller.set_screen_memory_enabled)
    tray.hud_toggle_requested.connect(_toggle_hud)
    tray.hand_gestures_toggled.connect(hand_gestures.set_enabled)
    tray.face_shield_toggled.connect(face_shield.set_enabled)
    tray.language_selected.connect(controller.set_language_mode)
    tray.open_memory_requested.connect(lambda: _open_memory_folder(memory_store.root_dir))
    tray.autostart_toggled.connect(lambda en: set_autostart_enabled(en, project_dir=Path.cwd()))
    tray.reset_position_requested.connect(
        lambda: (orb.apply_clamped_position(None), save_orb_position(cfg_path, orb.x(), orb.y()))
    )
    tray.quit_requested.connect(app.quit)

    def _on_mic_selected(device_pref: object) -> None:
        pref = device_pref if isinstance(device_pref, str) else None
        active = controller.switch_microphone(pref)
        save_mic_device(cfg_path, pref)
        tray.set_microphones(list_input_devices(), active_name=active, configured_pref=pref)

    tray.mic_selected.connect(_on_mic_selected)

    # Register native Windows global hotkey (no admin required)
    hotkey_filter = WindowsHotkeyFilter(
        config.ui.hotkey,
        on_trigger=controller.handle_orb_or_hotkey,
        hotkey_id=1,
    )
    if hotkey_filter.register():
        app.installNativeEventFilter(hotkey_filter)

    hud_hotkey_filter = WindowsHotkeyFilter(
        config.stark_lab.hud_hotkey,
        on_trigger=_toggle_hud,
        hotkey_id=2,
    )
    if hud_hotkey_filter.register():
        app.installNativeEventFilter(hud_hotkey_filter)

    def _cleanup() -> None:
        logger.info("Shutting down %s...", controller._persona.display_name)
        hotkey_filter.unregister()
        hud_hotkey_filter.unregister()
        camera_hub.stop_all()
        takeover_monitor.stop()
        clipboard_history.stop()
        screen_memory.stop()
        guardian_watcher.stop()
        focus_guard.stop()
        phone_remote.stop()
        mcp_bridge.close()
        browser_extension.stop()
        browser_playwright.close()
        if lecture_recorder.is_recording:
            lecture_recorder.stop()
        ocr_engine.close()
        reminder_manager.stop()
        demo_recorder.cancel()
        controller.stop()
        ghost_cursor.stop()
        click_ripple.stop()
        spotlight.stop()
        explainer_widget.stop()
        hud.stop()
        orb.stop()
        tray.hide()
        _release_single_instance_mutex(instance_mutex)

    app.aboutToQuit.connect(_cleanup)

    orb.show()
    tray.show()
    takeover_monitor.start()
    clipboard_history.start()
    screen_memory.start()
    guardian_watcher.start()
    focus_guard.start()
    if config.phone_remote.enabled:
        phone_remote.start()
    reminder_manager.start()
    browser_extension.start()
    controller.start()
    tray.set_mode(controller.active_mode)
    tray.set_microphones(
        list_input_devices(),
        active_name=mic.active_device_name,
        configured_pref=config.mic.device,
    )

    if controller.active_mode == "local":
        def _warmup_engines() -> None:
            logger.info("Pre-warming Whisper, TTS, and Ollama in background...")
            try:
                transcriber.warmup()
            except Exception as exc:
                logger.warning("Whisper warm-up failed: %s", exc)
            try:
                tts.warmup()
            except Exception as exc:
                logger.warning("TTS warm-up failed: %s", exc)
            try:
                ok = ollama.warmup()
                logger.info("Ollama warm-up %s.", "complete" if ok else "skipped (offline)")
            except Exception:
                pass
            logger.info("All local engines warm and ready.")

        threading.Thread(target=_warmup_engines, name="JarvisWarmup", daemon=True).start()
    else:
        logger.info("Gemini 4 Live mode ready — skipping local LLM/TTS warm-up.")

    return app.exec()
