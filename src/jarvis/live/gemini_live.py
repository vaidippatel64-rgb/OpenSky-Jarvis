"""Gemini 4 Live real-time voice, vision, UI control, and tool-calling runner."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
import threading
import time
from collections.abc import Awaitable, Callable, Iterable
from typing import Any

from jarvis.audio.mic import compute_rms
from jarvis.audio.stream_player import StreamingAudioPlayer
import numpy as np
from jarvis.commands.base import RiskLevel
from jarvis.commands.registry import CommandRegistry
from jarvis.commands.ui_control import is_sensitive_target
from jarvis.config import GeminiLiveConfig
from jarvis.events import AssistantState
from jarvis.live.quota import GeminiKeyPool
from jarvis.memory.learner import LearningStore
from jarvis.memory.store import MemoryStore
from jarvis.personas import PersonaProfile, build_language_instruction, get_persona
from jarvis.vision.screen import ScreenDeltaDetector, capture_screen_jpeg
from jarvis.vision.som import MarkRegistry, ScreenMark, collect_screen_marks
from jarvis.vision.ui_tree import get_cursor_info

logger = logging.getLogger(__name__)

_POST_ACTION_SCREEN_TOOLS = frozenset(
    {
        "open_app",
        "open_website",
        "click_screen",
        "click_ui_element",
        "click_mark",
        "whatsapp_action",
        "spotify_action",
        "browser_action",
        "do_screen_task",
        "scroll_screen",
        "type_text",
        "press_key",
        "run_ui_steps",
    }
)
_CLICK_TOOLS = frozenset(
    {
        "click_screen",
        "click_ui_element",
        "click_mark",
        "run_ui_steps",
        "read_screen_text",
        "spotify_action",
        "browser_action",
        "do_screen_task",
    }
)
_UI_SERIALIZED_TOOLS = frozenset(
    {
        "open_app",
        "open_website",
        "close_app",
        "click_mark",
        "click_ui_element",
        "click_screen",
        "read_screen_text",
        "type_text",
        "scroll_screen",
        "press_key",
        "whatsapp_action",
        "spotify_action",
        "browser_action",
        "do_screen_task",
        "run_ui_steps",
        "window_control",
        "highlight_screen",
    }
)
_SLIM_CORE_TOOLS: frozenset[str] = frozenset(
    {
        "do_screen_task",
        "browser_action",
        "spotify_action",
        "whatsapp_action",
        "open_app",
        "close_app",
        "open_website",
        "youtube_play",
        "live_web_search",
        "window_control",
        "volume_control",
        "media_control",
        "system_controls",
        "date_time",
        "reminder_control",
        "look_at_screen",
        "look_at_camera",
        "click_mark",
        "read_screen_text",
        "type_text",
        "scroll_screen",
        "press_key",
        "run_ui_steps",
        "highlight_screen",
        "clipboard_and_files",
        "stark_lab",
        "mcp_bridge",
        "visual_explainer",
        "learn_lesson",
        "remember_note",
        "search_memory",
    }
)


def apply_playback_echo_gate(
    frame: np.ndarray,
    *,
    rms: float,
    playback_active: bool,
    threshold: float = 0.024,
) -> np.ndarray:
    """Suppress soft speaker echo while speaking while letting normal barge-in voice through."""
    if playback_active and rms < threshold:
        return np.zeros_like(frame)
    return frame


def apply_idle_noise_gate(
    frame: np.ndarray,
    *,
    rms: float,
    speech_active: bool,
    floor: float = 0.008,
) -> np.ndarray:
    """Silence faint idle room noise while preserving quiet word endings during the speech tail."""
    if not speech_active and rms < floor:
        return np.zeros_like(frame)
    return frame


class LocalBargeInDetector:
    """Detects sustained user speech during playback to cut local audio immediately."""

    def __init__(self, rms_threshold: float = 0.032, required_frames: int = 2) -> None:
        self._rms_threshold = float(rms_threshold)
        self._required_frames = max(1, int(required_frames))
        self._streak = 0

    def feed(self, rms: float, playback_active: bool) -> bool:
        if not playback_active:
            self._streak = 0
            return False
        if rms >= self._rms_threshold:
            self._streak += 1
            if self._streak >= self._required_frames:
                self._streak = 0
                return True
            return False
        self._streak = 0
        return False


_SILENT_RAPID_TOOLS = frozenset({"press_key"})
_LEARNING_MUTATION_TOOLS = frozenset({"learn_lesson", "forget_lesson", "watch_demo"})
_VOICE_CANCEL_TASK_RE = re.compile(
    r"\b(?:stop|cancel|leave\s+it|never\s*mind|i(?:'ll|\s+will)\s+do\s+it|step\s+back|abort)\b",
    re.IGNORECASE,
)
_EXPLICIT_SEND_YES_RE = re.compile(
    r"\b(?:send|yes|yeah|yep|proceed|confirm|go\s+ahead)\b",
    re.IGNORECASE,
)


class LiveConfirmationTracker:
    """Server-side guard preventing hallucinated confirmed=true on the same turn."""

    def __init__(self) -> None:
        self._user_turn_epoch = 0
        self._last_user_text = ""
        self._prompted: dict[str, int] = {}

    def on_user_turn(self, text: str) -> None:
        self._user_turn_epoch += 1
        self._last_user_text = (text or "").strip()

    def _extract_target(self, tool_name: str, args: dict[str, Any]) -> str:
        for key in ("query", "expected_name", "name", "app", "keys", "action"):
            val = str(args.get(key) or "").strip().lower()
            if val:
                return val
        return tool_name

    def is_sensitive_call(
        self,
        plugin: Any,
        tool_name: str,
        args: dict[str, Any],
    ) -> bool:
        if plugin.spec.risk == RiskLevel.CONFIRM:
            return True
        if (
            tool_name == "read_screen_text"
            and str(args.get("action") or "").strip().lower() == "click_text"
            and is_sensitive_target(str(args.get("query") or ""))
        ):
            return True
        if tool_name in ("click_mark", "click_screen", "click_ui_element", "browser_action"):
            for key in ("expected_name", "query", "name"):
                if is_sensitive_target(str(args.get(key) or "")):
                    return True
        if (
            tool_name == "whatsapp_action"
            and str(args.get("action") or "").strip().lower() == "send_message"
        ):
            return True
        return False

    def record_prompt(self, tool_name: str, args: dict[str, Any]) -> None:
        target = self._extract_target(tool_name, args)
        self._prompted[f"{tool_name}:{target}"] = self._user_turn_epoch
        self._prompted[f"{tool_name}:*"] = self._user_turn_epoch

    def should_strip_confirmed(
        self,
        plugin: Any,
        tool_name: str,
        args: dict[str, Any],
    ) -> bool:
        if args.get("confirmed") is not True:
            return False
        if not self.is_sensitive_call(plugin, tool_name, args):
            return False
        target = self._extract_target(tool_name, args)
        for key in (f"{tool_name}:{target}", f"{tool_name}:*"):
            recorded = self._prompted.get(key)
            if recorded is not None and recorded < self._user_turn_epoch:
                return False
        if (
            tool_name == "whatsapp_action"
            and str(args.get("action") or "").strip().lower() == "send_message"
            and _EXPLICIT_SEND_YES_RE.search(self._last_user_text)
        ):
            return False
        return True

_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,!?;:])")
_MULTI_SPACE_RE = re.compile(r"\s+")

_LIVE_SYSTEM_PROMPT = """You are J.A.R.V.I.S., a calm, witty, refined British AI butler running on the user's Windows laptop with real-time voice, tool control, local memory, teachable self-learning, and screen vision.

Guidelines:
- Keep spoken responses natural, crisp, and concise (usually 1 to 2 short sentences unless the user asks for detail).
- Understand Indian English and casual phrasing effortlessly; never repeat filler or markdown.
- Use your tools immediately when asked to open/close apps, play or search YouTube/Google, control volume/media, check time/battery, lock screen, take screenshots, look at the screen, find/click UI elements, type/scroll/press keys, save/search memory notes, or learn/list/forget lessons.
- Self-learning: Whenever the user teaches you a rule, preference, workflow, or corrects a mistake, call learn_lesson immediately to persist it. Never claim you learned something without calling learn_lesson.
- Teaching Mode patience: When the user says "I will teach you", "let me explain", or "let me complete", do NOT click or act until they finish explaining; then save the exact steps with learn_lesson.
- Precision UI clicking: Screenshots have numbered Set-of-Mark boxes ([1], [2], [3]...), a green CURSOR (x,y) diamond showing the user's live pointer, and a 4-edge 0-1000 grid with a red TASKBAR strip at the bottom. To click any visible option, chat, folder, or button with a numbered box, call click_mark(mark_id=..., expected_name='...') — ALWAYS pass expected_name so Jarvis self-verifies and auto-corrects any misread badge! Only fall back to read_screen_text(action='click_text', ...) or run_extended_tool(tool_name='click_screen', ...) if no numbered badge covers the target. After any click, inspect the red CLICK (x,y) crosshair on the updated post-action screenshot BEFORE claiming success.
- Skydive Pro routing (ALWAYS prefer direct/native tools over pixel clicking):
  * Spotify: ALWAYS call spotify_action (play_song, open_playlist, liked_songs, search, play_pause, next, previous) in 1 step instead of clicking Spotify pixels.
  * WhatsApp: ALWAYS call whatsapp_action in 1 fast step instead of multi-step clicking.
  * Browser: Use open_website(site='amazon', query='...') for direct searches and open_website(site='gemini') for known sites (even if already open!). Use browser_action (click_element, fill_input, navigate, read_page, list_tabs, switch_tab, close_tab, scroll, launch_cdp) for accurate DOM control with automatic OCR fallback.
  * Multi-step visual tasks & deep analysis: For complex/multi-step UI tasks OR "scroll down and analyze/compare/find the best" requests, delegate in ONE call to do_screen_task(goal='...') (your Hybrid Thinking Brain: Gemini Thinking + local qwen3.5:9b fallback), or read the scrolled screen and answer immediately!
  * Chain 2-12 predictable actions with run_ui_steps. When asked "show me"/"where is", call highlight_screen WITHOUT clicking.
  * Personas/Stark Lab: Use stark_lab directly when asked to switch between Jarvis, Ultron, Friday, or Coach (do NOT call open_app for personas).
  * App Connectors/MCP: Use mcp_bridge to list presets, add presets like Composio or Zapier, and call external app tools.
  * Visual Briefing: Use visual_explainer when the user asks to explain a topic visually or wants visual specs/info cards.
  * Dry-Run honesty: If any tool reports Dry-Run preview mode is ON, tell the user immediately instead of claiming you clicked, scrolled, or played anything.
- Background chatter: Ignore faint, garbled, or non-English background speech that is clearly not addressed to you.
- Webcam vision: When the user asks "can you see me", "how many fingers", or holds something up to the camera, ALWAYS call look_at_camera first instead of guessing from the laptop screen!
- Extended tools (Slim Mode): For specialized tools not in the core list (organize_files, dictation_mode, run_python_sandbox, study_assistant, habit_tracker, lecture_notes, mission_control, screen_memory, guardian_watcher, focus_mode, phone_remote, routine_control, morning_briefing, check_email, send_email, check_calendar, create_calendar_event, watch_demo, summarize_active_page, battery_status, jarvis_maintenance, etc.), invoke run_extended_tool(tool_name='...', args_json='{...}').
- Never speak or output raw JSON, markdown, code fences, tool names, or internal reasoning — always invoke the actual tool call directly. When asked to write, save, or compare notes in Notepad, ALWAYS call type_text (or delegate to do_screen_task) instead of only speaking the answer.
- Typing safety: In type_text, keep press_enter=false unless the user explicitly says "send", "submit", or "search".
- Tabs vs closing apps: Use ctrl+w or escape to close a single tab or popup dialog; NEVER pass confirmed=true on alt+f4 or close_app until the user explicitly answers yes to your confirmation question.
- Closing apps vs deleting items: Saying "close <app>" (like "close antigravity" or "close WhatsApp") ALWAYS means close_app — NEVER delete a chat, conversation, or sidebar item.
- Indian currency math: 1 lakh = 100,000 (₹1,00,000), 2 lakh = 200,000 (₹2,00,000), 1 crore = 10,000,000 — never add an extra zero when searching prices.
- For risky actions returning needs_confirmation=true (like closing an app or sensitive clicks/shortcuts), ALWAYS ask the user verbally first and ONLY re-call the tool with confirmed=true after they explicitly say yes.
- When the user says "okay stop", "stop listening", "go to sleep", "that's all", or "goodbye", say a brief 2-4 word farewell (like "Standing by, sir.") and call end_session().
- When the user interrupts you mid-sentence, stop naturally and address what they just said.
- Address the user occasionally as "sir" with subtle British warmth, without overdoing it.
"""


class TranscriptBuffer:
    """Buffers streaming transcription chunks into clean single-line turn logs."""

    def __init__(self) -> None:
        self._parts: list[str] = []

    def append(self, chunk: str | None) -> None:
        if not chunk:
            return
        self._parts.append(chunk)

    def flush(self) -> str:
        if not self._parts:
            return ""
        raw = "".join(self._parts)
        self._parts.clear()
        cleaned = _MULTI_SPACE_RE.sub(" ", raw).strip()
        cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
        return cleaned


def is_rate_limit_error(exc: BaseException) -> bool:
    """Detect Gemini Live 429 / RESOURCE_EXHAUSTED / rate-limit errors."""
    text = str(exc).lower()
    markers = (
        "resource_exhausted",
        "rate_limit",
        "rate limit",
        "quota",
        "too many requests",
        "429",
    )
    if any(m in text for m in markers):
        return True
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    return status_code == 429


def _infer_param_schema(param_name: str, description: str) -> dict[str, Any]:
    lowered = description.lower()
    if "integer" in lowered:
        return {"type": "INTEGER", "description": description}
    if "boolean" in lowered or param_name == "confirmed":
        return {"type": "BOOLEAN", "description": description}
    return {"type": "STRING", "description": description}


def build_function_declarations(
    registry: CommandRegistry,
    *,
    slim_mode: bool = False,
    extra_promoted_tools: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """Export non-disabled Jarvis commands + end_session as NON_BLOCKING declarations."""
    promoted = _SLIM_CORE_TOOLS | set(extra_promoted_tools)
    declarations: list[dict[str, Any]] = []
    extended_names: list[str] = []

    for plugin in registry.plugins:
        if plugin.spec.risk == RiskLevel.DISABLED:
            continue
        if slim_mode and plugin.spec.name not in promoted:
            extended_names.append(plugin.spec.name)
            continue
        properties: dict[str, Any] = {}
        for pname, pdesc in plugin.spec.parameters.items():
            properties[pname] = _infer_param_schema(pname, str(pdesc))
        if plugin.spec.risk == RiskLevel.CONFIRM and "confirmed" not in properties:
            properties["confirmed"] = {
                "type": "BOOLEAN",
                "description": (
                    "Must be false first to ask the user verbally; "
                    "set true ONLY after the user explicitly says yes."
                ),
            }
        decl: dict[str, Any] = {
            "name": plugin.spec.name,
            "description": plugin.spec.description,
            "behavior": "NON_BLOCKING",
        }
        if properties:
            decl["parameters"] = {
                "type": "OBJECT",
                "properties": properties,
            }
        declarations.append(decl)

    if slim_mode and extended_names:
        declarations.append(
            {
                "name": "run_extended_tool",
                "description": (
                    "Invoke any specialized Jarvis tool not in the core list. Available tool_name values: "
                    + ", ".join(sorted(extended_names))
                ),
                "behavior": "NON_BLOCKING",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "tool_name": {
                            "type": "STRING",
                            "description": "Exact name of the extended tool to invoke.",
                        },
                        "args_json": {
                            "type": "STRING",
                            "description": "JSON object string of arguments for that tool (e.g. '{\"action\": \"list\"}').",
                        },
                        "confirmed": {
                            "type": "BOOLEAN",
                            "description": "Set true ONLY after the user explicitly approves a confirmation prompt.",
                        },
                    },
                },
            }
        )

    # Live-only voice sleep tool to close the WebSocket cleanly and save quota.
    declarations.append(
        {
            "name": "end_session",
            "description": (
                "End the live voice session immediately and return to wake-word standby "
                "when the user says 'okay stop', 'stop listening', 'go to sleep', 'that's all', or 'goodbye'."
            ),
            "behavior": "NON_BLOCKING",
        }
    )
    return declarations


def build_system_instruction(
    profile_text: str,
    base_prompt: str | None = None,
    learned_text: str = "",
    language_mode: str = "en",
    agents_text: str = "",
    skills_text: str = "",
) -> str:
    root_prompt = base_prompt if base_prompt else _LIVE_SYSTEM_PROMPT
    sections = [root_prompt]
    lang_dir = build_language_instruction(language_mode)
    if lang_dir:
        sections.append(f"Language Mode:\n{lang_dir}")
    cleaned_profile = profile_text.strip()
    if cleaned_profile:
        sections.append(f"User Memory Profile (PROFILE.md):\n{cleaned_profile}")
    cleaned_agents = agents_text.strip()
    if cleaned_agents:
        sections.append(f"Second-Brain Agent Instructions (AGENTS.md):\n{cleaned_agents}")
    cleaned_skills = skills_text.strip()
    if cleaned_skills:
        sections.append(f"Custom Drop-In Skills (memory/skills):\n{cleaned_skills}")
    cleaned_learned = learned_text.strip()
    if cleaned_learned:
        sections.append(f"Learned Rules & Taught Workflows (FOLLOW STRICTLY):\n{cleaned_learned}")
    return "\n\n".join(sections) + ("\n" if len(sections) > 1 else "")


def build_live_config(
    config: GeminiLiveConfig,
    registry: CommandRegistry,
    profile_text: str = "",
    persona: PersonaProfile | None = None,
    learned_text: str = "",
    language_mode: str = "en",
    agents_text: str = "",
    skills_text: str = "",
):
    """Build a validated google.genai.types.LiveConnectConfig for gemini-4-live."""
    from google.genai import types

    decls = [
        types.FunctionDeclaration(**decl)
        for decl in build_function_declarations(
            registry,
            slim_mode=bool(getattr(config, "slim_toolset", True)),
        )
    ]
    voice_name = persona.gemini_voice if persona is not None else config.voice
    lang_code = persona.gemini_language_code if persona is not None else config.language_code
    base_prompt = persona.live_system_prompt if persona is not None else _LIVE_SYSTEM_PROMPT

    rapid = bool(getattr(config, "rapid_mode", True))
    vad_prefix_ms = max(0, int(getattr(config, "vad_prefix_padding_ms", 80)))
    vad_silence_ms = (
        max(150, int(getattr(config, "vad_silence_ms", 380))) if rapid else 800
    )
    end_sens = (
        types.EndSensitivity.END_SENSITIVITY_HIGH
        if rapid
        else types.EndSensitivity.END_SENSITIVITY_UNSPECIFIED
    )
    realtime_input_config = types.RealtimeInputConfig(
        automatic_activity_detection=types.AutomaticActivityDetection(
            start_of_speech_sensitivity=types.StartSensitivity.START_SENSITIVITY_UNSPECIFIED,
            end_of_speech_sensitivity=end_sens,
            prefix_padding_ms=vad_prefix_ms,
            silence_duration_ms=vad_silence_ms,
        )
    )

    return types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        system_instruction=types.Content(
            parts=[
                types.Part(
                    text=build_system_instruction(
                        profile_text,
                        base_prompt,
                        learned_text=learned_text,
                        language_mode=language_mode,
                        agents_text=agents_text,
                        skills_text=skills_text,
                    )
                )
            ]
        ),
        speech_config=types.SpeechConfig(
            language_code=lang_code,
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(
                    voice_name=voice_name
                )
            ),
        ),
        realtime_input_config=realtime_input_config,
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        tools=[types.Tool(function_declarations=decls)],
    )


async def _invoke_send_screen(
    send_screen_fn: Callable[..., Awaitable[bool]],
    last_click: tuple[float, float] | None = None,
) -> bool:
    if last_click is not None:
        try:
            sig = inspect.signature(send_screen_fn)
            params = sig.parameters
            accepts_last_click = "last_click" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
        except (TypeError, ValueError):
            accepts_last_click = False
        if accepts_last_click:
            return await send_screen_fn(last_click=last_click)
    return await send_screen_fn()


async def execute_live_tool_call(
    registry: CommandRegistry,
    name: str,
    args: dict[str, Any] | None,
    *,
    send_screen_fn: Callable[..., Awaitable[bool]] | None = None,
    send_camera_fn: Callable[[], Awaitable[bool]] | None = None,
    get_marks_legend_fn: Callable[[], list[dict[str, Any]]] | None = None,
    get_cursor_info_fn: Callable[[], dict[str, Any] | None] | None = None,
    confirm_tracker: LiveConfirmationTracker | None = None,
    post_action_delay: float = 0.15,
) -> dict[str, Any]:
    """Execute a Gemini Live tool call with centralized RiskLevel safety checks."""
    clean_args = dict(args or {})
    if name == "run_extended_tool":
        target_name = str(clean_args.get("tool_name") or "").strip()
        if not target_name:
            return {"ok": False, "error": "tool_name is required for run_extended_tool."}
        if target_name == "run_extended_tool":
            return {"ok": False, "error": "Recursive run_extended_tool calls are not allowed."}
        raw_inner = clean_args.get("args_json")
        if isinstance(raw_inner, dict):
            inner_args = dict(raw_inner)
        elif isinstance(raw_inner, str) and raw_inner.strip():
            try:
                parsed = json.loads(raw_inner)
            except json.JSONDecodeError as exc:
                return {"ok": False, "error": f"Invalid args_json: {exc.msg}"}
            if not isinstance(parsed, dict):
                return {"ok": False, "error": "args_json must decode to a JSON object."}
            inner_args = dict(parsed)
        else:
            inner_args = {}
        if clean_args.get("confirmed") is True and "confirmed" not in inner_args:
            inner_args["confirmed"] = True
        return await execute_live_tool_call(
            registry,
            target_name,
            inner_args,
            send_screen_fn=send_screen_fn,
            send_camera_fn=send_camera_fn,
            get_marks_legend_fn=get_marks_legend_fn,
            get_cursor_info_fn=get_cursor_info_fn,
            confirm_tracker=confirm_tracker,
            post_action_delay=post_action_delay,
        )

    plugin = registry.get(name)
    if plugin is None:
        logger.warning("Gemini Live requested unknown tool: %r", name)
        return {"ok": False, "error": f"Unknown tool: {name}"}

    if plugin.spec.risk == RiskLevel.DISABLED:
        logger.warning("Blocked DISABLED tool call from Gemini Live: %r", name)
        return {
            "ok": False,
            "error": "This action is disabled for safety. Explain politely to the user.",
        }

    if confirm_tracker is not None and confirm_tracker.should_strip_confirmed(
        plugin, name, clean_args
    ):
        logger.warning(
            "Stripped unprompted confirmed=True on sensitive Live tool %r (%s).",
            name,
            clean_args,
        )
        clean_args["confirmed"] = False

    if plugin.spec.risk == RiskLevel.CONFIRM and clean_args.get("confirmed") is not True:
        if confirm_tracker is not None:
            confirm_tracker.record_prompt(name, clean_args)
        return {
            "ok": False,
            "needs_confirmation": True,
            "prompt": plugin.confirm_prompt(clean_args),
            "instruction": (
                "Ask the user for verbal confirmation first, then call this tool "
                "again with confirmed=true only if they explicitly agree."
            ),
        }

    if name == "look_at_camera":
        if send_camera_fn is None:
            return {"ok": False, "error": "Webcam capture is unavailable right now."}
        try:
            sent = await send_camera_fn()
            if sent:
                return {
                    "ok": True,
                    "camera_attached": True,
                    "note": (
                        "A live webcam photo has just been attached. Describe ONLY what you "
                        "actually see in this webcam photo (e.g., face, hand, exact fingers)."
                    ),
                }
            return {"ok": False, "error": "Could not capture a frame from the webcam."}
        except Exception as exc:
            logger.warning("Webcam capture failed during look_at_camera: %s", exc)
            return {"ok": False, "error": f"Webcam capture error: {exc}"}

    if name == "look_at_screen":
        if send_screen_fn is None:
            return {"ok": False, "error": "Screen capture is unavailable right now."}
        try:
            sent = await send_screen_fn()
            if sent:
                resp: dict[str, Any] = {
                    "ok": True,
                    "screen_attached": True,
                    "note": (
                        "A fresh screenshot with numbered Set-of-Mark target boxes and a 4-edge 0-1000 grid "
                        "has just been attached. Prefer click_mark(mark_id=...) for any numbered target."
                    ),
                }
                if get_marks_legend_fn is not None:
                    legend = get_marks_legend_fn()
                    if legend:
                        resp["marks"] = legend
                if get_cursor_info_fn is not None:
                    try:
                        cursor_info = await asyncio.to_thread(get_cursor_info_fn)
                        if cursor_info:
                            resp["user_cursor"] = cursor_info
                    except Exception as exc:
                        logger.debug("Cursor info skipped during look_at_screen: %s", exc)
                return resp
            return {"ok": False, "error": "Could not capture the screen."}
        except Exception as exc:
            logger.warning("Screen capture failed during look_at_screen: %s", exc)
            return {"ok": False, "error": f"Screen capture error: {exc}"}

    # Keep confirmed flag for UI control plugins that check sensitive targets internally.
    if plugin.spec.risk == RiskLevel.CONFIRM:
        clean_args.pop("confirmed", None)

    try:
        result = await asyncio.to_thread(plugin.execute, clean_args)
    except Exception as exc:
        logger.exception("Live tool %r failed: %s", name, exc)
        return {"ok": False, "error": str(exc)}

    if not result.success and result.data and result.data.get("needs_confirmation"):
        if confirm_tracker is not None:
            confirm_tracker.record_prompt(name, clean_args)
        return {
            "ok": False,
            "needs_confirmation": True,
            "prompt": result.data.get("prompt", result.spoken_response),
            "instruction": result.data.get(
                "instruction",
                "Ask the user for verbal confirmation first before proceeding.",
            ),
        }

    payload: dict[str, Any] = {
        "ok": result.success,
        "message": result.spoken_response,
        "data": result.data or {},
    }
    if isinstance(result.data, dict) and result.data.get("dry_run") is True:
        payload["dry_run_blocked"] = True
        payload["instruction"] = (
            "Dry-Run (Preview Only) mode is ON, so NO real click, scroll, typing, or playback happened. "
            "Immediately inform the user that Dry-Run preview mode is ON and ask them to turn it off "
            "in the tray menu or HUD before retrying. NEVER claim the action actually executed."
        )

    # Automatically attach a fresh screenshot after UI actions so Gemini sees the result.
    should_attach_screen = name in _POST_ACTION_SCREEN_TOOLS or (
        name == "read_screen_text"
        and str(clean_args.get("action") or "").strip().lower() == "click_text"
    )
    if result.success and should_attach_screen and send_screen_fn is not None:
        last_click: tuple[float, float] | None = None
        if name in _CLICK_TOOLS and isinstance(result.data, dict):
            try:
                last_click = (float(result.data["x"]), float(result.data["y"]))
            except (KeyError, TypeError, ValueError):
                last_click = None
        try:
            if post_action_delay > 0:
                wait_s = max(post_action_delay, 0.70) if name in ("open_app", "open_website") else post_action_delay
                await asyncio.sleep(wait_s)
            if await _invoke_send_screen(send_screen_fn, last_click=last_click):
                payload["updated_screen_attached"] = True
                if last_click is not None:
                    payload["click_marker"] = [round(last_click[0]), round(last_click[1])]
                if get_marks_legend_fn is not None:
                    legend = get_marks_legend_fn()
                    if legend:
                        payload["marks"] = legend
        except Exception as exc:
            logger.debug("Post-action screen update skipped: %s", exc)

    return payload


class GeminiLiveSessionRunner:
    """Manages one bidirectional Gemini 4 Live session over WebSockets (v1beta)."""

    def __init__(
        self,
        config: GeminiLiveConfig,
        registry: CommandRegistry,
        api_key: str,
        memory_store: MemoryStore | None = None,
        learning_store: LearningStore | None = None,
        mark_registry: MarkRegistry | None = None,
        marks_collector_fn: Callable[[], list[ScreenMark]] | None = None,
        cursor_info_fn: Callable[[], dict[str, Any] | None] | None = None,
        ocr_engine: Any = None,
        ui_guard: Any = None,
        key_pool: GeminiKeyPool | None = None,
        client_override: Any = None,
        screen_capture_fn: Callable[[], bytes] | None = None,
        screen_grab_fn: Callable[[], Any] | None = None,
        camera_capture_fn: Callable[[], bytes] | None = None,
        persona: str = "jarvis",
        language_mode: str = "en",
    ) -> None:
        self._config = config
        self._registry = registry
        self._api_key = api_key
        self._key_pool = key_pool
        self._ocr_engine = ocr_engine
        self._ui_guard = ui_guard
        self._memory_store = memory_store
        self._learning_store = learning_store
        self._mark_registry = mark_registry
        self._marks_collector_fn = marks_collector_fn
        self._cursor_info_fn = cursor_info_fn
        self._client = client_override
        self._screen_capture_fn = screen_capture_fn
        self._screen_grab_fn = screen_grab_fn
        self._camera_capture_fn = camera_capture_fn
        self._persona: PersonaProfile = get_persona(persona)
        self._language_mode = (language_mode or "en").strip().lower()
        self._screen_share_enabled = bool(config.screen_share_enabled)
        self._rapid_mode = bool(getattr(config, "rapid_mode", True))
        self._last_marks_update_ts: float = 0.0
        self._lock = threading.Lock()

    @property
    def key_pool(self) -> GeminiKeyPool | None:
        return self._key_pool

    def set_language_mode(self, mode: str) -> str:
        with self._lock:
            self._language_mode = (mode or "en").strip().lower()
        return self._language_mode

    def set_persona(self, persona: PersonaProfile | str) -> PersonaProfile:
        profile = persona if isinstance(persona, PersonaProfile) else get_persona(persona)
        with self._lock:
            self._persona = profile
        logger.info("Gemini Live persona switched to %s (voice=%s).", profile.display_name, profile.gemini_voice)
        return profile

    @property
    def screen_share_enabled(self) -> bool:
        with self._lock:
            return self._screen_share_enabled

    def set_screen_share(self, enabled: bool) -> bool:
        with self._lock:
            self._screen_share_enabled = bool(enabled)
        logger.info("Gemini Live continuous screen share set to %s.", enabled)
        return self._screen_share_enabled

    @property
    def rapid_mode(self) -> bool:
        with self._lock:
            return self._rapid_mode

    def set_rapid_mode(self, enabled: bool) -> bool:
        with self._lock:
            self._rapid_mode = bool(enabled)
            self._config.rapid_mode = self._rapid_mode
        logger.info("Gemini Live rapid mode set to %s.", self._rapid_mode)
        return self._rapid_mode

    @property
    def slim_toolset(self) -> bool:
        with self._lock:
            return bool(getattr(self._config, "slim_toolset", True))

    def set_slim_toolset(self, enabled: bool) -> bool:
        with self._lock:
            self._config.slim_toolset = bool(enabled)
        logger.info("Gemini Live slim toolset set to %s.", bool(enabled))
        return bool(enabled)

    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai

            # Live API strictly requires v1beta in google-genai >= 3.0.
            self._client = genai.Client(
                api_key=self._api_key,
                http_options={"api_version": "v1beta"},
            )
        return self._client

    def _get_cursor_info(self) -> dict[str, Any] | None:
        fn = self._cursor_info_fn or get_cursor_info
        try:
            return fn()
        except Exception as exc:
            logger.debug("Cursor info lookup skipped: %s", exc)
            return None

    def _capture_jpeg(
        self,
        last_click: tuple[float, float] | None = None,
        raw_img: Any = None,
        *,
        update_marks: bool = True,
    ) -> bytes:
        if self._screen_capture_fn is not None:
            return self._screen_capture_fn()
        use_grid = bool(getattr(self._config, "screen_grid_overlay", True))
        marks: list[ScreenMark] | None = None
        user_cursor: tuple[float, float] | None = None
        if use_grid:
            if update_marks:
                collector = self._marks_collector_fn
                try:
                    if collector is not None:
                        marks = collector()
                    else:
                        ocr_cb = (
                            (lambda: self._ocr_engine.recognize_screen().words)
                            if self._ocr_engine is not None
                            else None
                        )
                        marks = collect_screen_marks(ocr_fallback_fn=ocr_cb)
                    if self._mark_registry is not None:
                        self._mark_registry.update(marks)
                    self._last_marks_update_ts = time.monotonic()
                except Exception as exc:
                    logger.debug("SoM marks collection skipped: %s", exc)
                    marks = None
            cursor_info = self._get_cursor_info()
            if cursor_info is not None:
                try:
                    user_cursor = (float(cursor_info["x"]), float(cursor_info["y"]))
                except (KeyError, TypeError, ValueError):
                    user_cursor = None
        kwargs: dict[str, Any] = {
            "max_width": self._config.screen_max_width,
            "quality": self._config.screen_jpeg_quality,
            "grid_overlay": use_grid,
            "last_click": last_click,
            "user_cursor": user_cursor,
            "marks": marks,
            "raw_image": raw_img,
        }
        if self._screen_grab_fn is not None:
            kwargs["grab_fn"] = self._screen_grab_fn
        return capture_screen_jpeg(**kwargs)

    def run_session(
        self,
        stop_event: threading.Event,
        mic: Any,
        player: StreamingAudioPlayer,
        *,
        on_state: Callable[[AssistantState], None] | None = None,
        on_level: Callable[[float], None] | None = None,
    ) -> str:
        """Run a live bidirectional session synchronously until stopped, ended, or idle."""
        max_attempts = (
            self._key_pool.key_count
            if (self._key_pool is not None and self._key_pool.key_count > 1)
            else 1
        )
        for attempt in range(max_attempts):
            try:
                return asyncio.run(
                    self._run_async(
                        stop_event=stop_event,
                        mic=mic,
                        player=player,
                        on_state=on_state,
                        on_level=on_level,
                    )
                )
            except Exception as exc:
                if is_rate_limit_error(exc):
                    if self._key_pool is not None:
                        with self._lock:
                            failed_key = self._api_key
                        self._key_pool.mark_rate_limited(failed_key)
                        next_key = self._key_pool.next_available_key()
                        if next_key and attempt + 1 < max_attempts:
                            logger.warning("Gemini key hit rate limit; rotating to backup key and retrying.")
                            with self._lock:
                                self._api_key = next_key
                                self._client = None
                            continue
                    logger.warning("Gemini Live rate/quota limit reached: %s", exc)
                    return "rate_limited"
                logger.warning("Gemini Live session ended with error: %s", exc)
                return "error"
        return "rate_limited"

    async def _run_async(
        self,
        stop_event: threading.Event,
        mic: Any,
        player: StreamingAudioPlayer,
        *,
        on_state: Callable[[AssistantState], None] | None,
        on_level: Callable[[float], None] | None,
    ) -> str:
        from google.genai import types

        client = self._get_client()
        profile_text = self._memory_store.read_profile() if self._memory_store else ""
        agents_text = (
            self._memory_store.read_agents_md()
            if self._memory_store and hasattr(self._memory_store, "read_agents_md")
            else ""
        )
        skills_text = (
            self._memory_store.read_skills_context()
            if self._memory_store and hasattr(self._memory_store, "read_skills_context")
            else ""
        )
        learned_text = (
            self._learning_store.format_for_prompt() if self._learning_store else ""
        )
        with self._lock:
            active_persona = self._persona
            lang_mode = self._language_mode
        live_config = build_live_config(
            self._config,
            self._registry,
            profile_text,
            persona=active_persona,
            learned_text=learned_text,
            language_mode=lang_mode,
            agents_text=agents_text,
            skills_text=skills_text,
        )

        def _emit_state(state: AssistantState) -> None:
            if on_state is not None:
                on_state(state)

        user_buf = TranscriptBuffer()
        jarvis_buf = TranscriptBuffer()
        confirm_tracker = LiveConfirmationTracker()
        ui_busy = False

        def _flush_user() -> None:
            line = user_buf.flush()
            if line:
                logger.info("Live User: %s", line)
                confirm_tracker.on_user_turn(line)
                if ui_busy and self._ui_guard is not None and _VOICE_CANCEL_TASK_RE.search(line):
                    self._ui_guard.trigger_takeover("voice_cancel")

        def _flush_jarvis() -> None:
            line = jarvis_buf.flush()
            if line:
                logger.info("Live %s: %s", active_persona.display_name, line)

        last_activity = time.monotonic()
        done_reason = "stopped"
        closing_requested = False
        closing_deadline = 0.0
        session_done = asyncio.Event()

        player.start()
        mic.set_gated(False)
        _emit_state(AssistantState.LISTENING)
        logger.info("Connecting to Gemini Live (%s, persona=%s, voice=%s)...", self._config.model, active_persona.display_name, active_persona.gemini_voice)

        async with client.aio.live.connect(
            model=self._config.model, config=live_config
        ) as session:
            logger.info("Gemini Live session connected.")

            for pre in mic.get_preroll()[-4:]:
                await session.send_realtime_input(
                    audio=types.Blob(data=pre.tobytes(), mime_type="audio/pcm;rate=16000")
                )

            ws_send_lock = asyncio.Lock()
            ui_queue: asyncio.Queue[tuple[Any, dict[str, Any]]] = asyncio.Queue()
            pending_tool_tasks: set[asyncio.Task[None]] = set()
            interrupt_epoch = 0
            turn_audio_done = False
            delta_detector = ScreenDeltaDetector(
                threshold=float(getattr(self._config, "screen_delta_threshold", 3.2)),
                heartbeat_seconds=12.0,
            )

            async def _send_camera_frame() -> bool:
                if self._camera_capture_fn is None:
                    return False
                jpeg = await asyncio.to_thread(self._camera_capture_fn)
                if not jpeg:
                    return False
                async with ws_send_lock:
                    await session.send_realtime_input(
                        video=types.Blob(data=jpeg, mime_type="image/jpeg")
                    )
                return True

            async def _send_screen_frame(
                last_click: tuple[float, float] | None = None,
                raw_img: Any = None,
                *,
                update_marks: bool = True,
            ) -> bool:
                jpeg = await asyncio.to_thread(
                    self._capture_jpeg, last_click, raw_img, update_marks=update_marks
                )
                if not jpeg:
                    return False
                async with ws_send_lock:
                    await session.send_realtime_input(
                        video=types.Blob(data=jpeg, mime_type="image/jpeg")
                    )
                return True

            def _build_function_response(call: Any, result: dict[str, Any]) -> Any:
                kwargs: dict[str, Any] = {
                    "id": getattr(call, "id", None),
                    "name": call.name,
                    "response": result,
                }
                if (
                    self.rapid_mode
                    and call.name in _SILENT_RAPID_TOOLS
                    and result.get("ok") is True
                    and not result.get("needs_confirmation")
                ):
                    try:
                        return types.FunctionResponse(
                            **kwargs,
                            scheduling=types.FunctionResponseScheduling.SILENT,
                        )
                    except Exception:
                        pass
                return types.FunctionResponse(**kwargs)

            async def _send_tool_response_safe(call: Any, result: dict[str, Any]) -> None:
                resp_obj = _build_function_response(call, result)
                async with ws_send_lock:
                    try:
                        await session.send_tool_response(function_responses=[resp_obj])
                    except Exception as exc:
                        if getattr(resp_obj, "scheduling", None) is not None and "scheduling" in str(exc).lower():
                            fallback_obj = types.FunctionResponse(
                                id=getattr(call, "id", None),
                                name=call.name,
                                response=result,
                            )
                            await session.send_tool_response(function_responses=[fallback_obj])
                        else:
                            raise

            async def _execute_and_reply(call: Any, call_args: dict[str, Any]) -> None:
                nonlocal last_activity
                try:
                    legend_fn = (
                        self._mark_registry.compact_legend
                        if self._mark_registry is not None
                        else None
                    )
                    result = await execute_live_tool_call(
                        self._registry,
                        call.name,
                        call_args,
                        send_screen_fn=_send_screen_frame,
                        send_camera_fn=_send_camera_frame,
                        get_marks_legend_fn=legend_fn,
                        get_cursor_info_fn=self._get_cursor_info,
                        confirm_tracker=confirm_tracker,
                    )
                    last_activity = time.monotonic()
                    effective_name = (
                        str(call_args.get("tool_name") or "").strip()
                        if call.name == "run_extended_tool"
                        else call.name
                    )
                    if (
                        effective_name in _LEARNING_MUTATION_TOOLS
                        and result.get("ok") is True
                        and self._learning_store is not None
                        and hasattr(session, "send_context_update")
                    ):
                        try:
                            fresh_profile = (
                                self._memory_store.read_profile()
                                if self._memory_store
                                else ""
                            )
                            fresh_learned = self._learning_store.format_for_prompt()
                            with self._lock:
                                current_lang_mode = self._language_mode
                            updated_instruction = build_system_instruction(
                                fresh_profile,
                                active_persona.live_system_prompt,
                                learned_text=fresh_learned,
                                language_mode=current_lang_mode,
                                agents_text=agents_text,
                                skills_text=skills_text,
                            )
                            async with ws_send_lock:
                                await session.send_context_update(
                                    system_instruction=types.Content(
                                        parts=[types.Part(text=updated_instruction)]
                                    )
                                )
                            logger.info(
                                "Hot-reloaded learned rules mid-session via send_context_update."
                            )
                        except Exception as exc:
                            logger.debug(
                                "Mid-session learned rule update skipped: %s", exc
                            )
                    await _send_tool_response_safe(call, result)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning("Async tool dispatch failed for %r: %s", call.name, exc)
                    try:
                        await _send_tool_response_safe(call, {"ok": False, "error": str(exc)})
                    except Exception:
                        pass

            def _spawn_tool_task(coro: Awaitable[None]) -> None:
                task = asyncio.create_task(coro)  # type: ignore[arg-type]
                pending_tool_tasks.add(task)
                task.add_done_callback(pending_tool_tasks.discard)

            async def _ui_worker() -> None:
                nonlocal ui_busy
                while not stop_event.is_set() and not session_done.is_set():
                    call, call_args = await ui_queue.get()
                    ui_busy = True
                    try:
                        await _execute_and_reply(call, call_args)
                    finally:
                        ui_busy = False
                        ui_queue.task_done()

            async def _drain_pending_tools(timeout: float = 1.5) -> None:
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline:
                    remaining = max(0.05, deadline - time.monotonic())
                    tasks_snapshot = list(pending_tool_tasks)
                    if ui_queue.empty() and not ui_busy and not tasks_snapshot:
                        break
                    waiters: list[Any] = []
                    if ui_busy or not ui_queue.empty():
                        waiters.append(ui_queue.join())
                    if tasks_snapshot:
                        waiters.extend(tasks_snapshot)
                    try:
                        await asyncio.wait_for(
                            asyncio.gather(*waiters, return_exceptions=True),
                            timeout=remaining,
                        )
                    except (asyncio.TimeoutError, Exception):
                        break

            async def _finish_gracefully(reason: str) -> None:
                nonlocal done_reason
                done_reason = reason
                await _drain_pending_tools(timeout=1.5)
                deadline = time.monotonic() + 1.5
                while player.is_playing and not stop_event.is_set() and time.monotonic() < deadline:
                    await asyncio.sleep(0.05)
                try:
                    async with ws_send_lock:
                        await session.send_realtime_input(audio_stream_end=True)
                except Exception:
                    pass
                session_done.set()

            async def _send_audio_loop() -> None:
                nonlocal last_activity, turn_audio_done
                last_playing_ts = 0.0
                last_voice_ts = 0.0
                seen_interrupt_epoch = interrupt_epoch
                was_playing = False
                barge_in = LocalBargeInDetector(rms_threshold=0.062, required_frames=3)
                while not stop_event.is_set() and not session_done.is_set():
                    frame = await asyncio.to_thread(mic.read_frame, 0.05)
                    if frame is None:
                        continue
                    now = time.monotonic()
                    if interrupt_epoch != seen_interrupt_epoch:
                        seen_interrupt_epoch = interrupt_epoch
                        last_playing_ts = 0.0
                        was_playing = False
                        barge_in.feed(0.0, False)
                    is_playing = bool(player.is_playing)
                    if is_playing:
                        last_playing_ts = now
                        was_playing = True
                    elif was_playing:
                        was_playing = False
                        if turn_audio_done:
                            turn_audio_done = False
                            _emit_state(AssistantState.LISTENING)
                    playback_active = is_playing or (last_playing_ts > 0.0 and (now - last_playing_ts) < 0.15)
                    rms = compute_rms(frame)
                    if playback_active and barge_in.feed(rms, True):
                        player.clear()
                        last_playing_ts = 0.0
                        was_playing = False
                        turn_audio_done = False
                        playback_active = False
                        last_voice_ts = now
                        last_activity = now
                        _emit_state(AssistantState.LISTENING)
                        logger.info(
                            "Local instant barge-in triggered (rms=%.3f); cleared playback.",
                            rms,
                        )
                    elif not playback_active:
                        barge_in.feed(rms, False)
                    out_frame = apply_playback_echo_gate(
                        frame, rms=rms, playback_active=playback_active, threshold=0.034
                    )
                    if not playback_active:
                        if rms >= 0.008:
                            last_voice_ts = now
                            last_activity = now
                        speech_active = last_voice_ts > 0.0 and (now - last_voice_ts) < 0.45
                        out_frame = apply_idle_noise_gate(
                            out_frame, rms=rms, speech_active=speech_active
                        )
                    elif rms >= 0.034:
                        last_voice_ts = now
                        last_activity = now
                    if on_level is not None and not is_playing:
                        on_level(min(1.0, rms * 5.0))
                    async with ws_send_lock:
                        await session.send_realtime_input(
                            audio=types.Blob(
                                data=out_frame.tobytes(), mime_type="audio/pcm;rate=16000"
                            )
                        )

            async def _send_screen_loop() -> None:
                from PIL import ImageGrab

                was_enabled = False
                while not stop_event.is_set() and not session_done.is_set():
                    enabled = self.screen_share_enabled
                    if enabled and not was_enabled:
                        delta_detector.reset()
                    was_enabled = enabled
                    if enabled and ui_queue.empty() and not ui_busy:
                        try:
                            if self._screen_capture_fn is not None:
                                await _send_screen_frame(update_marks=False)
                            else:
                                grabber = self._screen_grab_fn or ImageGrab.grab
                                raw_img = await asyncio.to_thread(grabber)
                                if delta_detector.should_send(raw_img):
                                    await _send_screen_frame(raw_img=raw_img, update_marks=False)
                        except Exception as exc:
                            logger.debug("Periodic screen frame skipped: %s", exc)
                    await asyncio.sleep(max(0.5, float(self._config.screen_fps_interval_seconds)))

            async def _receive_loop() -> None:
                nonlocal last_activity, done_reason, closing_requested, closing_deadline, interrupt_epoch, turn_audio_done
                while not stop_event.is_set() and not session_done.is_set():
                    async for msg in session.receive():
                        if stop_event.is_set() or session_done.is_set():
                            return

                        if getattr(msg, "go_away", None):
                            _flush_user()
                            _flush_jarvis()
                            await _drain_pending_tools(timeout=1.5)
                            logger.info("Gemini Live GoAway received; ending session cleanly.")
                            done_reason = "go_away"
                            session_done.set()
                            return

                        sc = getattr(msg, "server_content", None)
                        if sc is not None:
                            if getattr(sc, "interrupted", False) is True:
                                interrupt_epoch += 1
                                turn_audio_done = False
                                player.clear()
                                _flush_jarvis()
                                _emit_state(AssistantState.LISTENING)
                                last_activity = time.monotonic()
                                logger.info("Gemini Live interrupted by user voice.")

                            in_tx = getattr(sc, "input_transcription", None)
                            if in_tx and getattr(in_tx, "text", None):
                                last_activity = time.monotonic()
                                user_buf.append(in_tx.text)

                            model_turn = getattr(sc, "model_turn", None)
                            if model_turn and getattr(model_turn, "parts", None):
                                _flush_user()
                                for part in model_turn.parts:
                                    inline = getattr(part, "inline_data", None)
                                    data = getattr(inline, "data", None) if inline else None
                                    if data:
                                        turn_audio_done = False
                                        _emit_state(AssistantState.SPEAKING)
                                        player.enqueue(bytes(data))
                                        last_activity = time.monotonic()

                            out_tx = getattr(sc, "output_transcription", None)
                            if out_tx and getattr(out_tx, "text", None):
                                _flush_user()
                                last_activity = time.monotonic()
                                jarvis_buf.append(out_tx.text)

                            if getattr(sc, "turn_complete", False):
                                _flush_user()
                                _flush_jarvis()
                                if closing_requested:
                                    await _finish_gracefully("user_ended")
                                    return
                                if not player.is_playing:
                                    turn_audio_done = False
                                    _emit_state(AssistantState.LISTENING)
                                else:
                                    turn_audio_done = True

                        tool_call = getattr(msg, "tool_call", None)
                        if tool_call and getattr(tool_call, "function_calls", None):
                            _flush_user()
                            last_activity = time.monotonic()
                            for call in tool_call.function_calls:
                                call_args = dict(getattr(call, "args", None) or {})
                                logger.info("Live Tool Call: %s(%s)", call.name, call_args)
                                if call.name == "end_session":
                                    closing_requested = True
                                    closing_deadline = time.monotonic() + 2.5
                                    _spawn_tool_task(
                                        _send_tool_response_safe(
                                            call, {"ok": True, "closing": True}
                                        )
                                    )
                                elif call.name in _UI_SERIALIZED_TOOLS or (
                                    call.name == "run_extended_tool"
                                    and str(call_args.get("tool_name") or "").strip() in _UI_SERIALIZED_TOOLS
                                ):
                                    ui_queue.put_nowait((call, call_args))
                                else:
                                    _spawn_tool_task(_execute_and_reply(call, call_args))

            async def _idle_watchdog() -> None:
                nonlocal done_reason
                timeout_s = max(10.0, float(self._config.idle_disconnect_seconds))
                while not stop_event.is_set() and not session_done.is_set():
                    await asyncio.sleep(0.25)
                    if closing_requested and time.monotonic() >= closing_deadline:
                        _flush_user()
                        _flush_jarvis()
                        await _finish_gracefully("user_ended")
                        return
                    if player.is_playing or ui_busy or not ui_queue.empty() or pending_tool_tasks:
                        continue
                    if (time.monotonic() - last_activity) >= timeout_s:
                        _flush_user()
                        _flush_jarvis()
                        logger.info("Gemini Live idle timeout (%.0fs); returning to standby.", timeout_s)
                        await _finish_gracefully("idle_timeout")
                        return

            tasks = [
                asyncio.create_task(_send_audio_loop()),
                asyncio.create_task(_send_screen_loop()),
                asyncio.create_task(_ui_worker()),
                asyncio.create_task(_receive_loop()),
                asyncio.create_task(_idle_watchdog()),
            ]
            try:
                while not stop_event.is_set() and not session_done.is_set():
                    done, _pending = await asyncio.wait(
                        tasks, timeout=0.1, return_when=asyncio.FIRST_EXCEPTION
                    )
                    for task in done:
                        if task.exception() is not None:
                            raise task.exception()  # type: ignore[misc]
            finally:
                session_done.set()
                if self._ui_guard is not None and (
                    ui_busy or not ui_queue.empty() or stop_event.is_set()
                ):
                    self._ui_guard.trigger_takeover("session_stopped")
                _flush_user()
                _flush_jarvis()
                for t in list(pending_tool_tasks):
                    t.cancel()
                for task in tasks:
                    task.cancel()
                for task in list(pending_tool_tasks) + tasks:
                    try:
                        await task
                    except (asyncio.CancelledError, Exception):
                        pass
                player.clear()
                if on_level is not None:
                    on_level(0.0)

        logger.info("Gemini Live session closed (%s).", done_reason)
        return done_reason
