"""Dedicated full-resolution Observe-Decide-Act-Verify Vision/Action sub-agent."""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import time
from collections.abc import Callable, Iterable
from contextlib import nullcontext
from typing import Any

import httpx

from jarvis.commands.base import CommandResult, RiskLevel
from jarvis.commands.registry import CommandRegistry
from jarvis.commands.ui_control import UIAutomationGuard
from jarvis.live.quota import GeminiKeyPool
from jarvis.security.safety_gate import DisplayFrameFence, SafetyGate
from jarvis.security.scrubber import scrub_sensitive_text
from jarvis.vision.action_guard import ActionRepeatGuard
from jarvis.vision.dsl import (
    DSLAnnotate,
    DSLClick,
    DSLClickMark,
    DSLConfirm,
    DSLDone,
    DSLFailed,
    DSLHotkey,
    DSLParseError,
    DSLScroll,
    DSLType,
    DSLWait,
    StreamingDSLFeed,
)
from jarvis.vision.screen import capture_screen_jpeg
from jarvis.vision.som import MarkRegistry, collect_screen_marks
from jarvis.vision.ui_tree import get_foreground_window_info

logger = logging.getLogger(__name__)

_AGENT_ALLOWED_ACTIONS: frozenset[str] = frozenset(
    {
        "click_mark",
        "click_text",
        "click_screen",
        "type_text",
        "press_key",
        "scroll_screen",
        "open_app",
        "open_website",
        "spotify_action",
        "browser_action",
        "whatsapp_action",
        "window_control",
        "wait_ms",
        "none",
    }
)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_INLINE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)
_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)

_VISION_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
)
_LOCAL_VLM_TOKENS: tuple[str, ...] = (
    "-vl",
    "vl:",
    "llava",
    "bakllava",
    "minicpm-v",
    "moondream",
    "llama3.2-vision",
    "pixtral",
    "gemma3",
)


def _is_local_vision_model(model_name: str) -> bool:
    """Return True when an Ollama model name supports base64 image inputs."""
    low = (model_name or "").strip().lower()
    if not low:
        return False
    return any(tok in low for tok in _LOCAL_VLM_TOKENS) or bool(re.search(r"vl\b", low))


def _strip_think_tags(raw: str) -> str:
    return _THINK_TAG_RE.sub("", raw or "").strip()


def _is_rate_limit_text(exc: BaseException) -> bool:
    t = str(exc).lower()
    return any(m in t for m in ("resource_exhausted", "rate_limit", "rate limit", "quota", "429"))


def _is_model_not_found(exc: BaseException) -> bool:
    t = str(exc).lower()
    return any(m in t for m in ("404", "not found", "not_found", "no longer available"))


def _is_transient_unavailable(exc: BaseException) -> bool:
    t = str(exc).lower()
    return any(
        m in t
        for m in (
            "503",
            "500",
            "502",
            "504",
            "unavailable",
            "overloaded",
            "high demand",
            "deadline_exceeded",
            "timed out",
            "timeout",
        )
    )


def _strip_json_fences(raw: str) -> str:
    txt = _strip_think_tags(raw)
    if txt.startswith("```"):
        txt = _FENCE_RE.sub("", txt).strip()
    return txt


def _extract_json_object(raw: str) -> dict[str, Any]:
    """Extract the first valid JSON object even when wrapped in <think> tags, fences, or prose."""
    txt = _strip_think_tags(raw)
    if not txt:
        raise ValueError("Empty model response.")
    candidates: list[str] = []
    if txt.startswith("```"):
        candidates.append(_FENCE_RE.sub("", txt).strip())
    for match in _INLINE_FENCE_RE.finditer(txt):
        candidates.append(match.group(1).strip())
    candidates.append(txt)

    for cand in candidates:
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            continue

    decoder = json.JSONDecoder()
    for cand in candidates:
        idx = cand.find("{")
        while idx != -1:
            try:
                parsed, _end = decoder.raw_decode(cand, idx)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass
            idx = cand.find("{", idx + 1)

    raise ValueError("Decision must be a JSON object.")


class VisionActionAgent:
    """Runs a closed-loop full-res Vision/Action task so the voice model stays fast and clean."""

    def __init__(
        self,
        registry_getter: Callable[[], CommandRegistry],
        guard: UIAutomationGuard,
        mark_registry: MarkRegistry,
        *,
        ocr_engine: Any = None,
        browser_cdp: Any = None,
        takeover_monitor: Any = None,
        key_pool: GeminiKeyPool | None = None,
        model: str = "gemini-3.5-flash-lite",
        thinking_budget: int = 1024,
        ollama_base_url: str = "http://127.0.0.1:11434",
        local_thinking_model: str = "qwen3.5:9b",
        local_fast_model: str = "qwen2.5:3b",
        local_thinking_fallback: bool = True,
        vision_provider: str = "auto",
        openrouter_base_url: str = "https://openrouter.ai/api/v1",
        openrouter_model: str = "google/gemini-2.5-flash",
        openrouter_api_key_env: str = "OPENROUTER_API_KEY",
        openrouter_api_key: str = "",
        openrouter_call_fn: Callable[[bytes, str], str] | None = None,
        max_steps_cap: int = 8,
        capture_fn: Callable[[tuple[float, float] | None], tuple[bytes, list[dict[str, Any]], str]] | None = None,
        model_call_fn: Callable[[bytes, str], str] | None = None,
        model_stream_fn: Callable[[bytes, str], Iterable[str]] | None = None,
        local_model_call_fn: Callable[[str], str] | None = None,
        stream_dsl: bool = False,
        safety_gate: SafetyGate | None = None,
        frame_fence: DisplayFrameFence | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._registry_getter = registry_getter
        self._guard = guard
        self._marks = mark_registry
        self._ocr = ocr_engine
        self._cdp = browser_cdp
        self._takeover = takeover_monitor
        self._key_pool = key_pool
        self._model = model
        self._thinking_budget = max(0, int(thinking_budget))
        self._ollama_base_url = ollama_base_url
        self._local_thinking_model = local_thinking_model
        self._local_fast_model = (local_fast_model or "").strip()
        self._local_thinking_fallback = bool(local_thinking_fallback)
        self._vision_provider = (vision_provider or "auto").strip().lower()
        self._openrouter_base_url = (openrouter_base_url or "https://openrouter.ai/api/v1").strip()
        self._openrouter_model = (openrouter_model or "google/gemini-2.5-flash").strip()
        self._openrouter_api_key_env = (openrouter_api_key_env or "OPENROUTER_API_KEY").strip()
        self._openrouter_api_key = (openrouter_api_key or "").strip()
        self._openrouter_call_fn = openrouter_call_fn
        self._max_steps_cap = max(1, int(max_steps_cap))
        self._capture_fn = capture_fn
        self._model_call_fn = model_call_fn
        self._model_stream_fn = model_stream_fn
        self._local_model_call_fn = local_model_call_fn
        self._stream_dsl = bool(stream_dsl)
        self._safety_gate = safety_gate if safety_gate is not None else SafetyGate()
        self._frame_fence = frame_fence
        self._repeat_guard = ActionRepeatGuard()
        self._sleep = sleep_fn
        self._last_brain_used = ""
        self._last_ocr_text = ""

    def _default_capture(
        self, last_click: tuple[float, float] | None
    ) -> tuple[bytes, list[dict[str, Any]], str]:
        ocr_words: list[Any] = []
        self._last_ocr_text = ""
        if self._ocr is not None:
            try:
                ocr_res = self._ocr.recognize_screen()
                ocr_words = list(getattr(ocr_res, "words", []) or [])
                self._last_ocr_text = str(getattr(ocr_res, "text", "") or "").strip()[:1800]
            except Exception as exc:
                logger.debug("VisionActionAgent OCR snapshot skipped: %s", exc)
        ocr_cb = (lambda: ocr_words) if ocr_words else None
        marks = collect_screen_marks(max_marks=60, ocr_fallback_fn=ocr_cb)
        self._marks.update(marks)
        jpeg = capture_screen_jpeg(
            max_width=1920,
            quality=85,
            grid_overlay=True,
            last_click=last_click,
            marks=marks,
        )
        win_info = get_foreground_window_info()
        if isinstance(win_info, dict):
            title = str(win_info.get("title") or "").strip()
            proc = str(win_info.get("process") or "").strip()
            win_title = f"{title} ({proc})" if (title and proc) else (title or proc)
        else:
            win_title = str(win_info or "")
        legend = self._marks.compact_legend(limit=60)
        return (jpeg, legend, win_title)

    def _call_local_thinking_model(
        self,
        prompt_text: str,
        jpeg_bytes: bytes | None = None,
    ) -> str:
        if self._local_model_call_fn is not None:
            return self._local_model_call_fn(prompt_text)

        def _build_user_message(model_name: str, text: str) -> dict[str, Any]:
            msg: dict[str, Any] = {"role": "user", "content": text}
            if jpeg_bytes and _is_local_vision_model(model_name):
                msg["images"] = [base64.b64encode(jpeg_bytes).decode("ascii")]
            return msg

        url = f"{self._ollama_base_url.rstrip('/')}/api/chat"
        if self._guard.aborted:
            raise RuntimeError("aborted")
        primary_prompt = (
            prompt_text
            if _is_local_vision_model(self._local_thinking_model)
            else prompt_text[:2800]
        )
        try:
            resp = httpx.post(
                url,
                json={
                    "model": self._local_thinking_model,
                    "stream": False,
                    "think": False,
                    "format": "json",
                    "keep_alive": "15m",
                    "options": {"temperature": 0.1, "num_predict": 256},
                    "messages": [_build_user_message(self._local_thinking_model, primary_prompt)],
                },
                timeout=20.0,
            )
            resp.raise_for_status()
            data = resp.json()
            return str((data.get("message") or {}).get("content") or "")
        except (httpx.TimeoutException, httpx.HTTPStatusError, httpx.ConnectError) as exc:
            if self._guard.aborted:
                raise RuntimeError("aborted") from exc
            if self._local_fast_model and self._local_fast_model != self._local_thinking_model:
                logger.warning(
                    "VisionActionAgent local model %s failed (%s); retrying with fast model %s.",
                    self._local_thinking_model,
                    exc,
                    self._local_fast_model,
                )
                fast_resp = httpx.post(
                    url,
                    json={
                        "model": self._local_fast_model,
                        "stream": False,
                        "think": False,
                        "format": "json",
                        "keep_alive": "15m",
                        "options": {"temperature": 0.1, "num_predict": 256},
                        "messages": [
                            _build_user_message(self._local_fast_model, prompt_text[:2400])
                        ],
                    },
                    timeout=20.0,
                )
                fast_resp.raise_for_status()
                fast_data = fast_resp.json()
                return str((fast_data.get("message") or {}).get("content") or "")
            raise

    def _has_openrouter_configured(self) -> bool:
        if self._openrouter_call_fn is not None:
            return True
        if self._openrouter_api_key:
            return True
        return bool(os.environ.get(self._openrouter_api_key_env, "").strip())

    def _call_openrouter_vision_model(self, jpeg_bytes: bytes, prompt_text: str) -> str:
        if self._openrouter_call_fn is not None:
            return self._openrouter_call_fn(jpeg_bytes, prompt_text)
        key = self._openrouter_api_key or os.environ.get(self._openrouter_api_key_env, "").strip()
        if not key:
            raise RuntimeError("OpenRouter API key not configured.")
        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        data_url = f"data:image/jpeg;base64,{b64}"
        url = f"{self._openrouter_base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {key}",
            "HTTP-Referer": "https://jarvis.local",
            "X-Title": "Jarvis Desktop",
        }
        payload: dict[str, Any] = {
            "model": self._openrouter_model,
            "temperature": 0.1,
            "max_tokens": 512,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_text},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
        }
        resp = httpx.post(url, headers=headers, json=payload, timeout=35.0)
        if resp.status_code == 400 and "response_format" in (resp.text or "").lower():
            payload_no_fmt = dict(payload)
            payload_no_fmt.pop("response_format", None)
            resp = httpx.post(url, headers=headers, json=payload_no_fmt, timeout=35.0)
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("OpenRouter returned no choices.")
        content = ((choices[0] or {}).get("message") or {}).get("content")
        if isinstance(content, list):
            parts = [
                str(item.get("text") or "")
                for item in content
                if isinstance(item, dict) and item.get("text")
            ]
            return "".join(parts)
        return str(content or "")

    def _call_gemini_vision_models(self, jpeg_bytes: bytes, prompt_text: str) -> tuple[str | None, Exception | None]:
        from google import genai
        from google.genai import types

        pool = self._key_pool
        last_exc: Exception | None = None
        candidate_models: list[str] = []
        for candidate in (self._model, *_VISION_FALLBACK_MODELS):
            name = (candidate or "").strip()
            if name and name not in candidate_models:
                candidate_models.append(name)

        if pool is not None and pool.key_count > 0 and pool.has_available_key():
            attempts = max(1, min(4, pool.key_count))
            tried_keys: set[str] = set()
            key = pool.active_key or pool.next_available_key()
            for attempt in range(attempts):
                if not key or key in tried_keys:
                    break
                tried_keys.add(key)
                rotate_key = False
                try:
                    contents = [
                        types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"),
                        prompt_text,
                    ]
                    client = genai.Client(api_key=key)
                    for model_name in candidate_models:
                        cfg_kwargs: dict[str, Any] = {
                            "response_mime_type": "application/json",
                            "temperature": 0.1,
                        }
                        if self._thinking_budget > 0 and hasattr(types, "ThinkingConfig"):
                            cfg_kwargs["thinking_config"] = types.ThinkingConfig(
                                thinking_budget=self._thinking_budget
                            )
                        try:
                            resp = client.models.generate_content(
                                model=model_name,
                                contents=contents,
                                config=types.GenerateContentConfig(**cfg_kwargs),
                            )
                            self._last_brain_used = "gemini_thinking"
                            return (str(getattr(resp, "text", "") or ""), None)
                        except Exception as inner_exc:
                            low_inner = str(inner_exc).lower()
                            if "thinking" in low_inner and "thinking_config" in cfg_kwargs:
                                cfg_kwargs.pop("thinking_config", None)
                                try:
                                    resp = client.models.generate_content(
                                        model=model_name,
                                        contents=contents,
                                        config=types.GenerateContentConfig(**cfg_kwargs),
                                    )
                                    self._last_brain_used = "gemini_thinking"
                                    return (str(getattr(resp, "text", "") or ""), None)
                                except Exception as retry_exc:
                                    inner_exc = retry_exc
                            if _is_model_not_found(inner_exc) and hasattr(types, "HttpOptions"):
                                beta_client = genai.Client(
                                    api_key=key,
                                    http_options=types.HttpOptions(api_version="v1beta"),
                                )
                                try:
                                    resp = beta_client.models.generate_content(
                                        model=model_name,
                                        contents=contents,
                                        config=types.GenerateContentConfig(**cfg_kwargs),
                                    )
                                    self._last_brain_used = "gemini_thinking"
                                    return (str(getattr(resp, "text", "") or ""), None)
                                except Exception as beta_exc:
                                    if "thinking" in str(beta_exc).lower() and "thinking_config" in cfg_kwargs:
                                        cfg_kwargs.pop("thinking_config", None)
                                        try:
                                            resp = beta_client.models.generate_content(
                                                model=model_name,
                                                contents=contents,
                                                config=types.GenerateContentConfig(**cfg_kwargs),
                                            )
                                            self._last_brain_used = "gemini_thinking"
                                            return (str(getattr(resp, "text", "") or ""), None)
                                        except Exception as beta_retry_exc:
                                            beta_exc = beta_retry_exc
                                    last_exc = beta_exc
                                    if _is_model_not_found(beta_exc):
                                        logger.warning(
                                            "VisionActionAgent model %s not found on v1/v1beta (%s); trying next fallback.",
                                            model_name,
                                            beta_exc,
                                        )
                                        continue
                                    if _is_transient_unavailable(beta_exc):
                                        logger.warning(
                                            "VisionActionAgent model %s temporarily unavailable (%s); trying next fallback.",
                                            model_name,
                                            beta_exc,
                                        )
                                        continue
                                    raise beta_exc
                            if _is_model_not_found(inner_exc):
                                last_exc = inner_exc
                                logger.warning(
                                    "VisionActionAgent model %s not found (%s); trying next fallback.",
                                    model_name,
                                    inner_exc,
                                )
                                continue
                            if _is_transient_unavailable(inner_exc):
                                last_exc = inner_exc
                                logger.warning(
                                    "VisionActionAgent model %s temporarily unavailable (%s); trying next fallback.",
                                    model_name,
                                    inner_exc,
                                )
                                continue
                            raise inner_exc
                except Exception as exc:
                    last_exc = exc
                    logger.warning(
                        "VisionActionAgent Gemini call failed (model=%s, attempt=%d/%d): %s",
                        self._model,
                        attempt + 1,
                        attempts,
                        exc,
                    )
                    if _is_rate_limit_text(exc):
                        pool.mark_rate_limited(key)
                        if pool.key_count > 1 and attempt + 1 < attempts:
                            key = pool.next_available_key()
                            rotate_key = True
                if not rotate_key:
                    break
        return (None, last_exc)

    def _default_model_call(self, jpeg_bytes: bytes, prompt_text: str) -> str:
        provider = self._vision_provider
        last_exc: Exception | None = None

        if provider == "local":
            logger.info(
                "VisionActionAgent using local thinking model directly (%s).",
                self._local_thinking_model,
            )
            local_reply = self._call_local_thinking_model(prompt_text, jpeg_bytes=jpeg_bytes)
            self._last_brain_used = "local_thinking"
            return local_reply

        if provider in ("openrouter", "openai_compat"):
            if self._guard.aborted:
                raise RuntimeError("aborted")
            if self._has_openrouter_configured():
                try:
                    reply = self._call_openrouter_vision_model(jpeg_bytes, prompt_text)
                    self._last_brain_used = "openrouter_vision"
                    return reply
                except Exception as exc:
                    last_exc = exc
                    logger.warning(
                        "VisionActionAgent OpenRouter call failed (model=%s): %s",
                        self._openrouter_model,
                        exc,
                    )
            gem_reply, gem_exc = self._call_gemini_vision_models(jpeg_bytes, prompt_text)
            if gem_reply is not None:
                return gem_reply
            last_exc = gem_exc or last_exc
        else:
            # auto | gemini
            gem_reply, gem_exc = self._call_gemini_vision_models(jpeg_bytes, prompt_text)
            if gem_reply is not None:
                return gem_reply
            last_exc = gem_exc
            if self._guard.aborted:
                raise RuntimeError("aborted")
            if self._has_openrouter_configured():
                try:
                    logger.info(
                        "VisionActionAgent failing over to OpenRouter (%s).",
                        self._openrouter_model,
                    )
                    reply = self._call_openrouter_vision_model(jpeg_bytes, prompt_text)
                    self._last_brain_used = "openrouter_vision"
                    return reply
                except Exception as exc:
                    last_exc = exc
                    logger.warning(
                        "VisionActionAgent OpenRouter failover failed (model=%s): %s",
                        self._openrouter_model,
                        exc,
                    )

        if self._guard.aborted:
            raise RuntimeError("aborted")
        if self._local_thinking_fallback:
            logger.info(
                "VisionActionAgent falling back to local thinking model (%s).",
                self._local_thinking_model,
            )
            local_reply = self._call_local_thinking_model(prompt_text, jpeg_bytes=jpeg_bytes)
            self._last_brain_used = "local_thinking"
            return local_reply

        raise last_exc or RuntimeError("No vision provider available for VisionActionAgent.")

    def _build_prompt(
        self,
        goal: str,
        active_window: str,
        marks: list[dict[str, Any]],
        history: list[dict[str, Any]],
        cdp_tabs: list[dict[str, Any]],
    ) -> str:
        tabs_note = (
            json.dumps([{"title": t.get("title", ""), "url": t.get("url", "")} for t in cdp_tabs[:6]])
            if cdp_tabs
            else "none (CDP not connected)"
        )
        safe_marks = [
            {**m, "name": scrub_sensitive_text(str(m.get("name") or ""))}
            for m in marks[:45]
        ]
        safe_ocr = scrub_sensitive_text(self._last_ocr_text) if self._last_ocr_text else ""
        ocr_block = (
            f"VISIBLE SCREEN TEXT (OCR):\n{safe_ocr}\n"
            if safe_ocr
            else ""
        )
        return (
            "You are Jarvis's high-precision desktop Vision & Thinking agent.\n"
            "Inspect the full-resolution screenshot (with numbered Set-of-Mark boxes [1]..[N], "
            "0-1000 coordinate grid, and red CLICK crosshair from the last click if any) and choose "
            "the SINGLE best next action to achieve the goal.\n\n"
            f"GOAL: {goal}\n"
            f"ACTIVE WINDOW: {active_window or 'unknown'}\n"
            f"CDP BROWSER TABS: {tabs_note}\n"
            f"MARKS: {json.dumps(safe_marks)}\n"
            f"{ocr_block}"
            f"HISTORY: {json.dumps(history[-6:])}\n\n"
            "Return ONLY one JSON object:\n"
            '{"status": "continue"|"done"|"failed"|"needs_confirmation", '
            '"action": "click_mark"|"click_text"|"click_screen"|"type_text"|"press_key"|"scroll_screen"|'
            '"open_app"|"open_website"|"spotify_action"|"browser_action"|"whatsapp_action"|'
            '"window_control"|"wait_ms"|"none", '
            '"args": {}, "summary": "brief 1-sentence reason or user-facing result"}\n\n'
            "Rules:\n"
            "- Prefer native actions first: spotify_action for Spotify, whatsapp_action for WhatsApp, "
            "open_website(site, query) for web searches, browser_action when CDP tabs are connected.\n"
            "- ALWAYS include expected_name when calling click_mark(mark_id=..., expected_name='...') so the target self-verifies.\n"
            "- Prefer click_mark or click_text(query=..., double_click=...) over raw click_screen(x, y).\n"
            "- Verify the red CLICK crosshair or changed screen state BEFORE returning status='done'.\n"
            "- If the goal asks to write/compare notes in Notepad or an editor, ALWAYS call type_text before 'done'.\n"
            "- Never click window Minimize, Maximize, or Close buttons unless the goal explicitly asks to minimize or close a window.\n"
            "- Never auto-send messages or bypass purchases/deletes; return status='needs_confirmation' with a clear question."
        )

    def _default_model_stream(self, jpeg_bytes: bytes, prompt_text: str) -> Iterable[str]:
        pool = self._key_pool
        if (
            self._vision_provider in ("auto", "gemini")
            and pool is not None
            and pool.key_count > 0
            and pool.has_available_key()
        ):
            key = pool.active_key or pool.next_available_key()
            if key:
                try:
                    from google import genai
                    from google.genai import types

                    client = genai.Client(api_key=key)
                    contents = [
                        types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"),
                        prompt_text,
                    ]
                    stream = client.models.generate_content_stream(
                        model=self._model,
                        contents=contents,
                        config=types.GenerateContentConfig(temperature=0.1),
                    )
                    self._last_brain_used = "gemini_stream_dsl"
                    for chunk in stream:
                        txt = str(getattr(chunk, "text", "") or "")
                        if txt:
                            yield txt
                    return
                except Exception as exc:
                    logger.debug("Gemini DSL stream failed; falling back (%s).", exc)
        if self._has_openrouter_configured() and self._openrouter_call_fn is None:
            key = self._openrouter_api_key or os.environ.get(self._openrouter_api_key_env, "").strip()
            if key:
                try:
                    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
                    url = f"{self._openrouter_base_url.rstrip('/')}/chat/completions"
                    headers = {
                        "Authorization": f"Bearer {key}",
                        "HTTP-Referer": "https://jarvis.local",
                        "X-Title": "Jarvis Desktop",
                    }
                    payload = {
                        "model": self._openrouter_model,
                        "temperature": 0.1,
                        "max_tokens": 256,
                        "stream": True,
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": prompt_text},
                                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                                ],
                            }
                        ],
                    }
                    self._last_brain_used = "openrouter_stream_dsl"
                    with httpx.stream("POST", url, headers=headers, json=payload, timeout=35.0) as resp:
                        resp.raise_for_status()
                        for line in resp.iter_lines():
                            if not line or not line.startswith("data:"):
                                continue
                            raw_data = line[5:].strip()
                            if raw_data == "[DONE]":
                                break
                            try:
                                evt = json.loads(raw_data)
                                delta = (((evt.get("choices") or [{}])[0]).get("delta") or {}).get("content")
                                if delta:
                                    yield str(delta)
                            except Exception:
                                continue
                    return
                except Exception as exc:
                    logger.debug("OpenRouter DSL stream failed; falling back (%s).", exc)
        yield self._default_model_call(jpeg_bytes, prompt_text)

    def _build_dsl_prompt(
        self,
        goal: str,
        active_window: str,
        marks: list[dict[str, Any]],
        history: list[dict[str, Any]],
        *,
        guide_mode: bool = False,
    ) -> str:
        safe_marks = [
            {**m, "name": scrub_sensitive_text(str(m.get("name") or ""))}
            for m in marks[:45]
        ]
        mode_rule = (
            "GUIDE MODE ONLY: Emit ONLY circle/arrow/box/platter/done/failed/confirm — NEVER click/type/hotkey/scroll."
            if guide_mode
            else "Emit one short command per line terminated by newline (line N executes immediately)."
        )
        return (
            "You are Jarvis's line-streaming Vision & Action controller.\n"
            f"{mode_rule}\n"
            "Allowed DSL lines:\n"
            "  click_mark <id> [left|right] [double] : <expected_name>\n"
            "  click <x>,<y> [left|right] [double] : <label>\n"
            "  type [enter:]<text>\n"
            "  hotkey <combo>\n"
            "  scroll <up|down> [1-10]\n"
            "  wait <seconds>\n"
            "  circle <x>,<y>,<r> : <label>\n"
            "  arrow <x1>,<y1>,<x2>,<y2> : <label>\n"
            "  box <x1>,<y1>,<x2>,<y2> : <label>\n"
            "  platter <x1>,<y1>,<x2>,<y2> : <label>\n"
            "  confirm <question>\n"
            "  done <brief summary>\n"
            "  failed <brief reason>\n\n"
            f"GOAL: {goal}\n"
            f"ACTIVE WINDOW: {active_window or 'unknown'}\n"
            f"MARKS: {json.dumps(safe_marks)}\n"
            f"HISTORY: {json.dumps(history[-6:])}\n"
        )

    def _sleep_abortable(self, seconds: float) -> bool:
        remaining_ms = max(0, int(round(seconds * 1000)))
        while remaining_ms > 0:
            if self._guard.aborted:
                return False
            chunk = min(25, remaining_ms)
            self._sleep(chunk / 1000.0)
            remaining_ms -= chunk
        return not self._guard.aborted

    def _map_dsl_to_tool(self, cmd: Any, *, guide_active: bool) -> tuple[str, dict[str, Any]]:
        if isinstance(cmd, DSLClickMark):
            if guide_active:
                return (
                    "highlight_screen",
                    {"mark_id": cmd.mark_id, "shape": "circle", "label": cmd.expected_name},
                )
            args: dict[str, Any] = {"mark_id": cmd.mark_id, "button": cmd.button, "double_click": cmd.double_click}
            if cmd.expected_name:
                args["expected_name"] = cmd.expected_name
            return ("click_mark", args)
        if isinstance(cmd, DSLClick):
            if guide_active:
                return (
                    "highlight_screen",
                    {"x": cmd.x, "y": cmd.y, "shape": "arrow", "label": cmd.target_description},
                )
            return (
                "click_screen",
                {
                    "x": cmd.x,
                    "y": cmd.y,
                    "button": cmd.button,
                    "double_click": cmd.double_click,
                    "target_description": cmd.target_description or "target",
                },
            )
        if isinstance(cmd, DSLType):
            return ("type_text", {"text": cmd.text, "press_enter": cmd.press_enter})
        if isinstance(cmd, DSLHotkey):
            return ("press_key", {"keys": cmd.keys})
        if isinstance(cmd, DSLScroll):
            args = {"direction": cmd.direction, "amount": cmd.amount}
            if cmd.x is not None and cmd.y is not None:
                args["x"], args["y"] = cmd.x, cmd.y
            return ("scroll_screen", args)
        if isinstance(cmd, DSLAnnotate):
            return (
                "highlight_screen",
                {
                    "x": (cmd.left + cmd.right) / 2.0,
                    "y": (cmd.top + cmd.bottom) / 2.0,
                    "shape": cmd.shape,
                    "label": cmd.label,
                },
            )
        return ("none", {})

    def run(
        self,
        goal: str,
        *,
        max_steps: int = 6,
        confirmed: bool = False,
        mode: str = "drive",
    ) -> CommandResult:
        clean_goal = (goal or "").strip()
        if not clean_goal:
            return CommandResult(success=False, spoken_response="Please tell me what screen task to run, sir.")
        if not self._guard.enabled:
            return CommandResult(
                success=False,
                spoken_response="Screen clicks and typing are currently disabled in the tray menu, sir.",
            )

        guide_active = self._guard.guide_mode or (mode or "").strip().lower() == "guide"
        steps_limit = max(1, min(self._max_steps_cap, int(max_steps)))
        capture_fn = self._capture_fn or self._default_capture
        model_fn = self._model_call_fn or self._default_model_call
        use_stream = self._model_stream_fn is not None or (
            self._stream_dsl and self._model_call_fn is None
        )
        registry = self._registry_getter()
        fence = (
            self._frame_fence
            if (self._frame_fence is not None and (self._capture_fn is None or self._frame_fence is not None))
            else None
        )

        self._last_brain_used = ""
        self._repeat_guard.reset()
        self._guard.clear_takeover()
        scope = (
            self._takeover.activity_scope()
            if self._takeover is not None
            else nullcontext()
        )
        history: list[dict[str, Any]] = []
        last_click: tuple[float, float] | None = None

        with scope:
            for step_idx in range(steps_limit):
                if self._guard.aborted:
                    reason = self._guard.abort_reason or "user takeover"
                    return CommandResult(
                        success=False,
                        spoken_response=f"Stopped screen task — you took control ({reason}), sir.",
                        data={"aborted": True, "abort_reason": reason, "steps": history},
                    )

                try:
                    jpeg, legend, active_win = capture_fn(last_click)
                except Exception as exc:
                    logger.warning("VisionActionAgent capture failed: %s", exc)
                    return CommandResult(
                        success=False,
                        spoken_response="I couldn't capture the screen for that task, sir.",
                        data={"steps": history, "error": str(exc)},
                    )
                expected_identity = fence.snapshot() if fence is not None else None

                if use_stream:
                    stream_fn = self._model_stream_fn or self._default_model_stream
                    dsl_prompt = self._build_dsl_prompt(
                        clean_goal, active_win, legend, history, guide_mode=guide_active
                    )
                    feed = StreamingDSLFeed()
                    raw_chunks: list[str] = []
                    decided_mode = ""  # "dsl" | "json"
                    executed_click_in_frame = False
                    try:
                        for chunk in stream_fn(jpeg, dsl_prompt):
                            if self._guard.aborted:
                                reason = self._guard.abort_reason or "user takeover"
                                return CommandResult(
                                    success=False,
                                    spoken_response=f"Stopped screen task — you took control ({reason}), sir.",
                                    data={"aborted": True, "abort_reason": reason, "steps": history},
                                )
                            text_chunk = str(chunk or "")
                            if not text_chunk:
                                continue
                            raw_chunks.append(text_chunk)
                            if not decided_mode:
                                stripped = "".join(raw_chunks).lstrip()
                                if not stripped:
                                    continue
                                decided_mode = "json" if stripped.startswith("{") else "dsl"
                            if decided_mode == "json":
                                continue
                            cmds = feed.feed(text_chunk)
                            for cmd in cmds:
                                if isinstance(cmd, DSLDone):
                                    out_data: dict[str, Any] = {
                                        "steps": history,
                                        "count": len(history),
                                        "brain_used": self._last_brain_used or "stream_dsl",
                                        "stream_dsl": True,
                                    }
                                    if guide_active:
                                        out_data["guide_mode"] = True
                                    if last_click is not None:
                                        out_data["x"], out_data["y"] = last_click
                                    return CommandResult(
                                        success=True,
                                        spoken_response=cmd.summary or "Done with that screen task, sir.",
                                        data=out_data,
                                    )
                                if isinstance(cmd, DSLFailed):
                                    return CommandResult(
                                        success=False,
                                        spoken_response=cmd.reason or "I couldn't complete that screen task, sir.",
                                        data={
                                            "steps": history,
                                            "count": len(history),
                                            "brain_used": self._last_brain_used or "stream_dsl",
                                            "stream_dsl": True,
                                        },
                                    )
                                if isinstance(cmd, DSLConfirm):
                                    return CommandResult(
                                        success=False,
                                        spoken_response=cmd.prompt,
                                        data={
                                            "needs_confirmation": True,
                                            "prompt": cmd.prompt,
                                            "steps": history,
                                            "stream_dsl": True,
                                        },
                                    )
                                if isinstance(cmd, DSLWait):
                                    if not self._sleep_abortable(cmd.ms / 1000.0):
                                        reason = self._guard.abort_reason or "user takeover"
                                        return CommandResult(
                                            success=False,
                                            spoken_response=f"Stopped screen task — you took control ({reason}), sir.",
                                            data={"aborted": True, "abort_reason": reason, "steps": history},
                                        )
                                    history.append({"step": len(history) + 1, "action": "wait_ms", "ok": True, "ms": cmd.ms})
                                    continue

                                tool_name, tool_args = self._map_dsl_to_tool(cmd, guide_active=guide_active)
                                if tool_name == "none":
                                    continue
                                is_click_tool = tool_name in ("click_mark", "click_screen", "click_ui_element")
                                if is_click_tool and executed_click_in_frame:
                                    # Enforce up-to-next-look: never run a blind second click on the same frame.
                                    history.append({
                                        "step": len(history) + 1,
                                        "action": tool_name,
                                        "ok": False,
                                        "message": "deferred until fresh screenshot",
                                    })
                                    break
                                if guide_active and tool_name in ("type_text", "press_key", "scroll_screen"):
                                    history.append({
                                        "step": len(history) + 1,
                                        "action": tool_name,
                                        "ok": False,
                                        "message": "blocked in guide mode",
                                    })
                                    continue
                                if fence is not None and not guide_active and tool_name != "highlight_screen":
                                    ok_f, reason_f = fence.verify(expected_identity)
                                    if not ok_f:
                                        return CommandResult(
                                            success=False,
                                            spoken_response=f"Paused before acting: {reason_f}, sir.",
                                            data={"fence_aborted": True, "reason": reason_f, "steps": history},
                                        )
                                plugin = registry.get(tool_name)
                                if plugin is None:
                                    history.append({"step": len(history) + 1, "action": tool_name, "ok": False, "message": f"{tool_name} unavailable"})
                                    continue
                                if confirmed and "confirmed" not in tool_args:
                                    tool_args["confirmed"] = True
                                sig = self._repeat_guard.build_signature(
                                    tool_name,
                                    tool_args,
                                    window_id=str(getattr(expected_identity, "hwnd", "") or ""),
                                )
                                if not guide_active and tool_name != "highlight_screen" and self._repeat_guard.is_blocked_repeat(sig):
                                    history.append({"step": len(history) + 1, "action": tool_name, "ok": False, "message": "blocked repeat after no change"})
                                    continue
                                res = plugin.execute(tool_args)
                                if not res.success and res.data and res.data.get("needs_confirmation"):
                                    prompt_msg = str(res.data.get("prompt") or res.spoken_response)
                                    return CommandResult(
                                        success=False,
                                        spoken_response=prompt_msg,
                                        data={"needs_confirmation": True, "prompt": prompt_msg, "steps": history},
                                    )
                                entry_s: dict[str, Any] = {
                                    "step": len(history) + 1,
                                    "action": tool_name,
                                    "ok": res.success,
                                    "message": res.spoken_response,
                                    "stream_dsl": True,
                                }
                                if isinstance(res.data, dict) and "x" in res.data and "y" in res.data:
                                    try:
                                        last_click = (float(res.data["x"]), float(res.data["y"]))
                                        entry_s["x"], entry_s["y"] = last_click
                                    except (TypeError, ValueError):
                                        pass
                                history.append(entry_s)
                                if is_click_tool:
                                    executed_click_in_frame = True
                        if decided_mode == "dsl":
                            for cmd in feed.flush():
                                if isinstance(cmd, DSLDone):
                                    out_data = {
                                        "steps": history,
                                        "count": len(history),
                                        "brain_used": self._last_brain_used or "stream_dsl",
                                        "stream_dsl": True,
                                    }
                                    if guide_active:
                                        out_data["guide_mode"] = True
                                    if last_click is not None:
                                        out_data["x"], out_data["y"] = last_click
                                    return CommandResult(
                                        success=True,
                                        spoken_response=cmd.summary or "Done with that screen task, sir.",
                                        data=out_data,
                                    )
                                if isinstance(cmd, DSLFailed):
                                    return CommandResult(
                                        success=False,
                                        spoken_response=cmd.reason or "I couldn't complete that screen task, sir.",
                                        data={"steps": history, "count": len(history), "stream_dsl": True},
                                    )
                                if isinstance(cmd, DSLConfirm):
                                    return CommandResult(
                                        success=False,
                                        spoken_response=cmd.prompt,
                                        data={"needs_confirmation": True, "prompt": cmd.prompt, "steps": history, "stream_dsl": True},
                                    )
                                tool_name, tool_args = self._map_dsl_to_tool(cmd, guide_active=guide_active)
                                if tool_name != "none":
                                    if guide_active and tool_name in ("type_text", "press_key", "scroll_screen"):
                                        continue
                                    plugin = registry.get(tool_name)
                                    if plugin is not None:
                                        if confirmed and "confirmed" not in tool_args:
                                            tool_args["confirmed"] = True
                                        res = plugin.execute(tool_args)
                                        history.append({
                                            "step": len(history) + 1,
                                            "action": tool_name,
                                            "ok": res.success,
                                            "message": res.spoken_response,
                                            "stream_dsl": True,
                                        })
                            if self._guard.dry_run:
                                return CommandResult(
                                    success=True,
                                    spoken_response="Dry-run preview: streamed DSL plan evaluated, sir.",
                                    data={"dry_run": True, "steps": history, "count": len(history), "stream_dsl": True},
                                )
                            if not self._sleep_abortable(0.35):
                                reason = self._guard.abort_reason or "user takeover"
                                return CommandResult(
                                    success=False,
                                    spoken_response=f"Stopped screen task — you took control ({reason}), sir.",
                                    data={"aborted": True, "abort_reason": reason, "steps": history},
                                )
                            continue
                        if decided_mode == "json":
                            decision = _extract_json_object("".join(raw_chunks))
                        else:
                            decision = {"status": "continue", "action": "none"}
                    except (DSLParseError, Exception) as exc:
                        if self._guard.aborted:
                            reason = self._guard.abort_reason or "user takeover"
                            return CommandResult(
                                success=False,
                                spoken_response=f"Stopped screen task — you took control ({reason}), sir.",
                                data={"aborted": True, "abort_reason": reason, "steps": history},
                            )
                        logger.warning("VisionActionAgent DSL stream error on step %d: %s", step_idx + 1, exc)
                        return CommandResult(
                            success=False,
                            spoken_response="The vision agent hit an error reading that screen, sir.",
                            data={"steps": history, "error": str(exc)},
                        )
                    # If JSON fallback was triggered inside stream mode, reuse `decision` below.
                    cdp_tabs = []
                else:
                    cdp_tabs = []
                    if self._cdp is not None:
                        try:
                            if self._cdp.is_connected():
                                cdp_tabs = self._cdp.list_tabs()
                        except Exception:
                            cdp_tabs = []

                    prompt = self._build_prompt(clean_goal, active_win, legend, history, cdp_tabs)
                    try:
                        raw_reply = model_fn(jpeg, prompt)
                        decision = _extract_json_object(raw_reply)
                    except Exception as exc:
                        if self._guard.aborted:
                            reason = self._guard.abort_reason or "user takeover"
                            return CommandResult(
                                success=False,
                                spoken_response=f"Stopped screen task — you took control ({reason}), sir.",
                                data={"aborted": True, "abort_reason": reason, "steps": history},
                            )
                        logger.warning("VisionActionAgent step %d parse/model error: %s", step_idx + 1, exc)
                        return CommandResult(
                            success=False,
                            spoken_response="The vision agent hit an error reading that screen, sir.",
                            data={"steps": history, "error": str(exc)},
                        )
                if self._guard.aborted:
                    reason = self._guard.abort_reason or "user takeover"
                    return CommandResult(
                        success=False,
                        spoken_response=f"Stopped screen task — you took control ({reason}), sir.",
                        data={"aborted": True, "abort_reason": reason, "steps": history},
                    )

                status = str(decision.get("status") or "continue").strip().lower()
                action = str(decision.get("action") or "none").strip()
                action_args = decision.get("args")
                if not isinstance(action_args, dict):
                    action_args = {}
                else:
                    action_args = dict(action_args)
                summary = str(decision.get("summary") or "").strip()

                if status == "done":
                    out_data: dict[str, Any] = {
                        "steps": history,
                        "count": len(history),
                        "brain_used": self._last_brain_used,
                    }
                    if last_click is not None:
                        out_data["x"], out_data["y"] = last_click
                    return CommandResult(
                        success=True,
                        spoken_response=summary or "Done with that screen task, sir.",
                        data=out_data,
                    )

                if status == "failed":
                    return CommandResult(
                        success=False,
                        spoken_response=summary or "I couldn't complete that screen task, sir.",
                        data={"steps": history, "count": len(history), "brain_used": self._last_brain_used},
                    )

                if status == "needs_confirmation":
                    prompt_msg = summary or "Shall I proceed with that sensitive step, sir?"
                    return CommandResult(
                        success=False,
                        spoken_response=prompt_msg,
                        data={"needs_confirmation": True, "prompt": prompt_msg, "steps": history},
                    )

                if action not in _AGENT_ALLOWED_ACTIONS:
                    history.append({"step": step_idx + 1, "action": action, "ok": False, "message": "disallowed action"})
                    continue

                if action == "none":
                    continue

                if action == "wait_ms":
                    try:
                        ms = max(0, min(1500, int(action_args.get("ms", 300))))
                    except (TypeError, ValueError):
                        ms = 300
                    if not self._sleep_abortable(ms / 1000.0):
                        reason = self._guard.abort_reason or "user takeover"
                        return CommandResult(
                            success=False,
                            spoken_response=f"Stopped screen task — you took control ({reason}), sir.",
                            data={"aborted": True, "abort_reason": reason, "steps": history},
                        )
                    history.append({"step": step_idx + 1, "action": "wait_ms", "ok": True, "ms": ms})
                    continue

                target_tool = "read_screen_text" if action == "click_text" else action
                if action == "click_text":
                    action_args["action"] = "click_text"
                if guide_active and target_tool in ("click_mark", "click_screen", "click_ui_element"):
                    target_tool = "highlight_screen"
                    action_args = {
                        k: action_args[k]
                        for k in ("mark_id", "x", "y", "name", "window", "label")
                        if k in action_args
                    }
                    action_args.setdefault("shape", "circle")
                elif guide_active and target_tool in ("type_text", "press_key", "scroll_screen"):
                    history.append({
                        "step": step_idx + 1,
                        "action": action,
                        "ok": False,
                        "message": "blocked in guide mode",
                    })
                    continue

                if fence is not None and not guide_active and target_tool not in ("highlight_screen", "none"):
                    ok_f, reason_f = fence.verify(expected_identity)
                    if not ok_f:
                        return CommandResult(
                            success=False,
                            spoken_response=f"Paused before acting: {reason_f}, sir.",
                            data={"fence_aborted": True, "reason": reason_f, "steps": history},
                        )

                plugin = registry.get(target_tool)
                if plugin is None:
                    history.append({"step": step_idx + 1, "action": action, "ok": False, "message": f"{target_tool} unavailable"})
                    continue

                if plugin.spec.risk == RiskLevel.DISABLED:
                    history.append({"step": step_idx + 1, "action": action, "ok": False, "message": "disabled for safety"})
                    continue

                if plugin.spec.risk == RiskLevel.CONFIRM and not confirmed and action_args.get("confirmed") is not True:
                    prompt_msg = plugin.confirm_prompt(action_args)
                    return CommandResult(
                        success=False,
                        spoken_response=prompt_msg,
                        data={"needs_confirmation": True, "prompt": prompt_msg, "steps": history},
                    )

                if confirmed and "confirmed" not in action_args:
                    action_args["confirmed"] = True

                if self._guard.aborted:
                    reason = self._guard.abort_reason or "user takeover"
                    return CommandResult(
                        success=False,
                        spoken_response=f"Stopped screen task — you took control ({reason}), sir.",
                        data={"aborted": True, "abort_reason": reason, "steps": history},
                    )

                sig = self._repeat_guard.build_signature(
                    target_tool,
                    action_args,
                    window_id=str(getattr(expected_identity, "hwnd", "") or ""),
                )
                if not guide_active and target_tool != "highlight_screen" and self._repeat_guard.is_blocked_repeat(sig):
                    history.append({
                        "step": step_idx + 1,
                        "action": action,
                        "ok": False,
                        "message": "blocked duplicate action after no visible change",
                    })
                    continue

                res = plugin.execute(action_args)
                if not res.success and res.data and res.data.get("needs_confirmation"):
                    prompt_msg = str(res.data.get("prompt") or res.spoken_response)
                    return CommandResult(
                        success=False,
                        spoken_response=prompt_msg,
                        data={"needs_confirmation": True, "prompt": prompt_msg, "steps": history},
                    )
                if isinstance(res.data, dict) and res.data.get("scroll_verified") is False:
                    self._repeat_guard.record_attempt(sig, changed=False)
                elif res.success:
                    self._repeat_guard.record_attempt(sig, changed=True)

                entry: dict[str, Any] = {
                    "step": step_idx + 1,
                    "action": action,
                    "ok": res.success,
                    "message": res.spoken_response,
                }
                if isinstance(res.data, dict) and "x" in res.data and "y" in res.data:
                    try:
                        last_click = (float(res.data["x"]), float(res.data["y"]))
                        entry["x"], entry["y"] = last_click
                    except (TypeError, ValueError):
                        pass
                history.append(entry)

                if self._guard.dry_run:
                    return CommandResult(
                        success=True,
                        spoken_response=f"Dry-run preview: {summary or res.spoken_response}",
                        data={"dry_run": True, "steps": history, "count": len(history)},
                    )

                wait_s = 0.65 if action in ("open_app", "open_website", "spotify_action") else 0.35
                if not self._sleep_abortable(wait_s):
                    reason = self._guard.abort_reason or "user takeover"
                    return CommandResult(
                        success=False,
                        spoken_response=f"Stopped screen task — you took control ({reason}), sir.",
                        data={"aborted": True, "abort_reason": reason, "steps": history},
                    )

        out_data = {
            "steps": history,
            "count": len(history),
            "max_steps_reached": True,
            "brain_used": self._last_brain_used,
        }
        if last_click is not None:
            out_data["x"], out_data["y"] = last_click
        return CommandResult(
            success=False,
            spoken_response=f"I completed {len(history)} steps on that task, sir, and stopped at the step limit.",
            data=out_data,
        )
