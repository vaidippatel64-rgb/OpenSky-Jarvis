"""Resilient HTTP client for local Ollama structured JSON routing."""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from jarvis.brain.persona import JARVIS_SYSTEM_PROMPT, OFFLINE_REPLY
from jarvis.config import OllamaConfig

logger = logging.getLogger(__name__)

_DECISION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string"},
        "args": {"type": "object"},
        "reply": {"type": "string"},
    },
    "required": ["action", "args", "reply"],
}

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.DOTALL)


@dataclass(frozen=True)
class LLMDecision:
    action: str
    args: dict[str, Any] = field(default_factory=dict)
    reply: str = ""
    offline: bool = False


_DEEP_REASONING_KEYWORDS: tuple[str, ...] = (
    "explain",
    "derive",
    "prove",
    "analyze",
    "compare",
    "architecture",
    "debug",
    "refactor",
    "step by step",
    "write code",
    "summarize",
    "essay",
    "plan",
)


class OllamaClient:
    """Talks to local Ollama (with dual-model escalation) or optional OpenAI-compatible BYOM."""

    def __init__(
        self,
        config: OllamaConfig,
        http_client: httpx.Client | None = None,
        system_prompt: str = JARVIS_SYSTEM_PROMPT,
        learned_context_fn: Callable[[], str] | None = None,
        active_app_fn: Callable[[], dict[str, str]] | None = None,
        language_instruction_fn: Callable[[], str] | None = None,
    ) -> None:
        self._config = config
        self._base_url = config.base_url.rstrip("/")
        self._external_client = http_client
        self._system_prompt = system_prompt
        self._learned_context_fn = learned_context_fn
        self._active_app_fn = active_app_fn
        self._language_instruction_fn = language_instruction_fn
        self._installed_models_cache: list[str] | None = None

    def set_system_prompt(self, prompt: str) -> None:
        self._system_prompt = prompt

    def select_model(self, utterance: str, available_models: list[str] | None = None) -> str:
        fast = self._config.model
        deep = str(getattr(self._config, "deep_model", "") or "").strip()
        if not deep or not getattr(self._config, "auto_escalate_deep", True):
            return fast
        low = (utterance or "").strip().lower()
        is_complex = len(low.split()) >= 14 or any(kw in low for kw in _DEEP_REASONING_KEYWORDS)
        if not is_complex:
            return fast
        if available_models is None:
            return deep if self._installed_models_cache is None or any(
                m.lower().startswith(deep.lower().split(":")[0]) for m in self._installed_models_cache
            ) else fast
        has_deep = any(m.lower() == deep.lower() or m.lower().startswith(f"{deep.lower()}:") for m in available_models)
        return deep if has_deep else fast

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        url = f"{self._base_url}{path}"
        if self._external_client is not None:
            return self._external_client.request(method, url, **kwargs)
        with httpx.Client() as client:
            return client.request(method, url, **kwargs)

    def is_available(self) -> bool:
        try:
            resp = self._request("GET", "/api/tags", timeout=2.0)
            return resp.status_code == 200
        except Exception:
            return False

    def has_model(self) -> bool:
        try:
            resp = self._request("GET", "/api/tags", timeout=2.0)
            resp.raise_for_status()
            models = resp.json().get("models", [])
            target = self._config.model.lower()
            for item in models:
                name = str(item.get("name", "")).lower()
                if name == target or name.startswith(f"{target}:"):
                    return True
            return False
        except Exception:
            return False

    def warmup(self) -> bool:
        """Preload the configured Ollama model into memory silently."""
        try:
            resp = self._request(
                "POST",
                "/api/chat",
                json={
                    "model": self._config.model,
                    "messages": [],
                    "keep_alive": self._config.keep_alive,
                },
                timeout=15.0,
            )
            return resp.status_code == 200
        except Exception:
            return False

    def decide(
        self,
        utterance: str,
        tools: list[dict[str, Any]],
        history: list[dict[str, str]] | None = None,
    ) -> LLMDecision:
        """Ask Ollama to pick a registered tool or reply concisely as Jarvis."""
        learned_block = ""
        if self._learned_context_fn is not None:
            try:
                learned_text = (self._learned_context_fn() or "").strip()
                if learned_text:
                    learned_block = f"\nLearned Rules & Workflows:\n{learned_text}\n"
            except Exception as exc:
                logger.debug("Could not load learned context for Ollama: %s", exc)
        app_block = ""
        if self._active_app_fn is not None:
            try:
                info = self._active_app_fn() or {}
                if info.get("title") or info.get("process"):
                    app_block = f"\nActive App: {info.get('process', '')} — {info.get('title', '')}\n"
            except Exception:
                pass
        lang_block = ""
        if self._language_instruction_fn is not None:
            try:
                lt = (self._language_instruction_fn() or "").strip()
                if lt:
                    lang_block = f"\nLanguage Mode:\n{lt}\n"
            except Exception:
                pass
        system_content = (
            f"{self._system_prompt}{learned_block}{app_block}{lang_block}\nAvailable tools:\n"
            f"{json.dumps(tools, ensure_ascii=False)}"
        )
        messages: list[dict[str, str]] = [{"role": "system", "content": system_content}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": utterance})

        provider = str(getattr(self._config, "provider", "ollama") or "ollama").strip().lower()
        if provider == "openai_compatible":
            oai_base = str(getattr(self._config, "openai_base_url", "") or "").rstrip("/")
            oai_model = str(getattr(self._config, "openai_model", "") or self._config.model)
            key_env = str(getattr(self._config, "openai_api_key_env", "OPENAI_API_KEY") or "OPENAI_API_KEY")
            api_key = os.environ.get(key_env, "").strip()
            if not oai_base:
                return LLMDecision(action="reply", reply="BYOM openai_base_url is not configured yet, sir.", offline=True)
            headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
            oai_url = f"{oai_base}/chat/completions"
            oai_payload = {
                "model": oai_model,
                "messages": messages,
                "temperature": 0.3,
                "response_format": {"type": "json_object"},
            }
            try:
                if self._external_client is not None:
                    resp = self._external_client.post(oai_url, json=oai_payload, headers=headers, timeout=self._config.timeout_seconds)
                else:
                    with httpx.Client() as client:
                        resp = client.post(oai_url, json=oai_payload, headers=headers, timeout=self._config.timeout_seconds)
                resp.raise_for_status()
                raw_content = resp.json()["choices"][0]["message"]["content"]
                return _parse_decision(raw_content)
            except Exception as exc:
                logger.warning("BYOM OpenAI-compatible request failed: %s", exc)
                return LLMDecision(action="reply", reply=OFFLINE_REPLY, offline=True)

        chosen_model = self.select_model(utterance)
        payload: dict[str, Any] = {
            "model": chosen_model,
            "messages": messages,
            "stream": False,
            "format": _DECISION_SCHEMA,
            "keep_alive": self._config.keep_alive,
            "options": {"temperature": 0.3, "num_predict": 140},
        }

        try:
            resp = self._request(
                "POST",
                "/api/chat",
                json=payload,
                timeout=self._config.timeout_seconds,
            )
            resp.raise_for_status()
            body = resp.json()
            raw_content = body.get("message", {}).get("content", "")
            return _parse_decision(raw_content)
        except httpx.ConnectError:
            logger.warning("Ollama is not reachable at %s.", self._base_url)
            return LLMDecision(action="reply", reply=OFFLINE_REPLY, offline=True)
        except httpx.TimeoutException:
            logger.warning("Ollama timed out after %.1fs.", self._config.timeout_seconds)
            return LLMDecision(
                action="reply",
                reply="My thoughts are taking a moment longer than usual, sir. Please try again.",
                offline=True,
            )
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code if exc.response is not None else "?"
            logger.warning("Ollama returned HTTP %s: %s", status, exc)
            if status == 404:
                return LLMDecision(
                    action="reply",
                    reply=f"The local model {self._config.model} isn't installed in Ollama yet, sir.",
                    offline=True,
                )
            return LLMDecision(action="reply", reply=OFFLINE_REPLY, offline=True)
        except (json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Ollama returned invalid JSON decision: %s", exc)
            return LLMDecision(
                action="reply",
                reply="I didn't quite catch my own train of thought there, sir. Could you repeat that?",
                offline=False,
            )


def _parse_decision(raw_content: str) -> LLMDecision:
    if not isinstance(raw_content, str) or not raw_content.strip():
        raise ValueError("Empty Ollama response content")
    cleaned = _CODE_FENCE_RE.sub("", raw_content.strip()).strip()
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("Ollama JSON decision must be an object")

    action = str(data.get("action", "reply")).strip() or "reply"
    raw_args = data.get("args", {})
    args = raw_args if isinstance(raw_args, dict) else {}
    reply = str(data.get("reply", "")).strip()
    return LLMDecision(action=action, args=args, reply=reply, offline=False)
