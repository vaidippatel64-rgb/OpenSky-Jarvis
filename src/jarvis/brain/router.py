"""Three-stage hybrid command router: confirm -> direct -> local Ollama."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from jarvis.brain.ollama_client import OllamaClient
from jarvis.brain.persona import (
    DISABLED_POWER_REPLY,
    UNKNOWN_TOOL_REPLY,
    parse_confirmation,
)
from jarvis.commands.base import CommandPlugin, RiskLevel
from jarvis.commands.registry import CommandRegistry
from jarvis.config import JarvisConfig
from jarvis.events import PendingConfirmation

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RouteOutcome:
    spoken_response: str
    request_confirmation: PendingConfirmation | None = None
    executed_command: str | None = None
    used_llm: bool = False
    confirmation_resolved: bool = False


_COMPOUND_SPLIT_RE = re.compile(r"\s+(?:and\s+then|then|and)\s+", re.IGNORECASE)


class HybridCommandRouter:
    """Routes speech cleanly with centralized safety enforcement."""

    def __init__(
        self,
        registry: CommandRegistry,
        ollama: OllamaClient,
        config: JarvisConfig,
        clock: Callable[[], float] = time.monotonic,
        dictation_state: Any = None,
        dictation_type_fn: Callable[[str, bool], None] | None = None,
    ) -> None:
        self._registry = registry
        self._ollama = ollama
        self._config = config
        self._clock = clock
        self._dictation_state = dictation_state
        self._dictation_type_fn = dictation_type_fn
        self._history: list[tuple[float, dict[str, str]]] = []

    def _prune_and_get_history(self) -> list[dict[str, str]]:
        now = self._clock()
        ttl = self._config.ollama.history_ttl_seconds
        max_msgs = max(0, int(self._config.ollama.history_turns) * 2)
        self._history = [(ts, msg) for ts, msg in self._history if now - ts <= ttl]
        if max_msgs == 0:
            return []
        return [msg for _, msg in self._history[-max_msgs:]]

    def _record_turn(self, user_text: str, assistant_text: str) -> None:
        now = self._clock()
        self._history.append((now, {"role": "user", "content": user_text}))
        if assistant_text:
            self._history.append((now, {"role": "assistant", "content": assistant_text}))

    def _enforce_and_execute(
        self,
        plugin: CommandPlugin,
        args: dict[str, Any],
        *,
        used_llm: bool,
        confirmation_resolved: bool = False,
        confirmed: bool = False,
    ) -> RouteOutcome:
        risk = plugin.spec.risk
        if risk == RiskLevel.DISABLED:
            reply = (
                DISABLED_POWER_REPLY
                if plugin.spec.name == "power_control"
                else f"{plugin.spec.name.replace('_', ' ')} is disabled for safety, sir."
            )
            return RouteOutcome(
                spoken_response=reply,
                used_llm=used_llm,
                confirmation_resolved=confirmation_resolved,
            )

        if risk == RiskLevel.CONFIRM and not confirmed:
            prompt = plugin.confirm_prompt(args)
            pending = PendingConfirmation(
                command_name=plugin.spec.name,
                args=dict(args),
                prompt=prompt,
                expires_at=self._clock() + self._config.stt.confirm_seconds,
            )
            return RouteOutcome(
                spoken_response=prompt,
                request_confirmation=pending,
                used_llm=used_llm,
                confirmation_resolved=confirmation_resolved,
            )

        result = plugin.execute(args)
        return RouteOutcome(
            spoken_response=result.spoken_response,
            executed_command=plugin.spec.name if result.success else None,
            used_llm=used_llm,
            confirmation_resolved=confirmation_resolved,
        )

    def _split_compound_direct(
        self, text: str
    ) -> list[tuple[CommandPlugin, dict[str, Any]]] | None:
        if not _COMPOUND_SPLIT_RE.search(text):
            return None
        parts = [p.strip() for p in _COMPOUND_SPLIT_RE.split(text) if p.strip()]
        if not (2 <= len(parts) <= 4):
            return None
        matched: list[tuple[CommandPlugin, dict[str, Any]]] = []
        for seg in parts:
            hit = self._registry.match_direct(seg)
            if hit is None:
                return None
            matched.append(hit)
        return matched

    def route(
        self,
        utterance: str,
        pending_confirmation: PendingConfirmation | None = None,
    ) -> RouteOutcome:
        text = utterance.strip()
        if not text:
            return RouteOutcome(spoken_response="")

        confirmation_resolved = False

        # Stage 1: Resolve active voice confirmation before treating as new command.
        if pending_confirmation is not None and self._clock() <= pending_confirmation.expires_at:
            decision = parse_confirmation(text)
            if decision == "yes":
                plugin = self._registry.get(pending_confirmation.command_name)
                if plugin is None:
                    return RouteOutcome(
                        spoken_response=UNKNOWN_TOOL_REPLY,
                        confirmation_resolved=True,
                    )
                outcome = self._enforce_and_execute(
                    plugin,
                    pending_confirmation.args,
                    used_llm=False,
                    confirmation_resolved=True,
                    confirmed=True,
                )
                self._record_turn(text, outcome.spoken_response)
                return outcome
            if decision == "no":
                reply = "Understood, sir. Cancelled."
                self._record_turn(text, reply)
                return RouteOutcome(
                    spoken_response=reply,
                    confirmation_resolved=True,
                )
            # Unrelated speech clears the stale confirmation and routes freshly.
            confirmation_resolved = True

        # Stage 1b: Active voice dictation bypasses Ollama and types formatted speech directly.
        if self._dictation_state is not None and getattr(self._dictation_state, "active", False):
            from jarvis.commands.dictation import format_dictated_text, is_stop_dictation_phrase

            if not is_stop_dictation_phrase(text):
                formatted = format_dictated_text(text)
                if self._dictation_type_fn is not None:
                    self._dictation_type_fn(formatted + " ", False)
                else:
                    dict_plugin = self._registry.get("dictation_mode")
                    if dict_plugin is not None:
                        dict_plugin.execute({"action": "dictate_text", "text": text, "add_trailing_space": True})
                return RouteOutcome(
                    spoken_response="",
                    executed_command="dictation_mode",
                    used_llm=False,
                    confirmation_resolved=confirmation_resolved,
                )

        # Stage 2: Fast deterministic direct command match (<10 ms, zero LLM).
        direct = self._registry.match_direct(text)
        if direct is not None:
            plugin, args = direct
            outcome = self._enforce_and_execute(
                plugin,
                args,
                used_llm=False,
                confirmation_resolved=confirmation_resolved,
            )
            self._record_turn(text, outcome.spoken_response)
            return outcome

        # Stage 2b: Compound direct fast-path (only when EVERY segment matches a direct command).
        compound = self._split_compound_direct(text)
        if compound is not None:
            replies: list[str] = []
            executed: list[str] = []
            for plugin, args in compound:
                step_out = self._enforce_and_execute(
                    plugin,
                    args,
                    used_llm=False,
                    confirmation_resolved=confirmation_resolved,
                )
                if step_out.spoken_response:
                    replies.append(step_out.spoken_response)
                if step_out.executed_command:
                    executed.append(step_out.executed_command)
                if step_out.request_confirmation is not None or (
                    step_out.executed_command is None and plugin.spec.risk == RiskLevel.DISABLED
                ):
                    combined_reply = " ".join(replies)
                    self._record_turn(text, combined_reply)
                    return RouteOutcome(
                        spoken_response=combined_reply,
                        request_confirmation=step_out.request_confirmation,
                        executed_command=",".join(executed) if executed else None,
                        used_llm=False,
                        confirmation_resolved=confirmation_resolved,
                    )
            combined_reply = " ".join(replies)
            self._record_turn(text, combined_reply)
            return RouteOutcome(
                spoken_response=combined_reply,
                executed_command=",".join(executed) if executed else None,
                used_llm=False,
                confirmation_resolved=confirmation_resolved,
            )

        # Stage 3: Fallback to local Ollama for casual phrasing & concise Jarvis Q&A.
        history = self._prune_and_get_history()
        tools = self._registry.tool_catalog_for_llm()
        llm_decision = self._ollama.decide(text, tools, history)

        if not llm_decision.action or llm_decision.action.lower() == "reply":
            reply = llm_decision.reply or "I'm at your service, sir."
            self._record_turn(text, reply)
            return RouteOutcome(
                spoken_response=reply,
                used_llm=True,
                confirmation_resolved=confirmation_resolved,
            )

        plugin = self._registry.get(llm_decision.action)
        if plugin is None:
            logger.warning("Ollama requested unknown tool %r.", llm_decision.action)
            reply = UNKNOWN_TOOL_REPLY
            self._record_turn(text, reply)
            return RouteOutcome(
                spoken_response=reply,
                used_llm=True,
                confirmation_resolved=confirmation_resolved,
            )

        outcome = self._enforce_and_execute(
            plugin,
            llm_decision.args,
            used_llm=True,
            confirmation_resolved=confirmation_resolved,
        )
        self._record_turn(text, outcome.spoken_response)
        return outcome
