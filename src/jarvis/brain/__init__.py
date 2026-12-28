"""Hybrid natural-language brain and local Ollama client."""

from jarvis.brain.ollama_client import LLMDecision, OllamaClient
from jarvis.brain.persona import (
    DISABLED_POWER_REPLY,
    JARVIS_SYSTEM_PROMPT,
    OFFLINE_REPLY,
    parse_confirmation,
)
from jarvis.brain.router import HybridCommandRouter, RouteOutcome

__all__ = [
    "DISABLED_POWER_REPLY",
    "HybridCommandRouter",
    "JARVIS_SYSTEM_PROMPT",
    "LLMDecision",
    "OFFLINE_REPLY",
    "OllamaClient",
    "RouteOutcome",
    "parse_confirmation",
]
