"""Cinematic Stark Lab control plugin (HUD, gestures, face shield, personas, language, audio pack)."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from jarvis.commands.base import (
    CommandPattern,
    CommandPlugin,
    CommandResult,
    CommandSpec,
    RiskLevel,
)
from jarvis.personas import build_language_instruction, list_personas, save_custom_persona

_OVERDRIVE_ON_RE = re.compile(
    r"^(?:enable|activate|turn\s+on)\s+(?:overdrive|crimson\s+eye|sharingan)(?:\s+mode)?$"
)
_OVERDRIVE_OFF_RE = re.compile(
    r"^(?:disable|deactivate|turn\s+off)\s+(?:overdrive|crimson\s+eye|sharingan)(?:\s+mode)?$"
)


class StarkLabPlugin(CommandPlugin):
    """Unified control tool for Phase 5 Stark Lab sensors, HUD, AI crew, language, and sound pack."""

    def __init__(
        self,
        *,
        hand_gestures: Any = None,
        face_shield: Any = None,
        toggle_hud_fn: Callable[[], bool] | None = None,
        switch_persona_fn: Callable[[str], str] | None = None,
        set_language_fn: Callable[[str], str] | None = None,
        set_sound_pack_fn: Callable[[str], str] | None = None,
        set_overdrive_fn: Callable[[bool], bool] | None = None,
        custom_personas_path: Any = None,
    ) -> None:
        self._gestures = hand_gestures
        self._shield = face_shield
        self._toggle_hud = toggle_hud_fn
        self._switch_persona = switch_persona_fn
        self._set_language = set_language_fn
        self._set_sound_pack = set_sound_pack_fn
        self._set_overdrive = set_overdrive_fn
        self._overdrive_enabled = False
        self._custom_path = custom_personas_path
        self._spec = CommandSpec(
            name="stark_lab",
            description=(
                "Control Cinematic Stark Lab features: toggle Holographic HUD (Ctrl+Alt+H), enable/disable "
                "hand gestures or anti-snooper face shield (OFF by default), switch/create AI crew personas "
                "(jarvis, ultron, friday, coach, custom), switch language mode (en, hinglish, hi, gu, auto), "
                "or toggle sound pack (stark/classic)."
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "action": (
                    "'toggle_hud', 'set_hand_gestures', 'set_face_shield', 'set_overdrive', 'switch_persona', "
                    "'create_persona', 'list_personas', 'set_language', 'set_sound_pack', or 'status'."
                ),
                "enabled": "Boolean for gesture, face shield, or overdrive toggles.",
                "persona": "Persona key: 'jarvis', 'ultron', 'friday', 'coach', or custom key.",
                "display_name": "Display name when creating a custom persona.",
                "prompt": "System prompt instructions when creating a custom persona.",
                "language": "Language mode: 'en', 'hinglish', 'hi', 'gu', or 'auto'.",
                "sound_pack": "Audio pack: 'stark' or 'classic'.",
            },
            examples=["toggle HUD", "switch to Friday", "speak in Hinglish"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(
                regex=_OVERDRIVE_ON_RE,
                extractor=lambda _m: {"action": "set_overdrive", "enabled": True},
            ),
            CommandPattern(
                regex=_OVERDRIVE_OFF_RE,
                extractor=lambda _m: {"action": "set_overdrive", "enabled": False},
            ),
        ]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        action = str(args.get("action") or "status").strip().lower()

        if action == "toggle_hud":
            if self._toggle_hud is None:
                return CommandResult(success=False, spoken_response="Holographic HUD is unavailable in headless mode, sir.")
            visible = self._toggle_hud()
            return CommandResult(
                success=True,
                spoken_response="Holographic HUD engaged, sir." if visible else "Holographic HUD hidden, sir.",
                data={"visible": visible},
            )

        if action == "set_hand_gestures":
            if self._gestures is None:
                return CommandResult(success=False, spoken_response="Hand gestures service is unavailable, sir.")
            en = bool(args.get("enabled", True))
            self._gestures.set_enabled(en)
            return CommandResult(
                success=True,
                spoken_response=f"Hand gestures {'enabled' if en else 'disabled'}, sir.",
                data=self._gestures.status(),
            )

        if action == "set_face_shield":
            if self._shield is None:
                return CommandResult(success=False, spoken_response="Face shield service is unavailable, sir.")
            en = bool(args.get("enabled", True))
            self._shield.set_enabled(en)
            return CommandResult(
                success=True,
                spoken_response=f"Anti-snooper face shield {'enabled' if en else 'disabled'}, sir.",
                data=self._shield.status(),
            )

        if action == "list_personas":
            crew = list_personas(self._custom_path)
            names = ", ".join(p.display_name for p in crew.values())
            return CommandResult(
                success=True,
                spoken_response=f"Available AI crew: {names}, sir.",
                data={"personas": list(crew.keys())},
            )

        if action == "switch_persona":
            key = str(args.get("persona") or "jarvis").strip().lower()
            if self._switch_persona is not None:
                active = self._switch_persona(key)
            else:
                active = key if key in list_personas(self._custom_path) else "jarvis"
            return CommandResult(
                success=True,
                spoken_response=f"Switched persona to {active}, sir.",
                data={"persona": active},
            )

        if action == "create_persona":
            name = str(args.get("display_name") or args.get("persona") or "").strip()
            prompt = str(args.get("prompt") or "").strip()
            if not name or not prompt:
                return CommandResult(success=False, spoken_response="Please provide both a name and personality prompt, sir.")
            prof = save_custom_persona(name, name, prompt, path=self._custom_path)
            return CommandResult(
                success=True,
                spoken_response=f"Created custom persona '{prof.display_name}', sir.",
                data={"key": prof.key, "display_name": prof.display_name},
            )

        if action == "set_language":
            lang = str(args.get("language") or "en").strip().lower()
            if lang not in ("en", "hinglish", "hi", "gu", "auto"):
                return CommandResult(success=False, spoken_response="Supported language modes: en, hinglish, hi, gu, auto.")
            if self._set_language is not None:
                lang = self._set_language(lang)
            return CommandResult(
                success=True,
                spoken_response=f"Language mode set to {lang}, sir.",
                data={"language": lang, "directive": build_language_instruction(lang)},
            )

        if action == "set_sound_pack":
            pack = str(args.get("sound_pack") or "stark").strip().lower()
            if self._set_sound_pack is not None:
                pack = self._set_sound_pack(pack)
            return CommandResult(
                success=True,
                spoken_response=f"Sound pack set to {pack}, sir.",
                data={"sound_pack": pack},
            )

        if action == "set_overdrive":
            en = bool(args.get("enabled", True))
            if self._set_overdrive is not None:
                en = bool(self._set_overdrive(en))
            self._overdrive_enabled = en
            return CommandResult(
                success=True,
                spoken_response="Overdrive Crimson Eye mode engaged, sir." if en else "Overdrive mode disengaged, sir.",
                data={"overdrive": en},
            )

        if action == "status":
            return CommandResult(
                success=True,
                spoken_response="Stark Lab systems standing by, sir.",
                data={
                    "hand_gestures": self._gestures.status() if self._gestures else {"enabled": False},
                    "face_shield": self._shield.status() if self._shield else {"enabled": False},
                    "personas": list(list_personas(self._custom_path).keys()),
                },
            )

        return CommandResult(success=False, spoken_response="Unknown stark_lab action, sir.")
