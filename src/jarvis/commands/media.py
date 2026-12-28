"""Volume and media playback control plugins for Windows."""

from __future__ import annotations

import contextlib
import ctypes
import logging
import re
from collections.abc import Callable
from typing import Any, Protocol

from jarvis.commands.base import (
    CommandPattern,
    CommandPlugin,
    CommandResult,
    CommandSpec,
    RiskLevel,
)

logger = logging.getLogger(__name__)

VK_MEDIA_NEXT_TRACK = 0xB0
VK_MEDIA_PREV_TRACK = 0xB1
VK_MEDIA_PLAY_PAUSE = 0xB3
KEYEVENTF_KEYUP = 0x0002

_VOL_UP_RE = re.compile(
    r"^(?:volume\s+up|turn\s+(?:up\s+the\s+volume|the\s+volume\s+up)|(?:increase|raise)\s+(?:the\s+)?volume|louder)$"
)
_VOL_DOWN_RE = re.compile(
    r"^(?:volume\s+down|turn\s+(?:down\s+the\s+volume|the\s+volume\s+down)|(?:decrease|lower|reduce)\s+(?:the\s+)?volume|quieter|softer)$"
)
_VOL_SET_RE = re.compile(
    r"^(?:set\s+(?:the\s+)?volume\s+(?:to\s+)?|volume\s+(?:to\s+)?)(\d{1,3})(?:\s*(?:percent|%))?$"
)
_MUTE_RE = re.compile(r"^(?:mute(?:\s+(?:the\s+)?(?:volume|audio|sound))?)$")
_UNMUTE_RE = re.compile(r"^(?:unmute(?:\s+(?:the\s+)?(?:volume|audio|sound))?)$")

_MEDIA_PLAY_PAUSE_RE = re.compile(
    r"^(?:play|pause|resume|play\s*/?\s*pause|pause\s+(?:the\s+)?(?:music|video|media|playback)|resume\s+(?:the\s+)?(?:music|video|media|playback))$"
)
_MEDIA_NEXT_RE = re.compile(r"^(?:next(?:\s+(?:track|song|video))?|skip(?:\s+(?:track|song))?)$")
_MEDIA_PREV_RE = re.compile(
    r"^(?:previous|prev)(?:\s+(?:track|song|video))?$|^go\s+back(?:\s+a\s+song)?$"
)


class VolumeController(Protocol):
    def get_percent(self) -> int:
        ...

    def set_percent(self, percent: int) -> int:
        ...

    def set_muted(self, muted: bool) -> None:
        ...


@contextlib.contextmanager
def _com_context():
    initialized = False
    try:
        import comtypes

        comtypes.CoInitialize()
        initialized = True
    except Exception:
        pass
    try:
        yield
    finally:
        if initialized:
            try:
                import comtypes

                comtypes.CoUninitialize()
            except Exception:
                pass


class _PycawVolumeController:
    """Modern pycaw wrapper using AudioDevice.EndpointVolume with legacy fallback."""

    def _endpoint(self):
        from comtypes import CLSCTX_ALL
        from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

        device = AudioUtilities.GetSpeakers()
        endpoint = getattr(device, "EndpointVolume", None)
        if endpoint is not None:
            return endpoint
        # Fallback for older pycaw versions.
        interface = device.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        return interface.QueryInterface(IAudioEndpointVolume)

    def get_percent(self) -> int:
        with _com_context():
            scalar = float(self._endpoint().GetMasterVolumeLevelScalar())
            return round(max(0.0, min(1.0, scalar)) * 100)

    def set_percent(self, percent: int) -> int:
        clamped = max(0, min(100, int(percent)))
        with _com_context():
            self._endpoint().SetMasterVolumeLevelScalar(clamped / 100.0, None)
        return clamped

    def set_muted(self, muted: bool) -> None:
        with _com_context():
            self._endpoint().SetMute(1 if muted else 0, None)


def _send_media_key(vk_code: int) -> None:
    user32 = ctypes.windll.user32
    user32.keybd_event(vk_code, 0, 0, 0)
    user32.keybd_event(vk_code, 0, KEYEVENTF_KEYUP, 0)


class VolumePlugin(CommandPlugin):
    """Controls Windows master speaker volume and mute state."""

    def __init__(
        self,
        controller_factory: Callable[[], VolumeController] = _PycawVolumeController,
        step: int = 10,
    ) -> None:
        self._factory = controller_factory
        self._step = step
        self._spec = CommandSpec(
            name="volume_control",
            description="Adjust Windows master volume or mute/unmute audio.",
            risk=RiskLevel.SAFE,
            parameters={
                "action": "'up', 'down', 'set', 'mute', or 'unmute'",
                "level": "Optional integer 0-100 when action is 'set'",
            },
            examples=["volume up", "volume down", "set volume to 40 percent", "mute", "unmute"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(regex=_VOL_UP_RE, extractor=lambda _m: {"action": "up"}),
            CommandPattern(regex=_VOL_DOWN_RE, extractor=lambda _m: {"action": "down"}),
            CommandPattern(
                regex=_VOL_SET_RE,
                extractor=lambda m: {"action": "set", "level": int(m.group(1))},
            ),
            CommandPattern(regex=_MUTE_RE, extractor=lambda _m: {"action": "mute"}),
            CommandPattern(regex=_UNMUTE_RE, extractor=lambda _m: {"action": "unmute"}),
        ]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        action = str(args.get("action") or args.get("direction") or "").strip().lower()
        try:
            ctrl = self._factory()
            if action == "up":
                new_level = ctrl.set_percent(ctrl.get_percent() + self._step)
                return CommandResult(
                    success=True,
                    spoken_response=f"Volume set to {new_level} percent, sir.",
                    data={"action": "up", "level": new_level},
                )
            if action == "down":
                new_level = ctrl.set_percent(ctrl.get_percent() - self._step)
                return CommandResult(
                    success=True,
                    spoken_response=f"Volume set to {new_level} percent, sir.",
                    data={"action": "down", "level": new_level},
                )
            if action == "set":
                raw_level = int(args.get("level", 50))
                new_level = ctrl.set_percent(raw_level)
                return CommandResult(
                    success=True,
                    spoken_response=f"Volume set to {new_level} percent, sir.",
                    data={"action": "set", "level": new_level},
                )
            if action == "mute":
                ctrl.set_muted(True)
                return CommandResult(
                    success=True,
                    spoken_response="Audio muted, sir.",
                    data={"action": "mute", "muted": True},
                )
            if action == "unmute":
                ctrl.set_muted(False)
                return CommandResult(
                    success=True,
                    spoken_response="Audio unmuted, sir.",
                    data={"action": "unmute", "muted": False},
                )
        except Exception as exc:
            logger.warning("Volume control failed (%s): %s", action, exc)
            return CommandResult(
                success=False,
                spoken_response="I couldn't adjust the system volume, sir.",
            )
        return CommandResult(
            success=False,
            spoken_response="I didn't understand that volume adjustment, sir.",
        )


class MediaControlPlugin(CommandPlugin):
    """Sends standard Windows media keys (play/pause, next, previous)."""

    def __init__(self, key_sender: Callable[[int], None] = _send_media_key) -> None:
        self._send_key = key_sender
        self._spec = CommandSpec(
            name="media_control",
            description="Control media playback (play/pause, next track, previous track).",
            risk=RiskLevel.SAFE,
            parameters={"action": "'play_pause', 'next', or 'previous'"},
            examples=["pause music", "resume", "next track", "previous song"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(
                regex=_MEDIA_PLAY_PAUSE_RE,
                extractor=lambda _m: {"action": "play_pause"},
            ),
            CommandPattern(
                regex=_MEDIA_NEXT_RE,
                extractor=lambda _m: {"action": "next"},
            ),
            CommandPattern(
                regex=_MEDIA_PREV_RE,
                extractor=lambda _m: {"action": "previous"},
            ),
        ]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        action = str(args.get("action", "")).strip().lower()
        mapping = {
            "play_pause": (VK_MEDIA_PLAY_PAUSE, "Done, sir."),
            "play": (VK_MEDIA_PLAY_PAUSE, "Resuming playback, sir."),
            "pause": (VK_MEDIA_PLAY_PAUSE, "Playback paused, sir."),
            "resume": (VK_MEDIA_PLAY_PAUSE, "Resuming playback, sir."),
            "next": (VK_MEDIA_NEXT_TRACK, "Skipping to the next track, sir."),
            "previous": (VK_MEDIA_PREV_TRACK, "Returning to the previous track, sir."),
        }
        entry = mapping.get(action)
        if entry is None:
            return CommandResult(
                success=False,
                spoken_response="I didn't understand that media command, sir.",
            )
        vk_code, reply = entry
        try:
            self._send_key(vk_code)
        except Exception as exc:
            logger.warning("Media key %s failed: %s", action, exc)
            return CommandResult(
                success=False,
                spoken_response="I couldn't send that media command, sir.",
            )
        return CommandResult(
            success=True,
            spoken_response=reply,
            data={"action": action},
        )
