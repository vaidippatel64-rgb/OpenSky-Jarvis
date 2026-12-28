"""Dedicated 1-step Spotify desktop controller using URIs, Ctrl+K, OCR, and media keys."""

from __future__ import annotations

import ctypes
import logging
import os
import re
import sys
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import quote

from jarvis.commands.base import (
    CommandPattern,
    CommandPlugin,
    CommandResult,
    CommandSpec,
    RiskLevel,
)
from jarvis.commands.ui_control import (
    UIAutomationGuard,
    emit_click_visual,
    invoke_click_fn,
    win32_click,
    win32_press_key,
    win32_type_text,
)
from jarvis.vision.ocr import find_text_matches

logger = logging.getLogger(__name__)

_KEYEVENTF_KEYUP = 0x0002
_MEDIA_VKS: dict[str, int] = {
    "play_pause": 0xB3,  # VK_MEDIA_PLAY_PAUSE
    "next": 0xB0,        # VK_MEDIA_NEXT_TRACK
    "previous": 0xB1,    # VK_MEDIA_PREV_TRACK
}

_PLAY_SONG_RE = re.compile(r"^play\s+(.+?)\s+(?:on|in)\s+spotify$")
_OPEN_PLAYLIST_RE = re.compile(
    r"^(?:open|play)\s+(?:my\s+)?(.+?)\s+playlist\s+(?:on|in)\s+spotify$"
)
_LIKED_SONGS_RE = re.compile(
    r"^(?:open|go\s+to|play)\s+(?:my\s+)?liked\s+songs(?:\s+(?:on|in)\s+spotify)?$"
)
_SEARCH_SPOTIFY_RE = re.compile(r"^search\s+(?:for\s+)?(.+?)\s+(?:on|in)\s+spotify$")
_TRACK_NUMBER_QUERY_RE = re.compile(
    r"^(?:(?:song|track)\s+)?(?:(?:number|no\.?)\s+|#)?(\d{1,4})$",
    re.IGNORECASE,
)
_PLAY_TRACK_NUM_SPOTIFY_RE = re.compile(
    r"^play\s+(?:song|track)\s+(?:number\s+|#)?(\d{1,4})\s+(?:on|in)\s+spotify$"
)


def _default_focus_spotify() -> bool:
    try:
        from jarvis.commands.windows_mgr import focus_window

        return focus_window("Spotify") is not None
    except Exception:
        return False


def _default_open_uri(uri: str) -> None:
    if hasattr(os, "startfile"):
        os.startfile(uri)  # type: ignore[attr-defined]


def _default_media_key(action: str) -> None:
    if sys.platform != "win32":
        return
    vk = _MEDIA_VKS.get(action)
    if vk is None:
        return
    ctypes.windll.user32.keybd_event(vk, 0, 0, 0)
    ctypes.windll.user32.keybd_event(vk, 0, _KEYEVENTF_KEYUP, 0)


class SpotifyActionPlugin(CommandPlugin):
    """Fast 1-step Spotify helper using native URIs, Ctrl+K quick-jump, OCR rows, and media keys."""

    def __init__(
        self,
        guard: UIAutomationGuard,
        *,
        ocr_engine: Any = None,
        locator: Any = None,
        focus_fn: Callable[[], bool] = _default_focus_spotify,
        open_uri_fn: Callable[[str], None] = _default_open_uri,
        click_fn: Callable[[float, float, str, bool], None] = win32_click,
        type_fn: Callable[[str, bool], None] = win32_type_text,
        press_fn: Callable[[str], None] = win32_press_key,
        media_key_fn: Callable[[str], None] = _default_media_key,
        on_click_visual: Callable[..., None] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._guard = guard
        self._ocr = ocr_engine
        self._locator = locator
        self._focus_fn = focus_fn
        self._open_uri = open_uri_fn
        self._click_fn = click_fn
        self._type_fn = type_fn
        self._press_fn = press_fn
        self._media_key = media_key_fn
        self._on_click_visual = on_click_visual
        self._sleep = sleep_fn
        self._spec = CommandSpec(
            name="spotify_action",
            description=(
                "Fast 1-step Spotify desktop controller: play a song, open a saved playlist, "
                "open Liked Songs, search, or control play/pause/next/previous. "
                "ALWAYS prefer this over clicking Spotify pixels!"
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "action": "'play_song', 'open_playlist', 'liked_songs', 'search', 'play_pause', 'next', or 'previous'.",
                "query": "Song name, artist, playlist title, or track number (e.g. 'Moral of the Story', 'English Only', '25').",
                "track_number": "Optional integer track number visible in the current playlist (e.g. 25 to play song #25 directly).",
                "song": "Optional specific song name to play inside the playlist or Liked Songs.",
                "autoplay": "Boolean; true to immediately start playback when opening a playlist or Liked Songs.",
            },
            examples=[
                "play moral of the story on spotify",
                "open english only playlist on spotify",
                "go to liked songs",
            ],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(
                regex=_LIKED_SONGS_RE,
                extractor=lambda m: {
                    "action": "liked_songs",
                    "autoplay": m.group(0).startswith("play"),
                },
            ),
            CommandPattern(
                regex=_OPEN_PLAYLIST_RE,
                extractor=lambda m: {
                    "action": "open_playlist",
                    "query": m.group(1).strip(),
                    "autoplay": m.group(0).startswith("play"),
                },
            ),
            CommandPattern(
                regex=_SEARCH_SPOTIFY_RE,
                extractor=lambda m: {"action": "search", "query": m.group(1).strip()},
            ),
            CommandPattern(
                regex=_PLAY_TRACK_NUM_SPOTIFY_RE,
                extractor=lambda m: {"action": "play_song", "track_number": int(m.group(1))},
            ),
            CommandPattern(
                regex=_PLAY_SONG_RE,
                extractor=lambda m: {"action": "play_song", "query": m.group(1).strip()},
            ),
        ]

    def _click_at(self, x: float, y: float, *, double_click: bool = False, label: str = "") -> None:
        self._guard.record_bot_cursor(x, y)
        emit_click_visual(self._on_click_visual, x, y, label)
        invoke_click_fn(self._click_fn, self._guard, x, y, "left", double_click)

    def _ensure_focused(self, wait_seconds: float = 0.0) -> bool:
        if self._focus_fn():
            return True
        if wait_seconds > 0:
            self._sleep(wait_seconds)
            return self._focus_fn()
        return False

    def _find_ocr_match(
        self,
        query: str,
        *,
        x_min: int = 0,
        x_max: int = 1000,
        y_min: int = 0,
        y_max: int = 1000,
        skip_top_input: bool = False,
    ) -> Any | None:
        if self._ocr is None or not query:
            return None
        try:
            ocr_res = self._ocr.recognize_screen()
            matches = find_text_matches(ocr_res, query, max_results=10)
            in_region = [
                m for m in matches if x_min <= m.x <= x_max and y_min <= m.y <= y_max
            ]
            if not in_region:
                return None
            if skip_top_input and len(in_region) >= 2:
                # Ctrl+K modal mirrors the typed query in the top input box; pick the result row below it.
                by_y = sorted(in_region, key=lambda m: (m.y, m.x))
                if by_y[1].y - by_y[0].y >= 30:
                    return by_y[1]
            return in_region[0]
        except Exception as exc:
            logger.debug("Spotify OCR lookup failed for %r: %s", query, exc)
        return None

    def _find_track_number_hit(self, track_num: int) -> Any | None:
        if self._ocr is None or track_num <= 0:
            return None
        target = str(track_num)
        try:
            ocr_res = self._ocr.recognize_screen()
            words = list(getattr(ocr_res, "words", []) or [])
            matches = [
                w
                for w in words
                if str(getattr(w, "text", "") or "").strip().rstrip(".)") == target
                and 40 <= getattr(w, "x", -1) <= 180
                and 160 <= getattr(w, "y", -1) <= 890
            ]
            if not matches:
                return None
            matches.sort(key=lambda w: (w.x, w.y))
            return matches[0]
        except Exception as exc:
            logger.debug("Spotify track number OCR lookup failed for %d: %s", track_num, exc)
        return None

    def _try_click_play_button(self) -> tuple[float, float] | None:
        if self._locator is None:
            return None
        try:
            hits = self._locator.find_elements(
                query="Play",
                window="Spotify",
                control_type="button",
                max_results=3,
                region_y_min=220,
                region_y_max=580,
                fast_first=True,
            )
            if hits:
                hit = hits[0]
                self._click_at(hit.x, hit.y, double_click=False, label="Play")
                return (float(hit.x), float(hit.y))
        except Exception as exc:
            logger.debug("Spotify Play button UIA lookup skipped: %s", exc)
        return None

    def execute(self, args: dict[str, Any]) -> CommandResult:
        action = str(args.get("action") or "play_song").strip().lower()
        query = str(args.get("query") or "").strip()
        song = str(args.get("song") or "").strip()
        autoplay = bool(args.get("autoplay", False))

        if action in _MEDIA_VKS:
            try:
                self._media_key(action)
                label = {"play_pause": "Toggled playback", "next": "Skipped to next track", "previous": "Went back to previous track"}[action]
                return CommandResult(success=True, spoken_response=f"{label} on Spotify, sir.", data={"action": action})
            except Exception as exc:
                logger.warning("Spotify media key %s failed: %s", action, exc)
                return CommandResult(success=False, spoken_response="I couldn't send that Spotify media command, sir.")

        if not self._guard.enabled:
            return CommandResult(
                success=False,
                spoken_response="Screen clicks and typing are currently disabled in the tray menu, sir.",
            )

        if self._guard.dry_run:
            target = song or query or action
            return CommandResult(
                success=True,
                spoken_response=f"Dry-run preview: would run Spotify {action} for {target}, sir.",
                data={"dry_run": True, "action": action, "query": query, "song": song},
            )

        if action == "search":
            if not query:
                return CommandResult(success=False, spoken_response="What should I search on Spotify, sir?")
            try:
                self._open_uri(f"spotify:search:{quote(query, safe='')}")
                self._ensure_focused(wait_seconds=0.35)
                return CommandResult(
                    success=True,
                    spoken_response=f"Searching Spotify for {query}, sir.",
                    data={"action": "search", "query": query},
                )
            except Exception as exc:
                logger.warning("Spotify search URI failed: %s", exc)
                return CommandResult(success=False, spoken_response="I couldn't open Spotify search, sir.")

        if action == "liked_songs":
            try:
                self._open_uri("spotify:collection:tracks")
            except Exception as exc:
                logger.warning("Spotify Liked Songs URI failed: %s", exc)
                return CommandResult(success=False, spoken_response="I couldn't open Liked Songs in Spotify, sir.")
            self._sleep(0.55)
            self._ensure_focused(wait_seconds=0.25)
            target_song = song or query
            if target_song:
                hit = self._find_ocr_match(target_song, x_min=60, x_max=980, y_min=180, y_max=890)
                if hit is not None:
                    self._click_at(hit.x, hit.y, double_click=True, label=target_song)
                    return CommandResult(
                        success=True,
                        spoken_response=f"Playing {target_song} from Liked Songs, sir.",
                        data={"action": "liked_songs", "song": target_song, "x": hit.x, "y": hit.y},
                    )
                return CommandResult(
                    success=True,
                    spoken_response=f"Opened Liked Songs, sir, though I couldn't spot '{target_song}' yet.",
                    data={"action": "liked_songs", "song_found": False, "song": target_song},
                )
            if autoplay:
                clicked = self._try_click_play_button()
                data: dict[str, Any] = {"action": "liked_songs", "autoplay": True}
                if clicked is not None:
                    data["x"], data["y"] = clicked
                return CommandResult(success=True, spoken_response="Playing your Liked Songs, sir.", data=data)
            return CommandResult(success=True, spoken_response="Opened your Liked Songs, sir.", data={"action": "liked_songs"})

        if action == "open_playlist":
            if not query:
                return CommandResult(success=False, spoken_response="Which Spotify playlist should I open, sir?")
            self._ensure_focused(wait_seconds=0.2)
            clicked_xy: tuple[float, float] | None = None
            sidebar_hit = self._find_ocr_match(query, x_min=0, x_max=360, y_min=150, y_max=900)
            if sidebar_hit is not None:
                self._click_at(sidebar_hit.x, sidebar_hit.y, double_click=False, label=query)
                clicked_xy = (float(sidebar_hit.x), float(sidebar_hit.y))
            else:
                self._press_fn("ctrl+k")
                self._sleep(0.22)
                self._type_fn(query, False)
                self._sleep(0.55)
                drop_hit = self._find_ocr_match(
                    query,
                    x_min=100,
                    x_max=900,
                    y_min=50,
                    y_max=600,
                    skip_top_input=True,
                )
                if drop_hit is not None:
                    self._click_at(drop_hit.x, drop_hit.y, double_click=False, label=query)
                    clicked_xy = (float(drop_hit.x), float(drop_hit.y))
                else:
                    self._press_fn("enter")

            if song:
                self._sleep(0.55)
                song_hit = self._find_ocr_match(song, x_min=60, x_max=980, y_min=180, y_max=890)
                if song_hit is not None:
                    self._click_at(song_hit.x, song_hit.y, double_click=True, label=song)
                    return CommandResult(
                        success=True,
                        spoken_response=f"Playing {song} from {query}, sir.",
                        data={"action": "open_playlist", "query": query, "song": song, "x": song_hit.x, "y": song_hit.y},
                    )
            elif autoplay:
                self._sleep(0.45)
                play_xy = self._try_click_play_button()
                if play_xy is not None:
                    clicked_xy = play_xy

            data = {"action": "open_playlist", "query": query}
            if clicked_xy is not None:
                data["x"], data["y"] = clicked_xy
            return CommandResult(
                success=True,
                spoken_response=f"Opened {query} on Spotify, sir.",
                data=data,
            )

        if action == "play_song":
            track_number: int | None = None
            raw_num = args.get("track_number")
            if raw_num not in (None, ""):
                try:
                    parsed_num = int(raw_num)
                    if parsed_num > 0:
                        track_number = parsed_num
                except (TypeError, ValueError):
                    track_number = None
            if track_number is None and query:
                num_match = _TRACK_NUMBER_QUERY_RE.match(query)
                if num_match:
                    parsed_num = int(num_match.group(1))
                    if parsed_num > 0:
                        track_number = parsed_num

            if track_number is not None:
                self._ensure_focused(wait_seconds=0.2)
                num_hit = self._find_track_number_hit(track_number)
                if num_hit is not None:
                    self._click_at(
                        num_hit.x,
                        num_hit.y,
                        double_click=False,
                        label=f"Track {track_number}",
                    )
                    return CommandResult(
                        success=True,
                        spoken_response=f"Playing track number {track_number} on Spotify, sir.",
                        data={
                            "action": "play_song",
                            "track_number": track_number,
                            "fast_path": True,
                            "x": num_hit.x,
                            "y": num_hit.y,
                        },
                    )
                return CommandResult(
                    success=False,
                    spoken_response=(
                        f"I couldn't see track number {track_number} on screen, sir. "
                        "Try scrolling the playlist first."
                    ),
                    data={"action": "play_song", "track_number": track_number, "found": False},
                )

            if not query:
                return CommandResult(success=False, spoken_response="Which song would you like me to play on Spotify, sir?")
            self._ensure_focused(wait_seconds=0.2)
            visible_hit = self._find_ocr_match(query, x_min=60, x_max=980, y_min=180, y_max=890)
            if visible_hit is not None:
                self._click_at(visible_hit.x, visible_hit.y, double_click=True, label=query)
                return CommandResult(
                    success=True,
                    spoken_response=f"Playing {query} on Spotify, sir.",
                    data={"action": "play_song", "query": query, "fast_path": True, "x": visible_hit.x, "y": visible_hit.y},
                )
            try:
                self._open_uri(f"spotify:search:{quote(query, safe='')}")
            except Exception as exc:
                logger.debug("Spotify search URI skipped (%s); trying Ctrl+K.", exc)
            self._sleep(0.85)
            self._ensure_focused(wait_seconds=0.2)
            result_hit = self._find_ocr_match(query, x_min=60, x_max=980, y_min=180, y_max=840)
            if result_hit is not None:
                self._click_at(result_hit.x, result_hit.y, double_click=True, label=query)
                return CommandResult(
                    success=True,
                    spoken_response=f"Playing {query} on Spotify, sir.",
                    data={"action": "play_song", "query": query, "x": result_hit.x, "y": result_hit.y},
                )
            # Final fallback: Ctrl+K quick search + Enter.
            self._press_fn("ctrl+k")
            self._sleep(0.22)
            self._type_fn(query, False)
            self._sleep(0.45)
            self._press_fn("enter")
            return CommandResult(
                success=True,
                spoken_response=f"Searching and starting {query} on Spotify, sir.",
                data={"action": "play_song", "query": query, "fallback": "ctrl+k"},
            )

        return CommandResult(
            success=False,
            spoken_response="Unknown Spotify action, sir. Use play_song, open_playlist, liked_songs, search, play_pause, next, or previous.",
        )
