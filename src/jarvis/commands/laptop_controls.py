"""Laptop controls: system health, brightness, dark/light mode, Wi-Fi/BT/DND, audio outputs."""

from __future__ import annotations

import ctypes
import logging
import os
import re
import subprocess
import sys
from collections.abc import Callable
from typing import Any

import psutil

from jarvis.commands.base import (
    CommandPattern,
    CommandPlugin,
    CommandResult,
    CommandSpec,
    RiskLevel,
)

logger = logging.getLogger(__name__)

_CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0
_WM_SETTINGCHANGE = 0x001A
_HWND_BROADCAST = 0xFFFF
_SMTO_ABORTIFHUNG = 0x0002

_BRIGHTNESS_SET_RE = re.compile(r"^(?:set\s+)?brightness\s+(?:to\s+)?(\d+)(?:\s*percent)?$")
_BRIGHTNESS_STEP_RE = re.compile(r"^(?:brightness|screen\s+brightness)\s+(up|down)$")
_THEME_RE = re.compile(r"^(?:turn\s+on|enable|switch\s+to)\s+(dark|light)\s+mode$")
_HEALTH_RE = re.compile(
    r"^(?:how(?:'s| is)\s+my\s+(?:cpu|gpu|ram|laptop|system)|system\s+health|what(?:'s| is)\s+slowing\s+down\s+my\s+laptop)$"
)
_SWITCH_AUDIO_RE = re.compile(r"^switch\s+audio\s+(?:output\s+)?to\s+(.+)$")


def _default_get_brightness() -> int | None:
    if sys.platform != "win32":
        return None
    try:
        proc = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-WindowStyle",
                "Hidden",
                "-Command",
                "(Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightness).CurrentBrightness",
            ],
            capture_output=True,
            text=True,
            timeout=4.0,
            creationflags=_CREATE_NO_WINDOW,
        )
        out = proc.stdout.strip()
        return int(out) if out.isdigit() else None
    except Exception:
        return None


def _default_set_brightness(level: int) -> bool:
    if sys.platform != "win32":
        return False
    clamped = max(0, min(100, int(level)))
    try:
        cmd = (
            "(Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightnessMethods) "
            f"| Invoke-CimMethod -MethodName WmiSetBrightness -Arguments @{{Timeout=1;Brightness={clamped}}}"
        )
        proc = subprocess.run(
            ["powershell.exe", "-NoProfile", "-WindowStyle", "Hidden", "-Command", cmd],
            capture_output=True,
            text=True,
            timeout=4.0,
            creationflags=_CREATE_NO_WINDOW,
        )
        return proc.returncode == 0
    except Exception:
        return False


def _default_set_theme(dark: bool) -> bool:
    if sys.platform != "win32":
        return False
    val = 0 if dark else 1
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize",
            0,
            winreg.KEY_SET_VALUE,
        ) as key:
            winreg.SetValueEx(key, "AppsUseLightTheme", 0, winreg.REG_DWORD, val)
            winreg.SetValueEx(key, "SystemUsesLightTheme", 0, winreg.REG_DWORD, val)
        ctypes.windll.user32.SendMessageTimeoutW(
            _HWND_BROADCAST,
            _WM_SETTINGCHANGE,
            0,
            "ImmersiveColorSet",
            _SMTO_ABORTIFHUNG,
            1000,
            None,
        )
        return True
    except Exception as exc:
        logger.warning("Theme switch failed: %s", exc)
        return False


def _default_open_uri(uri: str) -> None:
    if hasattr(os, "startfile"):
        os.startfile(uri)  # type: ignore[attr-defined]


def _default_list_audio_outputs() -> list[dict[str, str]]:
    if sys.platform != "win32":
        return []
    try:
        import comtypes
        from pycaw.pycaw import AudioUtilities

        comtypes.CoInitialize()
        try:
            devices = AudioUtilities.GetAllDevices()
            outputs: list[dict[str, str]] = []
            for dev in devices:
                try:
                    # Active render devices expose friendly names and eRender state (state==1 Active).
                    state = getattr(dev, "state", None)
                    name = str(getattr(dev, "FriendlyName", "") or "").strip()
                    dev_id = str(getattr(dev, "id", "") or "").strip()
                    state_str = str(state).lower()
                    if not name or not dev_id:
                        continue
                    if "active" not in state_str:
                        continue
                    if "microphone" in name.lower() or "mic" in name.lower():
                        continue
                    outputs.append({"id": dev_id, "name": name})
                except Exception:
                    continue
            return outputs
        finally:
            comtypes.CoUninitialize()
    except Exception as exc:
        logger.debug("Could not enumerate audio outputs: %s", exc)
        return []


def _default_switch_audio_output(device_id: str) -> bool:
    if sys.platform != "win32":
        return False
    try:
        import comtypes
        from ctypes import POINTER, HRESULT, c_wchar_p, c_uint32
        from comtypes import GUID, IUnknown, COMMETHOD

        class IPolicyConfig(IUnknown):
            _iid_ = GUID("{f8679f50-850a-41cf-9c72-430f290290c8}")
            _methods_ = [
                COMMETHOD([], HRESULT, "GetMixFormat", (["in"], c_wchar_p, "pszDeviceName")),
                COMMETHOD([], HRESULT, "GetDeviceFormat"),
                COMMETHOD([], HRESULT, "ResetDeviceFormat"),
                COMMETHOD([], HRESULT, "SetDeviceFormat"),
                COMMETHOD([], HRESULT, "GetProcessingPeriod"),
                COMMETHOD([], HRESULT, "SetProcessingPeriod"),
                COMMETHOD([], HRESULT, "GetShareMode"),
                COMMETHOD([], HRESULT, "SetShareMode"),
                COMMETHOD([], HRESULT, "GetPropertyValue"),
                COMMETHOD([], HRESULT, "SetPropertyValue"),
                COMMETHOD(
                    [],
                    HRESULT,
                    "SetDefaultEndpoint",
                    (["in"], c_wchar_p, "pszDeviceName"),
                    (["in"], c_uint32, "role"),
                ),
            ]

        comtypes.CoInitialize()
        try:
            policy = comtypes.CoCreateInstance(
                GUID("{870af99c-171d-4f9e-af0d-e63df40c2bc9}"),
                interface=IPolicyConfig,
                clsctx=comtypes.CLSCTX_ALL,
            )
            for role in (0, 1, 2):  # eConsole, eMultimedia, eCommunications
                policy.SetDefaultEndpoint(device_id, role)
            return True
        finally:
            comtypes.CoUninitialize()
    except Exception as exc:
        logger.debug("IPolicyConfig switch unavailable (%s).", exc)
        return False


def _default_get_gpu_usage() -> float | None:
    """Return peak Windows GPU engine utilization percentage (0-100), or None if unavailable."""
    if sys.platform != "win32":
        return None
    ps_script = (
        "$s = (Get-Counter '\\GPU Engine(*)\\Utilization Percentage' -ErrorAction SilentlyContinue).CounterSamples; "
        "$byType = $s | Group-Object { if($_.InstanceName -match 'engtype_([^_]+)'){ $Matches[1] } else { 'other' } }; "
        "$mx = 0.0; "
        "foreach($g in $byType){ $sum = ($g.Group | Measure-Object CookedValue -Sum).Sum; if($sum -gt $mx){ $mx = $sum } }; "
        "[math]::Round([math]::Min(100.0, $mx), 1)"
    )
    try:
        proc = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-WindowStyle",
                "Hidden",
                "-Command",
                ps_script,
            ],
            capture_output=True,
            text=True,
            timeout=4.0,
            creationflags=_CREATE_NO_WINDOW,
        )
        out = proc.stdout.strip()
        if not out:
            return None
        val = float(out)
        return round(max(0.0, min(100.0, val)), 1)
    except Exception:
        return None


def _default_health_snapshot(
    gpu_fn: Callable[[], float | None] = _default_get_gpu_usage,
) -> dict[str, Any]:
    cpu = round(psutil.cpu_percent(interval=0.2), 1)
    gpu_pct = gpu_fn()
    vm = psutil.virtual_memory()
    bat = psutil.sensors_battery()
    procs: list[tuple[float, str]] = []
    for p in psutil.process_iter(["name", "memory_percent"]):
        try:
            name = p.info.get("name") or ""
            mem = float(p.info.get("memory_percent") or 0.0)
            if name:
                procs.append((mem, name))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    procs.sort(reverse=True)
    top_procs = [{"name": n, "ram_pct": round(m, 1)} for m, n in procs[:3]]
    return {
        "cpu_pct": cpu,
        "gpu_pct": gpu_pct,
        "ram_pct": round(vm.percent, 1),
        "ram_used_gb": round((vm.total - vm.available) / (1024**3), 1),
        "ram_total_gb": round(vm.total / (1024**3), 1),
        "battery_pct": round(bat.percent) if bat else None,
        "top_processes": top_procs,
    }


class SystemControlsPlugin(CommandPlugin):
    """Laptop health diagnostics, brightness, theme toggle, quick settings, and audio output switching."""

    def __init__(
        self,
        get_brightness_fn: Callable[[], int | None] = _default_get_brightness,
        set_brightness_fn: Callable[[int], bool] = _default_set_brightness,
        set_theme_fn: Callable[[bool], bool] = _default_set_theme,
        open_uri_fn: Callable[[str], None] = _default_open_uri,
        list_outputs_fn: Callable[[], list[dict[str, str]]] = _default_list_audio_outputs,
        switch_output_fn: Callable[[str], bool] = _default_switch_audio_output,
        health_fn: Callable[[], dict[str, Any]] = _default_health_snapshot,
    ) -> None:
        self._get_brightness = get_brightness_fn
        self._set_brightness = set_brightness_fn
        self._set_theme = set_theme_fn
        self._open_uri = open_uri_fn
        self._list_outputs = list_outputs_fn
        self._switch_output = switch_output_fn
        self._health_fn = health_fn
        self._spec = CommandSpec(
            name="system_controls",
            description=(
                "Control laptop settings and inspect system health: CPU/GPU/RAM/top processes, "
                "screen brightness, dark/light mode, Bluetooth/Wi-Fi/Do Not Disturb settings, "
                "and listing/switching audio output devices."
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "action": "'health', 'brightness', 'dark_mode', 'light_mode', 'bluetooth', 'wifi', 'dnd', 'list_audio_outputs', or 'switch_audio_output'.",
                "value": "Brightness 0-100, 'up', or 'down' when action is 'brightness'.",
                "device": "Partial output name (e.g. 'headphones', 'speaker') for switch_audio_output.",
            },
            examples=[
                "system health",
                "set brightness to 60",
                "turn on dark mode",
                "switch audio to headphones",
            ],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(
                regex=_BRIGHTNESS_SET_RE,
                extractor=lambda m: {"action": "brightness", "value": m.group(1)},
            ),
            CommandPattern(
                regex=_BRIGHTNESS_STEP_RE,
                extractor=lambda m: {"action": "brightness", "value": m.group(1).lower()},
            ),
            CommandPattern(
                regex=_THEME_RE,
                extractor=lambda m: {"action": f"{m.group(1).lower()}_mode"},
            ),
            CommandPattern(regex=_HEALTH_RE, extractor=lambda _m: {"action": "health"}),
            CommandPattern(
                regex=_SWITCH_AUDIO_RE,
                extractor=lambda m: {"action": "switch_audio_output", "device": m.group(1).strip()},
            ),
        ]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        action = str(args.get("action") or "health").strip().lower()
        value = str(args.get("value") or "").strip().lower()
        device = str(args.get("device") or "").strip().lower()

        if action == "health":
            snap = self._health_fn()
            top = ", ".join(p["name"].removesuffix(".exe") for p in snap.get("top_processes", [])[:3])
            gpu_pct = snap.get("gpu_pct")
            if gpu_pct is not None:
                reply = (
                    f"CPU is at {snap['cpu_pct']} percent, GPU is at {gpu_pct} percent, "
                    f"and RAM is at {snap['ram_pct']} percent "
                    f"({snap['ram_used_gb']} of {snap['ram_total_gb']} GB)."
                )
            else:
                reply = (
                    f"CPU is at {snap['cpu_pct']} percent and RAM is at {snap['ram_pct']} percent "
                    f"({snap['ram_used_gb']} of {snap['ram_total_gb']} GB)."
                )
            if top:
                reply += f" Heaviest apps are {top}."
            return CommandResult(success=True, spoken_response=reply, data=snap)

        if action == "brightness":
            cur = self._get_brightness()
            if not value:
                if cur is None:
                    return CommandResult(success=False, spoken_response="I couldn't read your screen brightness, sir.")
                return CommandResult(success=True, spoken_response=f"Brightness is at {cur} percent, sir.", data={"brightness": cur})
            if value == "up":
                target = min(100, (cur if cur is not None else 50) + 15)
            elif value == "down":
                target = max(10, (cur if cur is not None else 50) - 15)
            else:
                try:
                    target = max(0, min(100, int(value)))
                except ValueError:
                    return CommandResult(success=False, spoken_response="Please give a brightness value from 0 to 100, sir.")
            if not self._set_brightness(target):
                return CommandResult(success=False, spoken_response="I couldn't adjust screen brightness on this display, sir.")
            return CommandResult(success=True, spoken_response=f"Brightness set to {target} percent, sir.", data={"brightness": target})

        if action in ("dark_mode", "light_mode"):
            want_dark = action == "dark_mode"
            ok = self._set_theme(want_dark)
            label = "dark" if want_dark else "light"
            if not ok:
                return CommandResult(success=False, spoken_response=f"I couldn't switch to {label} mode, sir.")
            return CommandResult(success=True, spoken_response=f"Switched Windows to {label} mode, sir.", data={"theme": label})

        uri_map = {
            "bluetooth": ("ms-settings:bluetooth", "Opening Bluetooth settings, sir."),
            "wifi": ("ms-settings:network-wifi", "Opening Wi-Fi settings, sir."),
            "dnd": ("ms-settings:quiethours", "Opening Do Not Disturb settings, sir."),
        }
        if action in uri_map:
            uri, msg = uri_map[action]
            try:
                self._open_uri(uri)
                return CommandResult(success=True, spoken_response=msg, data={"uri": uri})
            except Exception as exc:
                logger.warning("Failed to open %s: %s", uri, exc)
                return CommandResult(success=False, spoken_response=f"I couldn't open {action} settings, sir.")

        if action == "list_audio_outputs":
            outputs = self._list_outputs()
            if not outputs:
                return CommandResult(success=True, spoken_response="I couldn't detect playback devices right now, sir.", data={"outputs": []})
            names = ", ".join(o["name"] for o in outputs[:4])
            return CommandResult(success=True, spoken_response=f"Available audio outputs: {names}, sir.", data={"outputs": outputs})

        if action == "switch_audio_output":
            outputs = self._list_outputs()
            match = next((o for o in outputs if device in o["name"].lower()), None) if device else None
            if match and self._switch_output(match["id"]):
                return CommandResult(
                    success=True,
                    spoken_response=f"Switched audio output to {match['name']}, sir.",
                    data={"device": match},
                )
            self._open_uri("ms-settings:sound")
            return CommandResult(
                success=False,
                spoken_response="I opened Sound settings so you can pick that output device, sir.",
                data={"outputs": outputs},
            )

        return CommandResult(success=False, spoken_response="Unknown system control action, sir.")
