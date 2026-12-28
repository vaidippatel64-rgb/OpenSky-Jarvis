"""Universal Windows app discovery, reliable launching, and guarded app-closing plugins."""

from __future__ import annotations

import difflib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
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

PROTECTED_PROCESSES: frozenset[str] = frozenset(
    {
        "explorer.exe",
        "csrss.exe",
        "wininit.exe",
        "winlogon.exe",
        "services.exe",
        "lsass.exe",
        "svchost.exe",
        "smss.exe",
        "system",
        "dwm.exe",
    }
)

_SKIP_SHORTCUT_TOKENS = (
    "uninstall",
    "readme",
    "help",
    "license",
    "manual",
    "documentation",
    "install additional",
)

_KNOWN_SITE_NAMES: frozenset[str] = frozenset(
    {
        "youtube",
        "you tube",
        "youtube music",
        "google",
        "maps",
        "google maps",
        "amazon",
        "amazon india",
        "flipkart",
        "google drive",
        "github",
        "gmail",
        "chatgpt",
        "reddit",
        "wikipedia",
        "instagram",
        "linkedin",
        "netflix",
        "twitter",
    }
)

_BROWSER_NAMES: frozenset[str] = frozenset(
    {
        "chrome",
        "google chrome",
        "brave",
        "brave browser",
        "edge",
        "microsoft edge",
        "firefox",
        "opera",
        "arc",
    }
)

COMMON_SYNONYMS: dict[str, str] = {
    "vs code": "visual studio code",
    "vscode": "visual studio code",
    "code": "visual studio code",
    "edge": "microsoft edge",
    "chrome": "google chrome",
    "brave browser": "brave",
    "calc": "calculator",
    "files": "file explorer",
    "explorer": "file explorer",
    "store": "microsoft store",
    "cmd": "command prompt",
    "snip": "snipping tool",
    "task manager": "task manager",
    "taskmgr": "task manager",
    "settings": "settings",
    "windows settings": "settings",
    "system settings": "settings",
    "terminal": "terminal",
    "control panel": "control panel",
    "powershell": "windows powershell 5.1",
}

_URI_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]+:")
_APPS_FOLDER_PREFIX = "shell:appsfolder\\"
_OPEN_RE = re.compile(r"^(?:open|launch|start|run)\s+(?:the\s+)?(.+?)(?:\s+app)?$")
_CLOSE_RE = re.compile(r"^(?:close|quit|exit|terminate)\s+(?:the\s+)?(.+?)(?:\s+app)?$")
_LIST_APPS_RE = re.compile(
    r"^(?:what\s+apps\s+(?:are|do\s+i\s+have)\s+installed|list\s+(?:my\s+)?(?:installed\s+)?apps|show\s+(?:my\s+)?(?:installed\s+)?apps)$"
)
_SEARCH_APPS_RE = re.compile(r"^search\s+(?:installed\s+)?apps\s+for\s+(.+)$")

_CLOSE_EXE_OVERRIDES: dict[str, tuple[str, ...]] = {
    "settings": ("systemsettings.exe",),
    "windows settings": ("systemsettings.exe",),
    "system settings": ("systemsettings.exe",),
    "calculator": ("calculatorapp.exe", "calc.exe"),
    "whatsapp": ("whatsapp.root.exe", "whatsapp.exe"),
    "spotify": ("spotify.exe",),
    "discord": ("discord.exe",),
    "brave": ("brave.exe",),
    "brave browser": ("brave.exe",),
    "edge": ("msedge.exe",),
    "microsoft edge": ("msedge.exe",),
    "camera": ("windowscamera.exe",),
    "clock": ("time.exe",),
    "store": ("winstore.app.exe",),
    "microsoft store": ("winstore.app.exe",),
    "task manager": ("taskmgr.exe",),
    "taskmgr": ("taskmgr.exe",),
    "snipping tool": ("snippingtool.exe", "screenclippinghost.exe"),
}

_CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


def _should_skip_name(name: str) -> bool:
    if not name:
        return True
    return any(tok in name for tok in _SKIP_SHORTCUT_TOKENS)


def discover_start_apps() -> dict[str, str]:
    """Discover installed Win32/UWP/Store/Squirrel apps via PowerShell Get-StartApps."""
    if sys.platform != "win32":
        return {}
    try:
        proc = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-WindowStyle",
                "Hidden",
                "-Command",
                "Get-StartApps | Select-Object Name,AppID | ConvertTo-Json -Compress",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=6.0,
            creationflags=_CREATE_NO_WINDOW,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {}
        raw = json.loads(proc.stdout)
        items = [raw] if isinstance(raw, dict) else raw if isinstance(raw, list) else []
    except Exception as exc:
        logger.debug("Get-StartApps discovery skipped (%s).", exc)
        return {}

    discovered: dict[str, str] = {}
    for entry in items:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("Name") or "").strip().lower()
        app_id = str(entry.get("AppID") or "").strip()
        if not app_id or _should_skip_name(name):
            continue
        if app_id.lower().startswith(("http://", "https://")):
            continue
        discovered.setdefault(name, f"shell:AppsFolder\\{app_id}")
    return discovered


def discover_registry_app_paths() -> dict[str, str]:
    """Discover installed executables via Windows Registry App Paths (<2 ms)."""
    if sys.platform != "win32":
        return {}
    discovered: dict[str, str] = {}
    try:
        import winreg

        for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
            try:
                with winreg.OpenKey(
                    hive, r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths"
                ) as root_key:
                    idx = 0
                    while True:
                        try:
                            sub_name = winreg.EnumKey(root_key, idx)
                        except OSError:
                            break
                        idx += 1
                        try:
                            with winreg.OpenKey(root_key, sub_name) as sub_key:
                                val, _ = winreg.QueryValueEx(sub_key, "")
                                exe_path = str(val).strip().strip('"')
                                if exe_path and Path(exe_path).exists():
                                    low = sub_name.strip().lower()
                                    stem = low.removesuffix(".exe")
                                    if not _should_skip_name(stem):
                                        discovered.setdefault(stem, exe_path)
                        except OSError:
                            continue
            except OSError:
                continue
    except Exception as exc:
        logger.debug("Registry App Paths discovery skipped (%s).", exc)
    return discovered


def discover_start_menu_apps(
    search_dirs: list[Path] | None = None,
) -> dict[str, str]:
    """Scan Windows Start Menu shortcut folders (and Desktop root) for .lnk targets."""
    if search_dirs is None:
        dirs: list[Path] = []
        appdata = os.environ.get("APPDATA")
        programdata = os.environ.get("ProgramData")
        if appdata:
            dirs.append(Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs")
        if programdata:
            dirs.append(Path(programdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs")
        desktop_root = Path.home() / "Desktop"
    else:
        dirs = list(search_dirs)
        desktop_root = None

    discovered: dict[str, str] = {}
    for root in dirs:
        if not root.exists():
            continue
        try:
            for lnk in root.rglob("*.lnk"):
                name = lnk.stem.strip().lower()
                if _should_skip_name(name):
                    continue
                discovered.setdefault(name, str(lnk))
        except (PermissionError, OSError) as exc:
            logger.debug("Skipping Start Menu directory %s (%s).", root, exc)

    if desktop_root is not None and desktop_root.exists():
        try:
            for lnk in desktop_root.glob("*.lnk"):
                name = lnk.stem.strip().lower()
                if _should_skip_name(name):
                    continue
                discovered.setdefault(name, str(lnk))
        except (PermissionError, OSError) as exc:
            logger.debug("Skipping Desktop shortcut scan (%s).", exc)

    return discovered


def _is_verified_target(target: str) -> bool:
    t = target.strip()
    if not t:
        return False
    if t.lower().startswith(_APPS_FOLDER_PREFIX):
        return True
    if _URI_SCHEME_RE.match(t):
        return True
    try:
        if Path(t).exists():
            return True
    except OSError:
        pass
    if shutil.which(t):
        return True
    if not t.lower().endswith(".exe") and shutil.which(f"{t}.exe"):
        return True
    return False


def _default_launcher(target: str) -> None:
    # Microsoft Store / UWP / Squirrel AppsFolder targets
    if target.lower().startswith(_APPS_FOLDER_PREFIX):
        subprocess.Popen(
            ["explorer.exe", target],
            shell=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return
    # Multi-character URI schemes (ms-settings:, whatsapp:, microsoft.windows.camera:)
    if _URI_SCHEME_RE.match(target) and hasattr(os, "startfile"):
        os.startfile(target)  # type: ignore[attr-defined]
        return
    # Existing .lnk shortcut
    if target.lower().endswith(".lnk") and Path(target).exists() and hasattr(os, "startfile"):
        os.startfile(target)  # type: ignore[attr-defined]
        return
    # Existing absolute executable path
    if target.lower().endswith(".exe") and Path(target).exists():
        subprocess.Popen(
            [target],
            shell=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return

    resolved = shutil.which(target) or (
        shutil.which(f"{target}.exe") if not target.lower().endswith(".exe") else None
    )
    if resolved:
        subprocess.Popen(
            [resolved],
            shell=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return
    if hasattr(os, "startfile"):
        os.startfile(target)  # type: ignore[attr-defined]
    else:
        subprocess.Popen(
            [target],
            shell=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def _display_name(alias: str) -> str:
    special = {
        "vscode": "VS Code",
        "vs code": "VS Code",
        "visual studio code": "VS Code",
        "powershell": "PowerShell",
        "cmd": "Command Prompt",
        "chatgpt": "ChatGPT",
        "whatsapp": "WhatsApp",
    }
    return special.get(alias.lower(), alias.title())


def _build_verified_catalog(
    configured: dict[str, str],
    discovered: dict[str, str],
) -> dict[str, str]:
    """Merge discovered verified apps with config aliases without clobbering real paths."""
    catalog: dict[str, str] = {k.strip().lower(): v.strip() for k, v in discovered.items()}

    for raw_alias, raw_target in configured.items():
        alias = raw_alias.strip().lower()
        target = raw_target.strip()
        if not alias or not target:
            continue
        if _is_verified_target(target):
            catalog[alias] = target
            continue
        # Unverified bare string (e.g. 'brave' or 'spotify') -> link to verified discovered entry if present!
        t_low = target.lower().removesuffix(".exe")
        for key_candidate in (t_low, alias, COMMON_SYNONYMS.get(t_low, ""), COMMON_SYNONYMS.get(alias, "")):
            if key_candidate and key_candidate in discovered:
                catalog[alias] = discovered[key_candidate]
                break
        # Never overwrite a verified entry with an unverified bare string.
    return catalog


_FOCUS_IF_OPEN_APPS: frozenset[str] = frozenset(
    {
        "brave",
        "google chrome",
        "microsoft edge",
        "firefox",
        "whatsapp",
        "spotify",
        "discord",
        "visual studio code",
        "settings",
    }
)
_FOCUS_WINDOW_TITLES: dict[str, str] = {
    "brave": "Brave",
    "google chrome": "Chrome",
    "microsoft edge": "Edge",
    "firefox": "Firefox",
    "whatsapp": "WhatsApp",
    "spotify": "Spotify",
    "discord": "Discord",
    "visual studio code": "Visual Studio Code",
    "settings": "Settings",
}


class OpenAppPlugin(CommandPlugin):
    """Launches ANY installed Windows app using multi-source discovery + fuzzy matching."""

    def __init__(
        self,
        apps: dict[str, str],
        launcher: Callable[[str], None] = _default_launcher,
        discovered_apps: dict[str, str] | None = None,
        discover_start_menu: bool = True,
        verifier: Callable[[str], bool] = _is_verified_target,
        focus_window_fn: Callable[[str], str | None] | None = None,
    ) -> None:
        configured = {k.strip().lower(): v.strip() for k, v in apps.items()}
        if discovered_apps is not None:
            discovered = {k.strip().lower(): v.strip() for k, v in discovered_apps.items()}
        elif discover_start_menu:
            start_apps = discover_start_apps()
            start_menu = discover_start_menu_apps()
            reg_apps = discover_registry_app_paths()
            # Priority: Registry full .exe > Start Menu .lnk > shell:AppsFolder\<AppID>
            discovered = {**start_apps, **start_menu, **reg_apps}
        else:
            discovered = {}

        if verifier is _is_verified_target:
            self._apps = _build_verified_catalog(configured, discovered)
        else:
            catalog = dict(discovered)
            for alias, target in configured.items():
                if verifier(target):
                    catalog[alias] = target
                else:
                    t_low = target.lower().removesuffix(".exe")
                    for cand in (t_low, alias, COMMON_SYNONYMS.get(t_low, ""), COMMON_SYNONYMS.get(alias, "")):
                        if cand and cand in discovered:
                            catalog[alias] = discovered[cand]
                            break
            self._apps = catalog

        self._verifier = verifier
        self._core_aliases = sorted(k for k in configured if k in self._apps)
        self._launcher = launcher
        if focus_window_fn is not None:
            self._focus_window_fn: Callable[[str], str | None] | None = focus_window_fn
        elif launcher is _default_launcher:
            from jarvis.commands.windows_mgr import focus_window

            self._focus_window_fn = focus_window
        else:
            self._focus_window_fn = None
        self._spec = CommandSpec(
            name="open_app",
            description=(
                "Open ANY installed Windows application or system setting "
                "(e.g. Brave, Edge, Spotify, WhatsApp, Discord, VS Code, Notepad, Obsidian, Settings, Calculator). "
                "Supports fuzzy names; use list_installed_apps to check if unsure."
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "app": (
                    f"App name to launch (verified shortcuts include: {', '.join(self._core_aliases[:18])}, "
                    "plus all installed Start Menu/Store/Desktop apps)."
                ),
                "new_window": "Boolean; true only if the user explicitly asks for a brand-new window (default false: focuses existing open window first).",
            },
            examples=["open brave", "open spotify", "open settings", "launch vs code"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(
                regex=_OPEN_RE,
                extractor=lambda m: {"app": m.group(1).strip().lower()},
            )
        ]

    @property
    def app_names(self) -> list[str]:
        return sorted(self._apps.keys())

    def resolve_app(self, query: str, *, allow_fuzzy: bool = True) -> tuple[str, str] | None:
        q = query.strip().lower()
        if not q:
            return None
        if q in self._apps:
            return (q, self._apps[q])
        syn = COMMON_SYNONYMS.get(q)
        if syn and syn in self._apps:
            return (syn, self._apps[syn])
        if not allow_fuzzy or len(q) < 3:
            return None

        # Substring / word match preferring closest (shortest) installed app name.
        matches = [k for k in self._apps if q in k]
        if matches:
            best = min(matches, key=lambda name: (len(name), name))
            return (best, self._apps[best])

        # Reverse typo/close match (e.g. 'obsydian' -> 'obsidian', 'spotfy' -> 'spotify').
        close = difflib.get_close_matches(q, list(self._apps.keys()), n=1, cutoff=0.75)
        if close:
            return (close[0], self._apps[close[0]])
        return None

    def can_handle_direct(self, args: dict[str, Any]) -> bool:
        app = str(args.get("app", "")).strip().lower()
        if not app or app in _KNOWN_SITE_NAMES:
            return False
        # Direct routing uses exact/synonym match so websites never get hijacked by fuzzy app names.
        return self.resolve_app(app, allow_fuzzy=False) is not None

    def _missing_app_response(self, query: str) -> CommandResult:
        base = f"{_display_name(query)} doesn't appear to be installed on your computer, sir."
        if query.lower() in _BROWSER_NAMES:
            alt_browsers = [
                _display_name(b)
                for b in ("brave", "microsoft edge", "firefox", "google chrome")
                if b in self._apps and b != query.lower()
            ]
            if alt_browsers:
                base += f" I can open {' or '.join(alt_browsers[:2])} instead."
        return CommandResult(success=False, spoken_response=base)

    def execute(self, args: dict[str, Any]) -> CommandResult:
        raw_app = str(args.get("app", "")).strip().lower()
        if not raw_app:
            return CommandResult(
                success=False,
                spoken_response="Which application would you like me to open, sir?",
            )

        resolved = self.resolve_app(raw_app, allow_fuzzy=True)
        if resolved is None:
            return self._missing_app_response(raw_app)

        app_name, target = resolved
        if (
            app_name in _FOCUS_IF_OPEN_APPS
            and not bool(args.get("new_window", False))
            and self._focus_window_fn is not None
        ):
            title_query = _FOCUS_WINDOW_TITLES.get(app_name, _display_name(app_name))
            try:
                focused = self._focus_window_fn(title_query)
            except Exception:
                focused = None
            if focused:
                return CommandResult(
                    success=True,
                    spoken_response=f"Switched to {_display_name(app_name)}, sir.",
                    data={"app": app_name, "focused_existing": True, "window": focused},
                )
        try:
            self._launcher(target)
        except Exception as exc:
            logger.warning("Failed to launch %s (%s): %s", app_name, target, exc)
            return CommandResult(
                success=False,
                spoken_response=f"I found {_display_name(app_name)}, but Windows couldn't launch it, sir.",
            )
        return CommandResult(
            success=True,
            spoken_response=f"Opening {_display_name(app_name)}, sir.",
            data={"app": app_name, "target": target},
        )


class ListInstalledAppsPlugin(CommandPlugin):
    """Lists or filters installed applications available in OpenAppPlugin."""

    def __init__(self, open_app_plugin: OpenAppPlugin) -> None:
        self._open_app = open_app_plugin
        self._spec = CommandSpec(
            name="list_installed_apps",
            description="List or search applications actually installed on the user's Windows PC.",
            risk=RiskLevel.SAFE,
            parameters={"query": "Optional filter keyword (e.g. 'brave', 'music', 'code')."},
            examples=["what apps are installed", "list my apps", "search apps for brave"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(regex=_LIST_APPS_RE, extractor=lambda _m: {"query": ""}),
            CommandPattern(
                regex=_SEARCH_APPS_RE,
                extractor=lambda m: {"query": m.group(1).strip().lower()},
            ),
        ]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        query = str(args.get("query") or "").strip().lower()
        all_apps = self._open_app.app_names
        filtered = [a for a in all_apps if query in a] if query else all_apps
        if not filtered:
            return CommandResult(
                success=True,
                spoken_response=f"I didn't find any installed apps matching {query}, sir.",
                data={"apps": []},
            )
        sample = ", ".join(_display_name(a) for a in filtered[:10])
        return CommandResult(
            success=True,
            spoken_response=f"I found {len(filtered)} installed apps, including {sample}, sir.",
            data={"count": len(filtered), "apps": filtered[:40]},
        )


class CloseAppPlugin(CommandPlugin):
    """Gracefully terminates a user application after confirmation."""

    def __init__(
        self,
        apps: dict[str, str],
        require_confirm: bool = True,
        process_iter_fn: Callable[..., Any] = psutil.process_iter,
    ) -> None:
        self._apps = {k.strip().lower(): v.strip() for k, v in apps.items()}
        self._process_iter = process_iter_fn
        self._spec = CommandSpec(
            name="close_app",
            description="Close a running desktop application.",
            risk=RiskLevel.CONFIRM if require_confirm else RiskLevel.SAFE,
            parameters={"app": "Application name such as notepad or brave"},
            examples=["close notepad", "quit brave"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(
                regex=_CLOSE_RE,
                extractor=lambda m: {"app": m.group(1).strip().lower()},
            )
        ]

    def confirm_prompt(self, args: dict[str, Any]) -> str:
        app = str(args.get("app", "that application")).strip()
        return f"Shall I close {_display_name(app)}, sir?"

    def _resolve_exe_candidates(self, app: str) -> tuple[set[str], str | None]:
        lowered = app.lower()
        if lowered in _CLOSE_EXE_OVERRIDES:
            return (set(_CLOSE_EXE_OVERRIDES[lowered]), None)
        mapped = self._apps.get(lowered, lowered)
        if (
            mapped.lower().startswith(_APPS_FOLDER_PREFIX)
            or _URI_SCHEME_RE.match(mapped)
            or mapped.lower().endswith(".lnk")
        ):
            token = re.sub(r"[^a-z0-9]", "", lowered)
            protected_stems = {p.removesuffix(".exe") for p in PROTECTED_PROCESSES}
            if len(token) >= 3 and token not in protected_stems:
                return (set(), token)
            return (set(), None)
        exe = os.path.basename(mapped).lower()
        if not exe.endswith(".exe"):
            exe = f"{exe}.exe"
        return ({exe}, None)

    def execute(self, args: dict[str, Any]) -> CommandResult:
        app = str(args.get("app", "")).strip().lower()
        if not app:
            return CommandResult(
                success=False, spoken_response="Which application should I close, sir?"
            )
        exact_exes, stem_prefix = self._resolve_exe_candidates(app)
        protected_stems = {p.removesuffix(".exe") for p in PROTECTED_PROCESSES}
        if (exact_exes & PROTECTED_PROCESSES) or app in protected_stems or (
            stem_prefix is not None and stem_prefix in protected_stems
        ):
            return CommandResult(
                success=False,
                spoken_response=f"I'm afraid I can't close {_display_name(app)} as it's a protected Windows process, sir.",
            )
        if not exact_exes and not stem_prefix:
            return CommandResult(
                success=False,
                spoken_response=f"I can't automatically close {_display_name(app)}, sir.",
            )

        closed = 0
        matched_exe = ""
        for proc in self._process_iter(["name"]):
            try:
                name = (proc.info.get("name") or "").lower()
                if not name or name in PROTECTED_PROCESSES:
                    continue
                is_match = name in exact_exes or (
                    stem_prefix is not None
                    and name.endswith(".exe")
                    and name.removesuffix(".exe").startswith(stem_prefix)
                )
                if is_match:
                    proc.terminate()
                    closed += 1
                    matched_exe = name
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        if closed == 0:
            return CommandResult(
                success=False,
                spoken_response=f"{_display_name(app)} doesn't appear to be running, sir.",
            )
        return CommandResult(
            success=True,
            spoken_response=f"Closed {_display_name(app)}, sir.",
            data={"app": app, "exe": matched_exe, "closed_count": closed},
        )
