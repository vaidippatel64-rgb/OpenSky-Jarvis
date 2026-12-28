"""Proactive Guardian Watchers service (screen text, process exit, web change, file appear)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import psutil

logger = logging.getLogger(__name__)


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    content = json.dumps(payload, indent=2, ensure_ascii=False)
    for attempt in range(5):
        try:
            tmp.write_text(content, encoding="utf-8")
            os.replace(tmp, path)
            return
        except OSError:
            if attempt == 4:
                path.write_text(content, encoding="utf-8")
                tmp.unlink(missing_ok=True)
                return
            time.sleep(0.05 * (attempt + 1))


@dataclass
class WatchRule:
    id: str
    kind: str  # screen_text | process_exit | web_change | file_appear
    target: str
    label: str = ""
    one_shot: bool = True
    enabled: bool = True
    created_at: str = ""
    last_hash: str = ""
    saw_process: bool = False


class GuardianWatcherService:
    """Monitors active rules silently; zero CPU polling when no rules are armed."""

    def __init__(
        self,
        store_path: Path,
        *,
        on_trigger: Callable[[WatchRule, str], None] | None = None,
        ocr_text_fn: Callable[[], str] | None = None,
        process_running_fn: Callable[[str], bool] | None = None,
        fetch_url_fn: Callable[[str], str] | None = None,
        poll_interval: float = 10.0,
    ) -> None:
        self._path = Path(store_path)
        self._on_trigger = on_trigger
        self._ocr_text_fn = ocr_text_fn
        self._process_running_fn = process_running_fn or self._default_process_running
        self._fetch_url_fn = fetch_url_fn or self._default_fetch_url
        self._poll_interval = max(1.0, float(poll_interval))

        self._lock = threading.Lock()
        self._rules: list[WatchRule] = []
        self._next_num = 1
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._load()

    @staticmethod
    def _default_process_running(name: str) -> bool:
        needle = (name or "").strip().lower()
        if not needle:
            return False
        for proc in psutil.process_iter(["name"]):
            try:
                pname = str(proc.info.get("name") or "").lower()
                if needle in pname:
                    return True
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return False

    @staticmethod
    def _default_fetch_url(url: str) -> str:
        with httpx.Client(timeout=8.0, follow_redirects=True) as client:
            resp = client.get(url)
            resp.raise_for_status()
            return resp.text[:20000]

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                for item in raw:
                    if isinstance(item, dict) and item.get("id") and item.get("kind"):
                        self._rules.append(
                            WatchRule(
                                id=str(item["id"]),
                                kind=str(item["kind"]),
                                target=str(item.get("target") or ""),
                                label=str(item.get("label") or ""),
                                one_shot=bool(item.get("one_shot", True)),
                                enabled=bool(item.get("enabled", True)),
                                created_at=str(item.get("created_at") or ""),
                                last_hash=str(item.get("last_hash") or ""),
                                saw_process=bool(item.get("saw_process", False)),
                            )
                        )
                nums = [int(r.id[1:]) for r in self._rules if r.id.startswith("W") and r.id[1:].isdigit()]
                if nums:
                    self._next_num = max(nums) + 1
        except Exception as exc:
            logger.debug("Could not load watchers.json: %s", exc)

    def _save_locked(self) -> None:
        _write_json_atomic(self._path, [asdict(r) for r in self._rules])

    def add_rule(
        self,
        kind: str,
        target: str,
        label: str = "",
        *,
        one_shot: bool = True,
    ) -> WatchRule:
        k = (kind or "").strip().lower()
        if k not in ("screen_text", "process_exit", "web_change", "file_appear"):
            raise ValueError(f"Unsupported watcher kind: {k!r}")
        t = (target or "").strip()
        if not t:
            raise ValueError("Watcher target cannot be empty.")
        rule = WatchRule(
            id=f"W{self._next_num:03d}",
            kind=k,
            target=t,
            label=(label or f"{k}: {t}").strip(),
            one_shot=bool(one_shot),
            enabled=True,
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        if k == "process_exit":
            rule.saw_process = self._process_running_fn(t)
        with self._lock:
            self._next_num += 1
            self._rules.append(rule)
            self._save_locked()
        return rule

    def list_rules(self) -> list[dict[str, Any]]:
        with self._lock:
            return [asdict(r) for r in self._rules if r.enabled]

    def remove_rule(self, rule_id: str) -> bool:
        target = (rule_id or "").strip().upper()
        with self._lock:
            before = len(self._rules)
            self._rules = [r for r in self._rules if r.id.upper() != target]
            changed = len(self._rules) != before
            if changed:
                self._save_locked()
            return changed

    def clear(self) -> int:
        with self._lock:
            count = len(self._rules)
            self._rules.clear()
            self._save_locked()
            return count

    def check_once(self) -> list[tuple[WatchRule, str]]:
        with self._lock:
            active = [r for r in self._rules if r.enabled]
        if not active:
            return []

        fired: list[tuple[WatchRule, str]] = []
        screen_cache: str | None = None
        dirty = False

        for rule in active:
            detail = ""
            triggered = False
            try:
                if rule.kind == "screen_text" and self._ocr_text_fn is not None:
                    if screen_cache is None:
                        screen_cache = self._ocr_text_fn() or ""
                    if rule.target.lower() in screen_cache.lower():
                        triggered = True
                        detail = f"Saw '{rule.target}' on screen."
                elif rule.kind == "process_exit":
                    running = self._process_running_fn(rule.target)
                    if running and not rule.saw_process:
                        rule.saw_process = True
                        dirty = True
                    elif not running and rule.saw_process:
                        triggered = True
                        detail = f"Process '{rule.target}' finished and exited."
                elif rule.kind == "file_appear":
                    p = Path(rule.target)
                    if p.exists():
                        triggered = True
                        detail = f"File appeared: {p.name}."
                elif rule.kind == "web_change":
                    body = self._fetch_url_fn(rule.target)
                    digest = hashlib.sha256(body.encode("utf-8", errors="ignore")).hexdigest()[:16]
                    if not rule.last_hash:
                        rule.last_hash = digest
                        dirty = True
                    elif digest != rule.last_hash:
                        rule.last_hash = digest
                        dirty = True
                        triggered = True
                        detail = f"Page changed at {rule.target}."
            except Exception as exc:
                logger.debug("Watcher %s (%s) check skipped: %s", rule.id, rule.kind, exc)
                continue

            if triggered:
                fired.append((rule, detail))
                if rule.one_shot:
                    rule.enabled = False
                    dirty = True
                if self._on_trigger is not None:
                    try:
                        self._on_trigger(rule, detail)
                    except Exception as exc:
                        logger.debug("Watcher callback failed: %s", exc)

        if dirty:
            with self._lock:
                self._save_locked()
        return fired

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._loop, name="JarvisGuardianWatchers", daemon=True
            )
            self._thread.start()

    def stop(self, timeout: float = 1.5) -> None:
        self._stop_event.set()
        with self._lock:
            t = self._thread
            self._thread = None
        if t is not None:
            t.join(timeout=timeout)

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.check_once()
            except Exception as exc:
                logger.debug("Guardian watcher tick error: %s", exc)
            self._stop_event.wait(self._poll_interval)
