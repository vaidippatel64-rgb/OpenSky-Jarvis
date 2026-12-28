"""System telemetry helpers: GPU temperature, per-drive storage, and low-disk alerts."""

from __future__ import annotations

import logging
import subprocess
import threading
import time
from collections.abc import Callable
from typing import Any

import psutil

logger = logging.getLogger(__name__)

_GPU_CACHE_LOCK = threading.Lock()
_GPU_CACHE: tuple[float, int | None] = (0.0, None)
_GPU_CACHE_TTL_S = 5.0


def get_gpu_temp_c(
    run_cmd: Callable[..., Any] = subprocess.run,
    *,
    use_cache: bool = True,
) -> int | None:
    """Query NVIDIA GPU temperature (°C) via nvidia-smi with graceful fallback and caching."""
    global _GPU_CACHE
    now = time.monotonic()
    effective_cache = bool(use_cache) and run_cmd is subprocess.run
    if effective_cache:
        with _GPU_CACHE_LOCK:
            ts, cached = _GPU_CACHE
            if ts > 0.0 and (now - ts) < _GPU_CACHE_TTL_S:
                return cached
    temp: int | None = None
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = run_cmd(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=1.5,
            creationflags=flags,
        )
        if getattr(proc, "returncode", 1) == 0:
            raw = str(getattr(proc, "stdout", "") or "").strip().splitlines()
            if raw:
                val = raw[0].strip()
                if val.isdigit():
                    temp = int(val)
    except Exception as exc:
        logger.debug("GPU temperature query unavailable: %s", exc)
        temp = None
    if effective_cache:
        with _GPU_CACHE_LOCK:
            _GPU_CACHE = (now, temp)
    return temp


def list_disk_drives(
    partitions_fn: Callable[..., Any] = psutil.disk_partitions,
    usage_fn: Callable[[str], Any] = psutil.disk_usage,
) -> list[dict[str, Any]]:
    """Return fixed local drives with free/total GB and percent used."""
    drives: list[dict[str, Any]] = []
    seen: set[str] = set()
    try:
        parts = list(partitions_fn(all=False) or [])
    except Exception as exc:
        logger.debug("Disk partition listing failed: %s", exc)
        return []
    for part in parts:
        opts = str(getattr(part, "opts", "") or "").lower()
        if "cdrom" in opts or "removable" in opts:
            continue
        mount = str(getattr(part, "mountpoint", "") or "").strip()
        if not mount or mount in seen:
            continue
        seen.add(mount)
        try:
            usage = usage_fn(mount)
            free_gb = round(float(usage.free) / (1024 ** 3), 1)
            total_gb = round(float(usage.total) / (1024 ** 3), 1)
            drives.append(
                {
                    "mount": mount,
                    "free_gb": free_gb,
                    "total_gb": total_gb,
                    "percent": round(float(usage.percent), 1),
                }
            )
        except Exception:
            continue
    return drives


def find_low_disk_drives(
    threshold_gb: float = 20.0,
    partitions_fn: Callable[..., Any] = psutil.disk_partitions,
    usage_fn: Callable[[str], Any] = psutil.disk_usage,
) -> list[dict[str, Any]]:
    """Return local drives whose free space is below threshold_gb."""
    thresh = max(0.1, float(threshold_gb))
    return [
        d
        for d in list_disk_drives(partitions_fn=partitions_fn, usage_fn=usage_fn)
        if float(d.get("free_gb", 0.0)) < thresh
    ]


def collect_system_telemetry(
    *,
    run_cmd: Callable[..., Any] = subprocess.run,
    partitions_fn: Callable[..., Any] = psutil.disk_partitions,
    usage_fn: Callable[[str], Any] = psutil.disk_usage,
) -> dict[str, Any]:
    """Collect CPU, RAM, battery, GPU temperature, and drive free-space metrics."""
    cpu = 0.0
    ram = 0.0
    bat_str = "AC"
    try:
        cpu = float(psutil.cpu_percent(interval=None))
        ram = float(psutil.virtual_memory().percent)
        bat = psutil.sensors_battery()
        bat_str = f"{round(bat.percent)}%" if bat else "AC"
    except Exception:
        pass
    gpu_temp = get_gpu_temp_c(run_cmd=run_cmd)
    drives = list_disk_drives(partitions_fn=partitions_fn, usage_fn=usage_fn)
    return {
        "cpu": cpu,
        "ram": ram,
        "battery": bat_str,
        "gpu_temp_c": gpu_temp,
        "drives": drives,
    }
