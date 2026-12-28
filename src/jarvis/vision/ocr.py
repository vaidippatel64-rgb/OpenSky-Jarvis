"""Instant local Windows OCR engine backed by a persistent WinRT PowerShell worker."""

from __future__ import annotations

import difflib
import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from PIL import Image, ImageGrab

logger = logging.getLogger(__name__)

_PS_OCR_WORKER = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Storage.FileAccessMode, Windows.Storage, ContentType=WindowsRuntime]
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]
function Await-WinRT($op, $type) {
    $task = $asTaskGeneric.MakeGenericMethod($type).Invoke($null, @($op))
    $task.Wait() | Out-Null
    return $task.Result
}
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if ($null -eq $engine) {
    $lang = New-Object Windows.Globalization.Language('en-US')
    $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang)
}
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
[Console]::Out.WriteLine('{"ready":true}')
[Console]::Out.Flush()
while ($true) {
    $path = [Console]::In.ReadLine()
    if ($null -eq $path) { break }
    $path = $path.Trim()
    if ($path -eq '__EXIT__') { break }
    if (-not $path -or -not (Test-Path -LiteralPath $path)) {
        [Console]::Out.WriteLine('{"ok":false,"error":"missing_file","text":"","words":[],"lines":[]}')
        [Console]::Out.Flush()
        continue
    }
    try {
        $file = Await-WinRT ([Windows.Storage.StorageFile]::GetFileFromPathAsync($path)) ([Windows.Storage.StorageFile])
        $stream = Await-WinRT ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
        $decoder = Await-WinRT ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bmp = Await-WinRT ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        $res = Await-WinRT ($engine.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult])
        $pw = [double][Math]::Max(1, $bmp.PixelWidth)
        $ph = [double][Math]::Max(1, $bmp.PixelHeight)
        $words = New-Object System.Collections.ArrayList
        $lines = New-Object System.Collections.ArrayList
        $lineIdx = 0
        foreach ($line in $res.Lines) {
            [void]$lines.Add($line.Text)
            foreach ($w in $line.Words) {
                $r = $w.BoundingRect
                $l = [int][Math]::Round([Math]::Max(0, [Math]::Min(1000, $r.X * 1000.0 / $pw)))
                $t = [int][Math]::Round([Math]::Max(0, [Math]::Min(1000, $r.Y * 1000.0 / $ph)))
                $ri = [int][Math]::Round([Math]::Max(0, [Math]::Min(1000, ($r.X + $r.Width) * 1000.0 / $pw)))
                $bo = [int][Math]::Round([Math]::Max(0, [Math]::Min(1000, ($r.Y + $r.Height) * 1000.0 / $ph)))
                $cx = [int][Math]::Round(($l + $ri) / 2.0)
                $cy = [int][Math]::Round(($t + $bo) / 2.0)
                [void]$words.Add(@{ text = $w.Text; x = $cx; y = $cy; left = $l; top = $t; right = $ri; bottom = $bo; line = $lineIdx })
            }
            $lineIdx++
        }
        $stream.Dispose()
        $out = @{ ok = $true; text = $res.Text; words = $words; lines = $lines } | ConvertTo-Json -Compress -Depth 4
        [Console]::Out.WriteLine($out)
    } catch {
        $err = @{ ok = $false; error = $_.Exception.Message; text = ''; words = @(); lines = @() } | ConvertTo-Json -Compress
        [Console]::Out.WriteLine($err)
    }
    [Console]::Out.Flush()
}
"""


@dataclass(frozen=True)
class OCRWord:
    """A recognized OCR word or merged phrase in normalized 0..1000 coordinates."""

    text: str
    x: int
    y: int
    left: int
    top: int
    right: int
    bottom: int
    line: int = 0


@dataclass(frozen=True)
class OCRResult:
    """Full OCR output containing joined text, lines, and normalized word boxes."""

    text: str = ""
    words: list[OCRWord] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)


def find_text_matches(result: OCRResult, query: str, max_results: int = 6) -> list[OCRWord]:
    """Match single words, adjacent multi-word phrases on a line, or fuzzy tokens."""
    clean_q = " ".join((query or "").strip().lower().split())
    if not clean_q or not result.words:
        return []

    q_tokens = clean_q.split()
    hits: list[tuple[float, OCRWord]] = []

    if len(q_tokens) > 1:
        # Group words by line index preserving horizontal order.
        by_line: dict[int, list[OCRWord]] = {}
        for w in result.words:
            by_line.setdefault(w.line, []).append(w)
        for line_words in by_line.values():
            ordered = sorted(line_words, key=lambda w: w.left)
            span = len(q_tokens)
            for i in range(0, max(0, len(ordered) - span + 1)):
                chunk = ordered[i : i + span]
                joined = " ".join(w.text.strip().lower() for w in chunk)
                if joined == clean_q:
                    score = 1.0
                elif clean_q in joined:
                    score = 0.9
                else:
                    score = difflib.SequenceMatcher(None, clean_q, joined).ratio()
                if score >= 0.78:
                    l = min(w.left for w in chunk)
                    t = min(w.top for w in chunk)
                    r = max(w.right for w in chunk)
                    b = max(w.bottom for w in chunk)
                    hits.append(
                        (
                            score,
                            OCRWord(
                                text=" ".join(w.text for w in chunk),
                                x=round((l + r) / 2.0),
                                y=round((t + b) / 2.0),
                                left=l,
                                top=t,
                                right=r,
                                bottom=b,
                                line=chunk[0].line,
                            ),
                        )
                    )

    for w in result.words:
        wl = w.text.strip().lower()
        if not wl:
            continue
        if wl == clean_q:
            score = 1.0
        elif clean_q in wl:
            score = 0.88
        elif len(q_tokens) == 1:
            ratio = difflib.SequenceMatcher(None, clean_q, wl).ratio()
            score = ratio if ratio >= 0.74 else 0.0
        else:
            score = 0.0
        if score > 0.0:
            hits.append((score, w))

    hits.sort(key=lambda pair: (-pair[0], pair[1].top, pair[1].left))
    deduped: list[OCRWord] = []
    for _score, item in hits:
        if any(abs(k.x - item.x) <= 10 and abs(k.y - item.y) <= 10 for k in deduped):
            continue
        deduped.append(item)
        if len(deduped) >= max(1, int(max_results)):
            break
    return deduped


class ScreenOCREngine:
    """Thread-safe local WinRT OCR engine with persistent PowerShell worker."""

    def __init__(
        self,
        backend_fn: Callable[[Image.Image], OCRResult] | None = None,
        grab_fn: Callable[[], Image.Image] = ImageGrab.grab,
    ) -> None:
        self._backend_fn = backend_fn
        self._grab_fn = grab_fn
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None

    def _start_worker_locked(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-Command",
                _PS_OCR_WORKER,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=flags,
        )
        ready_line = proc.stdout.readline().strip() if proc.stdout else ""
        if '"ready"' not in ready_line:
            err = proc.stderr.read().strip() if proc.stderr else ""
            proc.kill()
            raise RuntimeError(f"WinRT OCR worker failed to start: {ready_line or err}")
        self._proc = proc
        return proc

    def recognize_image(self, image: Image.Image) -> OCRResult:
        if self._backend_fn is not None:
            return self._backend_fn(image)
        if sys.platform != "win32":
            return OCRResult()

        fd, tmp_path = tempfile.mkstemp(prefix="jarvis_ocr_", suffix=".png")
        os.close(fd)
        try:
            rgb = image if image.mode == "RGB" else image.convert("RGB")
            rgb.save(tmp_path, format="PNG")
            with self._lock:
                for attempt in range(2):
                    try:
                        proc = self._start_worker_locked()
                        assert proc.stdin is not None and proc.stdout is not None
                        proc.stdin.write(tmp_path + "\n")
                        proc.stdin.flush()
                        raw = proc.stdout.readline().strip()
                        if not raw:
                            raise RuntimeError("Empty OCR worker response")
                        payload = json.loads(raw)
                        if not payload.get("ok"):
                            logger.debug("WinRT OCR error: %s", payload.get("error"))
                            return OCRResult()
                        words: list[OCRWord] = []
                        for item in payload.get("words") or []:
                            words.append(
                                OCRWord(
                                    text=str(item.get("text") or ""),
                                    x=int(item.get("x", 0)),
                                    y=int(item.get("y", 0)),
                                    left=int(item.get("left", 0)),
                                    top=int(item.get("top", 0)),
                                    right=int(item.get("right", 0)),
                                    bottom=int(item.get("bottom", 0)),
                                    line=int(item.get("line", 0)),
                                )
                            )
                        lines = [str(ln) for ln in (payload.get("lines") or [])]
                        text = str(payload.get("text") or "")
                        return OCRResult(text=text, words=words, lines=lines)
                    except Exception as exc:
                        self._kill_worker_locked()
                        if attempt == 1:
                            logger.warning("WinRT OCR failed after restart: %s", exc)
                            return OCRResult()
            return OCRResult()
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    def recognize_screen(self) -> OCRResult:
        try:
            img = self._grab_fn()
        except Exception as exc:
            logger.warning("Screen capture for OCR failed: %s", exc)
            return OCRResult()
        return self.recognize_image(img)

    def _kill_worker_locked(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin and proc.poll() is None:
                proc.stdin.write("__EXIT__\n")
                proc.stdin.flush()
        except Exception:
            pass
        try:
            proc.terminate()
            proc.wait(timeout=1.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            self._kill_worker_locked()
