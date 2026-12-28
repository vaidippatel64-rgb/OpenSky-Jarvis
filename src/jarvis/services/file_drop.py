"""Context extractor for files dropped onto the Jarvis Command-Center HUD."""

from __future__ import annotations

from pathlib import Path
from typing import Any

_IMAGE_EXTS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
)
_TEXT_EXTS: frozenset[str] = frozenset(
    {
        ".txt",
        ".md",
        ".py",
        ".js",
        ".ts",
        ".tsx",
        ".jsx",
        ".json",
        ".yaml",
        ".yml",
        ".toml",
        ".ini",
        ".cfg",
        ".csv",
        ".tsv",
        ".log",
        ".html",
        ".css",
        ".sql",
        ".sh",
        ".ps1",
        ".bat",
        ".xml",
        ".rs",
        ".go",
        ".java",
        ".c",
        ".cpp",
        ".h",
    }
)


def extract_dropped_file_context(
    path: str | Path,
    max_chars: int = 3500,
) -> dict[str, Any]:
    """Read lightweight metadata & preview text for a PDF, image, text, or binary file."""
    target = Path(path)
    if not target.exists():
        return {"ok": False, "path": str(target), "error": f"File not found: {target.name}"}
    if target.is_dir():
        return {"ok": False, "path": str(target), "error": f"'{target.name}' is a folder, not a file."}

    size_bytes = target.stat().st_size
    size_kb = max(0.1, size_bytes / 1024.0) if size_bytes > 0 else 0.0
    ext = target.suffix.lower()

    if ext == ".pdf":
        try:
            from pypdf import PdfReader

            reader = PdfReader(str(target))
            page_count = len(reader.pages)
            chunks: list[str] = []
            used = 0
            for page in reader.pages[:8]:
                txt = (page.extract_text() or "").strip()
                if not txt:
                    continue
                remaining = max_chars - used
                if remaining <= 0:
                    break
                piece = txt[:remaining]
                chunks.append(piece)
                used += len(piece)
            content = "\n\n".join(chunks).strip()
            return {
                "ok": True,
                "name": target.name,
                "kind": "pdf",
                "pages": page_count,
                "size_bytes": size_bytes,
                "summary_header": f"PDF: {target.name} ({page_count} page(s), {size_kb:.1f} KB)",
                "content": content,
                "path": str(target.resolve()),
            }
        except Exception as exc:
            return {
                "ok": False,
                "name": target.name,
                "kind": "pdf",
                "path": str(target),
                "error": f"Could not read PDF '{target.name}': {exc}",
            }

    if ext in _IMAGE_EXTS:
        try:
            from PIL import Image

            with Image.open(target) as img:
                w, h = img.size
                fmt = str(img.format or ext.lstrip(".").upper())
                mode = str(img.mode or "")
            return {
                "ok": True,
                "name": target.name,
                "kind": "image",
                "width": w,
                "height": h,
                "format": fmt,
                "mode": mode,
                "size_bytes": size_bytes,
                "summary_header": f"Image: {target.name} ({w}x{h} {fmt}, {size_kb:.1f} KB)",
                "content": f"Image loaded: {target.name} ({w}x{h}, {fmt}, mode={mode}).",
                "path": str(target.resolve()),
            }
        except Exception as exc:
            return {
                "ok": False,
                "name": target.name,
                "kind": "image",
                "path": str(target),
                "error": f"Could not inspect image '{target.name}': {exc}",
            }

    if ext in _TEXT_EXTS or (ext == "" and size_bytes <= 256 * 1024):
        try:
            raw = target.read_text(encoding="utf-8", errors="replace")
            content = raw[:max_chars].strip()
            line_count = len(raw.splitlines())
            return {
                "ok": True,
                "name": target.name,
                "kind": "text",
                "lines": line_count,
                "size_bytes": size_bytes,
                "summary_header": f"Text/Code: {target.name} ({line_count} line(s), {size_kb:.1f} KB)",
                "content": content,
                "path": str(target.resolve()),
            }
        except Exception as exc:
            return {
                "ok": False,
                "name": target.name,
                "kind": "text",
                "path": str(target),
                "error": f"Could not read '{target.name}': {exc}",
            }

    return {
        "ok": True,
        "name": target.name,
        "kind": "binary",
        "size_bytes": size_bytes,
        "summary_header": f"File: {target.name} ({ext or 'binary'}, {size_kb:.1f} KB)",
        "content": "",
        "path": str(target.resolve()),
    }
