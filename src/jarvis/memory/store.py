"""Local second-brain Markdown vault store with AGENTS.md, skills/, and read-only _raw/ protection."""

from __future__ import annotations

import logging
import re
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

_STARTER_PROFILE = """# Jarvis Profile

Edit this file to teach Jarvis who you are and how you like to work.
Jarvis reads this profile at the start of every Gemini 4 Live session.

## About Me
- Name: (optional)
- Preferences: Keep answers concise, calm, and helpful.

## Folders
- `notes/` — Jarvis saves spoken notes and reminders here.
- `skills/` — Drop custom Markdown skill files here to extend Jarvis automatically.
- `_raw/` — Drop reference Markdown/text files here (read-only: Jarvis never edits `_raw/`).
"""

_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9_-]+")
_MULTIDASH_RE = re.compile(r"-+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_MAX_PROFILE_CHARS = 4000


def _sanitize_slug(title: str) -> str:
    raw = title.strip()
    if not raw or ".." in raw or "/" in raw or "\\" in raw:
        raise ValueError(f"Invalid note title (path traversal rejected): {title!r}")
    slug = _SLUG_CLEAN_RE.sub("-", raw.lower()).strip("-_")
    slug = _MULTIDASH_RE.sub("-", slug)
    if not slug:
        slug = "note"
    if len(slug) > 60:
        slug = slug[:60].rstrip("-_") or "note"
    return slug


class MemoryStore:
    """Manages local Markdown notes, AGENTS.md, drop-in skills/, read-only _raw/, and optional vault_dir."""

    def __init__(
        self,
        root_dir: Path,
        profile_file: str = "PROFILE.md",
        vault_dir: Path | str | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.profile_path = self.root_dir / profile_file
        self.agents_path = self.root_dir / "AGENTS.md"
        self.notes_dir = self.root_dir / "notes"
        self.skills_dir = self.root_dir / "skills"
        self.raw_dir = self.root_dir / "_raw"
        self.vault_dir = (
            Path(vault_dir) if vault_dir and str(vault_dir).strip() else None
        )

    def ensure_initialized(self) -> None:
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.notes_dir.mkdir(parents=True, exist_ok=True)
        self.skills_dir.mkdir(parents=True, exist_ok=True)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        if not self.profile_path.exists():
            self.profile_path.write_text(_STARTER_PROFILE, encoding="utf-8")

    def read_profile(self) -> str:
        self.ensure_initialized()
        try:
            text = self.profile_path.read_text(encoding="utf-8").strip()
            return text[:_MAX_PROFILE_CHARS]
        except OSError as exc:
            logger.warning("Could not read memory profile %s: %s", self.profile_path, exc)
            return ""

    def read_agents_md(self, max_chars: int = 2500) -> str:
        """Read optional memory/AGENTS.md (or vault_dir/AGENTS.md) instructions if present."""
        self.ensure_initialized()
        candidates = [self.agents_path]
        if self.vault_dir is not None:
            candidates.append(self.vault_dir / "AGENTS.md")
        for path in candidates:
            if not path.is_file():
                continue
            try:
                text = path.read_text(encoding="utf-8").strip()
                if text:
                    return text[:max_chars]
            except OSError as exc:
                logger.warning("Could not read AGENTS.md %s: %s", path, exc)
        return ""

    def save_skill(self, name: str, content: str) -> Path:
        """Write a custom drop-in skill strictly inside memory/skills/<slug>.md."""
        self.ensure_initialized()
        clean_content = content.strip()
        if not clean_content:
            raise ValueError("Skill content cannot be empty")
        slug = _sanitize_slug(name)
        target = (self.skills_dir / f"{slug}.md").resolve()
        skills_root = self.skills_dir.resolve()
        raw_root = self.raw_dir.resolve()
        if skills_root not in target.parents or raw_root in target.parents or target == raw_root:
            raise ValueError(f"Refusing to write outside skills directory: {target}")
        if not clean_content.startswith("#"):
            clean_content = f"# {name.strip()}\n\n{clean_content}\n"
        else:
            clean_content = clean_content + "\n"
        target.write_text(clean_content, encoding="utf-8")
        return target

    def list_skills(self) -> list[dict[str, str]]:
        """Discover drop-in Markdown skills in memory/skills/ and optional vault_dir/skills/."""
        self.ensure_initialized()
        dirs: list[tuple[Path, bool]] = [(self.skills_dir, False)]
        if self.vault_dir is not None and (self.vault_dir / "skills").is_dir():
            dirs.append((self.vault_dir / "skills", True))
        found: list[dict[str, str]] = []
        seen_names: set[str] = set()
        for folder, is_external in dirs:
            if not folder.exists():
                continue
            for path in sorted(folder.glob("*.md")):
                if path.stem in seen_names:
                    continue
                seen_names.add(path.stem)
                summary = path.stem
                try:
                    for line in path.read_text(encoding="utf-8").splitlines():
                        stripped = line.strip().lstrip("#").strip()
                        if stripped:
                            summary = stripped[:160]
                            break
                except OSError:
                    pass
                rel = f"vault:skills/{path.name}" if is_external else path.relative_to(self.root_dir).as_posix()
                found.append({"name": path.stem, "path": rel, "summary": summary})
        return found

    def read_skills_context(self, max_chars: int = 2400) -> str:
        """Compile concise instructions from drop-in skills for system prompt injection."""
        skills = self.list_skills()
        if not skills:
            return ""
        lines: list[str] = []
        used = 0
        for item in skills:
            body = ""
            if item["path"].startswith("vault:") and self.vault_dir is not None:
                p = self.vault_dir / "skills" / f"{item['name']}.md"
            else:
                p = self.root_dir / item["path"]
            try:
                raw_lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
                body = " ".join(raw_lines[:6])[:320]
            except OSError:
                body = item["summary"]
            line = f"- [skill:{item['name']}] {body}"
            if used + len(line) + 1 > max_chars:
                break
            lines.append(line)
            used += len(line) + 1
        return "\n".join(lines)

    def save_note(self, title: str, content: str) -> Path:
        """Write or append a timestamped Markdown note strictly under memory/notes/."""
        self.ensure_initialized()
        clean_content = content.strip()
        if not clean_content:
            raise ValueError("Note content cannot be empty")
        slug = _sanitize_slug(title)
        target = (self.notes_dir / f"{slug}.md").resolve()
        notes_root = self.notes_dir.resolve()
        raw_root = self.raw_dir.resolve()

        # Defense-in-depth: guarantee note stays inside notes/ and never touches _raw/.
        if notes_root not in target.parents or raw_root in target.parents or target == raw_root:
            raise ValueError(f"Refusing to write outside notes directory: {target}")

        stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        entry = f"- [{stamp}] {clean_content}\n"
        if target.exists():
            with open(target, "a", encoding="utf-8") as fh:
                fh.write(entry)
        else:
            header = f"# {title.strip()}\n\n"
            target.write_text(header + entry, encoding="utf-8")
        return target

    def list_notes(self) -> list[str]:
        self.ensure_initialized()
        items: list[str] = []
        if self.profile_path.exists():
            items.append(self.profile_path.name)
        if self.agents_path.exists():
            items.append(self.agents_path.name)
        for folder in (self.notes_dir, self.skills_dir, self.raw_dir):
            if not folder.exists():
                continue
            for path in sorted(folder.rglob("*.md")):
                items.append(path.relative_to(self.root_dir).as_posix())
        return items

    def search_notes(self, query: str, max_results: int = 5) -> list[dict[str, str]]:
        """Ranked multi-token search across profile, AGENTS.md, skills/, notes/, _raw/, and vault_dir."""
        self.ensure_initialized()
        needle = query.strip().lower()
        if not needle:
            return []
        tokens = _TOKEN_RE.findall(needle)

        entries: list[tuple[Path, str]] = []
        if self.profile_path.exists():
            entries.append((self.profile_path, self.profile_path.name))
        if self.agents_path.exists():
            entries.append((self.agents_path, self.agents_path.name))
        for folder in (self.notes_dir, self.skills_dir, self.raw_dir):
            if folder.exists():
                for pat in ("*.md", "*.txt"):
                    for p in sorted(folder.rglob(pat)):
                        entries.append((p, p.relative_to(self.root_dir).as_posix()))
        if self.vault_dir is not None and self.vault_dir.is_dir():
            for pat in ("*.md", "*.txt"):
                for p in sorted(self.vault_dir.rglob(pat)):
                    try:
                        rel = f"vault:{p.relative_to(self.vault_dir).as_posix()}"
                    except ValueError:
                        rel = f"vault:{p.name}"
                    entries.append((p, rel))

        scored: list[tuple[float, str, str]] = []
        for path, rel_path in entries:
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            best_score = 0.0
            best_snippet = ""
            for line in text.splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                low = stripped.lower()
                score = 0.0
                if needle in low:
                    score = 10.0 + len(needle) * 0.05
                elif tokens:
                    hits = sum(1 for tok in tokens if tok in low)
                    if hits > 0 and (hits == len(tokens) or hits / len(tokens) >= 0.5):
                        score = (hits / len(tokens)) * 5.0
                if score > best_score:
                    best_score = score
                    best_snippet = stripped[:240]
            if best_score > 0.0:
                scored.append((best_score, rel_path, best_snippet))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            {"path": rel, "snippet": snip}
            for _score, rel, snip in scored[:max_results]
        ]
