"""Second-brain memory command plugins (remember, search, list)."""

from __future__ import annotations

import logging
import re
from typing import Any

from jarvis.commands.base import (
    CommandPattern,
    CommandPlugin,
    CommandResult,
    CommandSpec,
    RiskLevel,
)
from jarvis.memory.store import MemoryStore

logger = logging.getLogger(__name__)

_REMEMBER_RE = re.compile(
    r"^(?:remember(?:\s+that)?|save\s+a?\s*note(?:\s+that)?|note\s+down(?:\s+that)?|jot\s+down(?:\s+that)?)\s+(.+)$"
)
_SEARCH_RE = re.compile(
    r"^(?:what\s+do\s+you\s+remember\s+about|search\s+my\s+notes\s+for|recall)\s+(.+)$"
)
_LIST_RE = re.compile(
    r"^(?:list\s+(?:my\s+)?notes|what\s+notes\s+do\s+i\s+have|show\s+(?:my\s+)?notes)$"
)


def _derive_title(content: str) -> str:
    words = [w for w in re.split(r"\s+", content.strip()) if w]
    return " ".join(words[:4]) or "note"


class RememberNotePlugin(CommandPlugin):
    """Saves a spoken note or memory into memory/notes/."""

    def __init__(self, store: MemoryStore) -> None:
        self._store = store
        self._spec = CommandSpec(
            name="remember_note",
            description="Save a note (or drop-in custom skill) into the user's local second-brain memory folder.",
            risk=RiskLevel.SAFE,
            parameters={
                "content": "The fact, reminder, note, or custom skill instructions to save.",
                "title": "Optional short title slug for the file.",
                "kind": "'note' (default) to save in memory/notes/, or 'skill' to save a drop-in skill in memory/skills/.",
            },
            examples=["remember that my project deadline is Friday", "save a note buy milk"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(
                regex=_REMEMBER_RE,
                extractor=lambda m: {"content": m.group(1).strip()},
            )
        ]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        content = str(args.get("content", "")).strip()
        if not content:
            return CommandResult(
                success=False,
                spoken_response="What would you like me to remember, sir?",
            )
        title = str(args.get("title") or "").strip() or _derive_title(content)
        kind = str(args.get("kind") or "note").strip().lower()
        try:
            if kind == "skill":
                saved_path = self._store.save_skill(title, content)
            else:
                saved_path = self._store.save_note(title, content)
        except Exception as exc:
            logger.warning("Failed to save %s (%r): %s", kind, title, exc)
            return CommandResult(
                success=False,
                spoken_response=f"I wasn't able to save that {kind}, sir.",
            )
        spoken = (
            f"Saved custom skill '{title}' to your skills folder, sir."
            if kind == "skill"
            else "Noted and saved to your memory folder, sir."
        )
        return CommandResult(
            success=True,
            spoken_response=spoken,
            data={"path": saved_path.as_posix(), "kind": kind},
        )


class SearchMemoryPlugin(CommandPlugin):
    """Searches PROFILE.md, notes/, and read-only _raw/ files."""

    def __init__(self, store: MemoryStore) -> None:
        self._store = store
        self._spec = CommandSpec(
            name="search_memory",
            description="Search the user's local second-brain memory notes for a topic or keyword.",
            risk=RiskLevel.SAFE,
            parameters={"query": "Keyword or phrase to search for"},
            examples=["what do you remember about my project", "search my notes for deadline"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(
                regex=_SEARCH_RE,
                extractor=lambda m: {"query": m.group(1).strip()},
            )
        ]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        query = str(args.get("query", "")).strip()
        if not query:
            return CommandResult(
                success=False,
                spoken_response="What should I look up in your notes, sir?",
            )
        hits = self._store.search_notes(query)
        if not hits:
            return CommandResult(
                success=True,
                spoken_response=f"I didn't find anything about {query} in your notes, sir.",
                data={"matches": []},
            )
        top_snippet = hits[0]["snippet"].lstrip("-# ")
        reply = f"From {hits[0]['path']}: {top_snippet}"
        return CommandResult(
            success=True,
            spoken_response=reply,
            data={"matches": hits},
        )


class ListMemoriesPlugin(CommandPlugin):
    """Lists available Markdown files in the user's second-brain folder."""

    def __init__(self, store: MemoryStore) -> None:
        self._store = store
        self._spec = CommandSpec(
            name="list_memories",
            description="List saved Markdown files in the user's local memory folder.",
            risk=RiskLevel.SAFE,
            parameters={},
            examples=["list my notes", "what notes do i have"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [CommandPattern(regex=_LIST_RE, extractor=lambda _m: {})]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        notes = self._store.list_notes()
        if not notes:
            return CommandResult(
                success=True,
                spoken_response="Your memory folder is currently empty, sir.",
                data={"notes": []},
            )
        names = ", ".join(n.rsplit("/", 1)[-1].removesuffix(".md") for n in notes[:6])
        return CommandResult(
            success=True,
            spoken_response=f"You have {len(notes)} memory files, including {names}, sir.",
            data={"notes": notes},
        )
