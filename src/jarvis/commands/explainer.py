"""Visual Explainer card command plugin inspired by ITACHI."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from typing import Any
from urllib.parse import quote

import httpx

from jarvis.commands.base import (
    CommandPattern,
    CommandPlugin,
    CommandResult,
    CommandSpec,
    RiskLevel,
)

logger = logging.getLogger(__name__)

_EXPLAIN_VIS_RE = re.compile(r"^explain\s+(.+?)\s+visually$")
_SHOW_INFO_RE = re.compile(
    r"^show\s+(?:me\s+)?(?:visual\s+)?(?:info|details|facts|specs)\s+(?:about|on|for)\s+(.+)$"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_MAX_IMAGE_BYTES = 1_500_000


def _split_facts(raw: str) -> list[str]:
    txt = (raw or "").strip()
    if not txt:
        return []
    parts = re.split(r"[\n|]+", txt)
    return [p.strip().lstrip("•-* ").strip() for p in parts if p.strip()][:8]


def _sentences_to_facts(extract: str, limit: int = 4) -> list[str]:
    cleaned = " ".join((extract or "").strip().split())
    if not cleaned:
        return []
    sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if len(s.strip()) >= 12]
    return sents[1 : 1 + limit] if len(sents) > 1 else sents[:limit]


def fetch_wikipedia_visual(
    topic: str,
    http_get: Callable[..., Any] = httpx.get,
) -> dict[str, Any] | None:
    """Fetch concise summary, URL, and optional thumbnail bytes from Wikipedia REST API."""
    clean = (topic or "").strip()
    if not clean:
        return None
    slug = quote(clean.replace(" ", "_"), safe="")
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}"
    headers = {"User-Agent": "JarvisDesktop/5.1"}
    try:
        resp = http_get(url, headers=headers, timeout=5.0, follow_redirects=True)
        if getattr(resp, "status_code", 200) >= 400:
            return None
        data = resp.json()
        if not isinstance(data, dict):
            return None
        extract = str(data.get("extract") or "").strip()
        if not extract:
            return None
        title = str(data.get("title") or clean).strip()
        description = str(data.get("description") or "").strip()
        page_url = str(((data.get("content_urls") or {}).get("desktop") or {}).get("page") or "")
        thumb_url = str((data.get("thumbnail") or {}).get("source") or "").strip()
        image_bytes: bytes | None = None
        if thumb_url.startswith(("http://", "https://")):
            try:
                img_resp = http_get(thumb_url, headers=headers, timeout=4.0, follow_redirects=True)
                content = bytes(getattr(img_resp, "content", b"") or b"")
                if getattr(img_resp, "status_code", 200) < 400 and 0 < len(content) <= _MAX_IMAGE_BYTES:
                    image_bytes = content
            except Exception as img_exc:
                logger.debug("Wikipedia thumbnail fetch skipped: %s", img_exc)
        return {
            "title": title,
            "summary": extract[:480],
            "description": description,
            "source": "Wikipedia",
            "url": page_url,
            "image_bytes": image_bytes,
            "facts": _sentences_to_facts(extract),
        }
    except Exception as exc:
        logger.debug("Wikipedia visual lookup failed for %r: %s", clean, exc)
        return None


class VisualExplainerPlugin(CommandPlugin):
    """Pops up a sleek Stark visual card window with summary, key facts, and optional image."""

    def __init__(
        self,
        on_show_explainer: Callable[[dict[str, Any]], None] | None = None,
        http_get: Callable[..., Any] = httpx.get,
    ) -> None:
        self._on_show = on_show_explainer
        self._http_get = http_get
        self._spec = CommandSpec(
            name="visual_explainer",
            description=(
                "Display a sleek visual briefing card on screen with a summary, key facts/specs, "
                "and optional Wikipedia image while narrating. Use whenever the user asks to explain "
                "something visually or wants visual specs/info cards."
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "topic": "Topic, product, person, or concept to explain visually (e.g. 'RTX 5080', 'Black Holes').",
                "summary": "Optional concise 1-2 sentence overview (auto-fetched from Wikipedia if omitted).",
                "facts": "Optional pipe-separated or newline-separated key facts/specs to display as cards.",
                "fetch_web": "Boolean; default true to fetch Wikipedia summary and thumbnail image when available.",
            },
            examples=["explain black holes visually", "show visual specs for RTX 5080"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(regex=_EXPLAIN_VIS_RE, extractor=lambda m: {"topic": m.group(1).strip()}),
            CommandPattern(regex=_SHOW_INFO_RE, extractor=lambda m: {"topic": m.group(1).strip()}),
        ]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        topic = str(args.get("topic") or "").strip()
        if not topic:
            return CommandResult(
                success=False,
                spoken_response="Which topic would you like me to explain visually, sir?",
            )

        summary = str(args.get("summary") or "").strip()
        facts = _split_facts(str(args.get("facts") or ""))
        fetch_web = bool(args.get("fetch_web", True))
        source = "Jarvis"
        title = topic
        image_bytes: bytes | None = None
        url = ""

        if fetch_web and (not summary or not facts):
            fetched = fetch_wikipedia_visual(topic, http_get=self._http_get)
            if fetched is not None:
                title = str(fetched.get("title") or topic)
                source = str(fetched.get("source") or "Wikipedia")
                url = str(fetched.get("url") or "")
                image_bytes = fetched.get("image_bytes")
                if not summary:
                    summary = str(fetched.get("summary") or "").strip()
                if not facts:
                    facts = list(fetched.get("facts") or [])

        if not summary and not facts:
            return CommandResult(
                success=False,
                spoken_response=f"I couldn't fetch visual details for {topic} right now, sir.",
                data={"topic": topic, "found": False},
            )

        if not summary and facts:
            summary = facts[0]

        payload: dict[str, Any] = {
            "title": title,
            "summary": summary,
            "facts": facts,
            "source": source,
            "url": url,
            "image_bytes": image_bytes,
        }
        if self._on_show is not None:
            try:
                self._on_show(payload)
            except Exception as exc:
                logger.warning("Visual explainer callback failed: %s", exc)

        spoken_lead = summary.split(".", 1)[0].strip()
        spoken = (
            f"Showing visual briefing for {title}, sir. {spoken_lead}."
            if spoken_lead
            else f"Showing visual briefing for {title}, sir."
        )
        return CommandResult(
            success=True,
            spoken_response=spoken,
            data={
                "title": title,
                "summary": summary,
                "facts": facts,
                "source": source,
                "url": url,
                "has_image": bool(image_bytes),
            },
        )
