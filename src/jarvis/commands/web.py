"""Web navigation, Google search, and YouTube playback command plugins."""

from __future__ import annotations

import logging
import re
import webbrowser
from collections.abc import Callable
from typing import Any
from urllib.parse import quote_plus

import httpx

from jarvis.commands.base import (
    CommandPattern,
    CommandPlugin,
    CommandResult,
    CommandSpec,
    RiskLevel,
)

logger = logging.getLogger(__name__)

KNOWN_SITES: dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "you tube": "https://www.youtube.com",
    "youtube music": "https://music.youtube.com",
    "google": "https://www.google.com",
    "maps": "https://www.google.com/maps",
    "google maps": "https://www.google.com/maps",
    "amazon": "https://www.amazon.in",
    "amazon india": "https://www.amazon.in",
    "flipkart": "https://www.flipkart.com",
    "drive": "https://drive.google.com",
    "google drive": "https://drive.google.com",
    "docs": "https://docs.google.com",
    "sheets": "https://sheets.google.com",
    "calendar": "https://calendar.google.com",
    "github": "https://github.com",
    "gmail": "https://mail.google.com",
    "chatgpt": "https://chatgpt.com",
    "claude": "https://claude.ai",
    "gemini": "https://gemini.google.com",
    "reddit": "https://www.reddit.com",
    "wikipedia": "https://www.wikipedia.org",
    "instagram": "https://www.instagram.com",
    "linkedin": "https://www.linkedin.com",
    "netflix": "https://www.netflix.com",
    "spotify": "https://open.spotify.com",
    "twitter": "https://x.com",
    "x": "https://x.com",
}

SITE_SEARCH_URLS: dict[str, str] = {
    "amazon": "https://www.amazon.in/s?k={q}",
    "amazon india": "https://www.amazon.in/s?k={q}",
    "amazon.in": "https://www.amazon.in/s?k={q}",
    "amazon.com": "https://www.amazon.com/s?k={q}",
    "flipkart": "https://www.flipkart.com/search?q={q}",
    "maps": "https://www.google.com/maps/search/{q}",
    "google maps": "https://www.google.com/maps/search/{q}",
    "maps.google.com": "https://www.google.com/maps/search/{q}",
    "youtube": "https://www.youtube.com/results?search_query={q}",
    "you tube": "https://www.youtube.com/results?search_query={q}",
    "youtube.com": "https://www.youtube.com/results?search_query={q}",
    "wikipedia": "https://en.wikipedia.org/w/index.php?search={q}",
    "wikipedia.org": "https://en.wikipedia.org/w/index.php?search={q}",
    "github": "https://github.com/search?q={q}",
    "github.com": "https://github.com/search?q={q}",
    "reddit": "https://www.reddit.com/search/?q={q}",
    "reddit.com": "https://www.reddit.com/search/?q={q}",
    "google": "https://www.google.com/search?q={q}",
    "google.com": "https://www.google.com/search?q={q}",
}

_YT_PLAY_RE = re.compile(r"^(?:play|put on)\s+(.+?)\s+on\s+you\s*tube$")
_YT_SEARCH_RE = re.compile(
    r"^(?:search\s+you\s*tube\s+for|you\s*tube\s+search(?:\s+for)?)\s+(.+)$"
)
_GOOGLE_SEARCH_RE = re.compile(
    r"^(?:search\s+(?:google\s+)?for|google(?:\s+for)?)\s+(.+)$"
)
_SITE_SEARCH_RE = re.compile(
    r"^search\s+(?:for\s+)?(.+?)\s+(?:on|in)\s+(amazon(?:\s+india)?|flipkart|google\s+maps|maps|wikipedia|github|reddit)$"
)
_IN_SITE_SEARCH_RE = re.compile(
    r"^(?:on|in)\s+(amazon(?:\s+india)?|flipkart|google\s+maps|maps|wikipedia|github|reddit)\s+search\s+(?:for\s+)?(.+)$"
)
_OPEN_SITE_RE = re.compile(
    r"^(?:open|go\s+to|visit|launch)\s+([a-z0-9][a-z0-9.\- /]*[a-z0-9])$"
)
_VIDEO_ID_RE = re.compile(r'"videoId":"([a-zA-Z0-9_-]{11})"')
_DOMAIN_RE = re.compile(r"^(?:[a-z0-9-]+\.)+[a-z]{2,}(?:/[^\s]*)?$")


def resolve_youtube_video_url(
    query: str,
    http_get: Callable[..., Any] = httpx.get,
    timeout: float = 2.5,
) -> str:
    """Resolve the top YouTube video URL for a query, falling back to search results."""
    encoded = quote_plus(query.strip())
    search_url = f"https://www.youtube.com/results?search_query={encoded}"
    try:
        response = http_get(
            search_url,
            timeout=timeout,
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        response.raise_for_status()
        match = _VIDEO_ID_RE.search(response.text)
        if match:
            return f"https://www.youtube.com/watch?v={match.group(1)}"
    except Exception as exc:
        logger.debug("YouTube top-video lookup failed for %r (%s); using search URL.", query, exc)
    return search_url


class YouTubePlayPlugin(CommandPlugin):
    """Plays top matching video on YouTube or opens YouTube search results."""

    def __init__(
        self,
        url_opener: Callable[[str], Any] = webbrowser.open,
        http_get: Callable[..., Any] = httpx.get,
    ) -> None:
        self._url_opener = url_opener
        self._http_get = http_get
        self._spec = CommandSpec(
            name="youtube_play",
            description="Play a video or search on YouTube.",
            risk=RiskLevel.SAFE,
            parameters={
                "query": "Video or music search query",
                "mode": "'play' (default) to open top result, or 'search'",
            },
            examples=["play lo-fi beats on youtube", "search youtube for python tutorials"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(
                regex=_YT_PLAY_RE,
                extractor=lambda m: {"query": m.group(1).strip(), "mode": "play"},
            ),
            CommandPattern(
                regex=_YT_SEARCH_RE,
                extractor=lambda m: {"query": m.group(1).strip(), "mode": "search"},
            ),
        ]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        query = str(args.get("query", "")).strip()
        mode = str(args.get("mode", "play")).strip().lower()
        if not query:
            return CommandResult(
                success=False,
                spoken_response="What would you like me to play on YouTube, sir?",
            )

        if query.lower() in ("youtube", "you tube", "home", "homepage", "youtube home", "open youtube"):
            url = "https://www.youtube.com"
            self._url_opener(url)
            return CommandResult(
                success=True,
                spoken_response="Opening YouTube, sir.",
                data={"url": url, "query": query, "mode": "home"},
            )

        if mode == "search":
            url = f"https://www.youtube.com/results?search_query={quote_plus(query)}"
            reply = f"Searching YouTube for {query}, sir."
        else:
            url = resolve_youtube_video_url(query, http_get=self._http_get)
            if "watch?v=" in url:
                reply = f"Playing {query} on YouTube, sir."
            else:
                reply = f"Opening YouTube results for {query}, sir."

        self._url_opener(url)
        return CommandResult(
            success=True,
            spoken_response=reply,
            data={"url": url, "query": query, "mode": mode},
        )


class GoogleSearchPlugin(CommandPlugin):
    """Searches Google in the default browser."""

    def __init__(self, url_opener: Callable[[str], Any] = webbrowser.open) -> None:
        self._url_opener = url_opener
        self._spec = CommandSpec(
            name="google_search",
            description="Search Google for a query in the default browser.",
            risk=RiskLevel.SAFE,
            parameters={"query": "Search query text"},
            examples=["search google for weather today", "google latest space news"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(
                regex=_GOOGLE_SEARCH_RE,
                extractor=lambda m: {"query": m.group(1).strip()},
            )
        ]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        query = str(args.get("query", "")).strip()
        if not query:
            return CommandResult(
                success=False,
                spoken_response="What would you like me to search for, sir?",
            )
        url = f"https://www.google.com/search?q={quote_plus(query)}"
        self._url_opener(url)
        return CommandResult(
            success=True,
            spoken_response=f"Searching Google for {query}, sir.",
            data={"url": url, "query": query},
        )


class OpenWebsitePlugin(CommandPlugin):
    """Opens known websites or explicit domains in the default browser."""

    def __init__(
        self,
        url_opener: Callable[[str], Any] = webbrowser.open,
        sites: dict[str, str] | None = None,
        *,
        browser_extension: Any = None,
        browser_cdp: Any = None,
    ) -> None:
        self._url_opener = url_opener
        self._sites = dict(KNOWN_SITES if sites is None else sites)
        self._ext = browser_extension
        self._cdp = browser_cdp
        self._spec = CommandSpec(
            name="open_website",
            description="Open a website or jump straight to search results on Amazon, Flipkart, Google Maps, YouTube, Wikipedia, GitHub, Reddit, or Google.",
            risk=RiskLevel.SAFE,
            parameters={
                "site": "Website name (e.g. amazon, flipkart, google maps, youtube, github, gemini, chatgpt, claude) or domain (e.g. example.com).",
                "query": "Optional search query to open search results directly in 1 instant step on Amazon, Flipkart, Google Maps, YouTube, Wikipedia, GitHub, Reddit, or Google — ALWAYS prefer this over clicking web search bars.",
                "new_tab": "Optional boolean; set true to force a new browser tab. By default navigates the active tab when the browser extension or CDP is connected.",
            },
            examples=["open youtube", "search vacuum cleaners on amazon", "open github"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(
                regex=_SITE_SEARCH_RE,
                extractor=lambda m: {
                    "site": m.group(2).strip().lower(),
                    "query": m.group(1).strip(),
                },
            ),
            CommandPattern(
                regex=_IN_SITE_SEARCH_RE,
                extractor=lambda m: {
                    "site": m.group(1).strip().lower(),
                    "query": m.group(2).strip(),
                },
            ),
            CommandPattern(
                regex=_OPEN_SITE_RE,
                extractor=lambda m: {"site": m.group(1).strip().lower()},
            ),
        ]

    def can_handle_direct(self, args: dict[str, Any]) -> bool:
        site = str(args.get("site", "")).strip().lower()
        return site in self._sites or site in SITE_SEARCH_URLS or bool(_DOMAIN_RE.match(site))

    def _open_url(self, url: str, *, new_tab: bool = False) -> str:
        if not new_tab:
            if self._ext is not None:
                try:
                    if self._ext.is_connected():
                        out = self._ext.navigate(url)
                        if isinstance(out, dict) and out.get("ok"):
                            return "extension"
                except Exception as exc:
                    logger.debug("OpenWebsitePlugin extension navigate failed: %s", exc)
            if self._cdp is not None:
                try:
                    if self._cdp.is_connected():
                        out = self._cdp.navigate(url)
                        if isinstance(out, dict) and out.get("ok"):
                            return "cdp"
                except Exception as exc:
                    logger.debug("OpenWebsitePlugin CDP navigate failed: %s", exc)
        self._url_opener(url)
        return "new_tab"

    def execute(self, args: dict[str, Any]) -> CommandResult:
        orig_site = str(args.get("site", "")).strip()
        raw_site = orig_site.lower()
        query = str(args.get("query") or "").strip()
        new_tab = args.get("new_tab") is True
        if not raw_site:
            return CommandResult(
                success=False, spoken_response="Which website would you like opened, sir?"
            )
        label_map = {
            "youtube": "YouTube",
            "you tube": "YouTube",
            "youtube.com": "YouTube",
            "youtube music": "YouTube Music",
            "github": "GitHub",
            "github.com": "GitHub",
            "chatgpt": "ChatGPT",
            "gemini": "Gemini",
            "claude": "Claude",
            "google maps": "Google Maps",
            "maps": "Google Maps",
            "maps.google.com": "Google Maps",
            "amazon": "Amazon India",
            "amazon india": "Amazon India",
            "amazon.in": "Amazon India",
            "amazon.com": "Amazon",
            "flipkart": "Flipkart",
            "linkedin": "LinkedIn",
        }
        norm_key = (
            raw_site.removeprefix("https://")
            .removeprefix("http://")
            .removeprefix("www.")
            .split("/", 1)[0]
        )
        if query:
            query_low = query.lower()
            if query_low in (raw_site, norm_key) or (
                query_low in self._sites and self._sites[query_low] == self._sites.get(raw_site)
            ):
                query = ""
        if query:
            query_low = query.lower()
            if norm_key in ("google", "google.com") and query_low in self._sites:
                url = self._sites[query_low]
                label = label_map.get(query_low, query_low.title())
                via = self._open_url(url, new_tab=new_tab)
                return CommandResult(
                    success=True,
                    spoken_response=f"Opening {label}, sir.",
                    data={"url": url, "site": query_low, "redirected_from_google": True, "via": via},
                )
            template = SITE_SEARCH_URLS.get(raw_site) or SITE_SEARCH_URLS.get(norm_key)
            if template is not None:
                url = template.format(q=quote_plus(query))
                label = label_map.get(raw_site, label_map.get(norm_key, norm_key.title()))
                via = self._open_url(url, new_tab=new_tab)
                return CommandResult(
                    success=True,
                    spoken_response=f"Searching {label} for {query}, sir.",
                    data={"url": url, "site": raw_site, "query": query, "via": via},
                )
        if raw_site in self._sites:
            url = self._sites[raw_site]
            label = label_map.get(raw_site, raw_site.title())
        elif raw_site.startswith(("http://", "https://")):
            url = orig_site
            label = orig_site.split("//", 1)[1].split("/", 1)[0]
        elif _DOMAIN_RE.match(raw_site):
            url = f"https://{raw_site}"
            label = raw_site
        else:
            return CommandResult(
                success=False,
                spoken_response=f"I don't recognize the website {raw_site}, sir.",
            )
        via = self._open_url(url, new_tab=new_tab)
        return CommandResult(
            success=True,
            spoken_response=f"Opening {label}, sir.",
            data={"url": url, "site": raw_site, "via": via},
        )
