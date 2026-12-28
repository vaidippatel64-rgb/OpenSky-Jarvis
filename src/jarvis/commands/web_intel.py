"""Live web search (weather, stocks/crypto, general news) and active browser/YouTube summarizer."""

from __future__ import annotations

import html
import json
import logging
import re
from collections.abc import Callable
from html.parser import HTMLParser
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
from jarvis.vision.ui_tree import get_active_browser_url

logger = logging.getLogger(__name__)

_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) JarvisAssistant/3.0"}

_FINANCE_SYMBOLS: dict[str, str] = {
    "bitcoin": "BTC-INR",
    "btc": "BTC-INR",
    "ethereum": "ETH-INR",
    "eth": "ETH-INR",
    "solana": "SOL-INR",
    "sol": "SOL-INR",
    "nifty": "^NSEI",
    "nifty 50": "^NSEI",
    "sensex": "^BSESN",
    "gold": "GC=F",
    "silver": "SI=F",
    "dollar": "INR=X",
    "usd to inr": "INR=X",
    "apple": "AAPL",
    "tesla": "TSLA",
    "nvidia": "NVDA",
    "google": "GOOGL",
    "alphabet": "GOOGL",
    "microsoft": "MSFT",
    "reliance": "RELIANCE.NS",
    "tcs": "TCS.NS",
    "infosys": "INFY.NS",
}

_WEATHER_KW = ("weather", "temperature", "forecast", "rain", "humidity")
_FINANCE_KW = ("price", "bitcoin", "btc", "eth", "ethereum", "crypto", "nifty", "sensex", "stock", "gold", "rate")

_WEATHER_RE = re.compile(r"^(?:what(?:'s| is)\s+the\s+)?weather(?:\s+in\s+(.+))?$")
_LIVE_PRICE_RE = re.compile(r"^(?:check\s+)?live\s+(?:price|rate)\s+(?:of\s+)?(.+)$")
_SEARCH_LIVE_RE = re.compile(r"^search\s+live\s+(?:for\s+)?(.+)$")
_SUMMARIZE_PAGE_RE = re.compile(
    r"^(?:summarize|explain)\s+(?:this\s+)?(?:page|article|tab|video|youtube\s+video)$"
)
_WHAT_PAGE_RE = re.compile(r"^what\s+is\s+this\s+(?:page|video)\s+about$")
_YT_ID_RE = re.compile(r"(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{11})")
_MULTI_WS_RE = re.compile(r"\s+")


class _ReadableTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.body_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        low = tag.lower()
        if low in ("script", "style", "noscript", "svg"):
            self._skip_depth += 1
        elif low == "title":
            self._in_title = True

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if low in ("script", "style", "noscript", "svg") and self._skip_depth > 0:
            self._skip_depth -= 1
        elif low == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        text = data.strip()
        if not text:
            return
        if self._in_title:
            self.title_parts.append(text)
        elif self._skip_depth == 0:
            self.body_parts.append(text)


class _DDGParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._in_title = False
        self._in_snippet = False
        self._cur_title: list[str] = []
        self._cur_snippet: list[str] = []
        self.results: list[dict[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        cls = (attr_map.get("class") or "").lower()
        if tag == "a" and "result__a" in cls:
            self._in_title = True
            self._cur_title = []
        elif tag in ("a", "div") and "result__snippet" in cls:
            self._in_snippet = True
            self._cur_snippet = []

    def handle_endtag(self, tag: str) -> None:
        if self._in_title and tag == "a":
            self._in_title = False
            title = _MULTI_WS_RE.sub(" ", "".join(self._cur_title)).strip()
            if title:
                self.results.append({"title": title, "snippet": ""})
        elif self._in_snippet and tag in ("a", "div"):
            self._in_snippet = False
            snip = _MULTI_WS_RE.sub(" ", "".join(self._cur_snippet)).strip()
            if self.results and snip:
                self.results[-1]["snippet"] = snip

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._cur_title.append(data)
        elif self._in_snippet:
            self._cur_snippet.append(data)


def fetch_weather(city: str = "", http_get: Callable[..., httpx.Response] = httpx.get) -> dict[str, Any]:
    loc = "" if city.lower().strip() in ("", "current location", "here") else quote_plus(city.strip())
    url = f"https://wttr.in/{loc}?format=j1"
    resp = http_get(url, headers=_HEADERS, timeout=5.0, follow_redirects=True)
    resp.raise_for_status()
    data = resp.json()
    cur = (data.get("current_condition") or [{}])[0]
    area_info = (data.get("nearest_area") or [{}])[0]
    area_name = ((area_info.get("areaName") or [{}])[0]).get("value") or city or "your location"
    desc = ((cur.get("weatherDesc") or [{}])[0]).get("value") or "Unknown"
    today = (data.get("weather") or [{}])[0]
    return {
        "location": area_name,
        "temp_c": cur.get("temp_C", "?"),
        "feels_like_c": cur.get("FeelsLikeC", "?"),
        "condition": desc,
        "humidity": cur.get("humidity", "?"),
        "wind_kmph": cur.get("windspeedKmph", "?"),
        "min_c": today.get("mintempC", "?"),
        "max_c": today.get("maxtempC", "?"),
    }


def _resolve_finance_symbol(query: str) -> str | None:
    low = query.strip().lower()
    for key, sym in _FINANCE_SYMBOLS.items():
        if key in low:
            return sym
    match = re.search(r"\b([A-Z]{2,5}(?:-[A-Z]{3}|\.NS|\.BO)?)\b", query)
    if match:
        return match.group(1)
    return None


def fetch_finance_quote(symbol: str, http_get: Callable[..., httpx.Response] = httpx.get) -> dict[str, Any]:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{quote_plus(symbol)}?interval=1d&range=5d"
    resp = http_get(url, headers=_HEADERS, timeout=6.0, follow_redirects=True)
    resp.raise_for_status()
    payload = resp.json()
    result = ((payload.get("chart") or {}).get("result") or [None])[0]
    if not result:
        raise ValueError(f"No chart data for {symbol}")
    meta = result.get("meta") or {}
    price = float(meta.get("regularMarketPrice"))
    prev = float(meta.get("chartPreviousClose") or meta.get("previousClose") or price)
    change_pct = ((price - prev) / prev * 100.0) if prev else 0.0
    return {
        "symbol": meta.get("symbol") or symbol,
        "currency": meta.get("currency") or "",
        "price": round(price, 2),
        "change_pct": round(change_pct, 2),
    }


def fetch_ddg_results(query: str, http_get: Callable[..., httpx.Response] = httpx.get) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    # 1. Instant answer API for clean definitions/summaries.
    try:
        ia = http_get(
            f"https://api.duckduckgo.com/?q={quote_plus(query)}&format=json&no_html=1",
            headers=_HEADERS,
            timeout=5.0,
            follow_redirects=True,
        )
        if ia.status_code == 200:
            data = ia.json()
            abstract = str(data.get("AbstractText") or "").strip()
            if abstract:
                results.append(
                    {"title": str(data.get("Heading") or query), "snippet": abstract[:320]}
                )
    except Exception:
        pass

    # 2. DuckDuckGo HTML results.
    try:
        resp = http_get(
            f"https://html.duckduckgo.com/html/?q={quote_plus(query)}",
            headers=_HEADERS,
            timeout=6.0,
            follow_redirects=True,
        )
        if resp.status_code == 200 and resp.text:
            parser = _DDGParser()
            parser.feed(resp.text)
            for item in parser.results[:4]:
                results.append(item)
    except Exception as exc:
        logger.debug("DDG HTML search skipped: %s", exc)
    return results[:4]


class LiveWebSearchPlugin(CommandPlugin):
    """Fetches real-time weather, market quotes (crypto/stocks), and general web results."""

    def __init__(self, http_get: Callable[..., httpx.Response] = httpx.get) -> None:
        self._http_get = http_get
        self._spec = CommandSpec(
            name="live_web_search",
            description=(
                "Search the live internet for real-time data: weather, live crypto/stock prices "
                "(Bitcoin, Ethereum, Nifty, Sensex, gold, stocks), latest news, scores, and current facts."
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "query": "What to search live (e.g. 'Bitcoin price INR', 'weather in Mumbai', 'latest space news').",
                "kind": "'auto' (default), 'weather', 'finance', or 'general'.",
            },
            examples=["what's the weather in Mumbai", "check live price of bitcoin"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(
                regex=_WEATHER_RE,
                extractor=lambda m: {"query": (m.group(1) or "current location").strip(), "kind": "weather"},
            ),
            CommandPattern(
                regex=_LIVE_PRICE_RE,
                extractor=lambda m: {"query": m.group(1).strip(), "kind": "finance"},
            ),
            CommandPattern(
                regex=_SEARCH_LIVE_RE,
                extractor=lambda m: {"query": m.group(1).strip(), "kind": "general"},
            ),
        ]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        query = str(args.get("query") or "").strip()
        kind = str(args.get("kind") or "auto").strip().lower()
        if not query and kind != "weather":
            return CommandResult(success=False, spoken_response="What would you like me to look up live, sir?")

        low = query.lower()
        if kind == "auto":
            if any(kw in low for kw in _WEATHER_KW):
                kind = "weather"
            elif any(kw in low for kw in _FINANCE_KW):
                kind = "finance"
            else:
                kind = "general"

        if kind == "weather":
            city = re.sub(r"^(?:weather\s+(?:in|for)\s+)", "", query, flags=re.IGNORECASE).strip()
            try:
                w = fetch_weather(city, http_get=self._http_get)
                reply = (
                    f"In {w['location']}, it's currently {w['temp_c']}°C and {w['condition'].lower()}, "
                    f"feels like {w['feels_like_c']}°C, with humidity at {w['humidity']} percent."
                )
                return CommandResult(success=True, spoken_response=reply, data=w)
            except Exception as exc:
                logger.warning("Weather lookup failed: %s", exc)
                return CommandResult(success=False, spoken_response="I couldn't reach the live weather feed right now, sir.")

        if kind == "finance":
            sym = _resolve_finance_symbol(query)
            if sym:
                try:
                    q = fetch_finance_quote(sym, http_get=self._http_get)
                    direction = "up" if q["change_pct"] >= 0 else "down"
                    reply = (
                        f"{q['symbol']} is trading at {q['price']} {q['currency']}, "
                        f"{direction} {abs(q['change_pct'])} percent."
                    )
                    return CommandResult(success=True, spoken_response=reply, data=q)
                except Exception as exc:
                    logger.debug("Finance lookup failed for %s (%s); falling back to web search.", sym, exc)

        results = fetch_ddg_results(query, http_get=self._http_get)
        if not results:
            return CommandResult(
                success=False,
                spoken_response=f"I couldn't retrieve live web results for {query} right now, sir.",
                data={"results": []},
            )
        top = results[0]
        snippet = top["snippet"] or top["title"]
        reply = f"Here's what I found: {snippet[:220]}"
        return CommandResult(
            success=True,
            spoken_response=reply,
            data={"query": query, "results": results},
        )


def _extract_youtube_text(page_html: str, http_get: Callable[..., httpx.Response]) -> tuple[str, str]:
    title_match = re.search(r"<title>(.*?)</title>", page_html, flags=re.IGNORECASE | re.DOTALL)
    title = html.unescape(title_match.group(1)).replace("- YouTube", "").strip() if title_match else "YouTube video"
    desc_match = re.search(r'"shortDescription":"((?:\\.|[^"\\])*)"', page_html)
    description = ""
    if desc_match:
        try:
            description = json.loads(f'"{desc_match.group(1)}"')
        except Exception:
            description = desc_match.group(1)

    # Best-effort YouTube caption track extraction.
    cap_text = ""
    cap_match = re.search(r'"captionTracks":(\[.*?\])', page_html)
    if cap_match:
        try:
            tracks = json.loads(cap_match.group(1))
            if isinstance(tracks, list) and tracks:
                base_url = str(tracks[0].get("baseUrl") or "")
                if base_url.startswith("https://"):
                    c_resp = http_get(base_url, headers=_HEADERS, timeout=5.0)
                    if c_resp.status_code == 200 and c_resp.text:
                        pieces = re.findall(r"<text[^>]*>(.*?)</text>", c_resp.text, flags=re.DOTALL)
                        cap_text = html.unescape(" ".join(re.sub(r"<[^>]+>", "", p) for p in pieces))
                        cap_text = _MULTI_WS_RE.sub(" ", cap_text).strip()
        except Exception:
            pass

    combined = cap_text if cap_text else description
    return (title, combined[:3800])


class SummarizeActivePagePlugin(CommandPlugin):
    """Reads the active browser tab URL and returns clean page or YouTube transcript text."""

    def __init__(
        self,
        url_getter: Callable[[], tuple[str, str] | None] = get_active_browser_url,
        http_get: Callable[..., httpx.Response] = httpx.get,
    ) -> None:
        self._get_url = url_getter
        self._http_get = http_get
        self._spec = CommandSpec(
            name="summarize_active_page",
            description=(
                "Read and extract text from the active browser tab (Brave/Edge/Chrome/Firefox) or "
                "YouTube video (title, description, and captions when available) so you can summarize or explain it."
            ),
            risk=RiskLevel.SAFE,
            parameters={"url": "Optional URL; if omitted, reads the active browser tab URL automatically."},
            examples=["summarize this page", "summarize this youtube video", "explain this article"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(regex=_SUMMARIZE_PAGE_RE, extractor=lambda _m: {}),
            CommandPattern(regex=_WHAT_PAGE_RE, extractor=lambda _m: {}),
        ]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        explicit_url = str(args.get("url") or "").strip()
        window_title = ""
        if explicit_url:
            url = explicit_url if explicit_url.startswith(("http://", "https://")) else f"https://{explicit_url}"
        else:
            found = self._get_url()
            if not found:
                return CommandResult(
                    success=False,
                    spoken_response="I couldn't detect an active browser tab URL right now, sir.",
                )
            window_title, url = found

        try:
            resp = self._http_get(url, headers=_HEADERS, timeout=8.0, follow_redirects=True)
            resp.raise_for_status()
            page_html = resp.text
        except Exception as exc:
            logger.warning("Failed to fetch page %s: %s", url, exc)
            return CommandResult(
                success=False,
                spoken_response="I couldn't load that page's contents right now, sir.",
                data={"url": url},
            )

        if "youtube.com" in url.lower() or "youtu.be" in url.lower() or _YT_ID_RE.search(url):
            title, content = _extract_youtube_text(page_html, self._http_get)
        else:
            parser = _ReadableTextParser()
            parser.feed(page_html)
            title = _MULTI_WS_RE.sub(" ", " ".join(parser.title_parts)).strip() or window_title or url
            content = _MULTI_WS_RE.sub(" ", " ".join(parser.body_parts)).strip()[:3800]

        preview = content[:240].strip() if content else title
        return CommandResult(
            success=True,
            spoken_response=f"I've read '{title}', sir. {preview}",
            data={"url": url, "title": title, "content": content},
        )
