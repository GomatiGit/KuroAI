"""Internetsuche für Kuro über eine selbst gehostete SearXNG-Instanz.

Ablauf: Das Sprachmodell ruft das Werkzeug ``web_search`` mit einem Suchbegriff
auf. Der Bot fragt SearXNG (JSON-API), lädt die besten Treffer, zieht den
lesbaren Text heraus und gibt alles als Kontext zurück. Das Modell entscheidet
dann selbst, was davon relevant ist, und antwortet.

Sicherheit: Es werden nur http(s)-Seiten im öffentlichen Internet geladen,
Adressen im Heimnetz (private, Loopback, Link-Local …) sind gesperrt, auch nach
Weiterleitungen. Größe, Dauer und Anzahl der Abrufe sind begrenzt.
"""
from __future__ import annotations

import asyncio
import ipaddress
import logging
import re
import socket
import time
from collections import deque
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urljoin, urlparse

import aiohttp

from kuro.llm import chat_tool

log = logging.getLogger(__name__)

WEB_SEARCH_TOOL = chat_tool(
    "web_search",
    "Im Internet suchen, wenn du eine Sachfrage nicht sicher beantworten kannst, "
    "aktuelle Informationen brauchst oder eine Anleitung (z. B. zum Programmieren). "
    "Nicht für Rollenspiel oder Smalltalk.",
    {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "query": {
                "type": "string",
                "minLength": 2,
                "maxLength": 200,
                "description": "Kurzer, präziser Suchbegriff, bei Technik gern auf Englisch.",
            },
        },
        "required": ["query"],
    },
)

MAX_PAGE_BYTES = 1_500_000
MAX_REDIRECTS = 3


# Ausdrücklicher Suchauftrag („such mal im Internet …“, „google mal …“).
EXPLICIT_REQUEST = re.compile(
    r"\bsuch\w*\b[^.!?\n]{0,40}?\b(?:im|in|übers?|ueber|per)\s+(?:dem\s+)?(?:internet|netz|web|google)\b"
    r"|\b(?:im|übers?|ueber)\s+(?:internet|netz|web)\b[^.!?\n]{0,40}?\b(?:such|nachschau|nachseh|recherchier)\w*"
    r"|\bgoogle?(?:st|t|n)?\b\s+(?:mal|bitte|doch|für|fuer|wie|was|wann|wer|wo|warum|ob|nach)\b"
    r"|\brecherchier\w*"
    r"|\b(?:look\s+up|search\s+(?:the\s+)?(?:web|internet|online)|google\s+it)\b",
    re.IGNORECASE,
)

# Sachfragen, bei denen eine Suche oft hilft (nur ein Hinweis an das Modell).
FACT_QUESTION = re.compile(
    r"\bwie\s+(?:lange|viel|viele|oft|hoch|groß|gross|alt|weit|teuer|schwer|funktioniert|"
    r"geht\s+(?:das|man)|mache|macht|kann\s+(?:ich|man)|erstell\w*|installier\w*|programmier\w*|baue?)\b"
    r"|\bwas\s+(?:ist|sind|bedeutet|kostet|heißt|heisst)\b"
    r"|\b(?:wer|wann|wo)\s+(?:ist|war|wurde|kommt|gibt|findet)\b"
    r"|\b(?:how\s+(?:to|do|does|long|much|many)|what\s+(?:is|are)|who\s+is)\b",
    re.IGNORECASE,
)

_QUERY_NOISE = (
    re.compile(r"<@!?\d+>"),
    re.compile(r"\bkuro\b[,:]?", re.IGNORECASE),
    re.compile(r"\b(?:kannst|könntest|koenntest|würdest|wuerdest|magst)\s+du\b", re.IGNORECASE),
    re.compile(r"\b(?:nach)?(?:such|google?|recherchier|schau|guck|seh|sieh)\w*\b", re.IGNORECASE),
    re.compile(r"\b(?:search\s+(?:the\s+)?(?:web|internet|online)(?:\s+for)?|look\s+up|google\s+it)\b",
               re.IGNORECASE),
    re.compile(r"\b(?:im|in|übers?|ueber|per)\s+(?:dem\s+)?(?:internet|netz|web|google)\b", re.IGNORECASE),
    re.compile(r"\b(?:mal|bitte|doch|eben|kurz|für\s+mich|fuer\s+mich|danach|nach|online|look\s+up)\b",
               re.IGNORECASE),
)


def explicit_search_query(text: str) -> str:
    """Macht aus „Kuro, such mal im Internet, wie lange …“ den Suchbegriff."""
    query = text or ""
    for pattern in _QUERY_NOISE:
        query = pattern.sub(" ", query)
    query = re.sub(r"\s+", " ", query).strip(" ,.:;!?-–\"'„“")
    return query[:200]


class WebSearchError(Exception):
    """Suche nicht möglich (SearXNG nicht erreichbar, Limit erreicht …)."""


@dataclass
class SearchHit:
    title: str
    url: str
    snippet: str = ""


@dataclass
class ResearchResult:
    query: str
    hits: list[SearchHit] = field(default_factory=list)
    pages: dict[str, str] = field(default_factory=dict)


# -- HTML zu Text -------------------------------------------------------------

_SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "header", "aside", "form",
         "button", "iframe", "template", "select", "option"}
_BLOCK = {"p", "div", "section", "article", "main", "li", "ul", "ol", "table", "tr", "br",
          "h1", "h2", "h3", "h4", "h5", "h6", "pre", "blockquote", "dd", "dt", "figcaption"}


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.main_parts: list[str] = []
        self._skip = 0
        self._main = 0
        self._pre = 0
        self.title = ""
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in _SKIP:
            self._skip += 1
        elif tag in ("main", "article"):
            self._main += 1
        elif tag == "pre":
            self._pre += 1
        elif tag == "title":
            self._in_title = True
        if tag in _BLOCK:
            self._emit("\n")
        if tag == "li":
            self._emit("• ")

    def handle_endtag(self, tag):
        if tag in _SKIP and self._skip:
            self._skip -= 1
        elif tag in ("main", "article") and self._main:
            self._main -= 1
        elif tag == "pre" and self._pre:
            self._pre -= 1
        elif tag == "title":
            self._in_title = False
        if tag in _BLOCK:
            self._emit("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
            return
        if self._skip:
            return
        if not self._pre:
            data = re.sub(r"\s+", " ", data)
        self._emit(data)

    def _emit(self, text: str) -> None:
        self.parts.append(text)
        if self._main:
            self.main_parts.append(text)


def html_to_text(html: str, max_chars: int = 3000) -> str:
    """Lesbarer Text einer Seite; bevorzugt <main>/<article>, ohne Menüs und Skripte."""
    parser = _TextExtractor()
    try:
        parser.feed(html)
        parser.close()
    except Exception:  # kaputtes HTML: nehmen, was bis dahin da ist
        pass
    main = "".join(parser.main_parts)
    text = main if len(main.strip()) > 200 else "".join(parser.parts)
    lines = [line.strip() for line in text.splitlines()]
    text = "\n".join(line for line in lines if line)
    text = re.sub(r"\n{3,}", "\n\n", text)
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0] + " …"
    return text


# -- Schutz vor Zugriffen ins Heimnetz ----------------------------------------

def _is_public_ip(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    return not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast
                or ip.is_reserved or ip.is_unspecified)


async def is_public_url(url: str) -> bool:
    """Nur http(s) und nur Hosts, die ausschließlich auf öffentliche Adressen zeigen."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    host = parsed.hostname
    try:
        return _is_public_ip(host)
    except ValueError:
        pass
    if host.lower() in ("localhost",) or host.lower().endswith((".local", ".lan", ".internal", ".home")):
        return False
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(
            host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM
        )
    except OSError:
        return False
    addresses = {info[4][0] for info in infos}
    return bool(addresses) and all(_is_public_ip(a) for a in addresses)


# -- Client -------------------------------------------------------------------

class WebSearch:
    def __init__(
        self,
        base_url: str,
        *,
        language: str = "de",
        safesearch: int = 1,
        max_results: int = 5,
        fetch_pages: int = 2,
        max_chars_per_page: int = 2500,
        timeout: float = 10.0,
        max_per_hour: int = 60,
        user_agent: str = "Mozilla/5.0 (compatible; KuroBot/1.0)",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.language = language
        self.safesearch = safesearch
        self.max_results = max_results
        self.fetch_pages = fetch_pages
        self.max_chars_per_page = max_chars_per_page
        self.timeout = aiohttp.ClientTimeout(total=timeout)
        self.max_per_hour = max_per_hour
        self.user_agent = user_agent
        self._recent: deque[float] = deque()
        self._session: aiohttp.ClientSession | None = None

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "WebSearch":
        return cls(
            str(cfg.get("base_url") or "http://searxng:8080"),
            language=str(cfg.get("language") or "de"),
            safesearch=int(cfg.get("safesearch", 1)),
            max_results=int(cfg.get("max_results", 5)),
            fetch_pages=int(cfg.get("fetch_pages", 2)),
            max_chars_per_page=int(cfg.get("max_chars_per_page", 2500)),
            timeout=float(cfg.get("timeout", 10)),
            max_per_hour=int(cfg.get("max_per_hour", 60)),
        )

    def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=self.timeout, headers={"User-Agent": self.user_agent}
            )
        return self._session

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()

    def _take_budget(self) -> None:
        now = time.monotonic()
        while self._recent and now - self._recent[0] > 3600:
            self._recent.popleft()
        if self.max_per_hour and len(self._recent) >= self.max_per_hour:
            raise WebSearchError("Stündliches Suchlimit erreicht.")
        self._recent.append(now)

    async def search(self, query: str) -> list[SearchHit]:
        query = re.sub(r"\s+", " ", query or "").strip()[:200]
        if len(query) < 2:
            raise WebSearchError("Suchbegriff zu kurz.")
        self._take_budget()
        params = {"q": query, "format": "json", "language": self.language,
                  "safesearch": str(self.safesearch)}
        try:
            async with self._get_session().get(f"{self.base_url}/search", params=params) as resp:
                if resp.status == 403:
                    raise WebSearchError(
                        "SearXNG lehnt JSON ab (HTTP 403). In settings.yml unter search.formats "
                        "muss json stehen."
                    )
                if resp.status >= 400:
                    raise WebSearchError(f"SearXNG antwortet mit HTTP {resp.status}.")
                data = await resp.json(content_type=None)
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            raise WebSearchError(f"SearXNG nicht erreichbar: {exc}") from exc
        hits: list[SearchHit] = []
        seen: set[str] = set()
        for item in data.get("results") or []:
            url = str(item.get("url") or "")
            if not url.startswith(("http://", "https://")) or url in seen:
                continue
            seen.add(url)
            hits.append(SearchHit(
                title=str(item.get("title") or url)[:200],
                url=url,
                snippet=re.sub(r"\s+", " ", str(item.get("content") or ""))[:400],
            ))
            if len(hits) >= self.max_results:
                break
        return hits

    async def fetch_text(self, url: str) -> str:
        """Seite laden (nur öffentliche Adressen, Weiterleitungen geprüft) und Text extrahieren."""
        session = self._get_session()
        for _ in range(MAX_REDIRECTS + 1):
            if not await is_public_url(url):
                raise WebSearchError(f"Adresse nicht erlaubt: {url}")
            async with session.get(url, allow_redirects=False) as resp:
                if resp.status in (301, 302, 303, 307, 308) and resp.headers.get("Location"):
                    url = urljoin(url, resp.headers["Location"])
                    continue
                if resp.status >= 400:
                    raise WebSearchError(f"HTTP {resp.status}")
                kind = resp.headers.get("Content-Type", "").lower()
                if not any(t in kind for t in ("text/html", "text/plain", "application/xhtml")):
                    raise WebSearchError(f"Kein Text ({kind or 'unbekannt'})")
                body = bytearray()
                async for chunk in resp.content.iter_chunked(64 * 1024):
                    body.extend(chunk)
                    if len(body) > MAX_PAGE_BYTES:
                        break
                charset = resp.charset or "utf-8"
                html = body.decode(charset, errors="replace")
                if "text/plain" in kind:
                    return html[: self.max_chars_per_page]
                return html_to_text(html, self.max_chars_per_page)
        raise WebSearchError("Zu viele Weiterleitungen")

    async def research(self, query: str) -> ResearchResult:
        result = ResearchResult(query=query, hits=await self.search(query))

        async def load(hit: SearchHit) -> None:
            try:
                text = await self.fetch_text(hit.url)
            except (WebSearchError, aiohttp.ClientError, asyncio.TimeoutError, UnicodeError) as exc:
                log.info("Seite übersprungen (%s): %s", hit.url, exc)
                return
            if len(text) > 200:
                result.pages[hit.url] = text

        await asyncio.gather(*(load(hit) for hit in result.hits[: self.fetch_pages]))
        return result


def format_results(result: ResearchResult, sanitize=lambda s: s) -> str:
    """Suchergebnisse als Kontext für das Sprachmodell."""
    if not result.hits:
        return f"Die Internetsuche nach „{sanitize(result.query)}“ hat nichts gefunden."
    lines = [f"Internetsuche nach „{sanitize(result.query)}“:"]
    for number, hit in enumerate(result.hits, start=1):
        lines.append(f"[{number}] {sanitize(hit.title)} <{hit.url}>")
        if hit.snippet:
            lines.append(f"    Auszug: {sanitize(hit.snippet)}")
        page = result.pages.get(hit.url)
        if page:
            lines.append(f"    Seiteninhalt:\n{sanitize(page)}")
    return "\n".join(lines)
