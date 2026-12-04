"""Internetsuche gegen einen lokalen Test-Server (SearXNG-Attrappe und Webseiten)."""

import pytest

aiohttp = pytest.importorskip("aiohttp")
from aiohttp import web  # noqa: E402
from aiohttp.test_utils import TestServer  # noqa: E402

from conftest import run  # noqa: E402
from kuro import websearch as ws  # noqa: E402

ARTICLE = """<html><head><title>CSS Tabellen</title><script>evil()</script></head><body>
<nav>Menü Startseite Impressum</nav>
<main><h1>Tabellen mit CSS</h1><p>Eine Tabelle baust du mit &lt;table&gt; und stylst sie mit
border-collapse.</p><pre>table {
  border-collapse: collapse;
}</pre><p>""" + "Mehr Text. " * 40 + """</p></main>
<footer>Cookies</footer></body></html>"""


def make_app(state):
    async def search(request):
        state["search"].append(dict(request.query))
        if request.query.get("q") == "verboten":
            return web.Response(status=403)
        base = state["base"]
        return web.json_response({"results": [
            {"title": "CSS Tabellen", "url": f"{base}/artikel", "content": "So geht border-collapse"},
            {"title": "Doppelt", "url": f"{base}/artikel", "content": "x"},
            {"title": "Umleitung", "url": f"{base}/umleitung", "content": "y"},
            {"title": "Kein http", "url": "ftp://example.org/x", "content": "z"},
            {"title": "Bild", "url": f"{base}/bild", "content": "img"},
        ]})

    async def artikel(request):
        return web.Response(text=ARTICLE, content_type="text/html")

    async def umleitung(request):
        raise web.HTTPFound("/artikel")

    async def bild(request):
        return web.Response(body=b"\x89PNG", content_type="image/png")

    app = web.Application()
    app.router.add_get("/search", search)
    app.router.add_get("/artikel", artikel)
    app.router.add_get("/umleitung", umleitung)
    app.router.add_get("/bild", bild)
    return app


async def with_server(test):
    state = {"search": []}
    server = TestServer(make_app(state))
    await server.start_server()
    state["base"] = str(server.make_url("")).rstrip("/")
    try:
        return await test(state["base"], state)
    finally:
        await server.close()


def test_html_to_text_prefers_main_and_drops_scripts_and_menus():
    text = ws.html_to_text(ARTICLE, max_chars=400)
    assert "Tabellen mit CSS" in text and "border-collapse: collapse;" in text
    assert "evil" not in text and "Impressum" not in text and "Cookies" not in text
    assert text.endswith("…") and len(text) <= 402


def test_private_and_odd_urls_are_blocked():
    for url in ("http://127.0.0.1/x", "http://192.168.178.112:11434/v1", "http://10.0.0.5/",
                "http://[::1]/", "http://169.254.1.1/", "file:///etc/passwd", "ftp://example.org",
                "http://localhost:8080", "http://nas.local/", "http://fritz.box.lan/"):
        assert run(ws.is_public_url(url)) is False, url
    assert run(ws.is_public_url("http://93.184.216.34/")) is True


def test_search_research_and_redirect_handling(monkeypatch):
    async def scenario(base, state):
        client = ws.WebSearch(base, max_results=4, fetch_pages=4, max_per_hour=3)
        # Der Test-Server läuft lokal; für diesen Test die Sperre aufheben.
        monkeypatch.setattr(ws, "is_public_url", lambda url: _true())
        found = await client.research("css tabelle")
        assert state["search"][0]["format"] == "json" and state["search"][0]["language"] == "de"
        assert [h.title for h in found.hits] == ["CSS Tabellen", "Umleitung", "Bild"]
        assert set(found.pages) == {f"{base}/artikel", f"{base}/umleitung"}, "Bild wird übersprungen"
        block = ws.format_results(found)
        assert "[1] CSS Tabellen" in block and "border-collapse" in block
        with pytest.raises(ws.WebSearchError, match="403"):
            await client.search("verboten")
        await client.search("drei")
        with pytest.raises(ws.WebSearchError, match="Suchlimit"):
            await client.search("vier")
        await client.close()

    async def _true():
        return True

    run(with_server(scenario))


def test_fetch_refuses_local_addresses_without_override():
    async def scenario(base, state):
        client = ws.WebSearch(base)
        with pytest.raises(ws.WebSearchError, match="nicht erlaubt"):
            await client.fetch_text(f"{base}/artikel")
        await client.close()

    run(with_server(scenario))


def test_unreachable_searxng_raises_clean_error():
    async def scenario():
        client = ws.WebSearch("http://127.0.0.1:9", timeout=2)
        with pytest.raises(ws.WebSearchError, match="nicht erreichbar"):
            await client.search("hallo")
        await client.close()

    run(scenario())


@pytest.mark.parametrize("text, query", [
    ("Kuro, such mal im Internet, wie lange man Möhren kochen sollte", "wie lange man Möhren kochen sollte"),
    ("kannst du bitte im internet nachschauen wann der nächste Vollmond ist?", "wann der nächste Vollmond ist"),
    ("google mal wie man in CSS eine Tabelle erstellt", "wie man in CSS eine Tabelle erstellt"),
    ("<@123> recherchier bitte was ein Raspberry Pi kostet", "was ein Raspberry Pi kostet"),
    ("search the web for python asyncio timeout", "python asyncio timeout"),
])
def test_explicit_search_request_and_query(text, query):
    assert ws.EXPLICIT_REQUEST.search(text)
    assert ws.explicit_search_query(text) == query


@pytest.mark.parametrize("text", [
    "Ich hab im Internet ein Video gesehen", "ich suche meine Socken", "Google ist doof", "hast du Hunger?",
])
def test_no_explicit_search_request(text):
    assert not ws.EXPLICIT_REQUEST.search(text)


def test_fact_question_hint():
    assert ws.FACT_QUESTION.search("Wie erstelle ich in CSS eine Tabelle?")
    assert ws.FACT_QUESTION.search("was ist ein Quasar")
    assert not ws.FACT_QUESTION.search("wie geht es dir?")
    assert not ws.FACT_QUESTION.search("hast du Hunger?")
