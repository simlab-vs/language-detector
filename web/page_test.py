# /// script
# requires-python = ">=3.11"
# dependencies = ["playwright==1.66.0", "pytest==9.1.1"]
# ///
"""Tests of the built page in Chromium.

Usage, after ``web/build.sh``::

    uv run --with playwright==1.66.0 playwright install chromium
    uv run web/page_test.py
"""

import sys
import threading
from collections.abc import Iterator
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from playwright.sync_api import Browser, Page, expect, sync_playwright

PAGE = Path(__file__).resolve().parent / "page"
"""Directory of the built page."""

LINES = [
    "🎉👩‍👩‍👧 Vielen Dank für Ihre schnelle Antwort 🎉",
    "Η συνάντηση θα γίνει τη Δευτέρα το πρωί.",
    "La re\u0301union aura lieu lundi a\u0300 dix heures.",
    "The meeting starts at ten. We drink coffee afterwards.",
]
"""Lines in German, Greek, French and English, with characters of several code units."""

CONTRASTS = """() => {
  const luminance = (channels) => channels
    .map((value) => (value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4))
    .reduce((sum, value, index) => sum + value * [0.2126, 0.7152, 0.0722][index], 0);
  const channels = (colour) => colour.match(/[\\d.]+/g).map(Number);
  const style = (element) => getComputedStyle(element);
  const ground = channels(style(document.body).backgroundColor).map((value) => value / 255);
  const ink = luminance(channels(style(document.querySelector("#text")).color).map((value) => value / 255));
  const mark = document.querySelector("mark");
  return ["da", "de", "el", "en", "es", "fi", "fr", "it", "nb", "nl", "nn", "pl", "pt", "sv", "other"].map((tag) => {
    mark.dataset.language = tag;
    const [red, green, blue, alpha] = channels(style(mark).backgroundColor.replace("srgb", ""));
    const seen = luminance([red, green, blue].map((value, index) => value * alpha + ground[index] * (1 - alpha)));
    return (Math.max(seen, ink) + 0.05) / (Math.min(seen, ink) + 0.05);
  });
}"""
"""Script that gives the contrast of the text on the colour of each language."""


class Handler(SimpleHTTPRequestHandler):
    """Handler that serves the page without writing a log."""

    def log_message(self, format: str, *args: object) -> None:
        """Write nothing."""


@pytest.fixture(scope="session")
def address() -> Iterator[str]:
    """Give the address of the served page."""
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=PAGE)) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{server.server_port}/"
        server.shutdown()


@pytest.fixture(scope="session")
def browser() -> Iterator[Browser]:
    """Give a browser."""
    with sync_playwright() as playwright:
        yield playwright.chromium.launch()


@pytest.fixture
def page(browser: Browser, address: str) -> Iterator[Page]:
    """Give the page with its first example shown."""
    page = browser.new_page()
    page.goto(address)
    page.wait_for_selector("mark")
    yield page
    page.close()


def marks(page: Page) -> list[tuple[str, str | None]]:
    """Give the text and the language of each mark."""
    script = "marks => marks.map(mark => [mark.textContent, mark.dataset.language ?? null])"
    return [(text, tag) for text, tag in page.eval_on_selector_all("mark", script)]


def test_marks_are_the_lines_or_sentences_of_the_text(page: Page) -> None:
    page.fill("#text", "\n\n".join([*LINES, "Hej"]))
    tags = ["de", "el", "fr", "en"]
    assert marks(page) == [*zip(LINES, tags, strict=True), ("Hej", None)]
    page.check("#sentences", force=True)
    sentences = [("The meeting starts at ten.", "en"), ("We drink coffee afterwards.", "en"), ("Hej", None)]
    assert marks(page) == [*zip(LINES[:3], tags, strict=False), *sentences]


def test_marks_after_edits_are_those_of_the_whole_text(page: Page) -> None:
    layer = "document.querySelector('.layer').innerHTML"
    texts = [
        "\n".join(LINES),
        "\n".join(LINES[1:]),
        f"\n{LINES[0]}\n\n\n{LINES[0]}\n",
        "",
        LINES[2],
        "\n".join(LINES * 2),
    ]
    for text in texts:
        page.fill("#text", text)
        assert page.text_content(".layer") == f"{text}\n"
        edited = page.evaluate(layer)
        page.fill("#text", "")
        page.fill("#text", text)
        assert page.evaluate(layer) == edited


def test_an_example_replaces_the_text_and_can_be_undone(page: Page) -> None:
    page.fill("#text", LINES[0])
    page.click("text=Greek, Danish")
    assert [tag for _, tag in marks(page)] == ["el", "da"]
    page.press("#text", "Control+z")
    assert page.input_value("#text") == LINES[0]
    assert marks(page) == [(LINES[0], "de")]


def test_the_language_at_the_cursor_and_the_shares_are_named(page: Page) -> None:
    page.fill("#text", "\n".join(LINES))
    page.press("#text", "Control+Home")
    expect(page.locator(".current")).to_contain_text("German, ")
    names = page.eval_on_selector_all(".shares li", "items => items.map(item => item.children[1].textContent)")
    assert sorted(names) == ["English", "French", "German", "Greek"]


@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_text_is_readable_on_every_colour(page: Page, scheme: str) -> None:
    page.emulate_media(color_scheme=scheme)
    page.evaluate("document.querySelector('mark').style.setProperty('--probability', 1)")
    assert min(page.evaluate(CONTRASTS)) >= 4.5


def test_the_page_connects_to_its_own_server_only(browser: Browser, address: str) -> None:
    page = browser.new_page()
    requests: list[str] = []
    page.on("request", lambda request: requests.append(request.url))
    page.goto(address)
    page.wait_for_selector("mark")
    loaded = len(requests)
    page.fill("#text", "\n".join(LINES))
    assert all(url.startswith(address) for url in requests)
    assert len(requests) == loaded


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
