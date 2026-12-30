# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow==13.0.0", "playwright==1.66.0", "pytest==9.1.1"]
# ///
"""Tests of the built page in Chromium, Firefox and WebKit.

Usage, after ``web/build.sh``::

    uvx playwright@1.66.0 install chromium firefox webkit
    uv run web/page_test.py
"""

import re
import sys
import threading
from collections.abc import Iterator
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image, ImageChops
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

TAGS = ["da", "de", "el", "en", "es", "fi", "fr", "it", "nb", "nl", "nn", "pl", "pt", "sv"]
"""Tags of the languages, in the order of the example that shows them all."""

SHORT_SENTENCES = """Vielen Dank für Ihre Antwort. To be sure we meet at ten. Your train leaves. We take the bus. \
Then we eat. A nice day. Two cups. """
"""Sentences with a "T", "Y", "W" or "A" at their start, which fonts move towards the character before it."""

CONTRASTS = """async (tags) => {
  const { colourOf } = await import("./layer.js");
  const luminance = (channels) => channels
    .map((value) => (value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4))
    .reduce((sum, value, index) => sum + value * [0.2126, 0.7152, 0.0722][index], 0);
  const context = new OffscreenCanvas(1, 1).getContext("2d");
  const seen = (...colours) => {
    for (const colour of colours) {
      context.fillStyle = colour;
      context.fillRect(0, 0, 1, 1);
    }
    return luminance([...context.getImageData(0, 0, 1, 1).data].slice(0, 3).map((value) => value / 255));
  };
  const style = (element) => getComputedStyle(element);
  const ground = style(document.body).backgroundColor;
  const ink = seen(style(document.querySelector("#text")).color);
  const swatch = document.querySelector(".painted");
  return tags.map((tag) => {
    swatch.style.backgroundColor = colourOf(tag);
    const colour = seen(ground, style(swatch).backgroundColor);
    return (Math.max(colour, ink) + 0.05) / (Math.min(colour, ink) + 0.05);
  });
}"""
"""Script that gives the contrast of the text on the colour of each language."""

HIGHLIGHTS = """() => [...CSS.highlights]
  .filter(([name]) => name !== "chosen")
  .flatMap(([name, ranges]) => [...ranges].map((range) => [range, name.split("-")[0]]))
  .sort(([left], [right]) => left.compareBoundaryPoints(Range.START_TO_START, right))
  .map(([range, tag]) => [range.toString(), tag])"""
"""Script that gives the text and the language of each highlight, in the order of the text."""

HIDDEN = """() => {
  const [editor, field] = [".editor", "#text"].map((selector) => document.querySelector(selector));
  return [field.scrollHeight - field.clientHeight, editor.scrollHeight - editor.clientHeight];
}"""
"""Script that gives the pixels that the field hides of its text, and those the editor can scroll."""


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


@pytest.fixture(scope="session", params=["chromium", "firefox", "webkit"])
def browser(request: pytest.FixtureRequest) -> Iterator[Browser]:
    """Give each browser, with scrollbars where it can show them."""
    options = {"ignore_default_args": ["--hide-scrollbars"]} if request.param == "chromium" else {}
    with sync_playwright() as playwright:
        browser = getattr(playwright, request.param).launch(**options)
        yield browser
        browser.close()


def opened(page: Page, address: str) -> Page:
    """Open the page, wait until it shows the languages of its first example, and give it."""
    page.goto(address)
    page.wait_for_selector(".shares li")
    return page


@pytest.fixture
def page(browser: Browser, address: str) -> Iterator[Page]:
    """Give the page with its first example shown."""
    page = opened(browser.new_page(), address)
    yield page
    page.close()


def wait_for_update(page: Page) -> None:
    """Wait until the page shows the last change of its text, which it may do in the next frame."""
    page.evaluate("() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))")


def ink(page: Page, seen: str, unseen: str) -> Image.Image:
    """Give a picture of the editor with the text of the element ``seen`` in black, without that of ``unseen``."""
    colours = f"{seen} {{ color: black !important }} {unseen} {{ color: transparent !important }}"
    style = page.add_style_tag(content=f"{colours} textarea {{ caret-color: transparent }}")
    picture = Image.open(BytesIO(page.locator(".editor").screenshot())).convert("L")
    style.evaluate("style => style.remove()")
    return picture


def is_aligned(page: Page) -> bool:
    """Give True iff the text of the field and of the layer behind it are at the same places.

    Letters that cross an underline differ by a few pixels, as the field is above it and the layer below.
    """
    wait_for_update(page)
    difference = ImageChops.difference(ink(page, "textarea", ".layer"), ink(page, ".layer", "textarea"))
    return sum(difference.histogram()[61:]) < 20


def highlights(page: Page) -> list[tuple[str, str]]:
    """Give the text and the language of each highlight, ``unknown`` for a part without a language."""
    wait_for_update(page)
    return [(text, tag) for text, tag in page.evaluate(HIGHLIGHTS)]


def test_highlights_are_the_lines_or_sentences_of_the_text(page: Page) -> None:
    page.fill("#text", "\n\n".join([*LINES, "Hej"]))
    tags = ["de", "el", "fr", "en"]
    assert highlights(page) == [*zip(LINES, tags, strict=True), ("Hej", "unknown")]
    page.check("#sentences", force=True)
    sentences = [("The meeting starts at ten.", "en"), ("We drink coffee afterwards.", "en"), ("Hej", "unknown")]
    assert highlights(page) == [*zip(LINES[:3], tags, strict=False), *sentences]


def test_highlights_after_edits_are_those_of_the_whole_text(page: Page) -> None:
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
        edited = highlights(page)
        assert page.text_content(".layer") == f"{text}\n"
        page.fill("#text", "")
        page.fill("#text", text)
        assert highlights(page) == edited
        assert [part for part, _ in edited] == [line for line in text.split("\n") if line]


def test_an_example_replaces_the_text_and_can_be_undone(page: Page) -> None:
    page.fill("#text", LINES[0])
    page.click("text=14 languages")
    assert [tag for _, tag in highlights(page)] == TAGS
    page.press("#text", "Control+z")
    assert page.input_value("#text") == LINES[0]
    assert highlights(page) == [(LINES[0], "de")]


def test_the_language_at_the_cursor_or_pointer_and_the_shares_are_named(page: Page) -> None:
    page.fill("#text", "\n".join(LINES))
    page.press("#text", "Control+Home")
    expect(page.locator(".current")).to_contain_text("German, ")
    page.hover("#text", position={"x": 60, "y": 70})
    expect(page.locator(".current")).to_contain_text("Greek, ")
    names = page.eval_on_selector_all(".shares li", "items => items.map(item => item.children[1].textContent)")
    assert sorted(names) == ["English", "French", "German", "Greek"]


def test_the_languages_of_an_unsure_part_are_named(page: Page) -> None:
    page.fill("#text", "Hotel")
    expect(page.locator(".current")).to_have_text(re.compile(r"Not sure: (\w+, ){2}\w+ or another language"))
    page.fill("#text", "12:30")
    expect(page.locator(".current")).to_have_text("Not sure about the language")


@pytest.mark.parametrize("split", ["#lines", "#sentences"])
@pytest.mark.parametrize("font", ["system-ui", "Liberation Sans"])
def test_colours_stay_behind_their_text(page: Page, split: str, font: str) -> None:
    page.add_style_tag(content=f"body {{ font-family: '{font}', sans-serif }}")
    page.check(split, force=True)
    page.fill("#text", "\n".join([SHORT_SENTENCES * 6, *LINES]))
    for width in [1057, 790, 611, 390]:
        page.set_viewport_size({"width": width, "height": 700})
        for place in [0, 1_000_000]:
            page.evaluate("place => (document.querySelector('.editor').scrollTop = place)", place)
            assert is_aligned(page), f"{width} pixels wide, scrolled to {place}"


def test_colours_stay_behind_the_text_while_it_starts_to_overflow(page: Page) -> None:
    page.set_viewport_size({"width": 390, "height": 700})
    page.fill("#text", "")
    for line in LINES * 3:
        page.keyboard.insert_text(line)
        page.keyboard.press("Enter")
        assert is_aligned(page)
    hidden, scrollable = page.evaluate(HIDDEN)
    assert hidden == 0 < scrollable


def test_keys_scroll_the_text(page: Page) -> None:
    page.fill("#text", "\n".join(LINES * 20))
    wait_for_update(page)
    top = "document.querySelector('.editor').scrollTop"
    page.press("#text", "Control+Home")
    page.wait_for_function(f"{top} < 20")
    page.press("#text", "PageDown")
    page.wait_for_function(f"{top} > 100")
    assert page.evaluate(HIDDEN)[1] > 2 * page.evaluate(top)
    page.press("#text", "Control+End")
    page.wait_for_function(f"{top} > {page.evaluate(HIDDEN)[1] - 100}")


@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_text_is_readable_on_every_colour(page: Page, scheme: str) -> None:
    page.emulate_media(color_scheme=scheme)
    assert min(page.evaluate(CONTRASTS, [*TAGS, "other"])) >= 4.5


@pytest.mark.parametrize("missing", ["**/*.wasm", "**/language_detector_web.js"])
def test_without_the_detector_the_page_says_so_and_the_text_scrolls(
    browser: Browser, address: str, missing: str
) -> None:
    page = browser.new_page()
    page.route(missing, lambda route: route.abort())
    page.goto(address)
    expect(page.locator(".current")).to_contain_text("could not be loaded")
    page.fill("#text", "\n".join(LINES * 20))
    wait_for_update(page)
    hidden, scrollable = page.evaluate(HIDDEN)
    assert hidden == 0 < scrollable
    page.close()


@pytest.mark.parametrize("reason", ["no highlights", "forced colours"])
def test_without_colours_the_list_names_the_languages(browser: Browser, address: str, reason: str) -> None:
    page = browser.new_page(forced_colors="active" if reason == "forced colours" else "none")
    if reason == "no highlights":
        page.add_init_script("delete CSS.highlights")
    opened(page, address)
    page.fill("#text", "\n".join(LINES))
    wait_for_update(page)
    names = page.eval_on_selector_all(".parts b", "names => names.map(name => name.textContent.split(',')[0])")
    assert names == ["German", "Greek", "French", "English"]
    assert "without colours" in page.inner_text(".note")
    page.close()


def test_the_start_of_a_long_text_is_coloured(page: Page) -> None:
    line = f"{LINES[3]}\n"
    script = "(field, text) => { field.value = text; field.dispatchEvent(new InputEvent('input')); }"
    page.eval_on_selector("#text", script, line * (200_000 // len(line)))
    assert sum(len(part) + 1 for part, _ in highlights(page)) == pytest.approx(100_000, abs=len(line))
    assert "first 100,000 characters" in page.inner_text(".note")
    assert page.evaluate(HIDDEN)[0] == 0
    page.fill("#text", line)
    expect(page.locator(".note")).not_to_contain_text("100,000")


def test_the_page_connects_to_its_own_server_only(browser: Browser, address: str) -> None:
    page = browser.new_page()
    requests: list[str] = []
    page.on("request", lambda request: requests.append(request.url))
    opened(page, address)
    loaded = len(requests)
    page.fill("#text", "\n".join(LINES))
    assert all(url.startswith(address) for url in requests)
    assert len(requests) == loaded
    assert page.get_attribute("#text", "spellcheck") == "false"
    page.close()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
