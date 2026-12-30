"""Texts laid out as the visible text of emails, in one or several languages, and the scores of their parts.

The texts are made from held-out segments: for each combination of languages of
``COMBINATIONS`` and layout of ``LAYOUTS``, a block of segments per language, the languages
in a random order. The blocks are not translations of each other. The development tables,
from the development segments of training sources (``DEVELOPMENT``), are for choosing
parameters; the test tables, from the evaluation-only sources (``TEST``), for reporting.

Usage, from ``training/``, after ``pipeline.py held-out`` and building the tools::

    uv run python mixed.py [MODEL]   # out/mixed.md, by the embedded model or the model file MODEL

The scores, per text: every language present is among the reported ones (found); a
language not present, or a wrong ``other``, is reported (false); and the share error, half
the sum over languages of the absolute difference between reported and true shares of
characters (the part of the text attributed to a wrong language).
"""

import itertools
import json
import random
import re
import subprocess
import sys
import textwrap
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from corpora import OTHER, TAGS, label
from features import TOOLS
from report import merged
from sets import SHORTEST, Split, read_words, stable_hash

HERE = Path(__file__).resolve().parent
"""Directory of the training project."""

OUT = HERE / "out"
"""Directory of the pipeline's outputs."""

MIXED = OUT / "sets" / "mixed"
"""Directory of the tables of mixed texts, ``dev-NAME.jsonl`` and ``test-NAME.jsonl``."""

DEVELOPMENT = {"tatoeba": ("tatoeba",), "thunderbird": ("thunderbird",), "web": ("fineweb-2", "c4")}
"""Training sources whose development segments make each development table."""

TEST = {"ud": ("ud",), "ntrex": ("ntrex",), "keycloak": ("keycloak",)}
"""Evaluation-only sources whose segments make each test table."""

SINGLES: tuple[tuple[str, ...], ...] = tuple((tag,) for tag in (*sorted(TAGS.values()), OTHER))
"""Each language alone, then one language that is none of ``TAGS``."""

COMBINATIONS: tuple[tuple[str, ...], ...] = (
    *SINGLES,
    *(("en", tag) for tag in sorted(set(TAGS.values()) - {"en"})),
    ("de", "fr"),
    ("de", "it"),
    ("fr", "it"),
    ("de", "fr", "it"),
)
"""Languages of a text: each alone, English and each other language, then Switzerland's."""

MIXED_TEXTS = 100
"""Texts per source, combination and layout."""

SINGLE_BLOCKS = 3
"""Blocks of a text in one language."""

LONGEST_SEGMENT = 300
"""Most characters of a segment."""

LONGEST_SHORT = 40
"""Most characters of a segment on a short line."""

NEUTRAL = (
    "CHF 1'250.00",
    "Fr. 20.-",
    "149,90 €",
    "12.03.2026, 14:30",
    "+41 22 555 01 23",
    "Tel. +41 44 555 01 23",
    "IBAN CH93 0076 2011 6238 5295 7",
    "ID 2026-00123-AB",
    "Anna Muster",
    "Example SA, CH-1204",
    "https://www.example.com/account?id=2026.",
    "info@example.com",
)
"""Lines of emails that are in no language: amounts, dates, numbers, names and addresses."""

type Blocks = list[list[str]]
"""Segments of each block of a text, in its order."""


def joined(blocks: Blocks, separator: str) -> str:
    """Give the segments of each block joined by spaces, and the blocks by ``separator``."""
    return separator.join(" ".join(block) for block in blocks)


def wrapped(blocks: Blocks, generator: random.Random) -> str:
    """Give each block broken into lines of at most 72 to 78 characters, an empty line between blocks."""
    width = generator.randint(72, 78)
    return "\n\n".join(
        textwrap.fill(" ".join(block), width, break_long_words=False, break_on_hyphens=False) for block in blocks
    )


def quoted(blocks: Blocks, generator: random.Random) -> str:
    """Give the blocks as ``wrapped`` does, the lines after the first block starting with ``>``."""
    first, *rest = wrapped(blocks, generator).split("\n\n")
    return "\n\n".join([first, *("> " + block.replace("\n", "\n> ") for block in rest)])


def bullets(blocks: Blocks, generator: random.Random) -> str:
    """Give each segment on a line of its own after a bullet, an empty line between blocks."""
    bullet = generator.choice("-*•")
    return "\n\n".join("\n".join(f"{bullet} {segment}" for segment in block) for block in blocks)


def short(blocks: Blocks, generator: random.Random) -> str:
    """Give each segment on a line of its own, followed by a line of ``NEUTRAL``."""
    return "\n".join(f"{segment}\n{generator.choice(NEUTRAL)}" for block in blocks for segment in block)


def inserted(blocks: Blocks, generator: random.Random) -> str:
    """Give each segment on a line of its own, those of the last block in the middle of the others."""
    *others, last = blocks
    lines = [segment for block in others for segment in block]
    middle = len(lines) // 2
    return "\n".join([*lines[:middle], *last, *lines[middle:]])


def bilingual(blocks: Blocks, generator: random.Random) -> str:
    """Give lines of a segment of each block, separated by slashes."""
    return "\n".join(" / ".join(block[line] for block in blocks) for line in range(min(map(len, blocks))))


@dataclass(frozen=True)
class Layout:
    """How the segments of a text are drawn and put together."""

    text: Callable[[Blocks, random.Random], str]
    longest: int = LONGEST_SEGMENT
    """Most characters of a segment."""
    segments: tuple[int, int] = (1, 6)
    """Fewest and most segments of a block."""
    last: tuple[int, int] | None = None
    """Fewest and most segments of the last block, ``segments`` iff ``None``."""


LAYOUTS = {
    "paragraphs": Layout(lambda blocks, generator: joined(blocks, "\n\n")),
    "notice": Layout(lambda blocks, generator: joined(blocks, "\n\n"), last=(6, 12)),
    "wrapped": Layout(wrapped),
    "quoted": Layout(quoted),
    "bullets": Layout(bullets),
    "short lines": Layout(short, longest=LONGEST_SHORT),
    "short line between": Layout(inserted, longest=LONGEST_SHORT, segments=(2, 6), last=(1, 1)),
    "one line": Layout(lambda blocks, generator: joined(blocks, " ")),
    "bilingual lines": Layout(bilingual, longest=LONGEST_SHORT, segments=(4, 4)),
}
"""Layouts by name: a paragraph per block as one long line; the same with a long last block;
paragraphs broken by hand; a reply over a quoted message; lists; short lines among amounts,
dates and addresses; one short line in the middle of others; every block in one line; and
lines with the same place in each language."""


def characters(text: str) -> int:
    """Give the characters, white space left out, of the words of ``text`` the detector reads."""
    return sum(len(word) for word in read_words(text))


type Pools = dict[str, dict[str, list[str]]]
"""Segments of each class of ``corpora.label``, by ISO 639-3 code."""


def pools(parts: Iterable[dict[str, list[str]]], longest: int) -> Pools:
    """Give the segments of ``parts`` of at least ``SHORTEST`` and at most ``longest`` characters."""
    found: Pools = defaultdict(lambda: defaultdict(list))
    for part in parts:
        for code in sorted(part):
            texts = [text for text in part[code] if len(text) <= longest and characters(text) >= SHORTEST]
            if texts:
                found[label(code)][code].extend(texts)
    return found


@dataclass(frozen=True)
class Mixed:
    """A text and the languages it is in."""

    combination: tuple[str, ...]
    layout: str
    text: str
    shares: dict[str, int]
    """Characters of each tag, as ``characters`` counts them."""


def mixed(combination: tuple[str, ...], name: str, pool: Pools, generator: random.Random) -> Mixed:
    """Give a text of the languages of ``combination`` in the layout ``name``.

    It has a block per language, ``SINGLE_BLOCKS`` blocks iff ``combination`` is one language.

    :precondition: ``pool`` has segments of each language of ``combination``, of at most the
        layout's ``longest`` characters.
    """
    layout = LAYOUTS[name]
    code = {tag: generator.choice(sorted(pool[tag])) for tag in combination}
    order = list(combination) if len(combination) > 1 else list(combination) * SINGLE_BLOCKS
    generator.shuffle(order)
    blocks: Blocks = []
    shares: dict[str, int] = defaultdict(int)
    for index, tag in enumerate(order):
        fewest, most = layout.last if layout.last and index == len(order) - 1 else layout.segments
        segments = pool[tag][code[tag]]
        block = generator.sample(segments, min(len(segments), generator.randint(fewest, most)))
        shares[tag] += sum(characters(segment) for segment in block)
        blocks.append(block)
    return Mixed(combination, name, layout.text(blocks, generator), dict(shares))


def mixed_texts(table: str, parts: list[dict[str, list[str]]]) -> list[Mixed]:
    """Give ``MIXED_TEXTS`` texts of each layout and each combination whose languages ``parts`` have."""
    by_longest = {longest: pools(parts, longest) for longest in {layout.longest for layout in LAYOUTS.values()}}
    made = []
    for combination in COMBINATIONS:
        for layout in LAYOUTS:
            pool = by_longest[LAYOUTS[layout].longest]
            if not all(tag in pool for tag in combination):
                continue
            generator = random.Random(stable_hash("mixed", table, "+".join(combination), layout))
            made.extend(mixed(combination, layout, pool, generator) for _ in range(MIXED_TEXTS))
    return made


def write_mixed(splits: dict[str, Split]) -> None:
    """Write the texts of each table of ``DEVELOPMENT`` and ``TEST`` as JSON lines to ``MIXED``."""
    MIXED.mkdir(parents=True, exist_ok=True)
    tables = {f"dev-{name}": [splits[source].dev for source in sources] for name, sources in DEVELOPMENT.items()}
    tables |= {f"test-{name}": [splits[source].test for source in sources] for name, sources in TEST.items()}
    for table, parts in tables.items():
        texts = mixed_texts(table, parts)
        with (MIXED / f"{table}.jsonl").open("w", encoding="utf-8") as stream:
            stream.writelines(json.dumps(asdict(text), ensure_ascii=False) + "\n" for text in texts)
        print(f"mixed {table}: {len(texts)} texts")


def read_mixed(table: str) -> list[Mixed]:
    """Give the texts of ``table`` that ``write_mixed`` wrote, in their order."""
    with (MIXED / f"{table}.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    return [Mixed(tuple(row["combination"]), row["layout"], row["text"], row["shares"]) for row in rows]


SPLITS = ("lines", "sentences")
"""Names of the crate's ``Split`` strategies."""

CHANGE_COST = 6
"""The crate's ``CHANGE_COST``."""


@dataclass(frozen=True)
class Rule:
    """Which languages of the parts of a text are reported."""

    cost: int
    """Cost of a change of language between neighbouring parts, 0 for each part alone."""
    least: float = 0.0
    """Least probability of a part that counts."""

    def name(self) -> str:
        """Give the name in the report."""
        together = f"change costs {self.cost}" if self.cost else "each part alone"
        return f"{together}, probability at least {self.least}" if self.least else together


COMPARED = (
    *(Rule(cost) for cost in (0, 2, 3, 4, 5, 6, 7, 8, 10)),
    *(Rule(0, least) for least in (0.8, 0.9, 0.95, 0.99)),
)
"""Rules compared on the development tables."""

REPORTED = (Rule(0), Rule(0, 0.99), Rule(CHANGE_COST))
"""Rules whose scores on the test tables are reported: each part alone, only sure parts, and the crate's."""


@dataclass(frozen=True)
class Found:
    """What the tools' ``parts`` gives for a text."""

    detection: str | None
    """Tag of the whole-text detection, ``None`` for no answer."""
    characters: dict[str, int]
    """Characters of the parts of each reported tag."""


@dataclass(frozen=True)
class Score:
    """Scores of the languages found in one text."""

    found: bool
    """True iff every language present is reported."""
    false: bool
    """True iff a language not present is reported."""
    error: float
    """Half the sum of the absolute differences between reported and true shares, in [0, 1]."""
    detected: bool
    """True iff the whole-text detection is the language with the most characters."""
    largest: bool
    """True iff the reported language with the largest share is the language with the most characters."""


def fractions_of(counts: dict[str, float]) -> dict[str, float]:
    """Give the fraction of the sum of ``counts`` of each tag, Nynorsk's added to Bokmål's.

    :precondition: the counts are not negative and their sum is positive.
    """
    total = sum(counts.values())
    found: dict[str, float] = defaultdict(float)
    for tag, count in counts.items():
        found[merged(tag)] += count / total
    return dict(found)


def score(text: Mixed, found: Found) -> Score:
    """Score what the tools found for ``text``, Bokmål and Nynorsk counting as one language as in ``report.py``.

    :precondition: ``text.shares`` is not empty and its counts are positive.
    """
    truth = fractions_of(dict(text.shares))
    reported = fractions_of(dict(found.characters)) if found.characters else {}
    largest = max(truth, key=lambda tag: truth[tag])
    return Score(
        found=set(truth) <= set(reported),
        false=bool(set(reported) - set(truth)),
        error=sum(abs(truth.get(tag, 0.0) - reported.get(tag, 0.0)) for tag in set(truth) | set(reported)) / 2,
        detected=found.detection is not None and merged(found.detection) == largest,
        largest=bool(reported) and max(reported, key=lambda tag: reported[tag]) == largest,
    )


def found_in(row: dict[str, Any], least: float) -> Found:
    """Give what the parts of at least probability ``least`` of a line of the tools' ``parts`` report."""
    counts: Counter[str] = Counter()
    for _, _, tag, probability, count in row["parts"]:
        if tag is not None and probability >= least:
            counts[tag] += count
    return Found(row["detect"], dict(counts))


def run(table: str, split: str, rule: Rule, model: str | None) -> list[Found]:
    """Give what the tools' ``parts`` finds by ``split`` and ``rule`` in each text of ``table``."""
    output = OUT / "mixed" / f"{table}-{split}-{rule.cost}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    model_file = [] if model is None else [model]
    arguments = ["parts", split, str(rule.cost), str(MIXED / f"{table}.jsonl"), str(output), *model_file]
    subprocess.run([str(TOOLS), *arguments], check=True)
    with output.open(encoding="utf-8") as stream:
        return [found_in(json.loads(line), rule.least) for line in stream]


@dataclass(frozen=True)
class Row:
    """A text, where it is from, how its languages were found, and its score."""

    table: str
    split: str
    rule: Rule
    text: Mixed
    score: Score


def percent(values: Iterable[float]) -> str:
    """Give the mean of ``values``, at least one, in percent with one decimal."""
    listed = list(values)
    return f"{100 * sum(listed) / len(listed):.1f}"


def section(title: str, rows: list[Row], key: Callable[[Row], str]) -> list[str]:
    """Give the Markdown table of the scores of ``rows`` by ``key``, split and rule."""
    lines = [
        f"## {title}",
        "",
        "| | Split | Rule | Texts | Found | False | Share error | Main language by detect | by largest share |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    cells: dict[tuple[str, str, Rule], list[Score]] = defaultdict(list)
    for row in rows:
        cells[key(row), row.split, row.rule].append(row.score)
    for (name, split, rule), scores in cells.items():
        columns = [
            percent(one.found for one in scores),
            percent(one.false for one in scores),
            percent(one.error for one in scores),
            percent(one.detected for one in scores),
            percent(one.largest for one in scores),
        ]
        lines.append(f"| {name} | {split} | {rule.name()} | {len(scores)} | {' | '.join(columns)} |")
    return [*lines, ""]


def scored(tables: Iterable[str], rules: Iterable[Rule], model: str | None) -> list[Row]:
    """Give the scores of the texts of ``tables`` by each of ``SPLITS`` and ``rules``."""
    rows = []
    for table in tables:
        texts = read_mixed(table)
        for split, rule in itertools.product(SPLITS, rules):
            found = run(table, split, rule, model)
            rows.extend(Row(table, split, rule, *pair) for pair in zip(texts, map(score, texts, found), strict=True))
    return rows


def kind(row: Row) -> str:
    """Give ``one language`` or ``several languages``, as the text of ``row`` has."""
    return "one language" if len(row.text.combination) == 1 else "several languages"


INNER_END = re.compile(r"[.!?…]\S* / ")
"""The end of a sentence before a slash."""


def layout_of(row: Row) -> str:
    """Give the layout of the text of ``row``, and of bilingual lines whether a sentence ends inside one."""
    if row.text.layout != "bilingual lines":
        return row.text.layout
    return "bilingual lines, " + ("sentences" if INNER_END.search(row.text.text) else "no sentence ends")


def main() -> None:
    """Score ``COMPARED`` on the development tables and ``REPORTED`` on the test tables, and write ``out/mixed.md``."""
    model = sys.argv[1] if len(sys.argv) > 1 else None
    report = ["# Languages of the parts of a text", ""]
    development = scored([f"dev-{name}" for name in DEVELOPMENT], COMPARED, model)
    report += section("Development", development, lambda row: "all")
    report += section("Development, by number of languages", development, kind)
    report += section("Development, by layout", development, lambda row: f"{kind(row)}, {layout_of(row)}")
    rows = scored([f"test-{name}" for name in TEST], REPORTED, model)
    report += section("Test", rows, kind)
    report += section("Test, by layout", rows, lambda row: f"{kind(row)}, {layout_of(row)}")
    report += section("Test, by source", rows, lambda row: f"{kind(row)}, {row.table}")
    report += section("Test, by languages", rows, lambda row: "+".join(row.text.combination))
    (OUT / "mixed.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
