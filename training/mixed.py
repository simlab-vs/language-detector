"""Texts that hold a message in several languages, and the scores of the languages by segment on them.

The texts are made from the test segments of the evaluation-only sources ``MIXED_SOURCES``:
for each combination of ``COMBINATIONS`` and layout of ``LAYOUTS``, a block of one to three
segments per language, the languages in a random order. ``lines`` puts each block on a
line of its own, an empty line between blocks; ``paragraph`` joins them in one line. The
blocks are not translations of each other.

Usage, from ``training/``, after ``pipeline.py held-out`` and building the tools::

    uv run python mixed.py [MODEL]   # out/mixed.md, by the embedded model or the model file MODEL

The scores, per text: every language present is among the reported ones (found); a
language not present, or ``other``, is reported (false); the share error, half the sum
over languages of the absolute difference between reported and true shares of characters
(the part of the text attributed to a wrong language); whether ``detect`` gives the
language with the most characters (dominant); and whether the largest reported share is
that language (largest). The single-language test tables of the same sources are scored
too: a text should get its language only.
"""

import json
import random
import subprocess
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from corpora import OTHER, TAGS, label
from features import TOOLS
from report import merged
from sets import SHORTEST, TEST_BUCKETS, Split, stable_hash

HERE = Path(__file__).resolve().parent
"""Directory of the training project."""

OUT = HERE / "out"
"""Directory of the pipeline's outputs."""

MIXED = OUT / "sets" / "mixed"
"""Directory of the tables of mixed texts, one per source of ``MIXED_SOURCES``."""

MIXED_SOURCES = ("ud", "ntrex", "keycloak")
"""Evaluation-only sources the mixed texts are made from."""

COMBINATIONS: tuple[tuple[str, ...], ...] = (
    *(("en", tag) for tag in sorted(set(TAGS.values()) - {"en"})),
    ("de", "fr"),
    ("de", "it"),
    ("fr", "it"),
    ("de", "fr", "it"),
)
"""Combinations of languages of the mixed texts: English and each other language, then Switzerland's."""

LAYOUTS = ("lines", "paragraph")
"""Layouts of the mixed texts."""

MIXED_TEXTS = 200
"""Mixed texts per source, combination and layout."""

LONGEST_SEGMENT = TEST_BUCKETS[-1][1] - 1
"""Most characters of a segment of a mixed text."""


def characters(text: str) -> int:
    """Give the characters of ``text`` the detector reads, white space left out.

    A word with ``://`` or ``@`` in it, or starting with ``www.``, is left out, as the
    crate's ``cleaned`` does.
    """
    words = text.split()
    return sum(len(word) for word in words if "://" not in word and "@" not in word and word[:4].lower() != "www.")


def pools(parts: Split) -> dict[str, list[str]]:
    """Give the test segments of each tag of ``parts``, of ``SHORTEST`` to ``LONGEST_SEGMENT`` characters."""
    found: dict[str, list[str]] = defaultdict(list)
    for code in sorted(parts.test):
        tag = label(code)
        if tag != OTHER:
            found[tag].extend(
                text for text in parts.test[code] if characters(text) >= SHORTEST and len(text) <= LONGEST_SEGMENT
            )
    return dict(found)


@dataclass(frozen=True)
class Mixed:
    """A text that holds a message in several languages."""

    combination: tuple[str, ...]
    layout: str
    text: str
    shares: dict[str, int]
    """Characters of each tag, as ``characters`` counts them."""


def mixed(combination: tuple[str, ...], layout: str, pool: dict[str, list[str]], generator: random.Random) -> Mixed:
    """Give a text of a block of one to three segments of ``pool`` per language of ``combination``.

    :precondition: ``pool`` has a segment of each language of ``combination``.
    """
    order = list(combination)
    generator.shuffle(order)
    blocks = {tag: " ".join(generator.sample(pool[tag], min(len(pool[tag]), generator.randint(1, 3)))) for tag in order}
    separator = "\n\n" if layout == "lines" else " "
    text = separator.join(blocks[tag] for tag in order)
    return Mixed(combination, layout, text, {tag: characters(block) for tag, block in blocks.items()})


def mixed_texts(name: str, parts: Split) -> list[Mixed]:
    """Give ``MIXED_TEXTS`` texts of each combination and layout whose languages ``parts`` has."""
    pool = pools(parts)
    made = []
    for combination in COMBINATIONS:
        if not all(tag in pool for tag in combination):
            continue
        for layout in LAYOUTS:
            generator = random.Random(stable_hash("mixed", name, "+".join(combination), layout))
            made.extend(mixed(combination, layout, pool, generator) for _ in range(MIXED_TEXTS))
    return made


def write_mixed(splits: dict[str, Split]) -> None:
    """Write the mixed texts of each source of ``MIXED_SOURCES`` as JSON lines to ``MIXED``."""
    MIXED.mkdir(parents=True, exist_ok=True)
    for name in MIXED_SOURCES:
        texts = mixed_texts(name, splits[name])
        with (MIXED / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
            stream.writelines(json.dumps(asdict(text), ensure_ascii=False) + "\n" for text in texts)
        print(f"mixed {name}: {len(texts)} texts")


def read_mixed(name: str) -> list[Mixed]:
    """Give the mixed texts of source ``name`` that ``write_mixed`` wrote, in their order."""
    with (MIXED / f"{name}.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    return [Mixed(tuple(row["combination"]), row["layout"], row["text"], row["shares"]) for row in rows]


@dataclass(frozen=True)
class Found:
    """What the tools' ``languages`` gives for a text."""

    detection: str | None
    """Tag of the whole-text detection, ``None`` for no answer."""
    fractions: dict[str, float]
    """Fraction of the characters of each reported tag."""


@dataclass(frozen=True)
class Score:
    """Scores of the languages by segment on one text."""

    found: bool
    """True iff every language present is reported."""
    false: bool
    """True iff a language not present is reported."""
    error: float
    """Half the sum of the absolute differences between reported and true shares, in [0, 1]."""
    dominant: bool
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
    reported = fractions_of(found.fractions) if found.fractions else {}
    error = sum(abs(truth.get(tag, 0.0) - reported.get(tag, 0.0)) for tag in set(truth) | set(reported)) / 2
    largest = max(truth, key=lambda tag: truth[tag])
    return Score(
        found=set(truth) <= set(reported),
        false=bool(set(reported) - set(truth)),
        error=error,
        dominant=found.detection is not None and merged(found.detection) == largest,
        largest=bool(reported) and max(reported, key=lambda tag: reported[tag]) == largest,
    )


def run(texts: list[Mixed], name: str, model: str | None) -> list[Found]:
    """Give what the tools' ``languages`` finds for each of ``texts``, its files named ``name`` in ``out/mixed/``."""
    directory = OUT / "mixed"
    directory.mkdir(parents=True, exist_ok=True)
    source, output = directory / f"{name}.in.jsonl", directory / f"{name}.jsonl"
    with source.open("w", encoding="utf-8") as stream:
        stream.writelines(json.dumps({"text": text.text}, ensure_ascii=False) + "\n" for text in texts)
    model_file = [] if model is None else [model]
    subprocess.run([str(TOOLS), "languages", str(source), str(output), *model_file], check=True)
    with output.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    return [Found(row["detect"], {tag: fraction for tag, fraction in row["shares"]}) for row in rows]


def scored(texts: list[Mixed], name: str, model: str | None) -> list[Score]:
    """Give the score of each of ``texts``, in their order, running the tools as ``run`` does."""
    return [score(text, found) for text, found in zip(texts, run(texts, name, model), strict=True)]


def summary(scores: list[Score]) -> str:
    """Give the Markdown cells of ``scores``.

    They are the count, the percentages found and false, the share error in points, and the
    percentages dominant and largest.
    """
    count = len(scores)

    def percent(values: Iterable[float]) -> str:
        return f"{100 * sum(values) / count:.1f}"

    return " | ".join(
        [
            str(count),
            percent(one.found for one in scores),
            percent(one.false for one in scores),
            percent(one.error for one in scores),
            percent(one.dominant for one in scores),
            percent(one.largest for one in scores),
        ]
    )


def group_of(combination: tuple[str, ...]) -> str:
    """Give the row a combination counts in: ``en+other`` for English and another language."""
    return "en+other" if combination[0] == "en" else "+".join(combination)


ROWS: tuple[tuple[str, Callable[[str, Mixed], str]], ...] = (
    ("Combination", lambda source, text: group_of(text.combination)),
    ("Source", lambda source, text: source),
    ("Each combination", lambda source, text: "+".join(text.combination)),
)
"""Rows of the tables of mixed texts: a heading and the row of a source's text."""


def mixed_tables(texts: list[tuple[str, Mixed]], scores: list[Score]) -> list[str]:
    """Give the Markdown tables of ``texts``, pairs of source and text, by each of ``ROWS`` and layout."""
    lines: list[str] = ["## Mixed texts", ""]
    for heading, key in ROWS:
        lines += [
            f"| {heading} | Layout | Texts | Found | False | Share error | Dominant by detect | Largest share |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        cells: dict[tuple[str, str], list[Score]] = defaultdict(list)
        for (source, text), one in zip(texts, scores, strict=True):
            cells[key(source, text), text.layout].append(one)
        lines += [f"| {row} | {layout} | {summary(found)} |" for (row, layout), found in cells.items()]
        lines.append("")
    return lines


def single_texts(name: str) -> list[Mixed]:
    """Give the texts of the single-language test table of source ``name``, layout ``single``."""
    with (OUT / "sets" / "test" / f"{name}.tsv").open(encoding="utf-8") as stream:
        pairs = [line.rstrip("\n").split("\t", 1) for line in stream]
    return [Mixed((label(code),), "single", text, {label(code): max(1, characters(text))}) for code, text in pairs]


def bucket_name(text: str) -> str:
    """Give the bucket of ``TEST_BUCKETS`` of ``text``'s length, as ``low-high`` characters.

    :precondition: the length is in a bucket.
    """
    low, high = next((low, high) for low, high in TEST_BUCKETS if low <= len(text) < high)
    return f"{low}-{high - 1}"


def single_table(model: str | None) -> list[str]:
    """Give the Markdown table of the languages by segment on the single-language test texts."""
    lines = [
        "## Single-language texts",
        "",
        "| Source | Length | Texts | Its language only | False | Right by detect |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for name in MIXED_SOURCES:
        texts = single_texts(name)
        cells: dict[str, list[Score]] = defaultdict(list)
        for text, one in zip(texts, scored(texts, f"{name}-single", model), strict=True):
            cells[bucket_name(text.text)].append(one)
        for bucket, found in cells.items():
            only = 100 * sum(one.found and not one.false for one in found) / len(found)
            false = 100 * sum(one.false for one in found) / len(found)
            right = 100 * sum(one.dominant for one in found) / len(found)
            lines.append(f"| {name} | {bucket} | {len(found)} | {only:.1f} | {false:.1f} | {right:.1f} |")
    return [*lines, ""]


def main() -> None:
    """Score the languages by segment on the mixed and single-language texts and write ``out/mixed.md``."""
    model = sys.argv[1] if len(sys.argv) > 1 else None
    texts: list[tuple[str, Mixed]] = []
    scores: list[Score] = []
    for name in MIXED_SOURCES:
        source_texts = read_mixed(name)
        texts += [(name, text) for text in source_texts]
        scores += scored(source_texts, name, model)
    report = ["# Languages by segment", "", *mixed_tables(texts, scores), *single_table(model)]
    (OUT / "mixed.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
