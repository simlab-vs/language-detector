"""The everyday words of ``everyday.toml``: right, wrong and unsure per language.

Usage, from ``training/``, after building the tools::

    uv run python everyday.py [MODEL.bin]   # by the embedded model or the model file

An answer is right iff its language has the word in its list, case ignored; Bokmål and
Nynorsk count as one.
"""

import subprocess
import sys
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

from features import TOOLS
from report import merged
from sets import write

HERE = Path(__file__).resolve().parent
"""Directory of the training project."""

OUT = HERE / "out"
"""Directory of the pipeline's outputs."""


def words() -> list[tuple[str, str]]:
    """Give each word with the tag of its list, in the order of ``everyday.toml``."""
    with (HERE / "everyday.toml").open("rb") as stream:
        lists = tomllib.load(stream)
    return [(tag, " ".join(word.split())) for tag, listed in lists.items() for word in str(listed).split(",")]


def outcome(word: str, given: str, languages: dict[str, set[str]]) -> str:
    """Give ``right``, ``wrong`` or ``unsure`` for the tag ``given`` to ``word``.

    ``languages`` has the languages of each word in lower case.
    """
    if given == "none":
        return "unsure"
    return "right" if merged(given) in languages[word.casefold()] else "wrong"


def main() -> None:
    """Print the outcomes per language and the wrong answers."""
    rows = words()
    source, output = OUT / "everyday.tsv", OUT / "everyday.predictions.tsv"
    write(source, rows)
    model = sys.argv[1:2]
    name = f"model:{Path(model[0]).stem}" if model else "own"
    subprocess.run([str(TOOLS), "predict", name, str(source), str(output), *model], check=True)
    predicted = output.read_text(encoding="utf-8").split("\n")[1:-1]
    languages: dict[str, set[str]] = defaultdict(set)
    for tag, word in rows:
        languages[word.casefold()].add(merged(tag))
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    wrong = []
    for (tag, word), given in zip(rows, predicted, strict=True):
        found = outcome(word, given, languages)
        counts[tag][found] += 1
        if found == "wrong":
            wrong.append(f"{word} ({tag}): {given}")
    print("| Language | Right | Wrong | Unsure |\n|---|---:|---:|---:|")
    for tag, count in counts.items():
        shares = " | ".join(f"{100 * count[found] / count.total():.0f}" for found in ("right", "wrong", "unsure"))
        print(f"| {tag} | {shares} |")
    print("\nWrong: " + ", ".join(wrong))


if __name__ == "__main__":
    main()
