"""The report comparing detectors on the held-out tables.

Usage: ``uv run python report.py DETECTOR...`` writes ``out/report.md``. A detector is
``run:<recipe>`` (the Python predictions of a run), or a column of the tools binary's
predictions in ``out/predictions/<table>.tsv`` (``own``, ``lingua-14``, ``model:<recipe>``
...); each must have predicted on every table.

A text of one of the 13 languages is right iff the detector gives its language, Bokmål
and Nynorsk counting as one (``nb``); a text of another language is right iff it gives
``other``.
"""

import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

from corpora import OTHER, label
from sets import TEST_BUCKETS

HERE = Path(__file__).resolve().parent
"""Directory of the training project."""

OUT = HERE / "out"
"""Directory of the pipeline's outputs."""

NORWEGIAN = {"nb", "nn"}
"""Tags counted as one language."""

PAIRS = (("da", "nb"), ("nb", "da"), ("sv", "da"), ("sv", "nb"), ("es", "pt"), ("pt", "es"), ("nl", "de"))
"""Confusions reported, as (true class, predicted class), Norwegian as ``nb``."""


def merged(tag: str) -> str:
    """Give ``tag`` with Nynorsk as Bokmål."""
    return "nb" if tag in NORWEGIAN else tag


def bucket_of(text: str) -> int | None:
    """Give the index of the bucket of ``TEST_BUCKETS`` of ``text``'s length."""
    return next((index for index, (low, high) in enumerate(TEST_BUCKETS) if low <= len(text) < high), None)


def table(path: Path) -> list[tuple[str, str]]:
    """Give the ``(language, text)`` rows of the table at ``path``."""
    with path.open(encoding="utf-8") as stream:
        return [tuple(line.rstrip("\n").split("\t", 1)) for line in stream]  # ty: ignore[invalid-explicit-return]


def predictions(detector: str, name: str) -> list[str]:
    """Give the predictions of ``detector`` on the table ``name``.

    :raises FileNotFoundError: iff nothing was predicted on the table.
    :raises LookupError: iff ``detector`` did not predict on it.
    """
    if detector.startswith("run:"):
        path = OUT / "runs" / detector[4:] / "predictions" / f"{name}.txt"
        return path.read_text(encoding="utf-8").split("\n")[:-1]
    path = OUT / "predictions" / f"{name}.tsv"
    lines = path.read_text(encoding="utf-8").split("\n")[:-1]
    header = lines[0].split("\t")
    if detector not in header:
        raise LookupError(f"{path} has no column {detector}")
    column = header.index(detector)
    return [line.split("\t")[column] for line in lines[1:]]


def accuracies(rows: list[tuple[str, str]], predicted: list[str]) -> dict[str, list[float]]:
    """Give the accuracy in each bucket of ``TEST_BUCKETS`` per class, and for ``targets`` and ``other``.

    A bucket without texts is ``nan``.
    """
    right: dict[str, Counter[int]] = defaultdict(Counter)
    total: dict[str, Counter[int]] = defaultdict(Counter)
    for (language, text), given in zip(rows, predicted, strict=True):
        bucket = bucket_of(text)
        if bucket is None:
            continue
        expected = merged(label(language))
        correct = merged(given) == expected
        group = "other" if expected == OTHER else "targets"
        for key in (expected if expected != OTHER else language, group):
            right[key][bucket] += correct
            total[key][bucket] += 1
    return {
        key: [100 * right[key][b] / total[key][b] if total[key][b] else float("nan") for b in range(len(TEST_BUCKETS))]
        for key in total
    }


def confusions(rows: list[tuple[str, str]], predicted: list[str]) -> dict[tuple[str, str], float]:
    """Give the percentage of each pair of ``PAIRS``: texts of its first class given its second, all lengths."""
    given: Counter[tuple[str, str]] = Counter()
    totals: Counter[str] = Counter()
    for (language, _), prediction in zip(rows, predicted, strict=True):
        expected = merged(label(language))
        totals[expected] += 1
        given[(expected, merged(prediction))] += 1
    return {pair: 100 * given[pair] / totals[pair[0]] if totals[pair[0]] else float("nan") for pair in PAIRS}


def cells(values: list[float]) -> str:
    """Give ``values`` as table cells with one decimal."""
    return " | ".join("" if math.isnan(value) else f"{value:.1f}" for value in values)


def section(name: str, detectors: list[str]) -> str:
    """Give the report's section on the table ``name``.

    :precondition: each of ``detectors`` has ``predictions`` on it.
    """
    rows = table(OUT / "sets/test" / f"{name}.tsv")
    buckets = " | ".join(f"{low}-{high - 1}" for low, high in TEST_BUCKETS)
    lines = [f"## {name}\n", f"{len(rows)} texts.\n"]
    lines += [f"| Detector | 13 languages: {buckets} | other languages as other: {buckets} |"]
    lines += ["|---|" + "---:|" * 2 * len(TEST_BUCKETS)]
    found = {detector: predictions(detector, name) for detector in detectors}
    for detector, predicted in found.items():
        scores = accuracies(rows, predicted)
        nothing = [float("nan")] * len(TEST_BUCKETS)
        targets, other = cells(scores.get("targets", nothing)), cells(scores.get("other", nothing))
        lines.append(f"| {detector} | {targets} | {other} |")
    lines += ["", "Per class, 20 to 49 characters:", ""]
    classes = sorted({merged(label(language)) if label(language) != OTHER else language for language, _ in rows})
    lines += ["| Detector | " + " | ".join(classes) + " |", "|---|" + "---:|" * len(classes)]
    for detector, predicted in found.items():
        scores = accuracies(rows, predicted)
        lines.append(f"| {detector} | " + cells([scores[key][1] for key in classes]) + " |")
    lines += ["", "Confusions, percent of the first class's texts:", ""]
    lines += ["| Detector | " + " | ".join(f"{a} → {b}" for a, b in PAIRS) + " |", "|---|" + "---:|" * len(PAIRS)]
    for detector, predicted in found.items():
        lines.append(f"| {detector} | " + cells(list(confusions(rows, predicted).values())) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    """Write the report of the detectors of the arguments."""
    detectors = sys.argv[1:]
    names = sorted(path.stem for path in (OUT / "sets/test").glob("*.tsv"))
    body = "\n".join(section(name, detectors) for name in names)
    (OUT / "report.md").write_text(f"# Language detectors on the held-out texts\n\n{body}")
    print(OUT / "report.md")


if __name__ == "__main__":
    main()
