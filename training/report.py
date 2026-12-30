"""The report comparing detectors on the held-out tables.

Usage: ``uv run python report.py DETECTOR...`` writes ``out/report.md``. A detector is
``run:<recipe>`` (the Python predictions of a run), or a column of the tools binary's
predictions in ``out/predictions/<table>.tsv`` (``own``, ``lingua-14``, ``model:<recipe>``
...); each must have predicted on every table.

A text of one of the 13 languages is right iff the detector gives its language, Bokmål
and Nynorsk counting as one (``nb``); a text of another language is right iff it gives
``other``. No answer is neither right nor wrong. The report starts with the means over the
evaluation-only sources ``UNSEEN``; texts of fewer than 12 characters are in the tables
``NAME-whole`` (whole segments of one to three words) and ``NAME-cut`` (cut from longer ones).
"""

import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

from corpora import OTHER, label
from recipe import CLASSES
from sets import SHORT_BUCKETS, TEST_BUCKETS

HERE = Path(__file__).resolve().parent
"""Directory of the training project."""

OUT = HERE / "out"
"""Directory of the pipeline's outputs."""

BUCKETS = (*SHORT_BUCKETS, *TEST_BUCKETS)
"""Length buckets of the report, in characters: lower bound inclusive, upper bound exclusive."""

PER_CLASS = (BUCKETS.index((6, 9)), BUCKETS.index((20, 50)))
"""Indices of the buckets of ``BUCKETS`` whose accuracy is given per class."""

UNSEEN = ("ud", "ntrex", "keycloak", "fastspell")
"""Sources that no model is trained on."""

NORWEGIAN = {"nb", "nn"}
"""Tags counted as one language."""

PAIRS = (("da", "nb"), ("nb", "da"), ("sv", "da"), ("sv", "nb"), ("es", "pt"), ("pt", "es"), ("nl", "de"))
"""Confusions reported, as (true class, predicted class), Norwegian as ``nb``."""


def merged(tag: str) -> str:
    """Give ``tag`` with Nynorsk as Bokmål."""
    return "nb" if tag in NORWEGIAN else tag


def bucket_of(text: str) -> int | None:
    """Give the index of the bucket of ``BUCKETS`` of ``text``'s length."""
    return next((index for index, (low, high) in enumerate(BUCKETS) if low <= len(text) < high), None)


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


def accuracies(rows: list[tuple[str, str]], predicted: list[str], outcome: str = "right") -> dict[str, list[float]]:
    """Give the percentage of ``outcome`` in each bucket of ``BUCKETS`` per class, and for ``targets`` and ``other``.

    ``outcome`` is ``right``, ``wrong`` or ``unsure`` (no answer). A bucket without texts is
    ``nan``.
    """
    matching: dict[str, Counter[int]] = defaultdict(Counter)
    total: dict[str, Counter[int]] = defaultdict(Counter)
    for (language, text), given in zip(rows, predicted, strict=True):
        bucket = bucket_of(text)
        if bucket is None:
            continue
        expected = merged(label(language))
        found = "unsure" if given == "none" else "right" if merged(given) == expected else "wrong"
        group = "other" if expected == OTHER else "targets"
        for key in (expected if expected != OTHER else language, group):
            matching[key][bucket] += found == outcome
            total[key][bucket] += 1
    return {
        key: [100 * matching[key][b] / total[key][b] if total[key][b] else float("nan") for b in range(len(BUCKETS))]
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


def unseen(detector: str, outcome: str, group: str) -> list[float]:
    """Give the percentage of ``outcome`` of ``detector`` on the texts of ``group`` in each bucket of ``BUCKETS``.

    It is the mean over the sources of ``UNSEEN`` with such texts, those of ``SHORT_BUCKETS``
    cut from sentences.
    ``group`` is ``targets`` or ``other``.

    :precondition: ``detector`` has ``predictions`` on these tables.
    """
    means = []
    for index, bucket in enumerate(BUCKETS):
        names = [f"{name}-cut" if bucket in SHORT_BUCKETS else name for name in UNSEEN]
        values = [
            accuracies(table(OUT / "sets/test" / f"{name}.tsv"), predictions(detector, name), outcome)[group][index]
            for name in names
        ]
        measured = [value for value in values if not math.isnan(value)]
        means.append(sum(measured) / len(measured))
    return means


def unseen_short(detector: str, language: str) -> float:
    """Give the percentage of right answers of ``detector`` on short texts of ``language``, one of ``CLASSES``.

    It is the mean over the sources of ``UNSEEN`` with texts of ``SHORT_BUCKETS`` cut from
    sentences in ``language``. Bokmål is right for Nynorsk and the reverse.

    :precondition: ``detector`` has ``predictions`` on these tables.
    """
    means = []
    for name in UNSEEN:
        rows = zip(table(OUT / "sets/test" / f"{name}-cut.tsv"), predictions(detector, f"{name}-cut"), strict=True)
        right = [
            merged(given) == merged(language)
            for (code, text), given in rows
            if label(code) == language and SHORT_BUCKETS[0][0] <= len(text) < SHORT_BUCKETS[-1][1]
        ]
        if right:
            means.append(100 * sum(right) / len(right))
    return sum(means) / len(means) if means else float("nan")


def summary(detectors: list[str]) -> str:
    """Give the report's section of means over ``UNSEEN``."""
    buckets = " | ".join(f"{low}-{high - 1}" for low, high in BUCKETS)
    lines = ["## Mean over the evaluation-only sources", ""]
    for group, title in (("targets", "13 languages"), ("other", "Other languages")):
        lines += [f"| {title} | | {buckets} |", "|---|---|" + "---:|" * len(BUCKETS)]
        for detector in detectors:
            for outcome in ("right", "wrong", "unsure"):
                lines.append(f"| {detector} | {outcome} | {cells(unseen(detector, outcome, group))} |")
        lines.append("")
    shortest, end = SHORT_BUCKETS[0][0], SHORT_BUCKETS[-1][1]
    lines += [f"Right per language, texts of {shortest} to {end - 1} characters:", ""]
    lines += ["| Detector | " + " | ".join(CLASSES) + " |", "|---|" + "---:|" * len(CLASSES)]
    for detector in detectors:
        lines.append(f"| {detector} | {cells([unseen_short(detector, language) for language in CLASSES])} |")
    return "\n".join([*lines, ""])


def section(name: str, detectors: list[str]) -> str:
    """Give the report's section on the table ``name``.

    :precondition: each of ``detectors`` has ``predictions`` on it.
    """
    rows = table(OUT / "sets/test" / f"{name}.tsv")
    buckets = " | ".join(f"{low}-{high - 1}" for low, high in BUCKETS)
    lines = [f"## {name}\n", f"{len(rows)} texts.\n"]
    lines += [f"| Detector | 13 languages: {buckets} | other languages as other: {buckets} |"]
    lines += ["|---|" + "---:|" * 2 * len(BUCKETS)]
    found = {detector: predictions(detector, name) for detector in detectors}
    for detector, predicted in found.items():
        scores = accuracies(rows, predicted)
        nothing = [float("nan")] * len(BUCKETS)
        targets, other = cells(scores.get("targets", nothing)), cells(scores.get("other", nothing))
        lines.append(f"| {detector} | {targets} | {other} |")
    classes = sorted({merged(label(language)) if label(language) != OTHER else language for language, _ in rows})
    for index in PER_CLASS:
        low, high = BUCKETS[index]
        lines += ["", f"Per class, {low} to {high - 1} characters:", ""]
        lines += ["| Detector | " + " | ".join(classes) + " |", "|---|" + "---:|" * len(classes)]
        for detector, predicted in found.items():
            scores = accuracies(rows, predicted)
            values = [scores[key][index] if key in scores else math.nan for key in classes]
            lines.append(f"| {detector} | {cells(values)} |")
    lines += ["", "Confusions, percent of the first class's texts:", ""]
    lines += ["| Detector | " + " | ".join(f"{a} → {b}" for a, b in PAIRS) + " |", "|---|" + "---:|" * len(PAIRS)]
    for detector, predicted in found.items():
        lines.append(f"| {detector} | " + cells(list(confusions(rows, predicted).values())) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    """Write the report of the detectors of the arguments."""
    detectors = sys.argv[1:]
    names = sorted(path.stem for path in (OUT / "sets/test").glob("*.tsv"))
    body = "\n".join([summary(detectors), *(section(name, detectors) for name in names)])
    (OUT / "report.md").write_text(f"# Language detectors on the held-out texts\n\n{body}")
    print(OUT / "report.md")


if __name__ == "__main__":
    main()
