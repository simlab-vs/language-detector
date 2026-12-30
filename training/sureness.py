"""The choice of the crate's ``SHORTNESS`` and ``LEAST_PROBABILITY``, on the development tables.

Usage, from ``training/``, after ``pipeline.py held-out`` and building the tools::

    uv run python sureness.py [MODEL]   # out/sureness.md, by the embedded model or the model file MODEL

``SHORTNESS`` is the value with which the probabilities of the detections come closest to how
often they are right, on the texts of fewer than 20 characters. Wrongly labelled texts, such
as English interface strings in another language's files, move it little, unlike a criterion
of the probability of each text's label. With it, the report gives by length how often
detections of a probability are right, and the right, wrong and missing answers at each
threshold of ``THRESHOLDS``. The classes weigh the same, Bokmål and Nynorsk as one.
"""

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from corpora import label
from features import TOOLS
from recipe import CLASSES
from report import BUCKETS, merged, table
from sets import read_words

HERE = Path(__file__).resolve().parent
"""Directory of the training project."""

OUT = HERE / "out"
"""Directory of the pipeline's outputs."""

SHORTNESSES = tuple(tenth / 10 for tenth in range(61))
"""Values of ``SHORTNESS`` compared."""

THRESHOLDS = (0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
"""Least probabilities of a detection compared."""

CONFIDENCES = ((0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01))
"""Ranges of probability compared with how often the detections are right."""

MERGED = np.array([CLASSES.index(merged(tag)) for tag in CLASSES])
"""Class that each class counts as."""


@dataclass(frozen=True)
class Scored:
    """Texts with their scores, a row each."""

    scores: np.ndarray
    truth: np.ndarray
    """Index of the class each text counts as."""
    read: np.ndarray
    """Characters the detector reads, white space left out."""
    length: np.ndarray
    """Characters."""

    def among(self, chosen: np.ndarray) -> Scored:
        """Give the texts whose entry in ``chosen`` is true."""
        return Scored(self.scores[chosen], self.truth[chosen], self.read[chosen], self.length[chosen])

    def weights(self) -> np.ndarray:
        """Give a weight per text, summing to one, that makes every class present weigh the same."""
        counts = np.bincount(self.truth, minlength=len(CLASSES))
        weights = 1.0 / counts[self.truth]
        return weights / weights.sum()

    def probabilities(self, shortness: float) -> np.ndarray:
        """Give the probabilities the crate gives with ``shortness``."""
        divided = self.scores / (1.0 + shortness / self.read)[:, None]
        exponentials = np.exp(divided - divided.max(axis=1, keepdims=True))
        return exponentials / exponentials.sum(axis=1, keepdims=True)


def scored(path: Path, model: str | None) -> Scored:
    """Give the texts of the table at ``path`` that the detector reads, with their scores."""
    output = OUT / "sureness" / f"{path.stem}.f32"
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(TOOLS), "scores", str(path), str(output), *([] if model is None else [model])], check=True)
    rows = table(path)
    found = Scored(
        scores=np.fromfile(output, dtype="<f4").reshape(len(rows), len(CLASSES)),
        truth=np.array([CLASSES.index(merged(label(language))) for language, _ in rows]),
        read=np.array([sum(len(word) for word in read_words(text)) for _, text in rows]),
        length=np.array([len(text) for _, text in rows]),
    )
    return found.among(~np.isnan(found.scores[:, 0]))


def joined(parts: list[Scored]) -> Scored:
    """Give the texts of all ``parts``."""
    return Scored(
        np.concatenate([part.scores for part in parts]),
        np.concatenate([part.truth for part in parts]),
        np.concatenate([part.read for part in parts]),
        np.concatenate([part.length for part in parts]),
    )


def dishonesty(texts: Scored, shortness: float) -> float:
    """Give the mean distance between the probability of detections and the share that is right.

    Detections are compared in ten ranges of probability of the same width.
    """
    rows = texts.probabilities(shortness)
    highest, right = rows.max(axis=1), MERGED[rows.argmax(axis=1)] == texts.truth
    differences = texts.weights() * (highest - right)
    ranges = np.minimum((10 * highest).astype(int), 9)
    return float(np.abs(np.bincount(ranges, weights=differences)).sum())


def best_shortness(texts: Scored) -> float:
    """Give the most honest of ``SHORTNESSES``, by the sum over the buckets below 20 characters."""
    buckets = [texts.among((texts.length >= low) & (texts.length < high)) for low, high in BUCKETS if high <= 20]
    present = [bucket for bucket in buckets if len(bucket.truth)]
    return min(SHORTNESSES, key=lambda value: sum(dishonesty(bucket, value) for bucket in present))


def lines_of(texts: Scored, shortness: float, name: str) -> tuple[str, str]:
    """Give the row of ``texts`` in the table of probabilities and in that of thresholds."""
    rows, weights = texts.probabilities(shortness), texts.weights()
    highest, right = rows.max(axis=1), MERGED[rows.argmax(axis=1)] == texts.truth
    honest = []
    for low, high in CONFIDENCES:
        within = (highest >= low) & (highest < high)
        mass = weights[within].sum()
        mean, correct = (weights * highest)[within].sum(), (weights * right)[within].sum()
        honest.append(f"{100 * mean / mass:.0f}: {100 * correct / mass:.0f}" if mass > 0 else "")
    outcomes = []
    for threshold in THRESHOLDS:
        answered = highest >= threshold
        shares = [weights[answered & right], weights[answered & ~right], weights[~answered]]
        outcomes.append(" / ".join(f"{100 * share.sum():.1f}" for share in shares))
    return f"| {name} | {' | '.join(honest)} |", f"| {name} | {' | '.join(outcomes)} |"


def main() -> None:
    """Choose ``SHORTNESS`` on the development tables and write ``out/sureness.md``."""
    model = sys.argv[1] if len(sys.argv) > 1 else None
    texts = joined([scored(OUT / "sets" / name, model) for name in ("dev.tsv", "dev-short.tsv")])
    shortness = best_shortness(texts)
    rows = [
        lines_of(texts.among((texts.length >= low) & (texts.length < high)), shortness, f"{low}-{high - 1}")
        for low, high in BUCKETS
    ]
    ranges = " | ".join(f"{low:.1f}-{min(high, 1.0):.1f}" for low, high in CONFIDENCES)
    report = [
        f"# Development texts with `SHORTNESS` {shortness}\n",
        "Mean probability of the detections: percentage that is right, by probability.\n",
        f"| Characters | {ranges} |",
        "|---|" + "---:|" * len(CONFIDENCES),
        *(row[0] for row in rows),
        "\nRight / wrong / unsure in %, by least probability.\n",
        "| Characters | " + " | ".join(str(threshold) for threshold in THRESHOLDS) + " |",
        "|---|" + "---:|" * len(THRESHOLDS),
        *(row[1] for row in rows),
    ]
    (OUT / "sureness.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
