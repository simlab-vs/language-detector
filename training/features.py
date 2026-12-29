"""Features of tables of texts, computed by the crate itself through the tools binary."""

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import scipy.sparse

HERE = Path(__file__).resolve().parent
"""Directory of the training project."""

TOOLS = HERE.parent / "target/release/language-detector-tools"
"""The tools binary: ``cargo build --release -p language-detector-tools``."""


@dataclass(frozen=True)
class Space:
    """A feature space of the crate's ``FeatureSpace``."""

    bits: int
    longest_ngram: int
    words: bool

    @property
    def size(self) -> int:
        """Give the number of feature indices."""
        return 1 << self.bits


def compute(space: Space, table: Path, directory: Path) -> scipy.sparse.csr_matrix:
    """Give the feature counts of the texts of ``table``, a row per line.

    They are computed into ``directory`` unless they are there.

    :precondition: ``directory`` holds the features of ``table`` in ``space`` or does not
        exist.
    """
    if not (directory / "counts.f32").exists():
        words = "words" if space.words else "no-words"
        arguments = [str(space.bits), str(space.longest_ngram), words, str(table), str(directory)]
        subprocess.run([str(TOOLS), "features", *arguments], check=True)
    return load(space, directory)


def load(space: Space, directory: Path) -> scipy.sparse.csr_matrix:
    """Give the CSR feature counts the tools binary wrote to ``directory``."""
    indptr = np.fromfile(directory / "indptr.i64", dtype="<i8")
    indices = np.fromfile(directory / "indices.i32", dtype="<i4")
    counts = np.fromfile(directory / "counts.f32", dtype="<f4")
    matrix: scipy.sparse.csr_matrix = scipy.sparse.csr_matrix(
        (counts, indices, indptr), shape=(len(indptr) - 1, space.size)
    )
    return matrix


def scaled(matrix: scipy.sparse.csr_matrix) -> scipy.sparse.csr_matrix:
    """Give ``matrix`` with each row divided by the square root of its total, as the crate scores.

    Rows without features stay empty.
    """
    totals = np.asarray(matrix.sum(axis=1)).ravel()
    factors = np.divide(1.0, np.sqrt(totals), out=np.zeros_like(totals), where=totals > 0)
    return cast(scipy.sparse.csr_matrix, scipy.sparse.diags(factors.astype(np.float32)).dot(matrix).tocsr())
