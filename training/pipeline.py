"""Build the texts of the sources, train recipes and predict on the held-out texts.

Usage, from ``training/``::

    uv run python pipeline.py held-out             # out/sets/dev.tsv, out/sets/test/*.tsv, out/sets/mixed/*.jsonl
    uv run python pipeline.py train recipes/X.toml # out/runs/X/

A run writes its training table, its model file iff the crate reads its kind
(``model.bin``), and its predictions on every held-out table (``predictions/``), all
under ``out/runs/<recipe>/``.
"""

import json
import random
import subprocess
import sys
from pathlib import Path
from typing import cast

import numpy as np

import characters
import features
import mixed
import models
import sources
from corpora import OTHER, label
from recipe import CLASSES, TRAIN_BUCKETS, Data, Recipe, load
from sets import (
    TEST_BUCKETS,
    Split,
    compose,
    fragments,
    shuffled,
    split,
    stable_hash,
    without_accents,
    write,
)

HERE = Path(__file__).resolve().parent
"""Directory of the training project."""

OUT = HERE / "out"
"""Directory of everything the pipeline writes, not committed."""

TEST_TEXTS = 500
"""Test texts per source, language and bucket of ``TEST_BUCKETS``."""

DEV_TEXTS = 150
"""Development texts per source, language and bucket of ``TEST_BUCKETS``."""


def generator(*parts: str) -> random.Random:
    """Give a generator seeded by ``parts``."""
    return random.Random(stable_hash(*parts))


def held_out_rows(parts: dict[str, list[str]], per_bucket: int, seed: str) -> list[tuple[str, str]]:
    """Give up to ``per_bucket`` texts per language and bucket of ``TEST_BUCKETS``.

    Each bucket's texts are made from all the language's segments: a segment is used at
    most once per bucket.
    """
    rows = []
    for language in sorted(parts):
        random_ = generator(seed, language)
        for bucket in TEST_BUCKETS:
            pool = shuffled(parts[language], random_)
            rows.extend((language, text) for text in compose(pool, bucket, per_bucket, random_))
    return rows


ROBUSTNESS = ("ud", "ntrex")
"""Sources whose test texts are also written in upper case and without accents."""


def held_out(splits: dict[str, Split]) -> None:
    """Write the development table, a test table per source, and the mixed texts of ``mixed.write_mixed``.

    The test tables of ``ROBUSTNESS`` are also written in upper case and without accents.
    """
    dev = []
    for name, parts in splits.items():
        rows = held_out_rows(parts.test, TEST_TEXTS, f"test:{name}")
        print(f"test {name}: {write(OUT / f'sets/test/{name}.tsv', rows)} texts")
        if name in ROBUSTNESS:
            write(OUT / f"sets/test/{name}-upper.tsv", [(code, text.upper()) for code, text in rows])
            write(OUT / f"sets/test/{name}-unaccented.tsv", [(code, without_accents(text)) for code, text in rows])
        dev.extend(held_out_rows(parts.dev, DEV_TEXTS, f"dev:{name}"))
    print(f"dev: {write(OUT / 'sets/dev.tsv', dev)} texts")
    mixed.write_mixed(splits)


def training_rows(recipe: Recipe, data: Data, parts: Split) -> list[tuple[str, str]]:
    """Give the training texts ``recipe`` takes from one source."""
    rows = []
    for language in sorted(parts.train):
        if language in data.leave_out:
            continue
        count = data.texts if label(language) != OTHER else data.other_texts
        random_ = generator(recipe.name, str(recipe.seed), data.source, language)
        pool = shuffled(parts.train[language], random_)
        made = [text for bucket in TRAIN_BUCKETS for text in compose(pool, bucket, count, random_)]
        if data.fragments:
            made.extend(fragments(pool, count * len(TRAIN_BUCKETS), random_))
        rows.extend((language, augmented(recipe, text, random_)) for text in made)
    return rows


def augmented(recipe: Recipe, text: str, random_: random.Random) -> str:
    """Give ``text``, changed as the recipe's augmentation draws."""
    draw = random_.random()
    if draw < recipe.augment.upper:
        return text.upper()
    if draw < recipe.augment.upper + recipe.augment.without_accents:
        return without_accents(text)
    return text


def labels_of(table: Path) -> np.ndarray:
    """Give the class index of each line of ``table``."""
    with table.open(encoding="utf-8") as stream:
        return np.array([CLASSES.index(label(line.split("\t", 1)[0])) for line in stream])


HELD_OUT = OUT / "sets"
"""Directory of the development and test tables."""


def held_out_tables() -> list[Path]:
    """Give the development table, then the test tables in the order of their names."""
    return [HELD_OUT / "dev.tsv", *sorted((HELD_OUT / "test").glob("*.tsv"))]


def training_table(recipe: Recipe, splits: dict[str, Split]) -> Path:
    """Write the training table of ``recipe`` and give its path."""
    rows = [row for data in recipe.data for row in training_rows(recipe, data, splits[data.source])]
    table = OUT / "runs" / recipe.name / "train.tsv"
    print(f"{recipe.name}: {write(table, rows)} training texts")
    if recipe.drop_english:
        kept = without_english_lookalikes(rows, table.with_name("langid.tsv"))
        print(f"{recipe.name}: {len(rows) - write(table, kept)} dropped as English")
    return table


def without_english_lookalikes(rows: list[tuple[str, str]], scratch: Path) -> list[tuple[str, str]]:
    """Give ``rows`` but those not labelled English that langid reads as English.

    Such texts are untranslated interface strings, or English paragraphs of documents of
    another language. ``scratch`` receives langid's predictions.
    """
    write(scratch.with_suffix(".in.tsv"), rows)
    subprocess.run(
        [str(features.TOOLS), "predict", "langid", str(scratch.with_suffix(".in.tsv")), str(scratch)], check=True
    )
    with scratch.open(encoding="utf-8") as stream:
        read = [line.rstrip("\n") for line in stream][1:]
    return [row for row, tag in zip(rows, read, strict=True) if not (tag == "en" and label(row[0]) != "en")]


def train(recipe: Recipe, table: Path) -> None:
    """Train ``recipe`` on its training table ``table`` and write its predictions.

    Its model file is written iff the crate reads its kind.
    """
    run = table.parent
    if recipe.training.kind == "characters":
        predictions = train_characters(recipe, table)
    else:
        predictions = train_hashed(recipe, table, run)
    (run / "predictions").mkdir(exist_ok=True)
    for held, predicted in predictions.items():
        (run / "predictions" / f"{held.stem}.txt").write_text("\n".join(predicted) + "\n")
    summary = {"space": vars(recipe.space), "training": vars(recipe.training)}
    (run / "run.json").write_text(json.dumps(summary, indent=2) + "\n")


def train_hashed(recipe: Recipe, table: Path, run: Path) -> dict[Path, list[str]]:
    """Train a model over hashed features on ``table`` and give its predictions on each held-out table.

    Its model file is written iff the crate reads its kind.
    """
    space = recipe.space
    counts = features.compute(space, table, run / "features/train")
    kept = np.diff(counts.indptr) > 0
    model = models.fit(recipe.training, space, counts[kept], labels_of(table)[kept], len(CLASSES))
    if (content := models.file_of(model, space, CLASSES)) is not None:
        (run / "model.bin").write_bytes(content)
    predictions = {}
    for held in held_out_tables():
        held_matrix = features.compute(space, held, run / "features" / held.stem)
        best = cast(list[int], models.scores(model, held_matrix).argmax(1).tolist())
        empty = cast(list[bool], (np.diff(held_matrix.indptr) == 0).tolist())
        predictions[held] = ["none" if blank else CLASSES[index] for index, blank in zip(best, empty, strict=True)]
    return predictions


def texts_of(table: Path) -> list[str]:
    """Give the text of each line of ``table``."""
    with table.open(encoding="utf-8") as stream:
        return [line.rstrip("\n").split("\t", 1)[1] for line in stream]


def train_characters(recipe: Recipe, table: Path) -> dict[Path, list[str]]:
    """Train the character network on ``table``, write its ONNX file, and give its predictions on held-out tables."""
    cleaned = [characters.cleaned(text) for text in texts_of(table)]
    kept = [index for index, text in enumerate(cleaned) if text is not None]
    texts = [text for text in cleaned if text is not None]
    model = characters.fit(recipe.training, texts, labels_of(table)[kept], len(CLASSES))
    (table.parent / "model.onnx").write_bytes(characters.onnx_file(model, CLASSES))
    return {
        held: characters.predictions(model, [characters.cleaned(text) for text in texts_of(held)], CLASSES)
        for held in held_out_tables()
    }


def main() -> None:
    """Run the command of the arguments."""
    match sys.argv[1:]:
        case ["held-out"]:
            held_out(split(sources.load()))
        case ["train", *paths]:
            recipes = [load(Path(path)) for path in paths]
            splits = split(sources.load())
            tables = [training_table(recipe, splits) for recipe in recipes]
            del splits
            for recipe, table in zip(recipes, tables, strict=True):
                train(recipe, table)
                print(f"{recipe.name}: trained", flush=True)
        case _:
            raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
