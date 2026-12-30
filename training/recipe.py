"""A recipe: everything that defines a model, in a TOML file of ``recipes/``."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

from corpora import TAGS
from features import Space
from models import Training

CLASSES = [*sorted(TAGS.values()), "other"]
"""Class tags of every model, in the order of its scores."""

TRAIN_BUCKETS = ((12, 30), (30, 60), (60, 150), (150, 400))
"""Length buckets of training texts, in characters."""


@dataclass(frozen=True)
class Data:
    """The training texts a recipe takes from a source."""

    source: str
    texts: int
    """Texts per bucket of ``TRAIN_BUCKETS`` and language of ``TAGS``, and as many fragments iff ``fragments``."""

    other_texts: int
    """Texts per bucket of each other language, and as many fragments iff ``fragments``."""

    fragments: bool
    short_texts: int
    """Whole segments of at most ``sets.MOST_SHORT_WORDS`` words per language of ``TAGS``, and as many cuts."""

    other_short_texts: int
    """Whole short segments of each other language, and as many cuts."""

    leave_out: tuple[str, ...]
    """ISO 639-3 codes of the languages kept out of training."""


@dataclass(frozen=True)
class Augment:
    """Shares of training texts changed to look like some emails' text."""

    upper: float
    """Share put in upper case."""

    without_accents: float
    """Share stripped of combining marks."""

    short_without_accents: float
    """Share of the short texts with combining marks that are added again without them."""


@dataclass(frozen=True)
class Recipe:
    """Everything that defines a model."""

    name: str
    description: str
    seed: int
    space: Space
    training: Training
    data: tuple[Data, ...]
    augment: Augment
    drop_english: bool
    """True iff training texts not labelled English that langid reads as English are dropped."""


def load(path: Path) -> Recipe:
    """Read the recipe at ``path``; its name is the file stem."""
    with path.open("rb") as stream:
        document = tomllib.load(stream)
    seed = document["seed"]
    augment = document.get("augment", {})
    return Recipe(
        name=path.stem,
        description=document["description"],
        seed=seed,
        space=Space(**document["features"]),
        training=Training(seed=seed, **document["training"]),
        data=tuple(
            Data(
                source=entry["source"],
                texts=entry["texts"],
                other_texts=entry["other_texts"],
                fragments=entry.get("fragments", True),
                short_texts=entry.get("short_texts", 0),
                other_short_texts=entry.get("other_short_texts", 0),
                leave_out=tuple(entry.get("leave_out", ())),
            )
            for entry in document["data"]
        ),
        augment=Augment(
            upper=augment.get("upper", 0.0),
            without_accents=augment.get("without_accents", 0.0),
            short_without_accents=augment.get("short_without_accents", 0.0),
        ),
        drop_english=document.get("drop_english", False),
    )
