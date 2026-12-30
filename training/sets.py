"""The training, development and test texts of a recipe.

Each segment of a source goes to one split by a hash of its group, so that the same
segments are held out whatever the recipe: a tenth to test, a tenth to development, the
rest to training (all to test for a source whose role is ``evaluate``). A held-out segment
whose normalised text is also a training segment of any source is dropped.

Texts are made per source and language from shuffled segments: joined by spaces up to a
length drawn in a bucket, or a window of words of a segment longer than the bucket.
Training texts also include fragments, one to four consecutive words of a segment, and
short texts of one to three words: whole segments and cuts of longer ones.

Tables are lines ``language<TAB>text``, the language as ISO 639-3.
"""

import hashlib
import itertools
import random
import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from corpora import READERS, Segment
from sources import File, Role, Source, fetch

TEST_BUCKETS = ((12, 20), (20, 50), (50, 100), (100, 301))
"""Length buckets of held-out texts, in characters: lower bound inclusive, upper bound exclusive."""

SHORT_BUCKETS = ((3, 6), (6, 9), (9, 12))
"""Length buckets of texts shorter than ``TEST_BUCKETS``, in the same form."""

MOST_SHORT_WORDS = 3
"""Most words of a short text."""

SHORTEST = 12
"""Fewest characters, white space left out, of a fragment."""


ADDRESS = re.compile(r"://|@|^www\.", re.IGNORECASE)
"""Found in the words that are URLs, host names or email addresses."""

CODE = re.compile(r"(?=.*[0-9])(?=.*[a-zA-Z])[\x00-\x7f]+")
"""Words of ASCII characters with a letter and a digit."""


def read_words(text: str) -> list[str]:
    """Give the words of ``text`` that the crate's ``cleaned`` keeps, in its order."""
    return [word for word in text.split() if not (ADDRESS.search(word) or CODE.fullmatch(word))]


@dataclass(frozen=True)
class Split:
    """The segments of a source, grouped by language, of each split."""

    train: dict[str, list[str]]
    dev: dict[str, list[str]]
    test: dict[str, list[str]]


def stable_hash(*parts: str) -> int:
    """Give a 64-bit hash of ``parts`` that does not depend on the process."""
    digest = hashlib.blake2b("\x1f".join(parts).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def normalised(text: str) -> str:
    """Give the letters and digits of ``text`` in lower case, for spotting duplicates."""
    return "".join(character for character in text.casefold() if character.isalnum())


def split_of(source: Source, file: File, segment: Segment) -> str:
    """Give the split of ``segment`` of ``file``: ``train``, ``dev`` or ``test``."""
    if source.role is Role.EVALUATE:
        return "test"
    if file.split is not None:
        return file.split
    tenth = stable_hash(source.name, segment.group) % 10
    return {0: "test", 1: "dev"}.get(tenth, "train")


def segments(source: Source) -> Iterator[tuple[File, Segment]]:
    """Give the segments of every file of ``source`` with their file, downloading the missing files."""
    reader = READERS[source.reader]
    for file in source.files:
        for segment in reader(fetch(file), file):
            yield file, segment


def split(sources: Iterable[Source]) -> dict[str, Split]:
    """Give the splits of every source by name, held-out duplicates of training segments dropped."""
    found: dict[str, Split] = {}
    seen: set[str] = set()
    for source in sources:
        parts = Split(train=defaultdict(list), dev=defaultdict(list), test=defaultdict(list))
        for file, segment in segments(source):
            getattr(parts, split_of(source, file, segment))[segment.language].append(segment.text)
        for texts in parts.train.values():
            seen.update(normalised(text) for text in texts)
        found[source.name] = parts
    for parts in found.values():
        for held_out in (parts.dev, parts.test):
            for language, texts in held_out.items():
                held_out[language] = [text for text in texts if normalised(text) not in seen]
    return found


def window(words: list[str], target: int, high: int, generator: random.Random) -> str:
    """Give consecutive words of ``words`` from a random start, joined by spaces.

    The text stops at ``target`` characters, shorter than ``high`` unless the first word
    alone is not.
    """
    start = generator.randrange(len(words))
    text = words[start]
    for word in words[start + 1 :]:
        if len(text) >= target or len(text) + 1 + len(word) >= high:
            break
        text = f"{text} {word}"
    return text


def compose(pool: list[str], bucket: tuple[int, int], count: int, generator: random.Random) -> list[str]:
    """Give up to ``count`` texts of a length in ``bucket``, consuming segments of ``pool`` from its end.

    A text is segments joined by spaces up to a length drawn in the bucket, or a window of
    words of a segment as long as the bucket's upper bound or longer.
    """
    low, high = bucket
    made: list[str] = []
    while len(made) < count and pool:
        target = generator.randrange(low, high)
        segment = pool.pop()
        if len(segment) >= high:
            text = window(segment.split(" "), target, high, generator)
        else:
            text = segment
            while pool and len(text) < target and len(text) + 1 + len(pool[-1]) < high:
                text = f"{text} {pool.pop()}"
        if low <= len(text) < high:
            made.append(text)
    return made


def fragments(pool: list[str], count: int, generator: random.Random) -> list[str]:
    """Give up to ``count`` fragments of segments of ``pool``, consuming them from its end.

    A fragment is one to four consecutive words with at least ``SHORTEST`` characters that
    are not white space.
    """
    made: list[str] = []
    while len(made) < count and pool:
        words = pool.pop().split(" ")
        span = generator.randint(1, min(4, len(words)))
        start = generator.randrange(len(words) - span + 1)
        fragment = " ".join(words[start : start + span])
        if sum(not character.isspace() for character in fragment) >= SHORTEST:
            made.append(fragment)
    return made


def has_letters(text: str) -> bool:
    """Give True iff ``text`` has a letter."""
    return any(character.isalpha() for character in text)


def whole_short(pool: list[str], count: int) -> list[str]:
    """Give the first ``count`` distinct segments of ``pool`` with letters and at most ``MOST_SHORT_WORDS`` words."""
    found = (text for text in pool if len(text.split(" ")) <= MOST_SHORT_WORDS and has_letters(text))
    return list(itertools.islice(dict.fromkeys(found), count))


@dataclass(frozen=True)
class Cut:
    """Consecutive words of a segment."""

    segment: str
    text: str


def cuts(pool: list[str], count: int, generator: random.Random) -> list[Cut]:
    """Give up to ``count`` cuts with letters, each of one to ``MOST_SHORT_WORDS`` words of a longer segment.

    A segment of ``pool`` gives at most one, in the order of ``pool``.
    """
    made: list[Cut] = []
    for segment in pool:
        words = segment.split(" ")
        if len(made) == count:
            break
        if len(words) > MOST_SHORT_WORDS:
            span = generator.randint(1, MOST_SHORT_WORDS)
            start = generator.randrange(len(words) - span + 1)
            text = " ".join(words[start : start + span])
            if has_letters(text):
                made.append(Cut(segment, text))
    return made


def without_accents(text: str) -> str:
    """Give ``text`` without its combining marks: ``é`` becomes ``e``, ``ά`` becomes ``α``."""
    decomposed = unicodedata.normalize("NFD", text)
    kept = "".join(character for character in decomposed if not unicodedata.combining(character))
    return unicodedata.normalize("NFC", kept)


def shuffled(texts: list[str], generator: random.Random) -> list[str]:
    """Give a shuffled copy of ``texts``."""
    copy = list(texts)
    generator.shuffle(copy)
    return copy


def write(path: Path, rows: Iterable[tuple[str, str]]) -> int:
    """Write the ``(language, text)`` rows to the table at ``path`` and give their number."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as stream:
        for language, text in rows:
            stream.write(f"{language}\t{text}\n")
            count += 1
    return count
