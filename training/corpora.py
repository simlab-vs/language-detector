"""Readers of the sources' files: the segments of text they hold and their language."""

import bz2
import gzip
import html
import io
import lzma
import re
import tarfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from sources import File

TAGS = {
    "dan": "da",
    "deu": "de",
    "ell": "el",
    "eng": "en",
    "spa": "es",
    "fin": "fi",
    "fra": "fr",
    "ita": "it",
    "nob": "nb",
    "nld": "nl",
    "nno": "nn",
    "pol": "pl",
    "por": "pt",
    "swe": "sv",
}
"""Tag of ``language_detector::Language`` of each of its languages' ISO 639-3 codes."""

OTHER = "other"
"""Class of every language not in ``TAGS``."""


def label(code: str) -> str:
    """Give the class of the ISO 639-3 code ``code``: its tag, else ``other``."""
    return TAGS.get(code, OTHER)


@dataclass(frozen=True)
class Segment:
    """A sentence or paragraph of one language."""

    language: str
    """ISO 639-3 code."""

    text: str
    """Text on one line: no tab, carriage return or line feed."""

    group: str
    """Identifier shared by the segments that must land in the same split, such as those of one document."""


Reader = Callable[[Path, File], Iterator[Segment]]
"""Function giving the segments of a downloaded file."""


def opened(path: Path) -> io.TextIOWrapper:
    """Open the UTF-8 text file at ``path``, decompressing it by its extension."""
    match path.suffix:
        case ".bz2":
            return bz2.open(path, "rt", encoding="utf-8")
        case ".xz":
            return lzma.open(path, "rt", encoding="utf-8")
        case ".gz":
            return gzip.open(path, "rt", encoding="utf-8")
        case _:
            return path.open(encoding="utf-8")


def one_line(text: str) -> str:
    """Give ``text`` on one line: every run of white space one space, none at either end."""
    return " ".join(text.split())


def tatoeba(path: Path, file: File) -> Iterator[Segment]:
    """Give the sentences of a tar archive of Tatoeba exports.

    The archive has a member per language, each line ``id<TAB>language<TAB>text``.
    """
    with tarfile.open(path) as archive:
        for member in archive:
            stream = archive.extractfile(member)
            if stream is None:
                continue
            for line in io.TextIOWrapper(stream, encoding="utf-8"):
                fields = line.rstrip("\n").split("\t", 2)
                if len(fields) == 3 and (text := one_line(fields[2])):
                    yield Segment(language=fields[1], text=text, group=f"tatoeba:{fields[0]}")


def conllu(path: Path, file: File) -> Iterator[Segment]:
    """Give the sentences of a CoNLL-U file of ``file.language``: its ``# text =`` lines."""
    if file.language is None:
        raise ValueError(f"{file.path}: a CoNLL-U file needs a language")
    with opened(path) as stream:
        for number, line in enumerate(stream):
            if line.startswith("# text = ") and (text := one_line(line[9:])):
                yield Segment(language=file.language, text=text, group=f"{file.path}:{number}")


ISO_639_3 = {
    "af": "afr",
    "ar": "ara",
    "ast": "ast",
    "az": "aze",
    "be": "bel",
    "bg": "bul",
    "bn": "ben",
    "br": "bre",
    "bs": "bos",
    "ca": "cat",
    "cs": "ces",
    "cy": "cym",
    "da": "dan",
    "de": "deu",
    "el": "ell",
    "en": "eng",
    "eo": "epo",
    "es": "spa",
    "et": "est",
    "eu": "eus",
    "fa": "fas",
    "fi": "fin",
    "fo": "fao",
    "fr": "fra",
    "fy": "fry",
    "ga": "gle",
    "gd": "gla",
    "gl": "glg",
    "he": "heb",
    "hi": "hin",
    "hr": "hrv",
    "hsb": "hsb",
    "dsb": "dsb",
    "hu": "hun",
    "hy": "hye",
    "id": "ind",
    "is": "isl",
    "it": "ita",
    "ja": "jpn",
    "ka": "kat",
    "kab": "kab",
    "kk": "kaz",
    "km": "khm",
    "ko": "kor",
    "ky": "kir",
    "lb": "ltz",
    "lt": "lit",
    "lv": "lav",
    "mk": "mkd",
    "ms": "msa",
    "nb": "nob",
    "nl": "nld",
    "nn": "nno",
    "no": "nob",
    "pa": "pan",
    "pl": "pol",
    "pt": "por",
    "rm": "roh",
    "ro": "ron",
    "ru": "rus",
    "se": "sme",
    "sk": "slk",
    "sl": "slv",
    "sq": "sqi",
    "sr": "srp",
    "sv": "swe",
    "sw": "swa",
    "ta": "tam",
    "th": "tha",
    "tl": "tgl",
    "tr": "tur",
    "uk": "ukr",
    "uz": "uzb",
    "vi": "vie",
    "zh": "zho",
    "cak": "cak",
    "trs": "trs",
}
"""ISO 639-3 code of each ISO 639-1 code, and of the three-letter codes locales use."""


def of_locale(locale: str) -> str:
    """Give the ISO 639-3 code of a locale such as ``nb-NO``, ``pt_BR`` or ``de``.

    An unknown language keeps its own code.
    """
    language = locale.replace("_", "-").split("-")[0].lower()
    return ISO_639_3.get(language, language)


def lines(path: Path, file: File) -> Iterator[Segment]:
    """Give a segment per non-empty line of a text file of ``file.language``."""
    if file.language is None:
        raise ValueError(f"{file.path}: a text file needs a language")
    with opened(path) as stream:
        for number, line in enumerate(stream):
            if text := one_line(line.lstrip("-–— ")):
                yield Segment(language=file.language, text=text, group=f"{file.path}:{number}")


def parquet(path: Path, file: File) -> Iterator[Segment]:
    """Give the segments of a Parquet file of ``file.language``.

    Options: ``text``, the column of the text (``text`` by default); ``group``, the column
    of the group, else the row; ``score`` and ``minimum_score``, a column and the least
    value of it a row needs; ``paragraphs``, ``yes`` iff each line of a text is a segment;
    ``rows``, the most rows read, from the first.
    """
    import pyarrow.parquet

    if file.language is None:
        raise ValueError(f"{file.path}: a Parquet file needs a language")
    text_column, group_column = file.option("text", "text") or "text", file.option("group")
    score_column, minimum = file.option("score"), float(file.option("minimum_score", "0") or "0")
    columns = [name for name in (text_column, group_column, score_column) if name is not None]
    limit = int(file.option("rows", "0") or "0")
    table = pyarrow.parquet.read_table(path, columns=columns).to_pylist()[: limit if limit > 0 else None]
    for row_number, row in enumerate(table):
        if score_column is not None and row[score_column] < minimum:
            continue
        group = f"{file.path}:{row[group_column] if group_column is not None else row_number}"
        parts = str(row[text_column]).split("\n") if file.option("paragraphs") == "yes" else [row[text_column]]
        for part in parts:
            if text := one_line(str(part)):
                yield Segment(language=file.language, text=text, group=group)


def jsonl(path: Path, file: File) -> Iterator[Segment]:
    """Give a segment per line of a JSON lines file, or per paragraph of each line's text.

    Options: ``text``, the field of the text; ``language``, the field of its ISO 639-3
    code, else every line is of ``file.language``; ``paragraphs``, ``yes`` for a segment
    per line of the text; ``rows``, the number of lines read from the start, all iff 0.
    A line's paragraphs share its group.
    """
    import json

    text_field, language_field = file.option("text", "text") or "text", file.option("language")
    limit = int(file.option("rows", "0") or "0")
    with opened(path) as stream:
        for number, line in enumerate(stream):
            if 0 < limit <= number:
                return
            record = json.loads(line)
            language = record[language_field] if language_field is not None else file.language
            text = str(record[text_field])
            parts = text.split("\n") if file.option("paragraphs") == "yes" else [text]
            for part in parts:
                if language is not None and (segment := one_line(part)):
                    yield Segment(language=language, text=segment, group=f"{file.path}:{number}")


MARKUP = re.compile(r"<[^>]*>|\{[^{}]*\}|&[a-zA-Z#0-9]+;|%(?:\d\$)?[sdS]|\$\w+|\\[nt]")
"""Tags, placeholders, entities and escapes of interface strings, which say nothing of the language."""


def interface_text(value: str) -> str:
    """Give the words of an interface string: without its markup, on one line."""
    return one_line(MARKUP.sub(" ", html.unescape(value)))


ENTRY = re.compile(r"([^=:\s]+)\s*[=:]\s*(.*)")
"""An entry of a properties file: its key and its value."""


def property_values(content: str) -> Iterator[tuple[str, str]]:
    r"""Give the key and value of each entry of a Java properties file.

    Continuation lines are joined and ``\uXXXX`` escapes decoded.
    """
    logical = re.sub(r"\\\n[ \t]*", "", content)
    for line in logical.splitlines():
        stripped = line.strip()
        if stripped and stripped[0] not in "#!" and (match := ENTRY.match(stripped)):
            key, value = str(match.group(1)), str(match.group(2))
            decoded = re.sub(r"\\u([0-9a-fA-F]{4})", lambda found: chr(int(found.group(1), 16)), value)
            yield key, decoded.replace("''", "'")


def properties(path: Path, file: File) -> Iterator[Segment]:
    """Give a segment per entry of a Java properties file of ``file.language``.

    Such as Keycloak's email messages; the entry's key is its group.
    """
    if file.language is None:
        raise ValueError(f"{file.path}: a properties file needs a language")
    for key, value in property_values(path.read_text(encoding="utf-8")):
        if text := interface_text(value):
            yield Segment(language=file.language, text=text, group=key)


FLUENT_ENTRY = re.compile(r"(-?[a-zA-Z][\w-]*)\s*=\s?(.*)")
"""The first line of a Fluent message or term: its identifier and the start of its value."""

FLUENT_ATTRIBUTE = re.compile(r"\s+\.([a-zA-Z][\w-]*)\s*=\s?(.*)")
"""An attribute line of a Fluent message: its name and its value."""

VARIANT_KEY = re.compile(r"\*?\[[^\]]*\]")
"""The key of a variant of a Fluent select expression, such as ``*[other]``."""

DTD_ENTITY = re.compile(r'<!ENTITY\s+([\w.-]+)\s+"([^"]*)"\s*>')
"""An entity of a DTD file: its name and its value."""


def fluent_values(content: str) -> Iterator[tuple[str, str]]:
    """Give the identifier and value of each message and attribute of a Fluent file, continuation lines joined."""
    key: str | None = None
    parts: list[str] = []
    for line in content.splitlines():
        if attribute := FLUENT_ATTRIBUTE.fullmatch(line):
            if key is not None:
                yield key, " ".join(parts)
            message = key.split(".")[0] if key is not None else ""
            key, parts = f"{message}.{attribute.group(1)}", [str(attribute.group(2))]
        elif line.startswith((" ", "\t")) and key is not None:
            parts.append(line.strip())
        elif entry := FLUENT_ENTRY.fullmatch(line):
            if key is not None:
                yield key, " ".join(parts)
            key, parts = str(entry.group(1)), [str(entry.group(2))]
        elif key is not None:
            yield key, " ".join(parts)
            key = None
            parts = []
    if key is not None:
        yield key, " ".join(parts)


def localised_values(name: str, content: str) -> Iterator[tuple[str, str]]:
    """Give the key and value of each string of a localisation file, by its extension."""
    if name.endswith(".ftl"):
        yield from ((key, VARIANT_KEY.sub(" ", value)) for key, value in fluent_values(content))
    elif name.endswith(".properties"):
        yield from property_values(content)
    elif name.endswith(".dtd"):
        yield from ((str(match.group(1)), str(match.group(2))) for match in DTD_ENTITY.finditer(content))


def mozilla(path: Path, file: File) -> Iterator[Segment]:
    """Give the strings of a tar archive of a Mozilla localisation repository.

    The archive has a directory per locale; a string's file and key are its group, the
    same in every locale.

    A string found in more than two languages, such as a brand name or an untranslated
    string, is left out.
    """
    found: list[Segment] = []
    with tarfile.open(path) as archive:
        for member in archive:
            parts = member.name.split("/")
            stream = archive.extractfile(member) if member.isfile() and len(parts) > 2 else None
            if stream is None or parts[1].startswith("."):
                continue
            content = stream.read().decode("utf-8", errors="replace")
            relative = "/".join(parts[2:])
            for key, value in localised_values(relative, content):
                if text := interface_text(value):
                    found.append(Segment(of_locale(parts[1]), text, f"{relative}:{key}"))
    languages: dict[str, set[str]] = {}
    for segment in found:
        languages.setdefault(segment.text, set()).add(segment.language)
    yield from (segment for segment in found if len(languages[segment.text]) <= 2)


READERS: dict[str, Reader] = {
    "tatoeba": tatoeba,
    "conllu": conllu,
    "lines": lines,
    "parquet": parquet,
    "jsonl": jsonl,
    "properties": properties,
    "mozilla": mozilla,
}
"""Readers by the name ``sources.toml`` gives them."""
