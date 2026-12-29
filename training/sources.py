"""The pinned files the training and the evaluation read, and their download.

``sources.toml`` lists each source with its licence, role and files; each file has a URL
and a SHA-256. ``uv run python sources.py`` downloads the missing files into ``data/`` and
checks every file's hash, so that every later step reads the same bytes.
"""

import hashlib
import os
import subprocess
import sys
import tomllib
import urllib.request
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

HERE = Path(__file__).resolve().parent
"""Directory of the training project."""

SOURCES = HERE / "sources.toml"
"""List of the sources."""

DATA = HERE / "data"
"""Directory of the downloaded files, not committed."""


class Role(StrEnum):
    """What a source is used for."""

    TRAIN = "train"
    """Split into training, development and test texts."""

    EVALUATE = "evaluate"
    """Test texts only: its licence or its domain keeps it out of training."""


@dataclass(frozen=True)
class File:
    """A pinned file of a source."""

    path: str
    """Path under ``data/``."""

    url: str
    sha256: str
    """Hexadecimal SHA-256 of the file's bytes."""

    language: str | None
    """ISO 639-3 code of every text of the file, ``None`` iff the file says per text."""

    split: str | None
    """Split of every segment of the file (``train``, ``dev`` or ``test``), ``None`` iff
    each segment's group decides."""

    options: tuple[tuple[str, str], ...]
    """Options of the reader, such as the field holding the text."""

    def option(self, name: str, default: str | None = None) -> str | None:
        """Give the option ``name``, ``default`` iff the file has none."""
        return dict(self.options).get(name, default)


@dataclass(frozen=True)
class Source:
    """A corpus: its licence, its role and its files."""

    name: str
    description: str
    licence: str
    licence_url: str
    role: Role
    reader: str
    """Name of the reader of ``corpora.READERS`` that reads its files."""

    files: tuple[File, ...]


def load(path: Path = SOURCES) -> list[Source]:
    """Read the sources of ``path``, in its order."""
    with path.open("rb") as stream:
        document = tomllib.load(stream)
    return [
        Source(
            name=entry["name"],
            description=entry["description"],
            licence=entry["licence"],
            licence_url=entry["licence_url"],
            role=Role(entry["role"]),
            reader=entry["reader"],
            files=tuple(
                File(
                    path=file["path"],
                    url=file["url"],
                    sha256=file["sha256"],
                    language=file.get("language"),
                    split=file.get("split"),
                    options=tuple(sorted(file.get("options", {}).items())),
                )
                for file in entry["file"]
            ),
        )
        for entry in document["source"]
    ]


def digest(path: Path) -> str:
    """Give the hexadecimal SHA-256 of the file at ``path``."""
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            hasher.update(chunk)
    return hasher.hexdigest()


class HashMismatchError(Exception):
    """A file's bytes are not those its source pins."""


GITHUB_API = "https://api.github.com/"
"""Start of the URLs of the repository's release assets."""


def github_token() -> str | None:
    """Give the token of ``GITHUB_TOKEN``, else of ``gh auth token``, ``None`` iff neither gives one."""
    if token := os.environ.get("GITHUB_TOKEN", ""):
        return token
    try:
        found = subprocess.run(["gh", "auth", "token"], check=False, capture_output=True, text=True)
    except FileNotFoundError:
        return None
    return found.stdout.strip() or None


def headers(url: str, token: str | None) -> dict[str, str]:
    """Give the headers of a download of ``url``.

    A release asset is asked for as bytes, with ``token`` iff it is given.
    """
    if not url.startswith(GITHUB_API):
        return {"User-Agent": "language-detector"}
    found = {"User-Agent": "language-detector", "Accept": "application/octet-stream"}
    return found if token is None else {**found, "Authorization": f"Bearer {token}"}


def fetch(file: File, data: Path = DATA) -> Path:
    """Download ``file`` into ``data`` unless it is there, and give its path.

    Raises
    ------
    HashMismatchError
        Iff the file's SHA-256 is not the pinned one; a downloaded file is then removed.
    """
    target = data / file.path
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        token = github_token() if file.url.startswith(GITHUB_API) else None
        request = urllib.request.Request(file.url, headers=headers(file.url, token))
        with urllib.request.urlopen(request) as response, partial.open("wb") as stream:
            while chunk := response.read(1 << 20):
                stream.write(chunk)
        partial.rename(target)
    found = digest(target)
    if found != file.sha256:
        target.unlink()
        raise HashMismatchError(f"{file.path}: SHA-256 {found}, pinned {file.sha256}")
    return target


def main() -> None:
    """Download every missing file and check every file's hash."""
    failures = 0
    for source in load():
        for file in source.files:
            try:
                fetch(file)
            except HashMismatchError as error:
                failures += 1
                print(error, file=sys.stderr)
        print(f"{source.name}: {len(source.files)} files")
    if failures:
        raise SystemExit(f"{failures} files do not match their hashes")


if __name__ == "__main__":
    main()
