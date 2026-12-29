import hashlib

import pytest

from sources import GITHUB_API, File, HashMismatchError, fetch, headers


def test_fetch_checks_the_hash_and_removes_a_wrong_file(tmp_path):
    origin = tmp_path / "origin.txt"
    origin.write_bytes(b"pinned bytes")
    good = hashlib.sha256(b"pinned bytes").hexdigest()
    data = tmp_path / "data"
    path = fetch(File("a/origin.txt", origin.as_uri(), good, None, None, ()), data)
    assert path.read_bytes() == b"pinned bytes"
    with pytest.raises(HashMismatchError):
        fetch(File("b/origin.txt", origin.as_uri(), "0" * 64, None, None, ()), data)
    assert not (data / "b/origin.txt").exists()


def test_release_assets_are_asked_for_as_bytes_with_the_token_iff_there_is_one():
    asset = f"{GITHUB_API}repos/owner/name/releases/assets/1"
    assert headers(asset, None) == {"User-Agent": "language-detector", "Accept": "application/octet-stream"}
    assert headers(asset, "secret")["Authorization"] == "Bearer secret"
    assert headers("https://example.com/file", "secret") == {"User-Agent": "language-detector"}
