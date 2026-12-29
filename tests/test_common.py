"""Path and provenance helpers."""

from __future__ import annotations

import hashlib

from indvis.common import git_provenance, portable_path, sha256_file


def test_portable_path_is_relative_inside_the_repository(tmp_path):
    assert portable_path(tmp_path / "data" / "splits", tmp_path) == "data/splits"


def test_portable_path_keeps_outside_paths_absolute(tmp_path):
    outside = tmp_path / "volume"
    assert portable_path(outside, tmp_path / "repo") == outside.as_posix()


def test_sha256_file(tmp_path):
    path = tmp_path / "x.bin"
    path.write_bytes(b"abc")
    assert sha256_file(path) == hashlib.sha256(b"abc").hexdigest()


def test_git_provenance_is_empty_outside_a_repository(tmp_path):
    assert git_provenance(tmp_path) == {"git_commit": None, "git_dirty": None}
