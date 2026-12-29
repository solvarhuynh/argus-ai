"""Small helpers shared by the scripts, the data layer and training."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(path: str | Path, base: Path = REPO_ROOT) -> Path:
    """Interpret relative paths from the repository root, not from the shell's cwd."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else base / candidate


def portable_path(path: str | Path, base: Path = REPO_ROOT) -> str:
    """Path to write into committed artefacts: repository-relative when possible."""
    path = Path(path)
    return path.relative_to(base).as_posix() if path.is_relative_to(base) else path.as_posix()


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_provenance(root: Path = REPO_ROOT) -> dict[str, object]:
    """Current commit, plus whether the working tree differs from it.

    A commit hash alone is misleading when uncommitted code produced the result.
    Both values are ``None`` when git or the repository is unavailable.
    """
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()

    try:
        return {"git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_dirty": None}
