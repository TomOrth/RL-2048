"""Explicit access to the shared game engine from experiment entry points."""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

from experiments.types import GitState

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))


def configure_logging() -> None:
    """Send CLI diagnostics to stderr without changing report output on stdout."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)


def stable_seed(*parts: object) -> int:
    """Return a stable integer seed derived from JSON-encoded values.

    Args:
        *parts: Values whose ordered representation identifies the seed.

    Returns:
        The first eight SHA-256 digest bytes interpreted as an integer.
    """
    value = json.dumps(parts, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "big")


def file_hash(path: Path) -> str:
    """Compute a SHA-256 digest without loading the file into memory.

    Args:
        path: File to hash.

    Returns:
        Lowercase hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def git_state() -> GitState:
    """Capture the repository commit and whether the worktree has changes.

    Returns:
        Commit hash and dirty flag for run provenance.
    """
    return {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
    }


def write_json(path: Path, value: Any) -> None:
    """Write stable, indented JSON, creating parent directories as needed.

    Args:
        path: Destination file.
        value: JSON-serializable payload from a file or third-party boundary.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
