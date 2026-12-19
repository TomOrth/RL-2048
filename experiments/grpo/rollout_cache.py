"""Crash-safe per-sample cache for GRPO continuation rollouts."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any


def canonical_hash(value: Any) -> str:
    """Hash JSON-compatible data using a stable canonical encoding."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(encoded).hexdigest()


class RolloutCache:
    """Store completed returns under a namespace for one complete evaluator identity.

    Every sample is a separate atomically replaced JSON file. A process crash can
    therefore lose at most the return currently being computed. Different
    evaluator identities use different namespaces and can never see each other's
    values.
    """

    schema_version = 1

    def __init__(self, root: Path, identity: dict[str, Any]) -> None:
        self.root = root
        self.identity = identity
        # Reject NaN/Infinity and non-JSON metadata before it becomes part of
        # the namespace; these values do not have portable canonical encodings.
        json.dumps(identity, sort_keys=True, allow_nan=False)
        self.identity_hash = canonical_hash(identity)
        self.namespace = root / self.identity_hash
        self.samples_dir = self.namespace / "samples"
        self.samples_dir.mkdir(parents=True, exist_ok=True)
        identity_path = self.namespace / "identity.json"
        identity_data = {"schema_version": self.schema_version,
                         "identity_hash": self.identity_hash, "identity": identity}
        if identity_path.exists():
            current = json.loads(identity_path.read_text())
            if current != identity_data:
                raise ValueError(f"Rollout cache identity mismatch in {self.namespace}")
        else:
            self._atomic_json(identity_path, identity_data)

    def _path(self, board_hash: str, direction: str, seed: int, sample_index: int) -> Path:
        key = canonical_hash({"board_hash": board_hash, "direction": direction,
                              "seed": seed, "sample_index": sample_index})
        return self.samples_dir / f"{key}.json"

    def get(self, board_hash: str, direction: str, seed: int, sample_index: int) -> float | None:
        """Read a completed sample if its identity and key match."""
        path = self._path(board_hash, direction, seed, sample_index)
        if not path.is_file():
            return None
        try:
            row = json.loads(path.read_text())
            if (row.get("schema_version") != self.schema_version
                    or row.get("identity_hash") != self.identity_hash
                    or row.get("board_hash") != board_hash
                    or row.get("direction") != direction
                    or row.get("seed") != seed
                    or row.get("sample_index") != sample_index
                    or row.get("content_sha256") != self._sample_digest(row)
                    or isinstance(row.get("return"), bool)
                    or not isinstance(row.get("return"), (int, float))):
                return None
            value = float(row["return"])
            return value if value == value and abs(value) != float("inf") else None
        except (OSError, ValueError, TypeError, AttributeError):
            return None

    def put(self, board_hash: str, direction: str, seed: int,
            sample_index: int, value: float) -> None:
        """Atomically publish one completed return."""
        if not value == value or abs(value) == float("inf"):
            raise ValueError("Rollout cache cannot store a non-finite return")
        row = {"schema_version": self.schema_version, "identity_hash": self.identity_hash,
               "board_hash": board_hash, "direction": direction, "seed": seed,
               "sample_index": sample_index, "return": float(value)}
        row["content_sha256"] = self._sample_digest(row)
        self._atomic_json(self._path(board_hash, direction, seed, sample_index), row)

    def count(self) -> int:
        """Return the number of valid, complete cache sample files."""
        count = 0
        for path in self.samples_dir.glob("*.json"):
            try:
                row = json.loads(path.read_text())
                value = row.get("return")
                if (row.get("schema_version") == self.schema_version
                        and row.get("identity_hash") == self.identity_hash
                        and isinstance(row.get("board_hash"), str)
                        and isinstance(row.get("direction"), str)
                        and type(row.get("seed")) is int
                        and type(row.get("sample_index")) is int
                        and row.get("content_sha256") == self._sample_digest(row)
                        and not isinstance(value, bool)
                        and isinstance(value, (int, float))
                        and math.isfinite(value)):
                    count += 1
            except (OSError, ValueError, TypeError, AttributeError):
                continue
        return count

    @staticmethod
    def _sample_digest(row: dict[str, Any]) -> str:
        """Hash the complete sample payload, excluding its checksum field."""
        return canonical_hash({key: value for key, value in row.items()
                               if key != "content_sha256"})

    @staticmethod
    def _atomic_json(path: Path, value: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp",
                                                  dir=path.parent)
        try:
            with os.fdopen(descriptor, "w") as stream:
                json.dump(value, stream, sort_keys=True, separators=(",", ":"))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
