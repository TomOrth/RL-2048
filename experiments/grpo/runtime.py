"""Atomic state, exclusive run locks, and shared budgets for GRPO workers."""

from __future__ import annotations

import fcntl
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any, IO


class BudgetExceeded(RuntimeError):
    """Signal a resumable stop at a work boundary rather than successful completion."""


def atomic_json(path: Path, value: Any) -> None:
    """Publish flushed JSON atomically, preserving an existing file on failure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class RunLock:
    """Hold a nonblocking OS lock whose ownership ends when the process exits."""

    def __init__(self, path: Path) -> None:
        """Choose the lock file without changing an existing run's contents."""
        self.path = path
        self.stream: IO[str] | None = None

    def __enter__(self) -> RunLock:
        """Acquire exclusive ownership, rejecting concurrent workers."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a+")
        try:
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.stream.close()
            self.stream = None
            raise RuntimeError(f"Another process owns this GRPO run: {self.path}") from None
        return self

    def __exit__(self, *args: Any) -> None:
        """Release ownership without removing the shared lock inode."""
        if self.stream is not None:
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
            self.stream.close()
            self.stream = None


def check_work_budget() -> None:
    """Check the parent runner's absolute deadline, when one was supplied."""
    value = os.environ.get("GRPO_DEADLINE_UNIX")
    if value is None:
        return
    deadline = float(value)
    if not math.isfinite(deadline):
        raise ValueError("GRPO_DEADLINE_UNIX must be finite")
    if time.time() >= deadline:
        raise BudgetExceeded("Wall-time budget exhausted; completed work is resumable")


def begin_rollout() -> None:
    """Reserve one uncached rollout attempt against the whole-run persistent cap.

    Attempts, including interrupted work, consume the cap. Cached completions do
    not. A filesystem lock serializes reservations across workers and rounds.
    """
    check_work_budget()
    ledger_name = os.environ.get("GRPO_ROLLOUT_LEDGER")
    limit_value = os.environ.get("GRPO_MAX_ROLLOUTS")
    if ledger_name is None and limit_value is None:
        return
    if ledger_name is None or limit_value is None:
        raise ValueError("GRPO_ROLLOUT_LEDGER and GRPO_MAX_ROLLOUTS must be set together")
    maximum = int(limit_value)
    if maximum < 1:
        raise ValueError("GRPO_MAX_ROLLOUTS must be positive")
    path = Path(ledger_name)
    with RunLock(path.with_suffix(".lock")):
        ledger = json.loads(path.read_text()) if path.exists() else {"started_rollouts": 0}
        count = ledger.get("started_rollouts")
        if type(count) is not int or count < 0:
            raise ValueError("Malformed rollout budget ledger")
        if count >= maximum:
            raise BudgetExceeded(f"Rollout-attempt budget exhausted ({count}/{maximum})")
        atomic_json(path, {"started_rollouts": count + 1, "last_started_at_unix": time.time()})
