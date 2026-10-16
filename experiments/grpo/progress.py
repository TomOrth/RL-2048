"""Terminal and redirected-output progress for frozen reward preparation."""

from __future__ import annotations

import logging
import sys
import time
from types import TracebackType
from typing import Any

from experiments.grpo.rewards import RewardEvaluator, RolloutProgress

logger = logging.getLogger(__name__)


class RewardProgress:
    """Observe one board's rollouts, restoring the evaluator on every exit."""

    def __init__(
        self, evaluator: RewardEvaluator, phase: str, index: int, boards: int,
        actions: int, *, progress: bool = True,
    ) -> None:
        """Configure a board progress bar and ten-second plain-text heartbeats.

        Args:
            evaluator: Frozen evaluator whose optional observer is chained.
            phase: Calibration or training-reward phase label.
            index: One-based board number within the phase.
            boards: Number of boards in this phase.
            actions: Number of legal first actions for this board.
            progress: Enable tqdm on an interactive stderr; logs remain enabled.
        """
        self.evaluator = evaluator
        self.label = f"{phase} board {index}/{boards}"
        short_phase = "Rewards" if phase == "Training rewards" else phase
        self.description = f"{short_phase} {index}/{boards}"
        self.total = actions * evaluator.config.rollouts
        self.completed = 0
        self.cached = 0
        self.moves = 0
        self.score = 0.0
        self.progress = progress
        self.previous = evaluator.progress_callback
        self.started = 0.0
        self.last_report = 0.0
        self.bar: Any = None

    def __enter__(self) -> RewardProgress:
        """Attach the observer and start the optional interactive display."""
        self.started = self.last_report = time.monotonic()
        if self.progress and sys.stderr.isatty():
            try:
                from tqdm import tqdm
            except ImportError:
                pass
            else:
                self.bar = tqdm(
                    total=self.total, desc=self.description, unit="rollout", dynamic_ncols=True,
                    bar_format="{desc} |{bar:6}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}] {postfix}",
                )
        if self.bar is None:
            logger.info("%s: starting %d rollout results (%d per legal action)",
                        self.label, self.total, self.evaluator.config.rollouts)
        self.evaluator.progress_callback = self.update
        return self

    def update(self, event: RolloutProgress) -> None:
        """Show live moves and count successful or cached rollout results."""
        if self.previous is not None:
            self.previous(event)
        if event.moves is not None:
            self.moves = event.moves
        if event.score is not None:
            self.score = event.score
        increment = event.rollouts if event.kind == "cached" else int(event.kind == "complete")
        self.completed += increment
        if event.kind == "cached":
            self.cached += increment
        now = time.monotonic()
        # Refresh the live game even before a long rollout completes. Avoid a
        # terminal write for every model call, and never use the safety cap as %.
        if self.bar is not None:
            self.bar.update(increment)
            if now - self.last_report >= 1 or event.kind != "move":
                self.bar.set_postfix_str(self._detail(event, compact=True))
                self.last_report = now
        elif now - self.last_report >= 10:
            logger.info("%s: %d/%d rollout results; %s; elapsed %.1f min",
                        self.label, self.completed, self.total, self._detail(event),
                        (now - self.started) / 60)
            self.last_report = now

    def _detail(self, event: RolloutProgress, *, compact: bool = False) -> str:
        """Describe the current fixed action, continuation, and observed game."""
        if event.kind == "cached":
            return f"action={event.direction} cached={self.cached}"
        if compact:
            return (f"{event.direction} {event.rollout}/{event.rollouts} "
                    f"m={self.moves} s={self.score:g} c={self.cached}")
        return (f"action={event.direction} sample={event.rollout}/{event.rollouts} "
                f"moves={self.moves} score={self.score:g} cached={self.cached}")

    def __exit__(
        self, exc_type: type[BaseException] | None, exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close on success, failure, or interruption without claiming false completion."""
        self.evaluator.progress_callback = self.previous
        status = "finished" if exc_type is None else "stopped"
        if self.bar is not None:
            if exc_type is not None:
                self.bar.set_description_str(f"{self.label} stopped")
            self.bar.close()
        else:
            logger.info("%s: %s, %d/%d rollout results (%d cached); elapsed %.1f min",
                        self.label, status, self.completed, self.total, self.cached,
                        (time.monotonic() - self.started) / 60)
