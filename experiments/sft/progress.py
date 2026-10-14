"""tqdm display for the TrainUI interface in our pinned MLX-LM trainer."""

from __future__ import annotations

import sys
from contextlib import contextmanager
from functools import partial
from collections.abc import Callable, Iterator
from types import TracebackType
from typing import Any, Literal
from unittest.mock import patch


class TqdmTrainUI:
    """Advance only when MLX has finished evaluating a training minibatch."""

    def __init__(self, total_iters: int, rank: int = 0, *, enabled: bool = True) -> None:
        """Create the training display for the primary distributed rank.

        Args:
            total_iters: Total minibatches in the training run.
            rank: Trainer rank; only rank zero writes progress.
            enabled: Whether an interactive terminal bar may be shown.
        """
        from tqdm import tqdm

        self._tqdm = tqdm
        self._rank = rank
        self._total = total_iters
        self._disabled = not enabled or rank != 0 or not sys.stderr.isatty()
        self._bar: Any = None
        self._metrics: dict[str, str] = {}

    def __enter__(self) -> TqdmTrainUI:
        """Open and return the progress UI context."""
        self._bar = self._tqdm(
            total=self._total, desc="Training", unit="batch",
            dynamic_ncols=True, disable=self._disabled,
        )

        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> Literal[False]:
        """Close the display without suppressing a training exception."""
        self._bar.close()

        return False

    def advance(self) -> None:
        """Advance by one completed training minibatch."""
        self._bar.update(1)

    def _write(self, message: str) -> None:
        """Write a plain training report for rank zero."""
        if self._rank == 0:
            self._tqdm.write(message, file=sys.stdout)

    def report_train(
        self, it: int, train_loss: float, tokens_sec: float, trained_tokens: int
    ) -> None:
        """Update the loss postfix and print the latest training report."""
        self._metrics["train"] = f"{train_loss:.4f}"
        self._bar.set_postfix(self._metrics)

        self._write(
            f"Iter {it}/{self._total}: training loss {train_loss:.4f}, "
            f"{tokens_sec:,.0f} target tokens/s, {trained_tokens:,} target tokens trained"
        )

    @contextmanager
    def val_task(self, total: int) -> Iterator[Callable[[], bool | None]]:
        """Yield an updater for the validation minibatch progress bar.

        Args:
            total: Number of validation minibatches.
        """
        with self._tqdm(
            total=total, desc="Validation", unit="batch", position=1,
            leave=False, dynamic_ncols=True, disable=self._disabled,
        ) as validation:
            yield lambda: validation.update(1)

    def report_val(self, it: int, val_loss: float, val_time: float) -> None:
        """Update validation loss display and report elapsed validation time."""
        self._metrics["val"] = f"{val_loss:.4f}"
        self._bar.set_postfix(self._metrics)

        # MLX reports validation before training iteration `it` begins.
        self._write(
            f"After {it - 1}/{self._total} training batches: "
            f"validation loss {val_loss:.4f} ({val_time:.2f}s)"
        )

    def report_save(self, checkpoint: Any) -> None:
        """Report the saved adapter checkpoint path."""
        self._write(f"Saved checkpoint: {checkpoint.name}")


@contextmanager
def training_progress(*, enabled: bool = True) -> Iterator[None]:
    """Replace only the trainer's display, restoring it even on interruption.

    MLX-LM 0.32.0 calls TrainUI.advance after each completed minibatch and
    val_task's callback after each validation batch. Reuse those hooks rather
    than estimating progress from sparse loss reports or changing its loop.
    """
    from mlx_lm.tuner import trainer

    with patch.object(trainer, "TrainUI", partial(TqdmTrainUI, enabled=enabled)):
        yield
