"""Verify reward progress preserves results and reports long or failed rollouts."""

from __future__ import annotations

import logging
import sys
import time
from types import SimpleNamespace
from typing import Any

import pytest

from app.engine import legal_moves
from experiments.grpo.collect import GreedyPolicy
from experiments.grpo.progress import RewardProgress
from experiments.grpo.rewards import RewardConfig, RewardEvaluator, RolloutProgress

BOARD = [[2, 2, 4, 8], [0] * 4, [0] * 4, [0] * 4]


def test_progress_preserves_samples_and_counts_cached_results_without_replay():
    """Observers do not change spawn streams, paired samples, or reward scaling."""
    config = RewardConfig(rollouts=3, horizon=4)
    control = RewardEvaluator(GreedyPolicy(), config, value_estimator=lambda _: 0.0)
    events: list[RolloutProgress] = []
    evaluator = RewardEvaluator(GreedyPolicy(), config, value_estimator=lambda _: 0.0,
                                progress_callback=events.append)
    original = evaluator.progress_callback
    total = len(legal_moves(BOARD)) * config.rollouts
    with RewardProgress(evaluator, "Calibration", 1, 1, len(legal_moves(BOARD)), progress=False) as view:
        actual = evaluator.evaluate_board(BOARD)
    assert actual == control.evaluate_board(BOARD)
    assert view.completed == view.total == total
    assert view.cached == 0
    assert sum(event.kind == "complete" for event in events) == total
    assert any(event.kind == "move" and event.moves == 4 for event in events)
    assert evaluator.progress_callback is original
    events.clear()
    with RewardProgress(evaluator, "Training rewards", 1, 1, len(legal_moves(BOARD)), progress=False) as view:
        cached = evaluator.evaluate_board(BOARD, scale=2.0)
    assert cached == control.evaluate_board(BOARD, scale=2.0)
    assert view.completed == view.cached == total
    assert all(event.kind == "cached" for event in events)
    assert evaluator.progress_callback is original


def test_redirected_output_reports_moves_before_a_rollout_completes(monkeypatch, caplog):
    """A long first game produces timed updates while completed count remains zero."""
    clock = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    evaluator = RewardEvaluator(GreedyPolicy(), RewardConfig(rollouts=8))
    caplog.set_level(logging.INFO, logger="experiments.grpo.progress")
    with pytest.raises(KeyboardInterrupt):
        with RewardProgress(evaluator, "Calibration", 1, 8, 3, progress=False) as view:
            clock[0] = 11.0
            view.update(RolloutProgress("move", "left", 1, 8, moves=147, score=2304))
            assert "0/24 rollout results" in caplog.text
            assert "moves=147 score=2304" in caplog.text
            assert "sample=1/8" in caplog.text
            raise KeyboardInterrupt()
    assert "stopped, 0/24" in caplog.text


@pytest.mark.parametrize("interrupted", [False, True])
def test_tqdm_closes_without_false_completion_on_cap_or_interrupt(monkeypatch, interrupted):
    """A failed or interrupted game never increments completed rollouts."""
    class FakeBar:
        def __init__(self, **kwargs: Any):
            self.total = kwargs["total"]
            self.n = 0
            self.closed = False
            self.description = kwargs["desc"]

        def update(self, amount):
            self.n += amount

        def set_postfix_str(self, value):
            pass

        def set_description_str(self, value):
            self.description = value

        def close(self):
            self.closed = True

    class InterruptPolicy(GreedyPolicy):
        def choose(self, *args):
            raise KeyboardInterrupt()

    monkeypatch.setitem(sys.modules, "tqdm", SimpleNamespace(tqdm=FakeBar))
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    events: list[RolloutProgress] = []
    evaluator = RewardEvaluator(InterruptPolicy() if interrupted else GreedyPolicy(),
                                RewardConfig(rollouts=2, max_moves=2 if interrupted else 1),
                                progress_callback=events.append)
    original = evaluator.progress_callback
    expected = KeyboardInterrupt if interrupted else RuntimeError
    with pytest.raises(expected):
        with RewardProgress(evaluator, "Calibration", 1, 8, len(legal_moves(BOARD))) as view:
            evaluator.evaluate_board(BOARD)
    assert view.bar.closed
    assert view.bar.n == view.completed == 0
    assert view.bar.total == len(legal_moves(BOARD)) * 2
    assert view.bar.description.endswith("stopped")
    assert evaluator.progress_callback is original
    assert not any(event.kind == "complete" for event in events)
