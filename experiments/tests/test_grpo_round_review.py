"""Regression coverage for resumable round evaluation boundaries."""

from __future__ import annotations

import pytest
from typing import Any

from experiments.evaluation.run import evaluate_games
from experiments.grpo import round_evaluation
from experiments.grpo.runtime import BudgetExceeded
from experiments.types import Board, Direction


class _FirstLegalBatchPolicy:
    """Choose a legal move without loading a model."""

    def choose(self, board: Board, legal: list[Direction]) -> Direction:
        return legal[0]

    def choose_batch(self, boards: list[Board], legal: list[list[Direction]]) -> list[Direction]:
        return [moves[0] for moves in legal]


def test_round_budget_policy_preserves_completed_games_before_stopping(monkeypatch):
    """The round worker cancels before a new game and keeps prior completions."""
    saved: list[Any] = []
    checks = 0

    def check_budget() -> None:
        nonlocal checks
        checks += 1
        if checks == 2:
            raise BudgetExceeded("test deadline")

    monkeypatch.setattr(round_evaluation, "check_work_budget", check_budget)

    with pytest.raises(round_evaluation._EvaluationBudgetStop, match="test deadline"):
        evaluate_games(
            round_evaluation._BudgetPolicy(_FirstLegalBatchPolicy()),
            [17, 18],
            max_moves=1,
            batch_size=1,
            on_result=saved.append,
        )

    assert len(saved) == 1
    assert saved[0]["seed"] == 17
    assert saved[0]["status"] == "capped"
    assert saved[0]["moves"] == 1
