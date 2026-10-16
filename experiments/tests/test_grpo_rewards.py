"""Focused tests for GRPO reward accounting and calibration safety."""

from __future__ import annotations

import pytest

from app.engine import legal_moves, slide
from experiments.grpo.rewards import (
    RewardConfig,
    RewardEvaluator,
    board_features,
    estimate_score_scale,
)
from experiments.types import Board, Direction


class FixedPolicy:
    """Choose the first legal action, while counting continuation calls."""

    def __init__(self) -> None:
        self.calls = 0

    def choose(self, board: Board, legal: list[Direction], seed: int) -> Direction:
        self.calls += 1
        return legal[0]


def test_corner_feature_accepts_any_tied_maximum_and_empty_board_is_safe():
    board = [[8, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 8]]
    features = board_features(board)
    assert features["corner"] == 1
    assert 0 <= features["snake"] <= 1
    assert features["emptiness"] == 14 / 16
    assert board_features([[0] * 4 for _ in range(4)]) == {
        "corner": 0.0, "snake": 0.0, "emptiness": 1.0,
    }


def test_first_merge_is_included_and_horizon_requires_value_estimator():
    board = [[2, 2, 4, 8], [0] * 4, [0] * 4, [0] * 4]
    _, first_delta, _ = slide(board, "left")
    policy = FixedPolicy()
    with pytest.raises(ValueError, match="requires a value estimator"):
        RewardEvaluator(policy, RewardConfig(horizon=1))

    evaluator = RewardEvaluator(
        policy,
        RewardConfig(rollouts=3, horizon=1, corner_weight=0, max_moves=10),
        value_estimator=lambda state: 0.0,
    )
    result = evaluator.evaluate_board(board)["left"]
    assert result.q_samples == (first_delta,) * 3
    assert result.q_mean >= first_delta


def test_max_moves_safety_cap_fails_instead_of_zero_tail():
    board = [[2, 2, 4, 8], [0] * 4, [0] * 4, [0] * 4]
    evaluator = RewardEvaluator(FixedPolicy(), RewardConfig(rollouts=2, max_moves=1))
    with pytest.raises(RuntimeError, match="before game over"):
        evaluator.evaluate_board(board)


def test_rollout_seed_set_is_board_stable_and_shared_between_directions():
    board = [[2, 2, 4, 8], [0] * 4, [0] * 4, [0] * 4]
    evaluator = RewardEvaluator(FixedPolicy(), RewardConfig(rollouts=4, max_moves=4))
    seeds_seen: list[int] = []

    def capture_seed(board: Board, direction: Direction, seed: int, *, rollout_index: int = 1) -> float:
        seeds_seen.append(seed)
        return float(slide(board, direction)[1])

    evaluator._rollout = capture_seed  # type: ignore[method-assign]
    legal = legal_moves(board)
    evaluator.evaluate_board(board)
    shared = evaluator.rollout_seeds(board)
    assert len(legal) >= 2
    assert seeds_seen == list(shared) * len(legal)
    assert evaluator.rollout_seeds(board) == shared


def test_duplicate_board_action_q_is_cached_and_unreliable_scale_is_refused():
    board = [[2, 2, 4, 8], [0] * 4, [0] * 4, [0] * 4]
    policy = FixedPolicy()
    evaluator = RewardEvaluator(
        policy,
        RewardConfig(rollouts=3, horizon=1, corner_weight=0),
        value_estimator=lambda _: 0.0,
    )
    evaluator.evaluate_board(board)
    calls = policy.calls
    evaluator.evaluate_board(board)
    assert policy.calls == calls
    with pytest.raises(ValueError, match="reliable positive Q gaps"):
        estimate_score_scale([{}], min_reliable_gaps=1)
