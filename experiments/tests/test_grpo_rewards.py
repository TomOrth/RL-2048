"""Focused tests for GRPO reward accounting and calibration safety."""

from __future__ import annotations

import json

import pytest

from app.engine import legal_moves, slide
from experiments.grpo.rewards import (
    RewardConfig,
    RewardEvaluator,
    board_features,
    estimate_score_scale,
)
from experiments.grpo.rollout_cache import RolloutCache
from experiments.grpo.runtime import BudgetExceeded
from experiments.types import Board, Direction


class FixedPolicy:
    """Choose the first legal action, while counting continuation calls."""

    def __init__(self) -> None:
        self.calls = 0

    def choose(self, board: Board, legal: list[Direction], seed: int) -> Direction:
        self.calls += 1
        return legal[0]


class BatchFixedPolicy(FixedPolicy):
    """Deterministic policy exposing the production batched continuation shape."""

    def __init__(self, version: str = "v1") -> None:
        super().__init__()
        self.version = version
        self.batch_calls = 0

    def choose_batch(self, boards: list[Board], legal: list[list[Direction]]) -> list[Direction]:
        self.batch_calls += 1
        return [moves[0] for moves in legal]

    def metadata(self) -> dict:
        return {"model_revision": self.version, "device": "cpu", "dtype": "float32",
                "adapter_path": None, "adapter_file_sha256": {},
                "candidate_decoder": "fixed-first-v1"}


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


def test_durable_sample_cache_resumes_and_invalidates_on_model_identity(tmp_path):
    board = [[2, 2, 4, 8], [0] * 4, [0] * 4, [0] * 4]
    config = RewardConfig(rollouts=2, max_moves=1000)
    cache = tmp_path / "rollout-cache"
    first_policy = BatchFixedPolicy("revision-a")
    first = RewardEvaluator(first_policy, config, continuation_id="fixed", cache_dir=cache,
                            batch_size=2)
    original = first.evaluate_board(board)
    assert first_policy.batch_calls > 0
    expected_count = len(legal_moves(board)) * config.rollouts
    assert first.cached_rollout_count == expected_count

    resumed_policy = BatchFixedPolicy("revision-a")
    resumed = RewardEvaluator(resumed_policy, config, continuation_id="fixed", cache_dir=cache,
                              batch_size=2)
    assert resumed.evaluate_board(board) == original
    assert resumed_policy.calls == 0
    assert resumed.cached_rollout_count == expected_count

    changed_policy = BatchFixedPolicy("revision-b")
    changed = RewardEvaluator(changed_policy, config, continuation_id="fixed", cache_dir=cache,
                              batch_size=2)
    assert changed.cached_rollout_count == 0
    assert changed.evaluate_board(board) == original
    assert changed_policy.batch_calls > 0


def test_durable_cache_rejects_incomplete_model_adapter_and_decoder_identity(tmp_path):
    class IncompletePolicy(BatchFixedPolicy):
        def metadata(self) -> dict:
            return {"model_revision": "revision-a"}

    with pytest.raises(ValueError, match="continuation metadata for"):
        RewardEvaluator(IncompletePolicy(), cache_dir=tmp_path / "cache")


def test_batched_and_serial_rollouts_preserve_returns(tmp_path):
    board = [[2, 2, 4, 8], [0] * 4, [0] * 4, [0] * 4]
    config = RewardConfig(rollouts=3, max_moves=1000)
    serial = RewardEvaluator(BatchFixedPolicy(), config, continuation_id="parity", batch_size=1)
    batched_policy = BatchFixedPolicy()
    batched = RewardEvaluator(batched_policy, config, continuation_id="parity", batch_size=3)
    serial_results = serial.evaluate_board(board)
    batched_results = batched.evaluate_board(board)
    assert {d: result.q_samples for d, result in serial_results.items()} == {
        d: result.q_samples for d, result in batched_results.items()
    }
    assert batched_policy.batch_calls > 0


def test_budget_cap_starts_only_work_that_can_be_cached_and_resumes(tmp_path, monkeypatch):
    board = [[2, 2, 4, 8], [0] * 4, [0] * 4, [0] * 4]
    ledger = tmp_path / "ledger.json"
    cache = tmp_path / "cache"
    monkeypatch.setenv("GRPO_ROLLOUT_LEDGER", str(ledger))
    monkeypatch.setenv("GRPO_MAX_ROLLOUTS", "1")
    evaluator = RewardEvaluator(
        BatchFixedPolicy(), RewardConfig(rollouts=2, max_moves=1000),
        continuation_id="budget-test", cache_dir=cache, batch_size=8,
    )
    with pytest.raises(BudgetExceeded, match="budget exhausted"):
        evaluator.evaluate_board(board)
    assert json.loads(ledger.read_text())["started_rollouts"] == 1
    assert evaluator.cached_rollout_count == 1

    monkeypatch.setenv("GRPO_MAX_ROLLOUTS", "2")
    direction = legal_moves(board)[0]
    samples = evaluator._q_samples(board, direction, evaluator.rollout_seeds(board))
    assert len(samples) == 2
    assert json.loads(ledger.read_text())["started_rollouts"] == 2


def test_malformed_or_tampered_cache_samples_are_ignored_and_replaced(tmp_path):
    cache = RolloutCache(tmp_path / "cache", {"policy": "unit-test"})
    board_digest = "a" * 64
    cache.put(board_digest, "left", 17, 1, 42.0)
    path = next(cache.samples_dir.glob("*.json"))
    row = json.loads(path.read_text())
    row["return"] = 43.0
    path.write_text(json.dumps(row))

    assert cache.get(board_digest, "left", 17, 1) is None
    assert cache.count() == 0
    cache.put(board_digest, "left", 17, 1, 42.0)
    assert cache.get(board_digest, "left", 17, 1) == 42.0
    assert cache.count() == 1
