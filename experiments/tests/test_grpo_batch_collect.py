"""Check scheduler batching, per-game RNG parity, failures, and session cleanup."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from experiments.grpo.collect import GreedyPolicy, _play_game, collect
from experiments.openenv.game import Game2048
from experiments.types import Board, Direction


class BatchGreedy(GreedyPolicy):
    """Deterministic policy recording the number of states per batch request."""

    def __init__(self) -> None:
        self.batches: list[int] = []

    def choose_batch(self, boards: list[Board], legal: list[list[Direction]]) -> list[Direction]:
        self.batches.append(len(boards))
        return [self.choose(board, moves) for board, moves in zip(boards, legal, strict=True)]


def test_batched_collection_matches_serial_reference_with_exploration_and_refill(tmp_path: Path) -> None:
    """Batch boundaries never change decisions, spawn streams, selection, or file order."""
    manifests = []
    outputs = []
    policies = []
    for size in (1, 3):
        policy = BatchGreedy()
        output = tmp_path / str(size)
        manifests.append(collect(
            output, games=7, boards_per_game=4, max_moves=1000, seed=321,
            policy_name="greedy", batch_size=size, exploration_game_fraction=0.5,
            exploration_epsilon=0.25, environment_factory=lambda cap: Game2048(max_moves=cap),
            policy_factory=lambda *_: policy,
        ))
        outputs.append(output)
        policies.append(policy)
    assert (outputs[0] / "train.records.jsonl").read_bytes() == (outputs[1] / "train.records.jsonl").read_bytes()
    assert policies[0].batches == []
    assert max(policies[1].batches) == 3
    assert 1 in policies[1].batches  # Pool drains after replacing completed games.
    inference = manifests[1]["collection"]["inference"]
    assert inference["max_policy_batch"] == 3
    assert inference["policy_calls"] < manifests[0]["collection"]["inference"]["policy_calls"]
    reference_rows = []
    exploratory = set(manifests[0]["collection"]["behavior"]["exploratory_game_seeds"])
    for index, seed in enumerate(manifests[0]["seeds"]):
        records, episode = _play_game(
            Game2048(max_moves=1000), GreedyPolicy(), seed, index, 1000, 4, 321,
            0.25 if seed in exploratory else 0.0,
            "exploratory" if seed in exploratory else "base",
        )
        reference_rows.extend(records)
        for manifest in manifests:
            actual = manifest["collection"]["episode_outcomes"][index]
            assert {k: v for k, v in actual.items() if k != "elapsed_seconds"} == {
                k: v for k, v in episode.items() if k != "elapsed_seconds"
            }
    actual_rows = [json.loads(line) for line in (outputs[1] / "train.records.jsonl").read_text().splitlines()]
    assert actual_rows == reference_rows


def test_all_random_episodes_skip_model_requests(tmp_path: Path) -> None:
    """Fully exploratory games can finish between yields without invoking the model."""
    class NeverCalled(BatchGreedy):
        def choose_batch(self, boards: Any, legal: Any) -> Any:
            raise AssertionError("No model calls expected")

    manifest = collect(
        tmp_path / "random", games=4, max_moves=12, policy_name="greedy", batch_size=3,
        exploration_game_fraction=1.0, exploration_epsilon=1.0,
        environment_factory=lambda cap: Game2048(max_moves=cap), policy_factory=lambda *_: NeverCalled(),
    )
    assert manifest["collection"]["inference"]["policy_calls"] == 0
    assert manifest["collection"]["games_failed"] == 0
    assert sum(item["random_legal_actions"] for item in manifest["collection"]["episode_outcomes"]) == 48


@pytest.mark.parametrize("interrupt", [False, True])
def test_failed_batch_or_interruption_closes_every_session(tmp_path: Path, interrupt: bool) -> None:
    """Keep batch failures visible and release remote-compatible session resources."""
    closed: list[int] = []
    created: list[Game2048] = []

    class CloseableGame(Game2048):
        def close(self) -> None:
            closed.append(id(self))

    def factory(cap: int) -> Game2048:
        game = CloseableGame(max_moves=cap)
        created.append(game)
        return game

    class BadBatch(BatchGreedy):
        def choose_batch(self, boards: Any, legal: Any) -> Any:
            if interrupt:
                raise KeyboardInterrupt()
            return []

    kwargs: dict[str, Any] = dict(games=5, max_moves=12, policy_name="greedy", batch_size=3,
                  exploration_game_fraction=0.0, environment_factory=factory,
                  policy_factory=lambda *_: BadBatch())
    if interrupt:
        with pytest.raises(KeyboardInterrupt):
            collect(tmp_path / "interrupted", **kwargs)
    else:
        manifest = collect(tmp_path / "bad", **kwargs)
        assert manifest["collection"]["games_failed"] == 5
        assert manifest["outputs"]["train"]["rows"] == 0
        assert all("exactly one action" in item["error"] for item in manifest["collection"]["episode_outcomes"])
    assert len(closed) == len(created)
    assert len(set(closed)) == len(closed)


def test_one_illegal_action_does_not_fail_other_games(tmp_path: Path) -> None:
    """Associate each result with its own game and retain successful siblings."""
    class OneBadChoice(BatchGreedy):
        def choose_batch(self, boards: Any, legal: Any) -> Any:
            result: Any = super().choose_batch(boards, legal)
            if len(self.batches) == 1:
                result[0] = "illegal"
            return result

    manifest = collect(
        tmp_path / "one-bad", games=5, max_moves=12, policy_name="greedy", batch_size=3,
        exploration_game_fraction=0.0, environment_factory=lambda cap: Game2048(max_moves=cap),
        policy_factory=lambda *_: OneBadChoice(),
    )
    assert manifest["collection"]["games_failed"] == 1
    assert manifest["collection"]["games_capped"] == 4
    assert [item["game_id"] for item in manifest["collection"]["episode_outcomes"]] == list(range(5))
    assert manifest["collection"]["episode_outcomes"][0]["status"] == "failed"


@pytest.mark.parametrize("size", [0, -1, True])
def test_invalid_batch_size_is_rejected_before_model_load(tmp_path: Path, size: int) -> None:
    with pytest.raises(ValueError, match="batch_size"):
        collect(tmp_path / "invalid", batch_size=size)


def test_shared_environment_is_rejected_and_active_session_closed(tmp_path: Path) -> None:
    """A factory cannot reset a session already owned by another active game."""
    closed = []

    class CloseableGame(Game2048):
        def close(self) -> None:
            closed.append(id(self))

    environment = CloseableGame(max_moves=12)
    with pytest.raises(ValueError, match="independent environment"):
        collect(
            tmp_path / "shared", games=3, batch_size=3, max_moves=12,
            exploration_game_fraction=0, environment_factory=lambda _: environment,
            policy_factory=lambda *_: BatchGreedy(),
        )
    assert closed == [id(environment)]
