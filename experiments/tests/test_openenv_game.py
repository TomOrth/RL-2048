"""SDK-free tests for deterministic OpenEnv 2048 game semantics."""

from __future__ import annotations

import json

import pytest

from app.engine import legal_moves, slide
from app.prompts import SYSTEM_PROMPT, messages
from experiments.openenv.game import Game2048
from experiments.types import Board, Direction


def _play_first_legal(game: Game2048) -> dict:
    observation = game.observation()
    return game.step(observation["legal_moves"][0])


def test_seeded_reset_and_shared_prompt_are_deterministic():
    first = Game2048().reset(seed=1234)
    second = Game2048().reset(seed=1234)
    assert first["board"] == second["board"]
    assert first["messages"] == second["messages"]
    assert first["messages"][0]["content"] == SYSTEM_PROMPT
    assert first["messages"] == messages(first["board"], first["legal_moves"])
    assert first["status"] == "ongoing"
    assert first["done"] is False


def test_snapshot_json_roundtrip_resumes_exact_spawn_rng_and_counters():
    original = Game2048()
    original.reset(seed=731)
    for _ in range(12):
        _play_first_legal(original)
    snapshot = json.loads(json.dumps(original.snapshot()))
    restored = Game2048()
    observation = restored.reset(snapshot=snapshot)
    assert observation["board"] == original.observation()["board"]
    assert observation["score"] == original.observation()["score"]
    assert observation["moves"] == original.observation()["moves"]

    for _ in range(10):
        assert _play_first_legal(original) == _play_first_legal(restored)


def test_pre_spawn_board_score_and_spawn_are_reported_separately():
    board: Board = [[2, 2, 0, 0], [0] * 4, [0] * 4, [0] * 4]
    game = Game2048()
    game.reset(seed=55, board=board)
    expected_pre_spawn, expected_score, _ = slide(board, "left")
    observation = game.step({"direction": "left"})
    assert observation["pre_spawn_board"] == expected_pre_spawn
    assert observation["score_delta"] == expected_score == 4
    assert observation["score"] == 4
    assert observation["spawned_tile"] is not None
    assert observation["board"] != observation["pre_spawn_board"]
    assert observation["moves"] == 1


def test_invalid_json_and_noop_actions_leave_board_counters_and_rng_untouched():
    board: Board = [[2, 0, 0, 0], [0] * 4, [0] * 4, [0] * 4]
    game = Game2048()
    game.reset(seed=91, board=board)
    before = game.snapshot()
    with pytest.raises(ValueError, match="exactly one field"):
        game.step({"direction": "right", "code": "print('bad')"})
    with pytest.raises(ValueError, match="Illegal or no-op"):
        game.step("up")
    assert game.snapshot() == before


def test_continue_after_2048_and_cap_is_truncation_not_termination():
    board: Board = [[2048, 2, 0, 0], [0] * 4, [0] * 4, [0] * 4]
    game = Game2048(max_moves=4)
    start = game.reset(seed=13, board=board)
    assert start["max_tile"] == 2048
    assert start["status"] == "ongoing"
    observation = game.step("right")
    assert observation["moves"] == 1
    assert observation["status"] == "ongoing"
    assert observation["terminated"] is False

    capped = Game2048(max_moves=1)
    capped.reset(seed=22, board=[[2, 0, 0, 0], [0] * 4, [0] * 4, [0] * 4])
    final = capped.step("right")
    assert final["status"] == "capped"
    assert final["done"] is True
    assert final["terminated"] is False
    assert final["truncated"] is True
    with pytest.raises(RuntimeError, match="capped"):
        capped.step("left")


def test_game_over_is_terminated_and_snapshot_reset_restores_it():
    terminal: Board = [
        [2, 4, 2, 4], [4, 2, 4, 2], [2, 4, 2, 4], [4, 2, 4, 2],
    ]
    game = Game2048()
    observation = game.reset(seed=5, board=terminal)
    assert observation["status"] == "game_over"
    assert observation["terminated"] is True
    assert observation["truncated"] is False
    restored = Game2048().reset(snapshot=json.loads(json.dumps(game.snapshot())))
    assert restored["status"] == "game_over"
    assert restored["done"] is True


def test_counterfactual_branches_have_independent_deterministic_rngs():
    source = Game2048()
    source.reset(seed=808)
    _play_first_legal(source)
    source_before = source.snapshot()
    first = source.branch(100)
    second = source.branch(100)
    different = source.branch(101)
    assert first.snapshot()["board"] == second.snapshot()["board"] == source_before["board"]
    assert first.snapshot()["spawn_rng_state"] == second.snapshot()["spawn_rng_state"]
    assert first.snapshot()["spawn_rng_state"] != different.snapshot()["spawn_rng_state"]
    assert _play_first_legal(first) == _play_first_legal(second)
    assert source.snapshot() == source_before


def test_legal_moves_are_engine_consistent_and_invalid_reset_is_atomic():
    game = Game2048(max_moves=10)
    observation = game.reset(seed=8)
    assert observation["legal_moves"] == legal_moves(observation["board"])
    before = game.snapshot()
    with pytest.raises(ValueError, match="four rows"):
        game.reset(seed=9, board=[[2, 3, 0, 0], [0] * 4, [0] * 4, [0] * 4], max_moves=2)
    assert game.snapshot() == before
