"""Verify reachable live curriculum states and separation from evaluation games."""

from __future__ import annotations

import copy
import json

import pytest

from experiments.grpo import live_curriculum as curriculum
from experiments.openenv.game import Game2048
from app.engine import slide


def test_group_seeds_and_fresh_starts_are_stable_and_training_only(monkeypatch):
    config = {"run_seed": 8192}
    original = curriculum.training_group_seed(config, 0)
    monkeypatch.setattr(curriculum, "_protected", lambda: {original})
    changed = curriculum.training_group_seed(config, 0)
    assert changed != original
    assert changed == curriculum.training_group_seed(config, 0)
    starts = [curriculum.choose_start(config, index, []) for index in range(8)]
    assert len({start["provenance"]["group_seed"] for start in starts}) == 8
    assert all(sum(value != 0 for row in start["board"] for value in row) == 2 for start in starts)
    assert all(start["provenance"]["ancestor_seeds"] == [start["provenance"]["group_seed"]] for start in starts)
    assert starts[6]["provenance"]["fallback_reason"] == "empty_learner_snapshot_pool"
    assert "fallback_reason" not in starts[0]["provenance"]


def _history(config):
    start = curriculum.choose_start(config, 0, [])
    game = Game2048()
    obs = game.reset(seed=start["provenance"]["group_seed"], board=start["board"])
    transitions = []
    while not obs["done"]:
        action = max(obs["legal_moves"], key=lambda direction: slide(obs["board"], direction)[1])
        before = obs
        obs = game.step(action)
        transitions.append({"board": before["board"], "legal_actions": before["legal_moves"],
                            "action": action, "score_delta": obs["score_delta"]})
    return [{"group_id": 0, "policy_version": 0, "start": start, "episodes": [{
        "member_id": 0, "status": "game_over", "score_start": 0, "score_end": obs["score"],
        "transitions": transitions,
    }]}]


def test_replay_start_is_a_real_learner_board_and_carries_ancestors():
    config = {"run_seed": 8192}
    history = _history(config)
    untouched = copy.deepcopy(history)
    start = curriculum.choose_start(config, 6, history)
    assert start["source"] == "learner_replay"
    index = start["provenance"]["transition_index"]
    transitions = history[0]["episodes"][0]["transitions"]
    assert start["board"] == transitions[index]["board"]
    assert start["score"] == sum(row["score_delta"] for row in transitions[:index])
    assert start["moves"] == index
    assert start["provenance"]["ancestor_seeds"] == history[0]["start"]["provenance"]["ancestor_seeds"]
    assert start == curriculum.choose_start(config, 6, history)
    assert history == untouched


def test_replay_rejects_evaluation_ancestry_and_invalid_scores(monkeypatch):
    config = {"run_seed": 8192}
    history = _history(config)
    seed = history[0]["start"]["provenance"]["root_seed"]
    monkeypatch.setattr(curriculum, "_protected", lambda: {seed})
    with pytest.raises(ValueError, match="reserved evaluation ancestor"):
        curriculum.choose_start(config, 6, history)
    monkeypatch.setattr(curriculum, "_protected", lambda: set())
    history[0]["episodes"][0]["score_end"] += 4
    with pytest.raises(ValueError, match="merge increments"):
        curriculum.choose_start(config, 6, history)


@pytest.fixture(scope="module")
def teacher_record():
    for seed in range(200):
        game = Game2048()
        obs = game.reset(seed=seed)
        actions = []
        while not obs["done"]:
            action = max(obs["legal_moves"], key=lambda direction: slide(obs["board"], direction)[1])
            actions.append(action)
            obs = game.step(action)
            if obs["max_tile"] >= 512 and obs["legal_moves"]:
                return {"seed": seed, "actions": actions, "board": obs["board"],
                        "score": obs["score"], "moves": len(actions)}
    pytest.fail("Expected an immediate-merge policy to encounter one reachable 512 board")


def _write_teacher(path, record):
    path.write_text(json.dumps({"schema_version": 1, "solver": {"name": "fixture-greedy", "version": "1"},
                                "records": [record]}))


def test_external_teacher_trace_is_replayed_and_source_hashed(tmp_path, teacher_record, monkeypatch):
    path = tmp_path / "teacher.json"
    _write_teacher(path, teacher_record)
    starts = curriculum.load_external_curriculum(path, reserved_seeds=set())
    assert starts[0]["board"] == teacher_record["board"]
    assert starts[0]["score"] == teacher_record["score"]
    assert starts[0]["provenance"]["actions"] == teacher_record["actions"]
    assert len(starts[0]["provenance"]["source_sha256"]) == 64
    monkeypatch.setattr(curriculum, "_protected", lambda: set())
    start = curriculum.choose_start({"run_seed": 8192, "external_curriculum": str(path)}, 7, [])
    assert start["source"] == "teacher"
    assert start["provenance"]["ancestor_seeds"] == [teacher_record["seed"]]
    assert start["provenance"]["group_seed"] != teacher_record["seed"]


def test_teacher_rejects_reserved_seed_and_fabricated_board(tmp_path, teacher_record):
    path = tmp_path / "teacher.json"
    _write_teacher(path, teacher_record)
    with pytest.raises(ValueError, match="reserved seed"):
        curriculum.load_external_curriculum(path, reserved_seeds={teacher_record["seed"]})
    tampered = copy.deepcopy(teacher_record)
    tampered["score"] += 4
    _write_teacher(path, tampered)
    with pytest.raises(ValueError, match="does not reproduce"):
        curriculum.load_external_curriculum(path, reserved_seeds=set())


def test_teacher_rejects_missing_solver_and_low_tile_starts(tmp_path):
    path = tmp_path / "teacher.json"
    path.write_text(json.dumps({"schema_version": 1, "records": []}))
    with pytest.raises(ValueError, match="named/versioned solver"):
        curriculum.load_external_curriculum(path, reserved_seeds=set())
    game = Game2048()
    obs = game.reset(seed=10)
    action = obs["legal_moves"][0]
    obs = game.step(action)
    _write_teacher(path, {"seed": 10, "actions": [action], "board": obs["board"], "score": obs["score"], "moves": 1})
    with pytest.raises(ValueError, match="at least 512"):
        curriculum.load_external_curriculum(path, reserved_seeds=set())
