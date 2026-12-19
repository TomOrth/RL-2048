"""Keep completed live evaluation games across deadline stops and cache checks."""

from __future__ import annotations

import copy
import json

import pytest

from experiments.evaluation import run as evaluation
from experiments.grpo import live
from experiments.grpo.runtime import BudgetExceeded


TERMINAL = [[2, 2, 8, 32], [128, 512, 2048, 8192],
            [32768, 131072, 524288, 2097152], [8388608, 33554432, 134217728, 536870912]]
LONGER = [[512, 256, 2048, 1024], [32768, 16, 2, 2],
          [4096, 16384, 128, 8192], [64, 4, 32, 8]]


class _Left:
    policy_hash = "evaluation-test-policy-v1"

    def __init__(self):
        self.calls = 0

    def logprobs_batch(self, boards, legal_actions):
        self.calls += 1
        return [[0.0 if action == "left" else -20.0 for action in legal] for legal in legal_actions]


def test_terminal_results_publish_before_the_next_budget_check_and_are_verified(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "new_board", lambda rng: copy.deepcopy(TERMINAL))
    policy = _Left()
    checks = 0

    def wall():
        nonlocal checks
        checks += 1
        if checks > 9:
            raise BudgetExceeded("after terminal batch")

    result = live._evaluate(policy, list(range(8)), 100, tmp_path, 8, wall)
    assert result["completed"] == 8
    assert policy.calls == 1
    assert checks == 9
    cached = live._evaluate(policy, list(range(8)), 100, tmp_path, 8, lambda: None)
    assert cached == result
    assert policy.calls == 1
    path = tmp_path / "evaluations/group-000008/seed-0.json"
    tampered = json.loads(path.read_text())
    tampered["result"]["score"] += 4
    path.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="checksum"):
        live._evaluate(policy, list(range(8)), 100, tmp_path, 8, lambda: None)


def test_partial_evaluation_keeps_finished_games_without_caching_budget_failure(tmp_path, monkeypatch):
    boards = iter([TERMINAL, LONGER])
    monkeypatch.setattr(evaluation, "new_board", lambda rng: copy.deepcopy(next(boards)))
    policy = _Left()
    checks = 0

    def wall():
        nonlocal checks
        checks += 1
        if checks >= 4:
            raise BudgetExceeded("between evaluation batches")

    with pytest.raises(BudgetExceeded, match="between evaluation batches"):
        live._evaluate(policy, [8, 7], 100, tmp_path, 8, wall)
    first = tmp_path / "evaluations/group-000008/seed-8.json"
    unfinished = tmp_path / "evaluations/group-000008/seed-7.json"
    assert json.loads(first.read_text())["result"]["status"] == "game_over"
    assert not unfinished.exists()
    original = first.read_bytes()
    monkeypatch.setattr(evaluation, "new_board", lambda rng: copy.deepcopy(LONGER))
    resumed = live._evaluate(policy, [8, 7], 100, tmp_path, 8, lambda: None)
    assert resumed["completed"] == 2
    assert first.read_bytes() == original
    assert [game["seed"] for game in resumed["games"]] == [8, 7]


def test_evaluation_cache_binds_the_committed_policy(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "new_board", lambda rng: copy.deepcopy(TERMINAL))
    policy = _Left()
    live._evaluate(policy, [8], 100, tmp_path, 8, lambda: None)
    policy.policy_hash = "different-adapter"
    with pytest.raises(ValueError, match="different policy"):
        live._evaluate(policy, [8], 100, tmp_path, 8, lambda: None)
