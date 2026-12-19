"""CPU-only contracts for live grouped trajectory collection and recovery."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.grpo import live_rollouts
from experiments.grpo.live_rollouts import RolloutCappedError, collect_group
from experiments.grpo.runtime import BudgetExceeded


TERMINAL_AFTER_LEFT = [
    [2, 2, 8, 32],
    [128, 512, 2048, 8192],
    [32768, 131072, 524288, 2097152],
    [8388608, 33554432, 134217728, 536870912],
]


def _start(board=TERMINAL_AFTER_LEFT):
    return {"board": board, "score": 17, "moves": 80,
            "source": "synthetic", "provenance": {"ancestor_seed": 401}}


class LeftPolicy:
    policy_hash = "left-v1"

    def __init__(self):
        self.calls = 0
        self.last_scored_tokens = 13

    def logprobs_batch(self, boards, legal_actions):
        self.calls += 1
        assert len(boards) == len(legal_actions)
        values = []
        for legal in legal_actions:
            values.append([0.0 if action == "left" else -20.0 for action in legal])
        return values


class RightPolicy:
    policy_hash = "right-v1"

    def logprobs_batch(self, boards, legal_actions):
        return [[-20.0 if action == "left" else 0.0 for action in legal]
                for legal in legal_actions]


class UniformPolicy:
    policy_hash = "uniform-v1"

    def logprobs_batch(self, boards, legal_actions):
        return [[0.0 for _ in legal] for legal in legal_actions]


def test_group_uses_same_start_and_normalized_old_logprobs_and_real_reward(tmp_path):
    policy = LeftPolicy()
    events = []
    record = collect_group(
        policy, _start(), tmp_path / "group", group_id=3, policy_version=8,
        group_size=4, seed=901, budget=lambda event, amount: events.append((event, amount)),
    )

    assert record["status"] == "group_ready"
    assert len(record["episodes"]) == 4
    assert policy.calls == 1  # All four active boards were scored together.
    assert [event for event, _ in events].count("trajectory_attempt") == 4
    assert [event for event, _ in events].count("environment_move") == 4
    assert [event for event, _ in events].count("scored_tokens") == 1
    for episode in record["episodes"]:
        assert episode["status"] == "game_over"
        assert episode["score_start"] == 17
        assert episode["score_end"] == 21  # Authoritative merge score, not historical score.
        assert episode["moves"] == 1
        transition = episode["transitions"][0]
        assert transition["board"] == TERMINAL_AFTER_LEFT
        assert transition["action"] == "left"
        assert transition["old_log_probs"] == pytest.approx([0.0, -20.0], abs=1e-8)
        assert sum(__import__("math").exp(value) for value in transition["old_log_probs"]) == pytest.approx(1)
        assert transition["old_log_prob"] == pytest.approx(0.0, abs=1e-8)
        assert transition["score_delta"] == 4
        assert episode["components"]["score"] == pytest.approx(4 / 1164)
        assert episode["reward"] == pytest.approx(
            4 / 1164 + 0.5 * episode["components"]["corner_mean"]
            + 0.8 * episode["components"]["emptiness_mean"]
        )
        assert 0 <= episode["components"]["corner"] <= 0.5
        assert 0 <= episode["components"]["emptiness"] <= 0.8
    assert all(ep["transitions"][0]["spawn_rng_state"] ==
               record["episodes"][0]["transitions"][0]["spawn_rng_state"]
               for ep in record["episodes"])


def test_configured_score_weight_changes_only_score_reward_component(tmp_path):
    baseline = collect_group(
        LeftPolicy(), _start(), tmp_path / "base", group_id=30, policy_version=1,
        group_size=1, seed=51,
    )["episodes"][0]
    weighted = collect_group(
        LeftPolicy(), _start(), tmp_path / "weighted", group_id=30, policy_version=1,
        group_size=1, seed=51,
        reward_config={"scale": 1164, "score_weight": 2.5,
                       "corner_weight": 0.5, "emptiness_weight": 0.8},
    )["episodes"][0]
    assert weighted["components"]["score"] == pytest.approx(2.5 * baseline["components"]["score"])
    assert weighted["components"]["corner"] == baseline["components"]["corner"]
    assert weighted["components"]["emptiness"] == baseline["components"]["emptiness"]
    assert weighted["reward"] - baseline["reward"] == pytest.approx(1.5 * baseline["components"]["score"])


def test_budget_stop_resumes_exactly_and_completed_game_cache_is_free(tmp_path):
    complete_dir = tmp_path / "complete"
    expected = collect_group(LeftPolicy(), _start(), complete_dir, group_id=5,
                             policy_version=2, group_size=2, seed=33)
    resume_dir = tmp_path / "resume"
    counters = {"moves": 0}
    seen = []

    def interrupt(event, amount):
        seen.append((event, amount))
        if event == "environment_move":
            counters["moves"] += 1
            if counters["moves"] == 2:
                raise BudgetExceeded("test deadline")

    with pytest.raises(BudgetExceeded, match="test deadline"):
        collect_group(LeftPolicy(), _start(), resume_dir, group_id=5,
                      policy_version=2, group_size=2, seed=33, budget=interrupt)
    completed_cache = resume_dir / "completed" / "member-00.json"
    assert completed_cache.exists()
    cached_episode = json.loads(completed_cache.read_text())["episode"]

    retry_events = []
    retry_policy = LeftPolicy()
    actual = collect_group(retry_policy, _start(), resume_dir, group_id=5,
                           policy_version=2, group_size=2, seed=33,
                           budget=lambda event, amount: retry_events.append((event, amount)))
    assert actual["episodes"] == expected["episodes"]
    assert actual["episodes"][0] == cached_episode
    assert retry_policy.calls == 1  # The completed member was not rescored or replayed.
    assert [event for event, _ in retry_events].count("trajectory_attempt") == 1
    assert [event for event, _ in retry_events].count("environment_move") == 1
    assert [event for event, _ in retry_events].count("scored_tokens") == 1


def test_orphan_transition_is_verified_and_reused_after_checkpoint_write_interruption(tmp_path, monkeypatch):
    expected = collect_group(LeftPolicy(), _start(), tmp_path / "expected", group_id=41,
                             policy_version=6, group_size=1, seed=62)
    directory = tmp_path / "orphan"
    original_persist = live_rollouts._persist_member
    interrupted = False

    def stop_after_transition(path, identity_hash, member_id, state):
        nonlocal interrupted
        if state["transitions"] and not interrupted:
            interrupted = True
            raise BudgetExceeded("after immutable transition, before cursor")
        original_persist(path, identity_hash, member_id, state)

    monkeypatch.setattr(live_rollouts, "_persist_member", stop_after_transition)
    with pytest.raises(BudgetExceeded, match="before cursor"):
        collect_group(LeftPolicy(), _start(), directory, group_id=41,
                      policy_version=6, group_size=1, seed=62)
    transition_path = directory / "transitions" / "member-00" / "step-000000.json"
    checkpoint_path = directory / "checkpoints" / "member-00.json"
    original_transition = transition_path.read_text()
    assert json.loads(checkpoint_path.read_text())["transition_count"] == 0
    monkeypatch.setattr(live_rollouts, "_persist_member", original_persist)
    actual = collect_group(LeftPolicy(), _start(), directory, group_id=41,
                           policy_version=6, group_size=1, seed=62)
    assert actual["episodes"] == expected["episodes"]
    assert len(list((directory / "transitions" / "member-00").glob("step-*.json"))) == 1

    # A tampered orphan is rejected before it can be adopted into the cursor.
    second_dir = tmp_path / "corrupt-orphan"
    monkeypatch.setattr(live_rollouts, "_persist_member", stop_after_transition)
    interrupted = False
    with pytest.raises(BudgetExceeded):
        collect_group(LeftPolicy(), _start(), second_dir, group_id=42,
                      policy_version=6, group_size=1, seed=62)
    orphan = second_dir / "transitions" / "member-00" / "step-000000.json"
    bad = json.loads(orphan.read_text())
    bad["transition"]["action"] = "right"
    orphan.write_text(json.dumps(bad))
    monkeypatch.setattr(live_rollouts, "_persist_member", original_persist)
    with pytest.raises(ValueError, match="checksum mismatch"):
        collect_group(LeftPolicy(), _start(), second_dir, group_id=42,
                      policy_version=6, group_size=1, seed=62)


def test_cap_quarantines_group_and_keeps_capped_sibling_artifact(tmp_path):
    start = _start([
        [512, 256, 2048, 1024], [32768, 16, 2, 2],
        [4096, 16384, 128, 8192], [64, 4, 32, 8],
    ])
    directory = tmp_path / "capped"
    with pytest.raises(RolloutCappedError, match="quarantined"):
        collect_group(UniformPolicy(), start, directory, group_id=2, policy_version=0,
                      group_size=2, seed=7, max_moves=1)
    checkpoint = json.loads((directory / "checkpoints" / "member-00.json").read_text())
    assert checkpoint["status"] == "capped"
    assert checkpoint["transition_count"] == 1
    assert (directory / "transitions" / "member-00" / "step-000000.json").exists()
    sibling = json.loads((directory / "completed" / "member-01.json").read_text())
    assert sibling["episode"]["status"] == "game_over"
    assert not (directory / "group-ready.json").exists()


def test_changed_identity_or_corrupt_checkpoint_is_rejected(tmp_path):
    directory = tmp_path / "identity"
    collect_group(LeftPolicy(), _start(), directory, group_id=2, policy_version=3,
                  group_size=1, seed=101)
    with pytest.raises(ValueError, match="changed identity"):
        collect_group(LeftPolicy(), _start(), directory, group_id=2, policy_version=4,
                      group_size=1, seed=101)

    changed_policy = LeftPolicy()
    changed_policy.policy_hash = "different-checkpoint"
    with pytest.raises(ValueError, match="changed identity"):
        collect_group(changed_policy, _start(), directory, group_id=2, policy_version=3,
                      group_size=1, seed=101)

    ready_path = directory / "group-ready.json"
    ready = json.loads(ready_path.read_text())
    ready["episodes"][0]["reward"] += 1
    ready_path.write_text(json.dumps(ready))
    with pytest.raises(ValueError, match="checksum mismatch"):
        collect_group(LeftPolicy(), _start(), directory, group_id=2, policy_version=3,
                      group_size=1, seed=101)
