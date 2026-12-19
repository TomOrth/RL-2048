"""Exercise live runner, real games, categorical gradients and replay together."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from experiments.grpo import live, live_curriculum
from experiments.grpo.live_policy import LivePolicy
from experiments.grpo.live_train import update_group
from experiments.grpo.runtime import BudgetExceeded


BOARD = [[512, 256, 2048, 1024], [32768, 16, 2, 2],
         [4096, 16384, 128, 8192], [64, 4, 32, 8]]


class _Tokenizer:
    pad_token_id = 0
    eos_token_id = 4
    eos_token = "<eos>"
    padding_side = "left"


class _Model(torch.nn.Module):  # type: ignore[name-defined,misc]
    def __init__(self):
        super().__init__()
        self.values = torch.nn.Parameter(torch.tensor([0.0, 0.1, -0.1, 0.2, -0.2]))

    def forward(self, input_ids, attention_mask=None, position_ids=None, logits_to_keep=0, use_cache=False):
        logits = self.values.view(1, 1, -1).expand(*input_ids.shape, -1)
        if logits_to_keep:
            logits = logits[:, -logits_to_keep:]
        return type("Output", (), {"logits": logits})()

    def save_pretrained(self, path):
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path / "model.pt")

    def load_adapter(self, path):
        self.load_state_dict(torch.load(Path(path) / "model.pt", weights_only=True))


def _policy(_config):
    policy = LivePolicy(_Model(), _Tokenizer())
    action_ids = {"up": 1, "down": 2, "left": 3, "right": 1}
    policy._encode_candidates = lambda board, actions: [([1, 2], [action_ids[action], 4]) for action in actions]  # type: ignore[method-assign]
    return policy


def _config(path, groups):
    config = copy.deepcopy(live.CONFIG_DEFAULTS)
    config.update(output_dir=str(path), max_updates=groups, max_trajectory_attempts=groups * 8,
                  max_wall_hours=1.0, learning_rate=0.02, report_every_groups=8)
    return config


def _near_end_starts(monkeypatch):
    original = live_curriculum.choose_start

    def choose(config, group_id, history):
        if group_id % 8 in (6, 7):
            return original(config, group_id, history)
        return {"board": copy.deepcopy(BOARD), "score": 100, "moves": 90, "source": "diagnostic",
                "provenance": {"ancestor_seeds": [7], "root_seed": 7, "group_seed": 7}}

    monkeypatch.setattr(live_curriculum, "choose_start", choose)
    monkeypatch.setattr(live_curriculum, "training_group_seed", lambda config, group_id: 7)


def test_eight_actual_groups_reach_learner_replay_with_updated_action_policy(tmp_path, monkeypatch):
    _near_end_starts(monkeypatch)
    monkeypatch.setattr(live, "_evaluate", lambda policy, seeds, *args: {"seeds": seeds, "games": [], "completed": 0})
    state = live.run_live(_config(tmp_path / "live", 8),
                          preflight_result={"incoming_adapter_sha256": {"model": "test"}, "evaluation_seeds": [100000]},
                          policy_factory=_policy)
    assert state["completed_trajectories"] == 64
    assert state["groups_processed"] == 8
    assert state["updates"] > 0
    assert state["groups"][6]["start"]["source"] == "learner_replay"
    assert state["groups"][7]["start"]["source"] == "learner_replay"
    assert state["coverage"]["unique_decision_boards"] > 1
    assert state["groups"][0]["metrics"]["adapter_delta_l2"] > 0
    assert "32768" in state["coverage"]["max_tile_counts"]
    assert state["moves"] == sum(group["moves"] for group in state["groups"])
    groups = [json.loads((tmp_path / "live/groups" / f"group-{index:06d}/group-ready.json").read_text())
              for index in range(8)]
    assert [group["policy_version"] for group in groups] == list(range(8))
    first_before = groups[0]["episodes"][0]["transitions"][0]["old_log_probs"]
    second_before = groups[1]["episodes"][0]["transitions"][0]["old_log_probs"]
    assert first_before != second_before


def test_crash_after_gradient_step_before_commit_reuses_group_once(tmp_path, monkeypatch):
    _near_end_starts(monkeypatch)
    proof = {"incoming_adapter_sha256": {"model": "test"}}
    straight_dir, resume_dir = tmp_path / "straight", tmp_path / "resume"
    straight = live.run_live(_config(straight_dir, 2), preflight_result=proof, policy_factory=_policy)
    crashed = False

    def update_then_crash(*args, **kwargs):
        nonlocal crashed
        metrics = update_group(*args, **kwargs)
        if not crashed:
            crashed = True
            raise RuntimeError("loss of process before update commit")
        return metrics

    with pytest.raises(RuntimeError, match="before update commit"):
        live.run_live(_config(resume_dir, 2), preflight_result=proof,
                      policy_factory=_policy, updater=update_then_crash)
    first_group_bytes = (resume_dir / "groups/group-000000/group-ready.json").read_bytes()
    resumed = live.run_live(_config(resume_dir, 2), resume=True, preflight_result=proof, policy_factory=_policy)
    assert resumed["attempts"] == straight["attempts"] == 16
    assert resumed["groups_processed"] == 2
    assert (resume_dir / "groups/group-000000/group-ready.json").read_bytes() == first_group_bytes
    left = torch.load(straight_dir / "checkpoints/update-000002/adapter/model.pt", weights_only=True)
    right = torch.load(resume_dir / "checkpoints/update-000002/adapter/model.pt", weights_only=True)
    assert torch.equal(left["values"], right["values"])
    left_state = torch.load(straight_dir / "checkpoints/update-000002/training-state.pt", weights_only=False)
    right_state = torch.load(resume_dir / "checkpoints/update-000002/training-state.pt", weights_only=False)
    assert torch.equal(left_state["optimizer"]["state"][0]["exp_avg"],
                       right_state["optimizer"]["state"][0]["exp_avg"])


def test_failed_commit_is_not_reported_complete_and_ready_group_is_free_at_attempt_cap(tmp_path, monkeypatch):
    _near_end_starts(monkeypatch)
    proof = {"incoming_adapter_sha256": {"model": "test"}}
    config = _config(tmp_path / "uncommitted", 1)
    original = live._save_commit

    def fail_second_checkpoint(policy, optimizer, directory, cursor, identity):
        if cursor["groups_processed"] == 1:
            raise RuntimeError("checkpoint storage interruption")
        return original(policy, optimizer, directory, cursor, identity)

    monkeypatch.setattr(live, "_save_commit", fail_second_checkpoint)
    with pytest.raises(RuntimeError, match="checkpoint storage"):
        live.run_live(config, preflight_result=proof, policy_factory=_policy)
    state = json.loads((tmp_path / "uncommitted/runner.json").read_text())
    assert state["status"] == "failed"
    assert json.loads((tmp_path / "uncommitted/commit.json").read_text())["group"] == 0
    assert state["attempts"] == config["max_trajectory_attempts"] == 8
    monkeypatch.setattr(live, "_save_commit", original)
    resumed = live.run_live(config, resume=True, preflight_result=proof, policy_factory=_policy)
    assert resumed["groups_processed"] == 1
    assert resumed["attempts"] == 8
    assert resumed["status"] == "completed"


def test_hard_stop_wall_ledger_is_charged_on_resume_and_budget_can_extend(tmp_path, monkeypatch):
    _near_end_starts(monkeypatch)
    proof = {"incoming_adapter_sha256": {"model": "test"}}
    config = _config(tmp_path / "hard-stop", 1)
    live.run_live(config, preflight_result=proof, policy_factory=_policy)
    ledger_path = tmp_path / "hard-stop/budget.json"
    ledger = json.loads(ledger_path.read_text())
    ledger.update(active=True, elapsed_seconds=10.0, accounted_at_unix=time.time() - 20)
    ledger_path.write_text(json.dumps(ledger))
    extended = {**config, "max_updates": 2, "max_trajectory_attempts": 16, "max_wall_hours": 15 / 3600}
    with pytest.raises(BudgetExceeded, match="Wall-time"):
        live.run_live(extended, resume=True, preflight_result=proof, policy_factory=_policy)
    saved = json.loads(ledger_path.read_text())
    assert saved["elapsed_seconds"] >= 30
    assert saved["active"] is False
    assert saved["attempts"] == 8
    assert saved["moves"] == ledger["moves"]
