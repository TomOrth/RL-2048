"""Focused runner recovery and isolation tests using a tiny injected policy."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

try:
    import torch
except ImportError:
    torch = None

from experiments.grpo import live
from experiments.grpo import live_rollouts
from experiments.grpo.runtime import BudgetExceeded


@pytest.mark.skipif(torch is None, reason="torch is required for update recovery")
class TinyModel(torch.nn.Module if torch is not None else object):  # type: ignore[misc]
    def __init__(self, value: float = 0.25):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(value))

    def save_pretrained(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path / "tiny.pt")

    def load_adapter(self, path: str) -> None:
        self.load_state_dict(torch.load(Path(path) / "tiny.pt", map_location="cpu", weights_only=True))


class TinyPolicy:
    def __init__(self, _config):
        self.torch = torch
        self.model = TinyModel()
        self.device = "cpu"


def _config(path: Path, updates: int = 2) -> dict:
    config = copy.deepcopy(live.CONFIG_DEFAULTS)
    config.update(output_dir=str(path), max_updates=updates, max_trajectory_attempts=8 * updates,
                  max_wall_hours=1.0, report_every_groups=1)
    return config


def _start(config, group_id, history):
    return {"board": [[0] * 4 for _ in range(4)], "score": 0, "moves": 0, "source": "fresh",
            "provenance": {"ancestor_seeds": [500000 + group_id], "root_seed": 500000 + group_id}}


def _collector(policy, start, directory, *, group_id, policy_version, group_size, seed, max_moves,
               reward_config, budget):
    directory.mkdir(parents=True, exist_ok=True)
    ready_path = directory / "group-ready.json"
    if ready_path.is_file():
        return live_rollouts._read_checked(ready_path)
    for _ in range(group_size):
        budget("trajectory_attempt", 1)
    episodes = []
    for member in range(group_size):
        budget("environment_move", 1)
        episodes.append({"member_id": member, "status": "game_over", "reward": float(member),
                         "score_start": start["score"], "score_end": member * 4, "moves": 1,
                         "components": {"score": member / 10, "corner": 0.2, "emptiness": 0.3},
                         "transitions": [{"board": [[member] + [0] * 3] + [[0] * 4 for _ in range(3)]}]})
    result = {"group_id": group_id, "policy_version": policy_version, "group_size": group_size,
              "episodes": episodes, "status": "group_ready"}
    live_rollouts._write_checked(directory / "group-ready.json", result)
    return result


def _updater(policy, group, optimizer, **kwargs):
    optimizer.zero_grad(set_to_none=True)
    (policy.model.weight - torch.tensor(2.0)).square().backward()
    optimizer.step()
    return {"loss": float(policy.model.weight.detach()), "entropy": 0.5, "kl": 0.1}


def _patch_curriculum(monkeypatch):
    monkeypatch.setattr("experiments.grpo.live_curriculum.choose_start", _start)
    monkeypatch.setattr("experiments.grpo.live_curriculum.training_group_seed", lambda config, group_id: 600000 + group_id)


@pytest.mark.skipif(torch is None, reason="torch is required for update recovery")
def test_two_updates_match_uninterrupted_when_resume_follows_atomic_commit(tmp_path, monkeypatch):
    _patch_curriculum(monkeypatch)
    proof = {"model": "tiny", "training_seeds": [600000, 600001]}
    straight = live.run_live(_config(tmp_path / "straight"), preflight_result=proof,
                             policy_factory=TinyPolicy, collector=_collector, updater=_updater)

    interrupted_dir = tmp_path / "resumed"
    original_save_commit = live._save_commit
    committed_once = False

    def crash_after_first_commit(*args, **kwargs):
        nonlocal committed_once
        result = original_save_commit(*args, **kwargs)
        if result.get("group") == 1 and not committed_once:
            committed_once = True
            raise RuntimeError("simulated process loss after durable update commit")
        return result

    monkeypatch.setattr(live, "_save_commit", crash_after_first_commit)
    with pytest.raises(RuntimeError, match="durable update commit"):
        live.run_live(_config(interrupted_dir), preflight_result=proof,
                      policy_factory=TinyPolicy, collector=_collector, updater=_updater)
    monkeypatch.setattr(live, "_save_commit", original_save_commit)
    resumed = live.run_live(_config(interrupted_dir), resume=True, preflight_result=proof,
                            policy_factory=TinyPolicy, collector=_collector, updater=_updater)

    assert straight["updates"] == resumed["updates"] == 2
    assert [g["group_id"] for g in straight["groups"]] == [g["group_id"] for g in resumed["groups"]] == [0, 1]
    assert [g["policy_version"] for g in straight["groups"]] == [g["policy_version"] for g in resumed["groups"]]
    a = torch.load(tmp_path / "straight/checkpoints/update-000002/training-state.pt", map_location="cpu", weights_only=False)
    b = torch.load(tmp_path / "resumed/checkpoints/update-000002/training-state.pt", map_location="cpu", weights_only=False)
    assert torch.equal(a["optimizer"]["state"][0]["exp_avg"], b["optimizer"]["state"][0]["exp_avg"])
    assert torch.equal(a["optimizer"]["state"][0]["exp_avg_sq"], b["optimizer"]["state"][0]["exp_avg_sq"])
    assert torch.equal(torch.load(tmp_path / "straight/checkpoints/update-000002/adapter/tiny.pt", weights_only=True)["weight"],
                       torch.load(tmp_path / "resumed/checkpoints/update-000002/adapter/tiny.pt", weights_only=True)["weight"])
    assert json.loads((interrupted_dir / "runner.json").read_text())["updates"] == 2


@pytest.mark.skipif(torch is None, reason="torch is required for update recovery")
def test_crash_during_update_replays_group_from_prior_adapter(tmp_path, monkeypatch):
    _patch_curriculum(monkeypatch)
    proof = {"model": "tiny", "training_seeds": [600000, 600001]}
    straight = live.run_live(_config(tmp_path / "straight-before"), preflight_result=proof,
                             policy_factory=TinyPolicy, collector=_collector, updater=_updater)

    interrupted_dir = tmp_path / "resume-before"
    crashed = False

    def crash_during_update(policy, group, optimizer, **kwargs):
        nonlocal crashed
        result = _updater(policy, group, optimizer, **kwargs)
        if not crashed:
            crashed = True
            raise RuntimeError("simulated crash during uncommitted update")
        return result

    with pytest.raises(RuntimeError, match="uncommitted update"):
        live.run_live(_config(interrupted_dir), preflight_result=proof, policy_factory=TinyPolicy,
                      collector=_collector, updater=crash_during_update)
    resumed = live.run_live(_config(interrupted_dir), resume=True, preflight_result=proof,
                            policy_factory=TinyPolicy, collector=_collector, updater=_updater)
    assert resumed["updates"] == straight["updates"] == 2
    assert resumed["attempts"] == straight["attempts"] == 16
    straight_adapter = torch.load(tmp_path / "straight-before/checkpoints/update-000002/adapter/tiny.pt", weights_only=True)
    resumed_adapter = torch.load(tmp_path / "resume-before/checkpoints/update-000002/adapter/tiny.pt", weights_only=True)
    assert torch.equal(straight_adapter["weight"], resumed_adapter["weight"])


@pytest.mark.skipif(torch is None, reason="torch is required for attempt-cap recovery")
def test_committed_group_resumes_when_attempt_budget_is_exactly_full(tmp_path, monkeypatch):
    _patch_curriculum(monkeypatch)
    config = _config(tmp_path / "at-cap", updates=1)
    config["max_trajectory_attempts"] = 8
    proof = {"model": "tiny", "training_seeds": [600000]}
    original_save_commit = live._save_commit

    def crash_after_group_commit(*args, **kwargs):
        marker = original_save_commit(*args, **kwargs)
        if marker.get("group") == 1:
            raise RuntimeError("lost runner after exact-cap commit")
        return marker

    monkeypatch.setattr(live, "_save_commit", crash_after_group_commit)
    with pytest.raises(RuntimeError, match="exact-cap commit"):
        live.run_live(config, preflight_result=proof, policy_factory=TinyPolicy,
                      collector=_collector, updater=_updater)
    monkeypatch.setattr(live, "_save_commit", original_save_commit)
    resumed = live.run_live(config, resume=True, preflight_result=proof, policy_factory=TinyPolicy,
                            collector=_collector, updater=_updater)
    assert resumed["groups_processed"] == 1
    assert resumed["updates"] == 1
    assert resumed["attempts"] == 8


@pytest.mark.skipif(torch is None, reason="torch is required for runner injection")
def test_attempt_budget_is_charged_before_start_and_stops_resumably(tmp_path, monkeypatch):
    _patch_curriculum(monkeypatch)
    config = _config(tmp_path / "budget", updates=2)
    config["max_trajectory_attempts"] = 7
    with pytest.raises(BudgetExceeded, match="attempt budget"):
        live.run_live(config, preflight_result={"model": "tiny"}, policy_factory=TinyPolicy,
                      collector=_collector, updater=_updater)
    state = json.loads((tmp_path / "budget/runner.json").read_text())
    assert state["attempts"] == 7
    assert state["updates"] == 0
    assert state["status"] == "paused_budget"


@pytest.mark.skipif(torch is None, reason="torch is required for runner injection")
def test_deadline_check_pauses_without_claiming_a_partial_update(tmp_path, monkeypatch):
    _patch_curriculum(monkeypatch)
    monkeypatch.setattr(live, "check_work_budget", lambda: (_ for _ in ()).throw(BudgetExceeded("Wall-time budget exhausted")))
    with pytest.raises(BudgetExceeded, match="Wall-time"):
        live.run_live(_config(tmp_path / "deadline"), preflight_result={"model": "tiny"},
                      policy_factory=TinyPolicy, collector=_collector, updater=_updater)
    state = json.loads((tmp_path / "deadline/runner.json").read_text())
    assert state["updates"] == 0
    assert state["completed_trajectories"] == 0
    assert state["status"] == "paused_budget"


def test_preflight_seed_check_rejects_reserved_training_seed(monkeypatch):
    config = {**live.CONFIG_DEFAULTS, "max_updates": 1, "run_seed": 1}
    monkeypatch.setattr("experiments.grpo.live_curriculum.training_group_seed", lambda *_: 100000)
    monkeypatch.setattr(live, "_directory_hashes", lambda path: {})
    # The seed generator is checked before artifacts or curriculum lineage are accepted.
    # Keep this assertion on the helper to ensure protected values are detected by preflight.
    monkeypatch.setattr(live, "_seed_sets", lambda _: ({100000}, [100000]))
    with pytest.raises(ValueError, match="overlaps reserved"):
        live.preflight(config)


def test_runner_has_no_frozen_q_preparation_path():
    source = Path(live.__file__).read_text()
    assert "grpo.prepare" not in source
    assert "rollout_cache" not in source


def test_config_allows_explicit_sft_initialization_and_rejects_empty_adapter_path(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"incoming_adapter_path": None}))
    assert live.load_live_config(path)["incoming_adapter_path"] is None
    path.write_text(json.dumps({"incoming_adapter_path": ""}))
    with pytest.raises(ValueError, match="path or null"):
        live.load_live_config(path)


def test_mac_curriculum_preserves_experiment_with_smaller_microbatches():
    from experiments.common import ROOT

    mac = live.load_live_config(ROOT / "experiments/configs/grpo-live-mps-curriculum.json")
    cuda = live.load_live_config(ROOT / "experiments/configs/grpo-live-unsloth-curriculum.json")
    changes = {key for key in mac if mac[key] != cuda[key]}
    assert changes == {"output_dir", "backend", "device", "dtype", "microbatch_size", "max_candidate_batch_size"}
    assert (mac["backend"], mac["device"], mac["dtype"]) == ("trl", "mps", "float32")
    assert mac["incoming_adapter_path"] is None
    assert mac["microbatch_size"] == 1


@pytest.mark.parametrize("overrides", [
    {"device": "mps"},
    {"backend": "trl", "device": "mps", "dtype": "bfloat16"},
    {"backend": "trl", "device": "cpu", "dtype": "float32"},
])
def test_live_config_rejects_unsupported_device_combinations(tmp_path, overrides):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(overrides))
    with pytest.raises(ValueError, match="Training requires"):
        live.load_live_config(path)


@pytest.mark.skipif(torch is None, reason="torch is required for RNG recovery")
def test_checkpoint_restores_mps_rng_state(tmp_path, monkeypatch):
    policy = TinyPolicy({})
    policy.device = "mps"
    saved_rng = torch.tensor([1, 2, 3], dtype=torch.uint8)
    restored: list = []
    monkeypatch.setattr(torch.mps, "get_rng_state", lambda: saved_rng)
    monkeypatch.setattr(torch.mps, "set_rng_state", restored.append)
    optimizer = torch.optim.Adam(policy.model.parameters())
    live._save_commit(policy, optimizer, tmp_path, {"updates": 0}, "mps-test")
    live._load_commit(policy, optimizer, tmp_path, "mps-test")
    assert len(restored) == 1
    assert torch.equal(restored[0], saved_rng)


def test_fresh_sft_preflight_does_not_require_a_grpo_adapter(tmp_path, monkeypatch):
    from experiments.grpo import config as artifact_config
    config = copy.deepcopy(live.CONFIG_DEFAULTS)
    config.update(incoming_adapter_path=None, external_curriculum=None)
    scale = tmp_path / "scale.json"
    scale.write_text(json.dumps({"score_scale": {"scale": 1164}}))
    config["scale_source"] = str(scale)
    monkeypatch.setattr(artifact_config, "validate_model_artifact", lambda path: {"model_type": "qwen3"})
    monkeypatch.setattr(artifact_config, "hash_weights", lambda path, artifact: {"model.safetensors": "sft"})
    def forbid_adapter(*args, **kwargs):
        raise AssertionError("Fresh SFT must not inspect an incoming GRPO adapter")
    monkeypatch.setattr(artifact_config, "validate_adapter_artifact", forbid_adapter)
    proof = live.preflight(config)
    assert proof["initialization"] == "sft_fresh_lora"
    assert proof["validated_adapter"] is None
    assert proof["incoming_adapter_sha256"] == {}
    assert proof["fresh_lora"]["init_lora_weights"] is True
    assert proof["model"]["weight_sha256"] == {"model.safetensors": "sft"}


@pytest.mark.skipif(torch is None, reason="torch is required for PEFT restore")
def test_real_peft_adapter_restore_preserves_optimizer_parameter_references(tmp_path):
    peft = pytest.importorskip("peft")

    class Base(torch.nn.Module):  # type: ignore[misc]
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(2, 2)

        def forward(self, value):
            return self.proj(value)

    class Policy:
        def __init__(self):
            self.torch = torch
            self.model = peft.get_peft_model(
                Base(), peft.LoraConfig(r=2, lora_alpha=2, target_modules=["proj"]),
            )

    path = tmp_path / "peft-run"
    first = Policy()
    optimizer = torch.optim.AdamW([p for p in first.model.parameters() if p.requires_grad], lr=0.01)
    loss = first.model(torch.tensor([[1.0, -2.0]])).square().sum()
    loss.backward()
    optimizer.step()
    cursor = {"updates": 1, "groups_processed": 1, "completed_trajectories": 8,
              "groups": [], "attempts": 8, "moves": 1, "elapsed_seconds": 0.1}
    live._save_commit(first, optimizer, path, cursor, "peft-test")
    expected = {name: value.detach().clone() for name, value in first.model.named_parameters() if value.requires_grad}

    restored = Policy()
    restored_optimizer = torch.optim.AdamW([p for p in restored.model.parameters() if p.requires_grad], lr=0.01)
    loaded_cursor, _ = live._load_commit(restored, restored_optimizer, path, "peft-test")
    actual = {name: value.detach() for name, value in restored.model.named_parameters() if value.requires_grad}
    assert loaded_cursor == cursor
    assert expected.keys() == actual.keys()
    assert all(torch.equal(expected[name], actual[name]) for name in expected)
    optimizer_refs = {id(parameter) for group in restored_optimizer.param_groups for parameter in group["params"]}
    trainable_refs = {id(parameter) for parameter in restored.model.parameters() if parameter.requires_grad}
    assert optimizer_refs == trainable_refs
