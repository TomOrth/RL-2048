from __future__ import annotations

import copy
import math

import pytest
torch = pytest.importorskip("torch")

from experiments.grpo.live_policy import LivePolicy
from experiments.grpo.live_train import update_group
from experiments.grpo.runtime import BudgetExceeded


class Tokenizer:
    pad_token_id = 0
    eos_token_id = 4
    eos_token = "<eos>"
    padding_side = "right"


class Model(torch.nn.Module):  # type: ignore[name-defined,misc]
    def __init__(self):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.tensor([0.0, 0.2, -0.1, 0.3, -0.4]))

    def forward(self, input_ids, attention_mask=None, position_ids=None, logits_to_keep=0, use_cache=False):
        logits = self.logits.view(1, 1, -1).expand(*input_ids.shape, -1)
        if isinstance(logits_to_keep, int) and logits_to_keep > 0:
            logits = logits[:, -logits_to_keep:, :]
        return type("Output", (), {"logits": logits})()


def policy(model=None):
    model = model or Model()
    instance = LivePolicy(model, Tokenizer(), max_candidate_batch_size=8)
    ids = {"up": 1, "down": 2, "left": 3, "right": 4}
    instance._encode_candidates = lambda board, actions: [([1], [ids[action], 4]) for action in actions]  # type: ignore[method-assign]
    return instance


def group_for(policy_value):
    legal = ["up", "down"]
    before = policy_value.logprobs_batch([[[0] * 4] * 4], [legal])[0]
    return {
        "group_size": 2,
        "episodes": [
            {"reward": 2.0, "transitions": [{
                "board": [[0] * 4] * 4, "legal_actions": legal, "action": "up",
                "old_log_prob": before[0], "old_log_probs": before,
            }]},
            {"reward": 0.0, "transitions": [{
                "board": [[0] * 4] * 4, "legal_actions": legal, "action": "down",
                "old_log_prob": before[1], "old_log_probs": before,
            }]},
        ],
    }


def test_identical_policy_has_unit_ratios_and_exact_zero_kl():
    model_policy = policy()
    group = group_for(model_policy)
    optimizer = torch.optim.SGD(model_policy.model.parameters(), lr=0.01)
    metrics = update_group(model_policy, group, optimizer)
    assert abs(metrics["ratio"] - 1.0) < 1e-6
    assert abs(metrics["kl"]) < 1e-6
    assert metrics["optimizer_stepped"] is True


def test_positive_advantage_clips_ratio_against_stored_behavior_probability():
    model_policy = policy()
    group = group_for(model_policy)
    first = group["episodes"][0]["transitions"][0]
    behavior = [float(torch.log(torch.tensor(0.1))), float(torch.log(torch.tensor(0.9)))]
    first["old_log_prob"] = behavior[0]  # current/behavior ratio exceeds 1 + epsilon
    first["old_log_probs"] = behavior
    second = group["episodes"][1]["transitions"][0]
    second["old_log_prob"] = behavior[1]
    second["old_log_probs"] = behavior
    optimizer = torch.optim.SGD(model_policy.model.parameters(), lr=0.01)
    metrics = update_group(model_policy, group, optimizer)
    assert metrics["clip_fraction"] == 1.0
    assert metrics["ratio"] > 1.0


def test_chunked_backward_matches_single_chunk_update():
    left = policy()
    right = policy(Model())
    right.model.load_state_dict(copy.deepcopy(left.model.state_dict()))
    group = group_for(left)
    optimizer_left = torch.optim.SGD(left.model.parameters(), lr=0.02)
    optimizer_right = torch.optim.SGD(right.model.parameters(), lr=0.02)
    update_group(left, group, optimizer_left, microbatch_size=1)
    update_group(right, group, optimizer_right, microbatch_size=8)
    torch.testing.assert_close(left.model.logits, right.model.logits, rtol=1e-6, atol=1e-7)


def test_zero_spread_group_does_not_step_optimizer():
    model_policy = policy()
    group = group_for(model_policy)
    group["episodes"][1]["reward"] = group["episodes"][0]["reward"]
    before = model_policy.model.logits.detach().clone()
    optimizer = torch.optim.Adam(model_policy.model.parameters(), lr=0.1)
    metrics = update_group(model_policy, group, optimizer)
    assert metrics["zero_spread"] is True
    assert metrics["optimizer_stepped"] is False
    torch.testing.assert_close(before, model_policy.model.logits)


def test_nonfinite_current_scores_abort_before_optimizer_step():
    model_policy = policy()
    group = group_for(model_policy)
    group["episodes"][0]["transitions"][0]["policy_version"] = 1
    group["episodes"][1]["transitions"][0]["policy_version"] = 1
    with torch.no_grad():
        model_policy.model.logits[0] = math.nan
    optimizer = torch.optim.SGD(model_policy.model.parameters(), lr=0.01)
    try:
        update_group(model_policy, group, optimizer)
    except FloatingPointError as error:
        assert "nonfinite" in str(error)
    else:
        raise AssertionError("Nonfinite current policy scores must abort the update")
    assert not optimizer.state


def test_budget_stop_between_microbatches_does_not_step_or_leave_gradients(monkeypatch):
    import experiments.grpo.live_train as live_train

    model_policy = policy()
    group = group_for(model_policy)
    optimizer = torch.optim.Adam(model_policy.model.parameters(), lr=0.1)
    calls = 0

    def stop_on_second_boundary():
        nonlocal calls
        calls += 1
        if calls == 2:
            raise BudgetExceeded("test deadline")

    monkeypatch.setattr(live_train, "check_work_budget", stop_on_second_boundary)
    with pytest.raises(BudgetExceeded, match="test deadline"):
        update_group(model_policy, group, optimizer, microbatch_size=1)
    assert not optimizer.state
    assert model_policy.model.logits.grad is None


def test_update_rejects_incomplete_or_mixed_version_groups():
    model_policy = policy()
    group = group_for(model_policy)
    optimizer = torch.optim.SGD(model_policy.model.parameters(), lr=0.01)
    group["status"] = "collecting"
    try:
        update_group(model_policy, group, optimizer)
    except ValueError as error:
        assert "group_ready" in str(error)
    else:
        raise AssertionError("Incomplete groups must not be optimized")

    group["status"] = "group_ready"
    group["policy_version"] = 4
    group["episodes"][0]["status"] = "game_over"
    group["episodes"][0]["policy_version"] = 4
    group["episodes"][1]["status"] = "game_over"
    group["episodes"][1]["policy_version"] = 3
    try:
        update_group(model_policy, group, optimizer)
    except ValueError as error:
        assert "policy_version" in str(error)
    else:
        raise AssertionError("Mixed policy versions must not be optimized")


def test_tiny_qwen3_lora_cpu_update_and_reload(tmp_path):
    """Exercise real causal-model gradients and PEFT serialization without downloads."""
    try:
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import Qwen3Config, Qwen3ForCausalLM
    except ImportError:
        pytest.skip("Qwen3/PEFT stack is not installed")

    config = Qwen3Config(
        vocab_size=16, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    base = Qwen3ForCausalLM(config)
    tuned = get_peft_model(base, LoraConfig(
        r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"],
        lora_dropout=0.0, task_type="CAUSAL_LM",
    ))
    live = LivePolicy(tuned, Tokenizer(), max_seq_length=64)
    live._encode_candidates = lambda board, actions: [([1, 5], [token, 2]) for token in (6 if a == "up" else 7 for a in actions)]  # type: ignore[method-assign]
    initial = {name: value.detach().clone() for name, value in live.model.named_parameters() if "lora_" in name}
    before = live.logprobs_batch([[]], [["up", "down"]])[0]
    group = {
        "group_size": 2,
        "episodes": [
            {"reward": 1.0, "transitions": [{
                "board": [], "legal_actions": ["up", "down"], "action": "up",
                "old_log_prob": before[0], "old_log_probs": before,
            }]},
            {"reward": -1.0, "transitions": [{
                "board": [], "legal_actions": ["up", "down"], "action": "down",
                "old_log_prob": before[1], "old_log_probs": before,
            }]},
        ],
    }
    optimizer = torch.optim.SGD([p for p in live.model.parameters() if p.requires_grad], lr=0.05)
    metrics = update_group(live, group, optimizer, microbatch_size=1)
    assert torch.isfinite(torch.tensor(metrics["loss"]))
    assert any(not torch.equal(initial[name], value) for name, value in live.model.named_parameters() if name in initial)

    adapter_dir = tmp_path / "adapter"
    live.model.save_pretrained(adapter_dir)
    reloaded = PeftModel.from_pretrained(Qwen3ForCausalLM(config), adapter_dir, is_trainable=True)
    saved = live.model.state_dict()
    restored = reloaded.state_dict()
    for key, value in saved.items():
        if "lora_" in key:
            torch.testing.assert_close(restored[key], value)
