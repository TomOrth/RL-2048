from __future__ import annotations

import pytest
from contextlib import nullcontext

torch = pytest.importorskip("torch")

from experiments.grpo.live_policy import LivePolicy


class ToyTokenizer:
    pad_token_id = 0
    eos_token_id = 4
    eos_token = "<eos>"
    padding_side = "right"


class ToyModel(torch.nn.Module):  # type: ignore[name-defined,misc]
    def __init__(self):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.tensor([0.0, 0.2, -0.1, 0.3, -0.4]))
        self.dropout = torch.nn.Dropout(0.5)
        self.last_logits_to_keep = None
        self.last_input_width = None

    def forward(self, input_ids, attention_mask=None, position_ids=None, logits_to_keep=0, use_cache=False):
        self.last_logits_to_keep = logits_to_keep
        self.last_input_width = input_ids.shape[1]
        logits = self.logits.view(1, 1, -1).expand(*input_ids.shape, -1)
        if isinstance(logits_to_keep, int) and logits_to_keep > 0:
            logits = logits[:, -logits_to_keep:, :]
        return type("Output", (), {"logits": logits})()


def make_policy():
    model = ToyModel()
    policy = LivePolicy(model, ToyTokenizer(), temperature=0.7, max_candidate_batch_size=8)
    ids = {"up": 1, "down": 2, "left": 3, "right": 4}

    def encoded(board, actions):
        return [([1, 2, 3], [ids[action], 4]) for action in actions]

    policy._encode_candidates = encoded  # type: ignore[method-assign]
    return policy


def test_candidate_distribution_matches_full_sequence_softmax_and_has_gradient():
    policy = make_policy()
    result = policy.candidate_logprobs_batch([[[0] * 4] * 4], [["up", "down", "left"]])[0]
    action_ids = torch.tensor([1, 2, 3])
    logits = policy.model.logits
    raw = torch.log_softmax(logits, 0)[action_ids] + torch.log_softmax(logits, 0)[4]
    expected = torch.log_softmax(raw / 0.7, 0)
    torch.testing.assert_close(result, expected)
    result[0].backward()
    assert policy.model.logits.grad is not None
    assert torch.count_nonzero(policy.model.logits.grad).item() > 0
    assert policy.model.last_logits_to_keep == 2
    assert policy.model.last_input_width > policy.model.last_logits_to_keep


def test_policy_retains_training_mode_with_dropout_disabled_and_reports_scored_tokens():
    policy = make_policy()
    assert policy.model.training
    assert policy.model.dropout.p == 0.0
    policy.logprobs_batch([[[0] * 4] * 4], [["up", "down"]])
    # Each candidate includes three prompt tokens and two JSON/EOS completion tokens.
    assert policy.last_scored_tokens == 10
    assert policy.scored_candidate_tokens == 4
    assert policy.scored_prompt_tokens == 6


def test_inference_returns_normalized_python_float_logprobs_without_stale_cache():
    policy = make_policy()
    boards, legal = [[[[0] * 4] * 4]], [["up", "down"]]
    first = policy.logprobs_batch(boards, legal)
    assert isinstance(first[0][0], float)
    assert abs(sum(torch.tensor(first[0]).exp()).item() - 1) < 1e-6
    with torch.no_grad():
        policy.model.logits[1].add_(3)
    second = policy.logprobs_batch(boards, legal)
    assert second != first


def test_single_legal_action_has_zero_logprob_gradient():
    policy = make_policy()
    single = policy.candidate_logprobs_batch([[[0] * 4] * 4], [["up"]])[0]
    assert single.item() == 0.0
    single.sum().backward()
    assert torch.count_nonzero(policy.model.logits.grad).item() == 0


def test_temperature_must_be_finite_and_positive():
    with pytest.raises(ValueError, match="finite and positive"):
        LivePolicy(ToyModel(), ToyTokenizer(), temperature=float("nan"))


def test_mps_loader_fails_clearly_when_metal_is_unavailable(monkeypatch):
    from experiments.grpo.live_policy import load_live_policy

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="available Apple Silicon Metal device"):
        load_live_policy({"backend": "trl", "device": "mps", "dtype": "float32"})


def test_trainable_lora_storage_is_fp32_while_base_dtype_is_preserved():
    from experiments.grpo.live_policy import _prepare_trainable_lora_parameters

    class MixedDtypeModel(torch.nn.Module):  # type: ignore[name-defined,misc]
        def __init__(self):
            super().__init__()
            self.base = torch.nn.Linear(2, 2, bias=False).to(dtype=torch.bfloat16)
            self.lora_A = torch.nn.Parameter(torch.ones((2, 2), dtype=torch.bfloat16))

    model = MixedDtypeModel()
    metadata = _prepare_trainable_lora_parameters(model, torch)
    assert model.lora_A.dtype == torch.float32
    assert not model.base.weight.requires_grad
    assert model.base.weight.dtype == torch.bfloat16
    assert metadata == {"dtype": "float32", "counts": {"torch.float32": 4}, "parameter_count": 4}


def test_cpu_trl_loader_attaches_trainable_lora_and_enables_checkpointing(tmp_path, monkeypatch):
    peft = pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    from experiments.grpo import live_policy, tokenization, train

    config = transformers.Qwen3Config(
        vocab_size=16, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    model_dir = tmp_path / "base"
    adapter_dir = tmp_path / "adapter"
    transformers.Qwen3ForCausalLM(config).save_pretrained(model_dir)
    adapter = peft.get_peft_model(
        transformers.Qwen3ForCausalLM(config),
        peft.LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"],
                        lora_dropout=0.0, task_type="CAUSAL_LM"),
    )
    adapter.save_pretrained(adapter_dir)
    tokenizer = ToyTokenizer()
    monkeypatch.setattr(tokenization, "load_tokenizer", lambda path: tokenizer)
    monkeypatch.setattr(live_policy, "load_tokenizer", lambda path: tokenizer)
    monkeypatch.setattr(train, "_unsloth_adapter_compat_dir", lambda path, base: nullcontext(path))
    result = live_policy.load_live_policy({
        "backend": "trl", "device": "cpu", "dtype": "float32",
        "model_path": str(model_dir), "incoming_adapter_path": str(adapter_dir),
        "max_seq_length": 64,
    })
    assert result.model.training
    assert result.model.is_gradient_checkpointing
    trainable = [name for name, value in result.model.named_parameters() if value.requires_grad]
    assert trainable and all("lora_" in name.lower() for name in trainable)
    assert result.trainable_parameter_dtype == "float32"
    assert result.trainable_parameter_dtype_counts == {"torch.float32": sum(
        value.numel() for name, value in result.model.named_parameters() if "lora_" in name.lower()
    )}


def test_fresh_sft_loader_preserves_base_predictions_and_can_learn(tmp_path, monkeypatch):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    from experiments.grpo import live_policy

    config = transformers.Qwen3Config(
        vocab_size=16, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    torch.manual_seed(23)
    reference = transformers.Qwen3ForCausalLM(config).eval()
    model_dir = tmp_path / "fused-sft"
    reference.save_pretrained(model_dir)
    monkeypatch.setattr(live_policy, "load_tokenizer", lambda path: ToyTokenizer())
    result = live_policy.load_live_policy({
        "backend": "trl", "device": "cpu", "dtype": "float32", "run_seed": 8192,
        "model_path": str(model_dir), "incoming_adapter_path": None,
        "adapter_path": str(tmp_path / "must-not-load-this-alias"), "max_seq_length": 64,
    })
    inputs = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        expected = reference(input_ids=inputs, use_cache=False).logits
        actual = result.model(input_ids=inputs, use_cache=False).logits
    assert torch.equal(expected, actual)
    assert all(torch.count_nonzero(p).item() == 0 for name, p in result.model.named_parameters() if "lora_B" in name)
    trainable = [p for p in result.model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(trainable, lr=0.1)
    result.model(input_ids=inputs, use_cache=False).logits.square().mean().backward()
    assert any(p.grad is not None and torch.count_nonzero(p.grad).item() for p in trainable)
    optimizer.step()
    with torch.no_grad():
        changed = result.model(input_ids=inputs, use_cache=False).logits
    assert not torch.equal(expected, changed)
