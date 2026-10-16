"""Fast tests for GRPO parsing and integration seams without ML packages."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from experiments.common import ROOT
from experiments.grpo.config import load_config
from experiments.grpo.train import (
    _validate_prompt_lengths,
    build_training_objects,
    make_reward_functions,
    parse_direction,
)


def test_parse_direction_requires_one_strict_json_field() -> None:
    """Accept exact action objects and reject repairable-looking variants."""
    assert parse_direction('{"direction":"left"}') == "left"
    assert parse_direction('{"direction":"left","explanation":"x"}') is None
    assert parse_direction('{"direction":"left","direction":"right"}') is None
    assert parse_direction("```json\n{\"direction\":\"left\"}\n```") is None
    assert parse_direction('{"direction":"Left"}') is None
    assert parse_direction([{"role": "assistant", "content": '{"direction":"up"}'}]) == "up"


def test_reward_functions_keep_gameplay_and_protocol_separate(tmp_path: Path) -> None:
    """A malformed completion receives zero gameplay plus its explicit penalty."""
    tables = {
        "board-a": {
            "actions": {
                "left": {"candidate_reward": 2.5, "score_only_reward": 2.0, "q_mean": 12, "corner": 1},
                "up": {"candidate_reward": 1.5, "score_only_reward": 1.5, "q_mean": 10, "corner": 0},
            }
        }
    }
    audit_path = tmp_path / "completion-audit.jsonl"
    gameplay, protocol = make_reward_functions(tables, -1.0, "candidate_reward", audit_path)
    samples = ['{"direction":"left"}', "answer: left", '{"direction":"right"}']
    ids = ["board-a"] * len(samples)

    assert gameplay(samples, ids) == [2.5, 0.0, 0.0]
    assert protocol(samples, ids) == [0.0, -1.0, -1.0]
    audit = json.loads(audit_path.read_text())
    assert audit["valid_action_diversity"] == 1
    assert audit["corner_only_spread"] is False
    assert audit["samples"][1]["completion"] == "answer: left"


def test_corner_only_diagnostic_requires_q_tie_and_geometry_variation(tmp_path: Path) -> None:
    """Flag corner-only variation only when Q ties across legal actions."""
    tables = {
        "board-a": {
            "actions": {
                "left": {"candidate_reward": 1.0, "q_mean": 10, "corner": 1},
                "up": {"candidate_reward": 1.1, "q_mean": 10, "corner": 0},
            }
        }
    }
    _, protocol = make_reward_functions(tables, -1.0, audit_path=tmp_path / "audit.jsonl")
    protocol(['{"direction":"left"}', '{"direction":"up"}'], ["board-a", "board-a"])
    audit = json.loads((tmp_path / "audit.jsonl").read_text())
    assert audit["corner_only_spread"] is True


def test_score_only_reward_field_can_be_selected() -> None:
    """Score-only controls read their prepared Q/C field, not the corner field."""
    tables = {"board-a": {"actions": {"left": {"candidate_reward": 2.5, "score_only_reward": 2.0}}}}
    gameplay, _ = make_reward_functions(tables, -1.0, "score_only_reward")
    assert gameplay(['{"direction":"left"}'], ["board-a"]) == [2.0]


def test_prompt_length_validation_uses_chat_tokenizer() -> None:
    """Reject overlength non-thinking prompts before starting training."""
    class Tokenizer:
        def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> list[int]:
            assert kwargs["enable_thinking"] is False
            return list(range(len(messages[1]["content"])))

    rows = [{"prompt": [{"role": "system", "content": "sys"}, {"role": "user", "content": "1234"}]}]
    _validate_prompt_lengths(Tokenizer(), rows, 4)
    try:
        _validate_prompt_lengths(Tokenizer(), rows, 3)
    except ValueError as error:
        assert "limit=3" in str(error)
    else:
        raise AssertionError("Overlength prompt unexpectedly passed validation")


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_trainer_builder_passes_lora_config_to_trainer_only(tmp_path: Path, device: str) -> None:
    """Construct a mocked fallback trainer with deterministic on-policy settings."""
    class FakeDataset:
        @classmethod
        def from_list(cls, values: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return values

    class FakeConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeTrainer:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeTokenizer:
        pad_token_id = 0
        eos_token = "eos"
        padding_side = "right"

        def apply_chat_template(self, prompt: list[dict[str, str]], **kwargs: Any) -> list[int]:
            assert kwargs["add_generation_prompt"] is True
            assert kwargs["enable_thinking"] is False
            return [1, 2]

    config = {
        "backend": "trl", "model_path": "artifacts/models/qwen3-1.7b-sft-2048",
        "run_name": "test", "learning_rate": 5e-6, "max_steps": 1,
        "num_generations": 2,
        "max_prompt_length": 8, "max_completion_length": 16,
        "temperature": 1.0, "top_p": 1.0, "beta": 0.0,
        "reward_scale_mode": "none", "logging_steps": 1, "save_steps": 1,
        "save_total_limit": 1, "seed": 7,
        "device": device, "num_iterations": 2,
        "per_device_train_batch_size": 1, "gradient_accumulation_steps": 2,
    }
    lora = object()
    modules = {
        "Dataset": FakeDataset,
        "GRPOConfig": FakeConfig,
        "GRPOTrainer": FakeTrainer,
        "load_model": lambda _config: (object(), FakeTokenizer()),
        "peft_config": lambda _config: lora,
    }
    rows = [{"prompt": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], "board_hash": "a"}]
    rewards: list[Any] = [lambda **kwargs: [], lambda **kwargs: []]

    trainer, tokenizer = build_training_objects(config, rows, rewards, tmp_path, modules)

    assert trainer.kwargs["peft_config"] is lora
    assert "peft_config" not in trainer.kwargs["args"].kwargs
    assert trainer.kwargs["args"].kwargs["generation_kwargs"] == {"do_sample": True}
    assert trainer.kwargs["args"].kwargs["use_vllm"] is False
    assert trainer.kwargs["args"].kwargs["bf16"] is (device == "cuda")
    assert trainer.kwargs["args"].kwargs["fp16"] is False
    assert trainer.kwargs["args"].kwargs["optim"] == "adamw_torch"
    assert trainer.kwargs["args"].kwargs["num_iterations"] == 2
    assert trainer.kwargs["args"].kwargs["per_device_train_batch_size"] == 1
    assert trainer.kwargs["args"].kwargs["use_liger_kernel"] is False
    assert trainer.kwargs["args"].kwargs["dataloader_pin_memory"] is (device != "mps")
    assert tokenizer.padding_side == "left"


def test_mac_configs_share_rewards_and_reject_unsloth_grpo(tmp_path: Path) -> None:
    """Keep matched upstream TRL runs and fail clearly for unsupported Unsloth."""
    candidate = load_config(ROOT / "experiments/configs/grpo-trl-mps-corner.json")
    control = load_config(ROOT / "experiments/configs/grpo-trl-mps-score-only.json")
    assert candidate["backend"] == "trl" and candidate["device"] == "mps"
    for key in candidate:
        if key not in {"reward_condition", "run_name", "adapter_path"}:
            assert candidate[key] == control[key]
    candidate["backend"] = "unsloth"
    config_path = tmp_path / "invalid.json"
    config_path.write_text(json.dumps(candidate))
    with pytest.raises(ValueError, match="does not implement GRPOTrainer"):
        load_config(config_path)
    candidate["backend"] = "trl"
    candidate["gradient_accumulation_steps"] = 3
    config_path.write_text(json.dumps(candidate))
    with pytest.raises(ValueError, match="divisible"):
        load_config(config_path)


def test_exported_tokenizer_load_preserves_special_ids_without_mutation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Normalize the Transformers 5 list for the pinned Transformers 4 loader."""
    import sys
    from types import SimpleNamespace
    from experiments.grpo.tokenization import load_tokenizer

    original = json.dumps({"extra_special_tokens": ["<|im_start|>", "<|im_end|>"]})
    config_path = tmp_path / "tokenizer_config.json"
    config_path.write_text(original)
    captured: dict[str, Any] = {}
    tokenizer = object()

    def from_pretrained(path: Path, **kwargs: Any) -> object:
        assert path == tmp_path
        captured.update(kwargs)
        return tokenizer

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=from_pretrained)
    ))
    assert load_tokenizer(tmp_path) is tokenizer
    assert captured["extra_special_tokens"] == {}
    assert captured["additional_special_tokens"] == ["<|im_start|>", "<|im_end|>"]
    assert config_path.read_text() == original
