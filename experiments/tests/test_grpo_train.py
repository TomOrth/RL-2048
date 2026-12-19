"""Fast tests for GRPO parsing and integration seams without ML packages."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from experiments.common import ROOT, file_hash
from experiments.grpo.config import load_config
from experiments.grpo.train import (
    _validate_prompt_lengths,
    build_training_objects,
    complete_training_checkpoints,
    make_reward_functions,
    install_checkpoint_safety_callback,
    parse_direction,
    restore_audit_logs,
    restore_grpo_resume_state,
    truncate_audit_logs,
    _validate_training_reward_contract,
    _validate_effective_grpo_batch,
    _load_incoming_adapter,
    _validate_incoming_adapter_model_identity,
    _unsloth_adapter_compat_dir,
    verify_saved_adapter,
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


def test_trainer_consumes_preweighted_prepared_rewards_without_double_weighting() -> None:
    """Combined and score-only fields already contain their prepared weights."""
    tables = {"board-a": {"actions": {
        "left": {"candidate_reward": 3.0, "score_only_reward": 5.0},
    }}}
    combined, _ = make_reward_functions(tables, -1.0, "candidate_reward")
    score_only, _ = make_reward_functions(tables, -1.0, "score_only_reward")
    completion = ['{"direction":"left"}']
    assert combined(completion, ["board-a"]) == [3.0]
    assert score_only(completion, ["board-a"]) == [5.0]


def test_reward_contract_checks_score_weight_for_score_only_and_combined() -> None:
    """Training config coefficients must match the package that supplied rewards."""
    manifest = {"config": {"score_weight": 1.0, "corner_weight": 0.5, "emptiness_weight": 0.8}}
    score_only = {"reward_condition": "score-only", "score_weight": 1.0}
    _validate_training_reward_contract(score_only, manifest)
    with pytest.raises(ValueError, match="score_weight"):
        _validate_training_reward_contract({**score_only, "score_weight": 2.0}, manifest)
    combined = {
        "reward_condition": "score+corner+emptiness", "score_weight": 1.0,
        "corner_weight": 0.5, "emptiness_weight": 0.8,
    }
    _validate_training_reward_contract(combined, manifest)


def test_effective_grpo_batch_guard_rejects_silent_backend_rewrites() -> None:
    """Preserve the configured eight-sample group under either microbatch profile."""
    from types import SimpleNamespace

    config = {
        "per_device_train_batch_size": 1, "gradient_accumulation_steps": 8,
        "num_generations": 8, "num_iterations": 2,
    }
    trainer = SimpleNamespace(
        args=SimpleNamespace(
            per_device_train_batch_size=1, gradient_accumulation_steps=8,
            generation_batch_size=8, world_size=1,
        ),
        num_generations=8, num_iterations=2,
    )
    _validate_effective_grpo_batch(config, trainer)
    trainer.args.per_device_train_batch_size = 8
    trainer.args.gradient_accumulation_steps = 1
    with pytest.raises(RuntimeError, match="changed configured GRPO batch semantics"):
        _validate_effective_grpo_batch(config, trainer)


def test_restore_audit_logs_truncates_post_checkpoint_records(tmp_path: Path) -> None:
    """A resume drops audit rows written after the selected trainer checkpoint."""
    output = tmp_path / "run"
    checkpoint = output / "checkpoint-10"
    checkpoint.mkdir(parents=True)
    records = {
        "completions.jsonl": b'{"step": 10}\n{"step": 11}\n',
        "behavior_logprobs.jsonl": b'{"generation_id": 8}\n{"generation_id": 9}\n',
    }
    cursor_files = {}
    for filename, data in records.items():
        path = output / filename
        path.write_bytes(data)
        first_line = data.splitlines(keepends=True)[0]
        cursor_files[filename] = {"bytes": len(first_line), "lines": 1}
    (checkpoint / "audit_cursors.json").write_text(json.dumps({
        "generation_counter": 9,
        "files": cursor_files,
    }))

    assert restore_audit_logs(output, checkpoint) == 9
    assert (output / "completions.jsonl").read_bytes() == b'{"step": 10}\n'
    assert (output / "behavior_logprobs.jsonl").read_bytes() == b'{"generation_id": 8}\n'


def test_restart_incomplete_clears_audits_for_fresh_optimizer_state(tmp_path: Path) -> None:
    """A scratch restart cannot leave samples from the abandoned trainer state."""
    output = tmp_path / "run"
    output.mkdir()
    for filename in ("completions.jsonl", "behavior_logprobs.jsonl"):
        (output / filename).write_text('{"old_attempt": true}\n')

    truncate_audit_logs(output)

    assert (output / "completions.jsonl").read_bytes() == b""
    assert (output / "behavior_logprobs.jsonl").read_bytes() == b""


def test_resume_callback_uses_installed_transformers_and_trl_callback_api(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Exercise checkpoint cursor callbacks with the pinned real Trainer types."""
    transformers = pytest.importorskip("transformers")
    trl = pytest.importorskip("trl")
    torch = pytest.importorskip("torch")
    monkeypatch.delenv("GRPO_DEADLINE_UNIX", raising=False)
    assert issubclass(trl.GRPOTrainer, transformers.Trainer)

    class Trainer:
        def __init__(self) -> None:
            import torch
            from types import SimpleNamespace

            self.args = SimpleNamespace(
                steps_per_generation=2, num_iterations=2,
                gradient_accumulation_steps=2, per_device_train_batch_size=1,
                num_generations=2, generation_batch_size=2, world_size=1,
            )
            self.num_iterations = 2
            self.num_generations = 2
            self._step = 4
            self._buffered_inputs = {
                "input_ids": torch.tensor([[1, 2, 3]]),
                "old_per_token_logps": torch.tensor([[-0.8, -1.2]]),
                "advantages": torch.tensor([0.25]),
            }

        def add_callback(self, callback: Any) -> None:
            self.callback = callback

    output = tmp_path / "trainer-output"
    output.mkdir()
    (output / "completions.jsonl").write_text('{"step": 2}\n')
    (output / "behavior_logprobs.jsonl").write_text('{"generation_id": 1}\n')
    checkpoint = output / "checkpoint-2"
    checkpoint.mkdir()
    for name in (
        "trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth",
        "adapter_model.safetensors",
    ):
        (checkpoint / name).write_bytes(b"upstream-checkpoint")
    (checkpoint / "trainer_state.json").write_text('{"global_step": 2}')
    trainer = Trainer()
    generation_state = {"generation_counter": 2}
    identity = {"sha256": "test-identity"}
    install_checkpoint_safety_callback(trainer, output, generation_state, identity)

    args = transformers.TrainingArguments(output_dir=str(output), report_to=[])
    state = transformers.TrainerState(global_step=2)
    control = transformers.TrainerControl()
    trainer.callback.on_step_end(args, state, control)
    trainer.callback.on_save(args, state, control)

    cursor = json.loads((checkpoint / "audit_cursors.json").read_text())
    assert cursor["generation_counter"] == 2
    assert cursor["files"]["completions.jsonl"] == {"bytes": 12, "lines": 1}
    assert json.loads((checkpoint / "training_identity.json").read_text()) == identity
    assert complete_training_checkpoints(output) == [checkpoint]

    restored: Any = Trainer()
    restored._step = 0
    restored._buffered_inputs = None
    from types import SimpleNamespace
    restored.accelerator = SimpleNamespace(device="cpu")
    restore_grpo_resume_state(restored, checkpoint)
    assert restored._step == 4
    assert restored._buffered_inputs.keys() == trainer._buffered_inputs.keys()
    for name, tensor in trainer._buffered_inputs.items():
        assert torch.equal(restored._buffered_inputs[name], tensor)
    new_per_token_logps = restored._buffered_inputs["old_per_token_logps"]
    old_per_token_logps = trainer._buffered_inputs["old_per_token_logps"]
    assert torch.equal(torch.exp(new_per_token_logps - old_per_token_logps), torch.ones_like(old_per_token_logps))
    assert restore_audit_logs(output, checkpoint) == 2

    monkeypatch.setenv("GRPO_DEADLINE_UNIX", "1")
    next_state = transformers.TrainerState(global_step=3)
    next_control = transformers.TrainerControl()
    trainer._step = 6
    next_checkpoint = output / "checkpoint-3"
    next_checkpoint.mkdir()
    for name in (
        "trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth",
        "adapter_model.safetensors",
    ):
        (next_checkpoint / name).write_bytes(b"upstream-checkpoint")
    (next_checkpoint / "trainer_state.json").write_text('{"global_step": 3}')
    trainer.callback.on_step_end(args, next_state, next_control)
    assert next_control.should_save is True
    with pytest.raises(RuntimeError, match="budget exhausted"):
        trainer.callback.on_save(args, next_state, next_control)
    assert (next_checkpoint / "audit_cursors.json").is_file()


def test_real_tiny_grpo_budget_resume_matches_uninterrupted_lora_updates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Compare actual TRL optimizer results across a mid-generation checkpoint resume."""
    torch = pytest.importorskip("torch")
    datasets = pytest.importorskip("datasets")
    peft = pytest.importorskip("peft")
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    trl = pytest.importorskip("trl")
    from experiments.grpo.runtime import BudgetExceeded
    from experiments.grpo.train import (
        complete_training_checkpoints,
        install_checkpoint_safety_callback,
        restore_grpo_resume_state,
    )

    def build(output_path: Path) -> Any:
        torch.manual_seed(1234)
        model_config = transformers.Qwen3Config(
            vocab_size=8, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32,
        )
        model_config.use_cache = False
        model = peft.get_peft_model(
            transformers.Qwen3ForCausalLM(model_config),
            peft.LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"),
        )
        tokenizer_core = tokenizers.Tokenizer(tokenizers.models.WordLevel(
            {"<unk>": 0, "<pad>": 1, "<bos>": 2, "<eos>": 3, "prompt": 4,
             "x": 5, "y": 6, "z": 7}, unk_token="<unk>",
        ))
        tokenizer_core.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
        tokenizer = transformers.PreTrainedTokenizerFast(
            tokenizer_object=tokenizer_core, unk_token="<unk>", pad_token="<pad>",
            bos_token="<bos>", eos_token="<eos>",
        )
        tokenizer.model_input_names = ["input_ids", "attention_mask"]
        args = trl.GRPOConfig(
            output_dir=str(output_path), max_steps=2, per_device_train_batch_size=2,
            gradient_accumulation_steps=1, num_generations=2, num_iterations=2,
            max_completion_length=2, temperature=1.0, top_p=1.0, top_k=0, beta=0.0,
            learning_rate=1e-3, scale_rewards="none", use_vllm=False, report_to="none",
            logging_strategy="no", save_strategy="steps", save_steps=1, save_total_limit=2,
            gradient_checkpointing=False, disable_tqdm=True, bf16=False, fp16=False,
            seed=1234, dataloader_pin_memory=False,
        )
        return trl.GRPOTrainer(
            model=model, reward_funcs=lambda completions, **kwargs: [1.0, -1.0], args=args,
            train_dataset=datasets.Dataset.from_list([{"prompt": "prompt"}]),
            processing_class=tokenizer,
        )

    reference_dir = tmp_path / "reference"
    reference = build(reference_dir)
    install_checkpoint_safety_callback(reference, reference_dir, {"generation_counter": 0}, {"sha256": "tiny"})
    reference.train()
    reference_weights = {
        name: value.detach().cpu().clone()
        for name, value in peft.get_peft_model_state_dict(reference.model).items()
    }

    interrupted_dir = tmp_path / "interrupted"
    interrupted = build(interrupted_dir)
    install_checkpoint_safety_callback(interrupted, interrupted_dir, {"generation_counter": 0}, {"sha256": "tiny"})
    monkeypatch.setenv("GRPO_DEADLINE_UNIX", "1")
    with pytest.raises(BudgetExceeded):
        interrupted.train()
    monkeypatch.delenv("GRPO_DEADLINE_UNIX", raising=False)
    checkpoints = complete_training_checkpoints(interrupted_dir)
    assert len(checkpoints) == 1
    assert interrupted.state.global_step == 1

    resumed_dir = build(interrupted_dir)
    install_checkpoint_safety_callback(resumed_dir, interrupted_dir, {"generation_counter": 0}, {"sha256": "tiny"})
    restore_grpo_resume_state(resumed_dir, checkpoints[0])
    assert resumed_dir._step == 1
    assert resumed_dir._buffered_inputs is not None
    resumed_dir.train(resume_from_checkpoint=str(checkpoints[0]))
    resumed_weights = peft.get_peft_model_state_dict(resumed_dir.model)
    assert all(torch.equal(reference_weights[name], resumed_weights[name].cpu()) for name in reference_weights)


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


def test_trainer_builder_uses_incoming_adapter_without_new_peft_config(tmp_path: Path) -> None:
    """A resumed round passes its loaded trainable adapter directly to TRL."""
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
            return [1, 2]

    base, adapter = object(), object()
    config = {
        "backend": "trl", "model_path": "model", "incoming_adapter_path": "adapter",
        "run_name": "test-resume", "learning_rate": 5e-6, "max_steps": 1,
        "num_generations": 2, "max_prompt_length": 8, "max_completion_length": 16,
        "temperature": 1.0, "top_p": 1.0, "beta": 0.0, "reward_scale_mode": "none",
        "logging_steps": 1, "save_steps": 1, "save_total_limit": 1, "seed": 7,
        "device": "mps", "num_iterations": 2, "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 2,
    }
    modules = {
        "Dataset": FakeDataset,
        "GRPOConfig": FakeConfig,
        "GRPOTrainer": FakeTrainer,
        "load_model": lambda _config: (base, FakeTokenizer()),
        "load_adapter": lambda model, _config: adapter if model is base else None,
        "peft_config": lambda _config: pytest.fail("must not create a fresh LoRA config"),
    }
    rows = [{"prompt": [
        {"role": "system", "content": "s"}, {"role": "user", "content": "u"},
    ], "board_hash": "a"}]

    trainer, _ = build_training_objects(config, rows, [], tmp_path, modules)

    assert trainer.kwargs["model"] is adapter
    assert trainer.kwargs["peft_config"] is None


def test_real_incoming_peft_adapter_updates_and_roundtrips_on_tiny_cpu_model(tmp_path: Path) -> None:
    """Exercise actual PEFT loading, gradients, saving, and exact reload without downloads."""
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    from peft import get_peft_model_state_dict

    config = transformers.Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
    )
    config.use_cache = False
    base_dir = tmp_path / "tiny-base"
    base_dir.mkdir()
    torch.manual_seed(29)
    transformers.Qwen3ForCausalLM(config).save_pretrained(base_dir)

    source = transformers.Qwen3ForCausalLM.from_pretrained(base_dir, local_files_only=True)
    source_adapter = peft.get_peft_model(source, peft.LoraConfig(
        r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM",
    ))
    with torch.no_grad():
        for name, parameter in source_adapter.named_parameters():
            if "lora_B" in name:
                parameter.normal_(mean=0.0, std=0.02)
    source_path = tmp_path / "incoming-adapter"
    source_adapter.save_pretrained(source_path)
    source_config_path = source_path / "adapter_config.json"
    source_config = json.loads(source_config_path.read_text())
    source_config["base_model_name_or_path"] = "/Users/old-host/model/tiny-base"
    source_config_path.write_text(json.dumps(source_config))
    original_source_config = source_config_path.read_bytes()
    source_weight_hashes = {
        path.name: file_hash(path) for path in base_dir.glob("model*.safetensors")
    }
    source_model = {
        "architecture": "Qwen3ForCausalLM", "model_type": "qwen3", "revision": "tiny-revision",
        "weight_sha256": source_weight_hashes,
    }
    (tmp_path / "run.json").write_text(json.dumps({"model": source_model}))
    from experiments.grpo.config import validate_adapter_artifact
    adapter_identity = validate_adapter_artifact(
        source_path, model_path=base_dir, lora_rank=2, lora_alpha=4,
        target_modules=["q_proj", "v_proj"],
    )
    assert adapter_identity["base_locator_matches"] is False
    _validate_incoming_adapter_model_identity(adapter_identity, source_model)
    with pytest.raises(ValueError, match="base weights"):
        _validate_incoming_adapter_model_identity(adapter_identity, {
            **source_model, "weight_sha256": {"model.safetensors": "different"},
        })

    base = transformers.Qwen3ForCausalLM.from_pretrained(base_dir, local_files_only=True)
    with _unsloth_adapter_compat_dir(source_path, base_dir) as portable_adapter_path:
        normalized_config = json.loads((portable_adapter_path / "adapter_config.json").read_text())
        assert normalized_config["base_model_name_or_path"] == str(base_dir.resolve())
        loaded = _load_incoming_adapter(base, portable_adapter_path)
    assert source_config_path.read_bytes() == original_source_config
    loaded_state = get_peft_model_state_dict(loaded)
    source_state = get_peft_model_state_dict(source_adapter)
    assert loaded.peft_config["default"].r == 2
    assert loaded.peft_config["default"].target_modules == {"q_proj", "v_proj"}
    assert all(parameter.requires_grad for name, parameter in loaded.named_parameters() if "lora_" in name)
    assert all(torch.equal(source_state[name].cpu(), loaded_state[name].cpu()) for name in source_state)

    input_ids = torch.tensor([[1, 5, 7, 9, 2], [1, 8, 3, 4, 2]])
    before = {name: value.detach().clone() for name, value in loaded_state.items()}
    loaded.train()
    loss = loaded(input_ids=input_ids, labels=input_ids).loss
    loss.backward()
    trainable = [parameter for parameter in loaded.parameters() if parameter.requires_grad]
    assert trainable and all(parameter.grad is not None for parameter in trainable)
    torch.optim.SGD(trainable, lr=0.1).step()
    updated = get_peft_model_state_dict(loaded)
    assert any(not torch.equal(before[name], updated[name]) for name in before)

    saved_path = tmp_path / "updated-adapter"
    loaded.save_pretrained(saved_path)
    reloaded_base = transformers.Qwen3ForCausalLM.from_pretrained(base_dir, local_files_only=True)
    reloaded = _load_incoming_adapter(reloaded_base, saved_path)
    assert verify_saved_adapter(reloaded, saved_path)["exact_tensor_match"] is True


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


def test_combined_reward_config_and_incoming_adapter_validation(tmp_path: Path) -> None:
    """Accept the new explicit condition and reject incompatible saved LoRA shapes."""
    from experiments.grpo.config import validate_adapter_artifact

    config = load_config(ROOT / "experiments/configs/grpo-trl-mps-corner.json")
    config.update(
        reward_condition="score+corner+emptiness", score_weight=1.0,
        corner_weight=0.5, emptiness_weight=0.8, snake_weight=0.0,
        incoming_adapter_path="adapter",
    )
    config_path = tmp_path / "combined.json"
    config_path.write_text(json.dumps(config))
    validated = load_config(config_path)
    assert validated["score_weight"] == 1.0
    assert validated["incoming_adapter_path"] == "adapter"

    base = tmp_path / "base"
    adapter = tmp_path / "adapter"
    base.mkdir()
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"placeholder")
    (adapter / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "task_type": "CAUSAL_LM",
        "base_model_name_or_path": str(base), "r": 16, "lora_alpha": 16,
        "target_modules": ["q_proj", "v_proj"],
    }))
    identity = validate_adapter_artifact(
        adapter, model_path=base, lora_rank=16, lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
    )
    assert identity["target_modules"] == ["q_proj", "v_proj"]
    with pytest.raises(ValueError, match="rank/alpha"):
        validate_adapter_artifact(
            adapter, model_path=base, lora_rank=8, lora_alpha=16,
            target_modules=["q_proj", "v_proj"],
        )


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
