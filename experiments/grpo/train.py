"""Run a local Transformers/Unsloth GRPO experiment over prepared 2048 boards."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import logging
import math
import os
import random
import shutil
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from experiments.common import ROOT, file_hash, git_state
from experiments.grpo.config import (
    hash_weights,
    load_config,
    resolve_path,
    validate_adapter_artifact,
    validate_model_artifact,
    validate_reward_inputs,
)
from experiments.grpo.runtime import BudgetExceeded, check_work_budget

logger = logging.getLogger(__name__)
_DIRECTIONS = {"up", "down", "left", "right"}


def _load_incoming_adapter(model: Any, adapter_path: Path) -> Any:
    """Attach one existing LoRA adapter as trainable PEFT parameters."""
    from peft import PeftModel

    return PeftModel.from_pretrained(model, adapter_path, is_trainable=True)


def parse_direction(completion: Any) -> str | None:
    """Parse one strict JSON direction completion without repairing its text.

    Args:
        completion: Raw string or TRL chat completion representation.

    Returns:
        A recognized direction, or ``None`` for malformed or extra content.
    """
    if isinstance(completion, list):
        if len(completion) != 1 or not isinstance(completion[0], dict):
            return None
        completion = completion[0].get("content")
    if not isinstance(completion, str):
        return None
    try:
        parsed = json.loads(completion, object_pairs_hook=_unique_json_object)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    if not isinstance(parsed, dict) or set(parsed) != {"direction"}:
        return None
    direction = parsed["direction"]
    if not isinstance(direction, str) or direction not in _DIRECTIONS:
        return None
    return direction


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a JSON object while rejecting repeated keys."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _completion_text(completion: Any) -> str:
    """Return raw completion text for audit records."""
    if isinstance(completion, list) and len(completion) == 1 and isinstance(completion[0], dict):
        completion = completion[0].get("content")
    return completion if isinstance(completion, str) else repr(completion)


def make_reward_functions(
    tables: dict[str, dict[str, Any]],
    invalid_penalty: float,
    reward_field: str = "candidate_reward",
    audit_path: Path | None = None,
) -> tuple[Callable[..., list[float]], Callable[..., list[float]]]:
    """Create separated gameplay and protocol reward functions.

    Args:
        tables: Prepared reward rows keyed by board hash.
        invalid_penalty: Negative reward for malformed or illegal output.
        reward_field: Prepared action field used for the gameplay reward.
        audit_path: Optional JSONL destination for raw sampled completions.

    Returns:
        Gameplay-score and protocol-penalty functions for TRL.
    """
    def components(completion: Any, board_hash: str) -> tuple[str | None, float, float, bool]:
        direction = parse_direction(completion)
        table = tables[board_hash]
        actions = table["actions"]
        valid = direction is not None and direction in actions
        gameplay = float(actions[direction][reward_field]) if valid and direction is not None else 0.0
        protocol = 0.0 if valid else invalid_penalty
        return direction, gameplay, protocol, valid

    def gameplay_reward(completions: Sequence[Any], board_hash: Sequence[str], **kwargs: Any) -> list[float]:
        """Return the cached board/action reward for each raw completion."""
        del kwargs
        return [components(completion, board_id)[1] for completion, board_id in zip(completions, board_hash)]

    def protocol_reward(completions: Sequence[Any], board_hash: Sequence[str], **kwargs: Any) -> list[float]:
        """Penalize malformed JSON and directions absent from the legal table."""
        details = [components(completion, board_id) for completion, board_id in zip(completions, board_hash)]
        if audit_path is not None:
            sample_ids = kwargs.get("sample_id", board_hash)
            grouped: dict[str, list[tuple[str, Any, tuple[str | None, float, float, bool]]]] = defaultdict(list)
            for board_id, sample_id, completion, detail in zip(
                board_hash, sample_ids, completions, details, strict=True
            ):
                grouped[sample_id].append((board_id, completion, detail))
            with audit_path.open("a") as stream:
                for sample_id, group in grouped.items():
                    board_id = group[0][0]
                    table = tables[board_id]
                    q_values = [float(value["q_mean"]) for value in table["actions"].values()]
                    geometry = [float(value["corner"]) for value in table["actions"].values()]
                    records = [
                        {
                            "board_hash": board_id,
                            "completion": _completion_text(completion),
                            "direction": direction,
                            "gameplay_reward": gameplay,
                            "protocol_penalty": penalty,
                            "valid": valid,
                            "q_mean": table["actions"][direction]["q_mean"] if valid and direction else None,
                        }
                        for _, completion, (direction, gameplay, penalty, valid) in group
                    ]
                    group_rewards = [value[2][1] + value[2][2] for value in group]
                    sampled_actions = [table["actions"][value[2][0]] for value in group if value[2][3]]
                    sampled_q = [float(action["q_mean"]) for action in sampled_actions]
                    sampled_corner = [float(action["corner"]) for action in sampled_actions]
                    corner_signal = (
                        len(sampled_actions) == len(group) and len(sampled_q) > 1
                        and max(sampled_q) == min(sampled_q)
                        and max(sampled_corner) != min(sampled_corner)
                        and max(group_rewards) != min(group_rewards)
                        and reward_field == "candidate_reward"
                    )
                    stream.write(json.dumps({
                        "board_hash": board_id,
                        "sample_id": sample_id,
                        "samples": records,
                        "group_size": len(group),
                        "valid_action_diversity": len({value[2][0] for value in group if value[2][3]}),
                        "reward_spread": max(group_rewards) - min(group_rewards),
                        "zero_q_spread": max(q_values) == min(q_values),
                        "legal_q_span": max(q_values) - min(q_values),
                        "corner_varies": max(geometry) != min(geometry),
                        "sampled_q_span": max(sampled_q) - min(sampled_q) if sampled_q else None,
                        "corner_only_spread": corner_signal,
                        "completion_token_logprobs": "recorded before optimizer updates in behavior_logprobs.jsonl",
                    }, sort_keys=True) + "\n")
        return [detail[2] for detail in details]

    return gameplay_reward, protocol_reward


def make_dataset_rows(prompts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert prepared board prompts to TRL chat-prompt rows.

    Args:
        prompts: Verified records from the preparation pipeline.

    Returns:
        Rows containing a chat prompt and board hash used by reward functions.
    """
    return [
        {"prompt": row["messages"], "board_hash": row["board_hash"], "sample_id": f"{index}:{row['board_hash']}"}
        for index, row in enumerate(prompts)
    ]


def build_training_objects(
    config: dict[str, Any],
    rows: list[dict[str, Any]],
    reward_functions: list[Callable[..., list[float]]],
    output_path: Path,
    modules: dict[str, Any] | None = None,
) -> tuple[Any, Any]:
    """Load the selected model backend and construct a TRL GRPOTrainer.

    Args:
        config: Validated run configuration.
        rows: Prompt dataset rows.
        reward_functions: Independent gameplay and protocol rewards.
        output_path: New adapter output directory.
        modules: Optional injected dependencies for light-weight tests.

    Returns:
        A trainer and the tokenizer used for chat prompting.

    Raises:
        RuntimeError: If the selected accelerator or dependencies are unavailable.
    """
    if modules is None:
        try:
            import torch
        except ImportError as error:
            raise RuntimeError("Install experiments/grpo_mps (Mac) or experiments/grpo (CUDA)") from error
        device = config.get("device", "cuda")
        if device == "mps":
            if config["backend"] != "trl":
                raise RuntimeError("Unsloth does not implement GRPO on MLX; select backend='trl' for MPS")
            if not torch.backends.mps.is_available():
                raise RuntimeError("The selected Mac GPU is unavailable: PyTorch MPS is required")
            model_dtype = torch.float32
        else:
            if not torch.cuda.is_available():
                raise RuntimeError("The selected CUDA GPU is unavailable")
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("This CUDA run requires BF16 support")
            model_dtype = torch.bfloat16
        torch.manual_seed(config["seed"])
        if device == "cuda":
            torch.cuda.manual_seed_all(config["seed"])

        peft_config = None
        if config["backend"] == "unsloth":
            # Unsloth patches model loading and must initialize before TRL/Transformers.
            from unsloth import FastLanguageModel
            from datasets import Dataset
            from trl import GRPOConfig, GRPOTrainer

            _require_pinned_unsloth_stack()
            model_path = resolve_path(config["model_path"])
            incoming_adapter = config.get("incoming_adapter_path")
            # The exported Transformers-5 tokenizer config stores unnamed tokens
            # as a list. Point Unsloth at a temporary normalized copy; the model
            # and original tokenizer artifacts remain untouched.
            with _unsloth_tokenizer_compat_dir(model_path) as tokenizer_dir:
                if incoming_adapter:
                    with _unsloth_adapter_compat_dir(resolve_path(incoming_adapter), model_path) as adapter_dir:
                        model, _ = FastLanguageModel.from_pretrained(
                            model_name=str(adapter_dir),
                            tokenizer_name=str(tokenizer_dir),
                            max_seq_length=config["max_prompt_length"] + config["max_completion_length"],
                            load_in_4bit=False,
                            dtype=torch.bfloat16,
                            fast_inference=False,
                            local_files_only=True,
                            trust_remote_code=False,
                        )
                else:
                    model, _ = FastLanguageModel.from_pretrained(
                        model_name=str(model_path),
                        tokenizer_name=str(tokenizer_dir),
                        max_seq_length=config["max_prompt_length"] + config["max_completion_length"],
                        load_in_4bit=False,
                        dtype=torch.bfloat16,
                        fast_inference=False,
                        local_files_only=True,
                        trust_remote_code=False,
                    )
            if not incoming_adapter:
                model = FastLanguageModel.get_peft_model(
                    model,
                    r=config["lora_rank"],
                    target_modules=config["target_modules"],
                    lora_alpha=config["lora_alpha"],
                    lora_dropout=config["lora_dropout"],
                    bias="none",
                    use_gradient_checkpointing="unsloth",
                    random_state=config["seed"],
                )
            else:
                # Loading an adapter directory with Unsloth's loader takes the
                # PEFT adapter path and restores it trainable; don't create a
                # second LoRA module over it.
                FastLanguageModel.for_training(model)
            from experiments.grpo.tokenization import load_tokenizer
            tokenizer = load_tokenizer(model_path)
        else:
            from datasets import Dataset
            from peft import LoraConfig
            from transformers import AutoModelForCausalLM
            from trl import GRPOConfig, GRPOTrainer
            from experiments.grpo.tokenization import load_tokenizer

            model_path = resolve_path(config["model_path"])
            tokenizer = load_tokenizer(model_path)
            model = AutoModelForCausalLM.from_pretrained(
                model_path, local_files_only=True, torch_dtype=model_dtype,
                attn_implementation="sdpa", trust_remote_code=False,
                device_map=None,
            )
            incoming_adapter = config.get("incoming_adapter_path")
            if incoming_adapter:
                model = _load_incoming_adapter(model, resolve_path(incoming_adapter))
            else:
                peft_config = LoraConfig(
                    r=config["lora_rank"], lora_alpha=config["lora_alpha"],
                    lora_dropout=config["lora_dropout"], target_modules=config["target_modules"],
                    bias="none", task_type="CAUSAL_LM",
                )
        dataset = Dataset.from_list(rows)
    else:
        # Test seam: injected constructor factories avoid all ML imports and allocations.
        peft_config = None
        torch = modules.get("torch")
        Dataset = modules["Dataset"]
        GRPOConfig = modules["GRPOConfig"]
        GRPOTrainer = modules["GRPOTrainer"]
        model, tokenizer = modules["load_model"](config)
        dataset = Dataset.from_list(rows)
        if config["backend"] == "trl":
            if config.get("incoming_adapter_path"):
                load_adapter = modules.get("load_adapter")
                if not callable(load_adapter):
                    raise RuntimeError("Injected incoming-adapter builds require a load_adapter factory")
                model = load_adapter(model, config)
            else:
                peft_config = modules["peft_config"](config)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    kwargs: dict[str, Any] = {
        "output_dir": str(output_path),
        "run_name": config["run_name"],
        "learning_rate": config["learning_rate"],
        "max_steps": config["max_steps"],
        "per_device_train_batch_size": config.get("per_device_train_batch_size", config["num_generations"]),
        "gradient_accumulation_steps": config["gradient_accumulation_steps"],
        "num_generations": config["num_generations"],
        "num_iterations": config.get("num_iterations", 1),
        "max_completion_length": config["max_completion_length"],
        "temperature": config["temperature"],
        "top_p": config["top_p"],
        "top_k": 0,
        "generation_kwargs": {"do_sample": True},
        "beta": config["beta"],
        "scale_rewards": config["reward_scale_mode"],
        "loss_type": "grpo",
        "use_vllm": False,
        "disable_dropout": True,
        "repetition_penalty": 1.0,
        "multi_objective_aggregation": "sum_then_normalize",
        "bf16": config.get("device", "cuda") == "cuda",
        "fp16": False,
        "optim": "adamw_torch",
        "use_liger_kernel": False,
        "torch_compile": False,
        "dataloader_pin_memory": config.get("device", "cuda") != "mps",
        "gradient_checkpointing": True,
        "logging_steps": config["logging_steps"],
        "save_steps": config["save_steps"],
        "save_total_limit": config["save_total_limit"],
        "report_to": "none",
        "remove_unused_columns": False,
        "seed": config["seed"],
        "data_seed": config["seed"],
        "chat_template_kwargs": {"enable_thinking": False},
    }
    _validate_prompt_lengths(tokenizer, rows, config["max_prompt_length"])
    training_args = GRPOConfig(**kwargs)
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_functions,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config if config["backend"] == "trl" else None,
    )
    if modules is None:
        _validate_effective_grpo_batch(config, trainer)
    if modules is None and trainer.accelerator.device.type != config.get("device", "cuda"):
        raise RuntimeError(f"Requested {config.get('device', 'cuda')}, got {trainer.accelerator.device}")
    return trainer, tokenizer


def _validate_effective_grpo_batch(config: dict[str, Any], trainer: Any) -> None:
    """Reject any backend rewrite that changes the configured prompt-group reuse."""
    args = trainer.args
    expected = {
        "per_device_train_batch_size": int(config.get(
            "per_device_train_batch_size", config["num_generations"],
        )),
        "gradient_accumulation_steps": int(config["gradient_accumulation_steps"]),
        "num_generations": int(config["num_generations"]),
        "num_iterations": int(config.get("num_iterations", 1)),
    }
    observed = {
        "per_device_train_batch_size": int(args.per_device_train_batch_size),
        "gradient_accumulation_steps": int(args.gradient_accumulation_steps),
        "num_generations": int(trainer.num_generations),
        "num_iterations": int(trainer.num_iterations),
    }
    if observed != expected:
        raise RuntimeError(f"Trainer changed configured GRPO batch semantics: {observed} != {expected}")
    expected_generation_batch = (
        expected["per_device_train_batch_size"]
        * expected["gradient_accumulation_steps"]
        * int(args.world_size)
    )
    if int(args.generation_batch_size) != expected_generation_batch:
        raise RuntimeError(
            "Trainer generation_batch_size differs from the configured effective batch: "
            f"{args.generation_batch_size} != {expected_generation_batch}"
        )


def _require_pinned_unsloth_stack() -> None:
    """Fail early when the private GRPO hook stack differs from the audited pins."""
    expected = {"trl": "0.27.1", "unsloth": "2026.10.5"}
    for package, wanted in expected.items():
        try:
            actual = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError as error:
            raise RuntimeError(f"Unsloth training requires pinned {package}=={wanted}") from error
        if actual != wanted:
            raise RuntimeError(
                f"Unsloth GRPO compatibility was audited for {package}=={wanted}; found {actual}"
            )


class _TokenizerCompatDirectory:
    """Context manager for Unsloth's tokenizer loader without artifact mutation."""

    def __init__(self, source: Path):
        self.source = source
        self.temp: tempfile.TemporaryDirectory[str] | None = None

    def __enter__(self) -> Path:
        config_path = self.source / "tokenizer_config.json"
        saved = json.loads(config_path.read_text())
        if not isinstance(saved.get("extra_special_tokens"), list):
            return self.source
        tokens = saved["extra_special_tokens"]
        if any(not isinstance(token, str) for token in tokens):
            raise ValueError("Expected string values in exported extra_special_tokens")
        self.temp = tempfile.TemporaryDirectory(prefix="grpo-tokenizer-")
        target = Path(self.temp.name)
        for path in self.source.iterdir():
            if path.name != "tokenizer_config.json" and path.is_file():
                try:
                    (target / path.name).symlink_to(path.resolve())
                except OSError:
                    shutil.copy2(path, target / path.name)
        saved["extra_special_tokens"] = {}
        saved["additional_special_tokens"] = tokens
        (target / "tokenizer_config.json").write_text(json.dumps(saved))
        return target

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if self.temp is not None:
            self.temp.cleanup()


def _unsloth_tokenizer_compat_dir(model_path: Path) -> _TokenizerCompatDirectory:
    """Return an ephemeral canonical-tokenizer view for Unsloth's loader."""
    return _TokenizerCompatDirectory(model_path)


class _AdapterCompatDirectory:
    """Expose adapter weights with a host-correct base path without mutation."""

    def __init__(self, source: Path, model_path: Path):
        self.source = source
        self.model_path = model_path
        self.temp: tempfile.TemporaryDirectory[str] | None = None

    def __enter__(self) -> Path:
        self.temp = tempfile.TemporaryDirectory(prefix="grpo-adapter-")
        target = Path(self.temp.name)
        for path in self.source.iterdir():
            destination = target / path.name
            if path.name == "adapter_config.json":
                config = json.loads(path.read_text())
                config["base_model_name_or_path"] = str(self.model_path.resolve())
                destination.write_text(json.dumps(config))
            elif path.is_file():
                try:
                    destination.symlink_to(path.resolve())
                except OSError:
                    shutil.copy2(path, destination)
        if not (target / "adapter_config.json").is_file():
            raise FileNotFoundError(f"Incoming adapter config is missing: {self.source}")
        return target

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if self.temp is not None:
            self.temp.cleanup()


def _unsloth_adapter_compat_dir(adapter_path: Path, model_path: Path) -> _AdapterCompatDirectory:
    """Return a temporary PEFT adapter view with the active base-model path."""
    return _AdapterCompatDirectory(adapter_path, model_path)


def install_behavior_likelihood_recorder(
    trainer: Any,
    rows: list[dict[str, Any]],
    output_path: Path,
    *,
    generation_start: int = 0,
) -> dict[str, int]:
    """Record behavior likelihoods before any optimizer update.

    Recompute one forward pass after the pinned TRL generation/reward method
    returns. Joining by input row and masks preserves duplicate completions on
    different boards, regardless of the later optimization batch ordering.
    Top-p/top-k filtering is disabled so temperature-adjusted model logprobs
    describe the sampling distribution exactly.

    Args:
        trainer: Constructed TRL 0.27.1 trainer.
        rows: Prepared dataset rows (retained for API compatibility).
        output_path: Destination for generated IDs and token log probabilities.
        generation_start: Next generation ID restored from a saved checkpoint.

    Raises:
        RuntimeError: If the pinned scoring API or sampling settings differ.
    """
    del rows
    if not hasattr(trainer, "_generate_and_score_completions") or not hasattr(
        trainer, "_get_per_token_logps_and_entropies"
    ):
        raise RuntimeError("Behavior logging requires the pinned TRL 0.27.1 API")
    if trainer.top_p != 1.0 or trainer.top_k not in (None, 0, -1):
        raise RuntimeError("Behavior logging requires top_p=1 and disabled top_k")
    if trainer.accelerator.num_processes != 1:
        raise RuntimeError("The initial GRPO behavior logger supports one training process")
    original = trainer._generate_and_score_completions
    generation_state = {"generation_counter": generation_start}

    def audited_generate_and_score(inputs: list[dict[str, Any]]) -> Any:
        import torch

        output = original(inputs)
        ids = torch.cat([output["prompt_ids"], output["completion_ids"]], dim=1)
        mask = torch.cat([output["prompt_mask"], output["completion_mask"]], dim=1)
        with torch.no_grad():
            result = trainer._get_per_token_logps_and_entropies(
                trainer.model, ids, mask, output["completion_ids"].size(1),
                batch_size=trainer.args.per_device_train_batch_size,
            )
        logps = result[0] if isinstance(result, tuple) else result["logps"]
        values = logps.detach().float().cpu().tolist()
        completions = output["completion_ids"].detach().cpu().tolist()
        completion_masks = output["completion_mask"].detach().cpu().tolist()
        prompts = output["prompt_ids"].detach().cpu().tolist()
        prompt_masks = output["prompt_mask"].detach().cpu().tolist()
        with output_path.open("a") as stream:
            for index, (row, prompt, prompt_mask, tokens, token_mask, scores) in enumerate(zip(
                inputs, prompts, prompt_masks, completions, completion_masks, values, strict=True
            )):
                token_ids = [token for token, keep in zip(tokens, token_mask, strict=True) if keep]
                token_logps = [score for score, keep in zip(scores, token_mask, strict=True) if keep]
                stream.write(json.dumps({
                    "generation_id": generation_state["generation_counter"],
                    "sample_index": index,
                    "sample_id": row.get("sample_id"),
                    "board_hash": row["board_hash"],
                    "prompt_token_ids": [token for token, keep in zip(prompt, prompt_mask, strict=True) if keep],
                    "completion_token_ids": token_ids,
                    "behavior_token_logprobs": token_logps,
                    "behavior_sequence_logprob": sum(token_logps),
                    "behavior_distribution": {
                        "temperature": trainer.temperature, "top_p": trainer.top_p,
                        "top_k": trainer.top_k, "sampling": "on-policy Transformers generate",
                    },
                }, sort_keys=True) + "\n")
        generation_state["generation_counter"] += 1
        return output

    trainer._generate_and_score_completions = audited_generate_and_score
    return generation_state


def restore_audit_logs(output_path: Path, checkpoint_path: Path) -> int:
    """Truncate append-only audits to the exact checkpointed byte cursors.

    Any records written after the latest trainer checkpoint are discarded,
    because that checkpoint cannot resume from their policy/RNG state.
    """
    cursor_path = checkpoint_path / "audit_cursors.json"
    if not cursor_path.is_file():
        raise ValueError(f"Checkpoint has no audit cursor: {cursor_path}")
    cursors = json.loads(cursor_path.read_text())
    for filename in ("completions.jsonl", "behavior_logprobs.jsonl"):
        entry = cursors.get("files", {}).get(filename)
        if (not isinstance(entry, dict) or type(entry.get("bytes")) is not int
                or type(entry.get("lines")) is not int):
            raise ValueError(f"Checkpoint audit cursor is invalid for {filename}")
        path = output_path / filename
        if not path.is_file() or path.stat().st_size < entry["bytes"]:
            raise ValueError(f"Audit log is shorter than checkpoint cursor: {path}")
        with path.open("r+b") as stream:
            stream.truncate(entry["bytes"])
        if path.read_bytes().count(b"\n") != entry["lines"]:
            raise ValueError(f"Audit log line cursor differs from checkpoint: {path}")
    generation_counter = cursors.get("generation_counter")
    if type(generation_counter) is not int or generation_counter < 0:
        raise ValueError("Checkpoint generation counter is invalid")
    return generation_counter


def truncate_audit_logs(output_path: Path) -> None:
    """Clear audit rows when explicitly restarting optimizer state from scratch."""
    for name in ("completions.jsonl", "behavior_logprobs.jsonl"):
        path = output_path / name
        if path.exists():
            path.write_bytes(b"")


def _cpu_tree(value: Any) -> Any:
    """Copy buffered TRL inputs to CPU while preserving their container shape."""
    import torch

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported object in TRL generation buffer: {type(value).__name__}")


def _device_tree(value: Any, device: Any) -> Any:
    """Move restored buffered TRL tensors to the trainer's accelerator device."""
    import torch

    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _device_tree(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_device_tree(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_device_tree(item, device) for item in value)
    return value


def _grpo_resume_settings(trainer: Any) -> dict[str, int]:
    """Capture the pinned TRL buffering dimensions needed for an exact resume."""
    args = trainer.args
    return {
        "steps_per_generation": int(args.steps_per_generation),
        "num_iterations": int(trainer.num_iterations),
        "gradient_accumulation_steps": int(args.gradient_accumulation_steps),
        "per_device_train_batch_size": int(args.per_device_train_batch_size),
        "num_generations": int(trainer.num_generations),
        "generation_batch_size": int(args.generation_batch_size),
        "world_size": int(args.world_size),
    }


def _write_torch_atomic(path: Path, value: dict[str, Any]) -> None:
    """Publish a torch checkpoint payload atomically beside its destination."""
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def complete_training_checkpoints(output_path: Path) -> list[Path]:
    """List checkpoints with committed full trainer and GRPO reuse state."""
    complete: list[Path] = []
    for checkpoint in output_path.glob("checkpoint-*"):
        if not checkpoint.is_dir():
            continue
        commit_path = checkpoint / "resume_commit.json"
        if not commit_path.is_file():
            continue
        try:
            commit = json.loads(commit_path.read_text())
            files = commit["files"]
            for filename in ("audit_cursors.json", "grpo_resume_state.pt", "training_identity.json"):
                path = checkpoint / filename
                record = files[filename]
                if (not path.is_file() or path.stat().st_size != record["bytes"]
                        or file_hash(path) != record["sha256"]):
                    raise ValueError("Committed resume payload changed")
            required = set(commit["required_trainer_files"])
            required.update(("trainer_state.json", "optimizer.pt", "scheduler.pt"))
            if not any((checkpoint / name).is_file() for name in (
                "adapter_model.safetensors", "model.safetensors", "pytorch_model.bin",
                "model.safetensors.index.json", "pytorch_model.bin.index.json",
            )):
                raise ValueError("Checkpoint model weights are missing")
            if any(not (checkpoint / name).is_file() for name in required):
                raise ValueError("Checkpoint trainer state is incomplete")
            saved_step = json.loads((checkpoint / "trainer_state.json").read_text()).get("global_step")
            if saved_step != commit.get("global_step"):
                raise ValueError("Checkpoint global step differs from resume commit")
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
        complete.append(checkpoint)
    def checkpoint_step(path: Path) -> int:
        try:
            return int(path.name.removeprefix("checkpoint-"))
        except ValueError:
            return -1

    return sorted(complete, key=checkpoint_step)


def restore_grpo_resume_state(trainer: Any, checkpoint_path: Path) -> None:
    """Restore TRL's generation buffer omitted by upstream Trainer checkpoints."""
    import torch

    committed = {path.resolve() for path in complete_training_checkpoints(checkpoint_path.parent)}
    if checkpoint_path.resolve() not in committed:
        raise ValueError("Checkpoint lacks a valid full trainer and GRPO reuse-state commit")
    commit = json.loads((checkpoint_path / "resume_commit.json").read_text())
    saved_global_step = json.loads((checkpoint_path / "trainer_state.json").read_text()).get("global_step")
    if type(saved_global_step) is not int or saved_global_step != commit.get("global_step"):
        raise ValueError("Checkpoint global step is invalid")
    state = torch.load(checkpoint_path / "grpo_resume_state.pt", map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("global_step") != saved_global_step:
        raise ValueError("Saved GRPO reuse state has a different global step")
    if state.get("settings") != _grpo_resume_settings(trainer):
        raise ValueError("Saved GRPO generation settings differ from this resume")
    micro_step = state.get("micro_step")
    accumulation = trainer.args.gradient_accumulation_steps
    if type(micro_step) is not int or micro_step != saved_global_step * accumulation:
        raise ValueError("Saved TRL private step is not aligned with optimizer checkpoint")
    buffered_inputs = state.get("buffered_inputs")
    generate_every = trainer.args.steps_per_generation * trainer.num_iterations
    if micro_step % generate_every and buffered_inputs is None:
        raise ValueError("Checkpoint is mid-generation reuse but has no buffered GRPO inputs")
    trainer._step = micro_step
    trainer._buffered_inputs = _device_tree(buffered_inputs, trainer.accelerator.device)


def install_checkpoint_safety_callback(
    trainer: Any,
    output_path: Path,
    generation_state: dict[str, int],
    training_identity: dict[str, Any],
) -> None:
    """Persist audit/reuse state and stop only after a safe checkpoint save."""
    from transformers import TrainerCallback

    class CheckpointSafetyCallback(TrainerCallback):  # type: ignore[misc]
        pending_budget_error: BaseException | None = None

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            try:
                check_work_budget()
            except BudgetExceeded as error:
                self.pending_budget_error = error
                control.should_save = True
            return control

        def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            checkpoint.mkdir(parents=True, exist_ok=True)
            files = {}
            for filename in ("completions.jsonl", "behavior_logprobs.jsonl"):
                path = output_path / filename
                content = path.read_bytes() if path.exists() else b""
                files[filename] = {
                    "bytes": len(content),
                    "lines": content.count(b"\n"),
                }
            _write_json_atomic(checkpoint / "audit_cursors.json", {
                "global_step": state.global_step,
                "generation_counter": generation_state["generation_counter"],
                "files": files,
            })
            _write_json_atomic(checkpoint / "training_identity.json", training_identity)
            micro_step = trainer._step
            accumulation = trainer.args.gradient_accumulation_steps
            if micro_step != state.global_step * accumulation:
                raise RuntimeError("TRL private step is not aligned with the optimizer checkpoint")
            _write_torch_atomic(checkpoint / "grpo_resume_state.pt", {
                "version": 1,
                "global_step": state.global_step,
                "micro_step": micro_step,
                "settings": _grpo_resume_settings(trainer),
                "buffered_inputs": _cpu_tree(trainer._buffered_inputs),
            })
            required_trainer_files = [
                "trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth",
            ]
            model_files = [name for name in (
                "adapter_model.safetensors", "model.safetensors", "pytorch_model.bin",
                "model.safetensors.index.json", "pytorch_model.bin.index.json",
            ) if (checkpoint / name).is_file()]
            if not all((checkpoint / name).is_file() for name in required_trainer_files) or not model_files:
                raise RuntimeError("Upstream Trainer checkpoint is missing full model/optimizer/RNG state")
            required_trainer_files.extend(model_files)
            committed_files = {}
            for name in ("audit_cursors.json", "grpo_resume_state.pt", "training_identity.json"):
                path = checkpoint / name
                committed_files[name] = {"bytes": path.stat().st_size, "sha256": file_hash(path)}
            # This marker is the commit point: a partial save before it is
            # ignored by complete_training_checkpoints and may be restarted.
            _write_json_atomic(checkpoint / "resume_commit.json", {
                "version": 1,
                "global_step": state.global_step,
                "required_trainer_files": required_trainer_files,
                "files": committed_files,
            })
            if self.pending_budget_error is not None:
                raise self.pending_budget_error
            return control

    trainer.add_callback(CheckpointSafetyCallback())


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    """Write JSON through a sibling temporary file to survive interruption."""
    try:
        from experiments.grpo.runtime import atomic_json
    except ImportError:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
        temporary.replace(path)
    else:
        atomic_json(path, value)


def _training_identity(
    config: dict[str, Any],
    model_artifact: dict[str, Any],
    reward_data: Path,
    incoming_adapter: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build a strict resume identity from config and all immutable inputs."""
    immutable = {
        "config": config,
        "model": model_artifact,
        "training_stack": {
            package: _package_version(package)
            for package in ("torch", "transformers", "trl", "datasets", "peft", "unsloth")
        },
        "reward_files": {
            name: file_hash(reward_data / name)
            for name in ("manifest.json", "prompts.jsonl", "reward_table.jsonl", "calibration.jsonl")
        },
        "incoming_adapter": incoming_adapter,
    }
    import hashlib
    digest = hashlib.sha256(
        json.dumps(immutable, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {"sha256": digest, **immutable}


def _validate_incoming_adapter_model_identity(
    adapter: dict[str, Any] | None,
    model_artifact: dict[str, Any],
) -> None:
    """Compare copied adapter provenance with the actual configured base weights."""
    if adapter is None:
        return
    source_model = adapter.get("source_model")
    if source_model is None:
        if not adapter.get("base_locator_matches"):
            raise ValueError("Relocated incoming adapter lacks source model weight identity")
        return
    source_hashes = source_model.get("weight_sha256")
    actual_hashes = model_artifact.get("weight_sha256")
    if not isinstance(source_hashes, dict) or source_hashes != actual_hashes:
        raise ValueError("Incoming adapter source base weights differ from the configured model")
    for key in ("architecture", "model_type", "revision"):
        saved, actual = source_model.get(key), model_artifact.get(key)
        if saved is not None and actual is not None and saved != actual:
            raise ValueError(f"Incoming adapter source base {key} differs from the configured model")


def _package_version(name: str) -> str | None:
    """Return a package version without importing its runtime modules."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _validate_training_reward_contract(config: dict[str, Any], manifest: dict[str, Any]) -> None:
    """Require reward condition and configured coefficients to match preparation."""
    reward_config = manifest.get("config", {})
    score_weight = float(config.get("score_weight", 1.0))
    observed_score_weight = float(reward_config.get("score_weight", 1.0))
    if not math.isclose(score_weight, observed_score_weight, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("Training config score_weight differs from the prepared reward manifest")
    if config["reward_condition"] != "score+corner+emptiness":
        return
    if manifest.get("reward_condition") not in (None, "score+corner+emptiness"):
        raise ValueError("Reward package condition differs from score+corner+emptiness")
    for key in ("corner_weight", "emptiness_weight"):
        expected = float(config.get(key, 0.0))
        observed = float(reward_config.get(key, 0.0))
        if not math.isclose(expected, observed, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"Training config {key} differs from the prepared reward manifest")
    if not math.isclose(float(reward_config.get("snake_weight", 0.0)), 0.0, abs_tol=1e-12):
        raise ValueError("score+corner+emptiness requires snake_weight=0")


def _validate_prompt_lengths(tokenizer: Any, rows: list[dict[str, Any]], limit: int) -> None:
    """Reject any prompt that TRL would truncate before generation.

    Args:
        tokenizer: Loaded tokenizer whose chat template is used by TRL.
        rows: Dataset rows containing system and user chat messages.
        limit: Configured maximum prompt token count.

    Raises:
        ValueError: If a prompt exceeds the configured token limit.
    """
    for index, row in enumerate(rows):
        tokens = tokenizer.apply_chat_template(
            row["prompt"], tokenize=True, add_generation_prompt=True,
            enable_thinking=False,
        )
        if len(tokens) > limit:
            raise ValueError(
                f"Prepared prompt {index} needs {len(tokens)} tokens, limit={limit}; increase max_prompt_length"
            )


def verify_saved_adapter(model: Any, adapter_path: Path) -> dict[str, Any]:
    """Check saved PEFT tensors against the trained model before it is released.

    Args:
        model: Trained PEFT model with only LoRA parameters trainable.
        adapter_path: Directory written by the upstream trainer.

    Returns:
        Exact roundtrip verification and saved tensor count.

    Raises:
        RuntimeError: If tensor keys or values differ from the trained adapter.
    """
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file

    expected = get_peft_model_state_dict(model)
    saved = load_file(str(adapter_path / "adapter_model.safetensors"), device="cpu")
    if set(saved) != set(expected):
        raise RuntimeError("Saved PEFT adapter tensor names differ from the trained model")
    if any(not torch.equal(value.detach().cpu(), saved[name]) for name, value in expected.items()):
        raise RuntimeError("Saved PEFT adapter tensors differ from the trained model")
    return {"exact_tensor_match": True, "tensor_count": len(saved)}


def main() -> None:
    """Validate inputs and train upstream TRL on MPS or CUDA."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("experiments/configs/grpo-corner.json"))
    parser.add_argument("--preflight-only", action="store_true", help="Validate local inputs without importing ML libraries")
    parser.add_argument("--max-steps", type=int, help="Override optimizer steps for a short verification run")
    parser.add_argument("--output", type=Path, help="Override run directory; existing directories are rejected")
    resume_group = parser.add_mutually_exclusive_group()
    resume_group.add_argument(
        "--resume-from-checkpoint", type=Path,
        help="Resume the full trainer state from an exact checkpoint in the existing output run",
    )
    resume_group.add_argument(
        "--restart-incomplete", action="store_true",
        help="Restart an interrupted run from its incoming adapter when it has no full trainer checkpoint",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    if args.max_steps is not None:
        if args.max_steps < 1:
            parser.error("--max-steps must be positive")
        config["max_steps"] = args.max_steps
    model_path = resolve_path(config["model_path"])
    reward_data = resolve_path(config["reward_data"])
    output_path = args.output.resolve() if args.output else resolve_path(config["adapter_path"])
    if not model_path.is_dir():
        raise FileNotFoundError(f"Local SFT model directory not found: {model_path}")
    model_artifact = validate_model_artifact(model_path)
    incoming_adapter = None
    if config.get("incoming_adapter_path"):
        incoming_adapter = validate_adapter_artifact(
            resolve_path(config["incoming_adapter_path"]),
            model_path=model_path,
            lora_rank=config["lora_rank"],
            lora_alpha=config["lora_alpha"],
            target_modules=config["target_modules"],
        )
    prompts, reward_manifest = validate_reward_inputs(
        reward_data, expected_source_type=config.get("expected_prompt_source"),
    )
    _validate_training_reward_contract(config, reward_manifest)
    if output_path.exists() and not args.preflight_only and not args.resume_from_checkpoint and not args.restart_incomplete:
        raise ValueError(f"Adapter output already exists: {output_path}; choose a new adapter_path")
    if args.resume_from_checkpoint and not output_path.is_dir():
        raise ValueError("--resume-from-checkpoint requires the existing run output directory")
    if args.restart_incomplete and not output_path.is_dir():
        raise ValueError("--restart-incomplete requires an existing run output directory")
    preflight = {
        "prompt_rows": len(prompts),
        "reward_manifest_sha256": file_hash(reward_data / "manifest.json"),
        "prompt_sha256": file_hash(reward_data / "prompts.jsonl"),
        "reward_table_sha256": file_hash(reward_data / "reward_table.jsonl"),
        "model_artifact": model_artifact,
        "incoming_adapter": incoming_adapter,
        "training_backend": config["backend"],
        "requested_device": config["device"],
        "model_hash_status": "checkpoint shards are structurally verified; SHA-256 is computed only for a real training run",
    }
    if args.preflight_only:
        print(json.dumps(preflight, indent=2))
        return

    model_artifact["weight_sha256"] = hash_weights(model_path, model_artifact)
    _validate_incoming_adapter_model_identity(incoming_adapter, model_artifact)
    identity = _training_identity(config, model_artifact, reward_data, incoming_adapter)
    checkpoint_path: Path | None = None
    generation_start = 0
    restart_existing_run: dict[str, Any] | None = None
    if args.resume_from_checkpoint:
        checkpoint_path = args.resume_from_checkpoint.resolve()
        if checkpoint_path.parent.resolve() != output_path.resolve() or not checkpoint_path.is_dir():
            raise ValueError("Resume checkpoint must be a direct checkpoint-* child of the configured run")
        if checkpoint_path.resolve() not in {
            path.resolve() for path in complete_training_checkpoints(output_path)
        }:
            raise ValueError("Resume checkpoint has no complete Trainer and GRPO reuse-state commit")
        run_path = output_path / "run.json"
        checkpoint_identity_path = checkpoint_path / "training_identity.json"
        if not run_path.is_file() or not checkpoint_identity_path.is_file():
            raise ValueError("Resume requires run provenance and checkpoint training identity files")
        saved_run = json.loads(run_path.read_text())
        saved_identity = saved_run.get("training_identity", {})
        checkpoint_identity = json.loads(checkpoint_identity_path.read_text())
        if saved_identity.get("sha256") != identity["sha256"]:
            raise ValueError("Saved run config or immutable model/reward/adapter inputs differ from this resume")
        if checkpoint_identity.get("sha256") != identity["sha256"]:
            raise ValueError("Checkpoint was created for different training inputs")
        generation_start = restore_audit_logs(output_path, checkpoint_path)
    elif args.restart_incomplete:
        run_path = output_path / "run.json"
        if not run_path.is_file():
            if any(not path.name.startswith(".run.json.") for path in output_path.iterdir()):
                raise ValueError("Restart requires run provenance; refusing to reuse an unidentified output directory")
            # An empty directory (or an unfinished first atomic JSON write)
            # contains no training work to recover and can be initialized.
        else:
            restart_existing_run = json.loads(run_path.read_text())
            if restart_existing_run.get("training_identity", {}).get("sha256") != identity["sha256"]:
                raise ValueError("Saved run config or immutable model/reward/adapter inputs differ from this restart")
            if restart_existing_run.get("status") == "completed":
                raise ValueError("A completed run cannot be restarted in place")
            if complete_training_checkpoints(output_path):
                raise ValueError("A full trainer checkpoint exists; use --resume-from-checkpoint")
            truncate_audit_logs(output_path)
    elif output_path.exists() and not args.preflight_only:
        raise ValueError(f"Adapter output already exists: {output_path}; choose a new adapter_path")
    tables = {
        row["board_hash"]: row
        for row in (json.loads(line) for line in (reward_data / "reward_table.jsonl").read_text().splitlines())
    }
    output_path.mkdir(parents=True, exist_ok=True)
    if args.resume_from_checkpoint:
        run = json.loads((output_path / "run.json").read_text())
        run["status"] = "resuming"
        run["resume_from_checkpoint"] = str(checkpoint_path)
    elif restart_existing_run is not None:
        run = restart_existing_run
        run["status"] = "restarting"
        run.pop("error", None)
        run.pop("adapter_update", None)
        run.pop("training_metrics", None)
        run.pop("adapter_save_verification", None)
        run.pop("resume_from_checkpoint", None)
    else:
        run = {
            "config": config,
            "config_sha256": file_hash(args.config),
            "training_identity": identity,
            "git": git_state(),
            "model": {
                "path": str(model_path), "id": config["model_id"], "revision": config["model_revision"],
                **model_artifact,
            },
            "incoming_adapter": incoming_adapter,
            "reward_manifest": reward_manifest,
            "preflight": preflight,
            "generation": {
                "backend": "transformers_generate_via_trl",
                "constrained_sampling": False,
                "temperature": config["temperature"], "top_p": config["top_p"], "top_k": 0,
                "num_generations": config["num_generations"],
                "completion_log_probabilities": "Exact sampled token IDs and temperature-adjusted per-token and sequence log-probabilities are persisted to behavior_logprobs.jsonl using the pinned TRL 0.27.1 scoring helper.",
            },
            "seed": config["seed"],
            "versions": {},
            "status": "starting",
        }
    _write_json_atomic(output_path / "run.json", run)
    package_names = ["torch", "transformers", "trl", "datasets", "peft"]
    if config["backend"] == "unsloth":
        package_names.append("unsloth")
    run["versions"] = {
        name: importlib.metadata.version(name)
        for name in package_names
        if _has_distribution(name)
    }
    random.seed(config["seed"])
    audit_path = output_path / "completions.jsonl"
    reward_field = "score_only_reward" if config["reward_condition"] == "score-only" else "candidate_reward"
    reward_functions = list(make_reward_functions(
        tables, config["invalid_penalty"], reward_field, audit_path,
    ))
    try:
        trainer, tokenizer = build_training_objects(
            config, make_dataset_rows(prompts), reward_functions, output_path
        )
        generation_state = install_behavior_likelihood_recorder(
            trainer, make_dataset_rows(prompts), output_path / "behavior_logprobs.jsonl",
            generation_start=generation_start,
        )
        install_checkpoint_safety_callback(trainer, output_path, generation_state, identity)
        run["runtime"] = {
            "trainer_class": f"{type(trainer).__module__}.{type(trainer).__name__}",
            "device": str(trainer.accelerator.device),
            "dtype": str(next(trainer.model.parameters()).dtype),
            "optimizer": str(trainer.args.optim),
        }
        initial_adapter = {
            name: value.detach().float().cpu().clone()
            for name, value in trainer.model.named_parameters() if value.requires_grad
        }
        if not initial_adapter or any("lora_" not in name for name in initial_adapter):
            raise RuntimeError("Expected a frozen SFT model with trainable GRPO LoRA parameters only")
        run["status"] = "running"
        _write_json_atomic(output_path / "run.json", run)
        started = time.perf_counter()
        if checkpoint_path:
            restore_grpo_resume_state(trainer, checkpoint_path)
            trainer.train(resume_from_checkpoint=str(checkpoint_path))
        else:
            trainer.train()
        trainer.save_model(str(output_path / "adapter"))
        tokenizer.save_pretrained(str(output_path / "adapter"))
        delta_squared = sum(
            float(((value.detach().float().cpu() - initial_adapter[name]) ** 2).sum().item())
            for name, value in trainer.model.named_parameters() if name in initial_adapter
        )
        if not math.isfinite(delta_squared):
            raise RuntimeError("The trained LoRA contains a non-finite parameter update")
        run["adapter_update"] = {
            "parameter_tensors": len(initial_adapter),
            "delta_l2": delta_squared ** 0.5,
            "nonzero": delta_squared > 0,
        }
        run["training_metrics"] = trainer.state.log_history
        run["adapter_save_verification"] = verify_saved_adapter(trainer.model, output_path / "adapter")
        run["status"] = "completed"
        run["elapsed_seconds"] = time.perf_counter() - started
    except Exception as error:
        if isinstance(error, BudgetExceeded):
            run.update(status="budget_stopped", error=str(error))
            raise SystemExit(75) from error
        run.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    except KeyboardInterrupt:
        run["status"] = "interrupted"
        raise
    finally:
        _write_json_atomic(output_path / "run.json", run)
    print(json.dumps({"status": run["status"], "runtime": run["runtime"],
                      "adapter_update": run["adapter_update"],
                      "adapter_save_verification": run["adapter_save_verification"]}, indent=2))


def _has_distribution(name: str) -> bool:
    """Return whether an installed package has distribution metadata."""
    try:
        importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
