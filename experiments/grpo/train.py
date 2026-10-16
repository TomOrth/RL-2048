"""Run a local Transformers/Unsloth GRPO experiment over prepared 2048 boards."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import logging
import math
import random
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from experiments.common import ROOT, file_hash, git_state, write_json
from experiments.grpo.config import (
    hash_weights,
    load_config,
    resolve_path,
    validate_model_artifact,
    validate_reward_inputs,
)

logger = logging.getLogger(__name__)
_DIRECTIONS = {"up", "down", "left", "right"}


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

            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=str(resolve_path(config["model_path"])),
                max_seq_length=config["max_prompt_length"] + config["max_completion_length"],
                load_in_4bit=False,
                dtype=torch.bfloat16,
                fast_inference=False,
                local_files_only=True,
                trust_remote_code=False,
            )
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
            peft_config = LoraConfig(
                r=config["lora_rank"], lora_alpha=config["lora_alpha"],
                lora_dropout=config["lora_dropout"], target_modules=config["target_modules"],
                bias="none", task_type="CAUSAL_LM",
            )
        dataset = Dataset.from_list(rows)
    else:
        # Test seam: injected constructor factories avoid all ML imports and allocations.
        torch = modules.get("torch")
        Dataset = modules["Dataset"]
        GRPOConfig = modules["GRPOConfig"]
        GRPOTrainer = modules["GRPOTrainer"]
        model, tokenizer = modules["load_model"](config)
        dataset = Dataset.from_list(rows)
        if config["backend"] == "trl":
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
    if modules is None and trainer.accelerator.device.type != config.get("device", "cuda"):
        raise RuntimeError(f"Requested {config.get('device', 'cuda')}, got {trainer.accelerator.device}")
    return trainer, tokenizer


def install_behavior_likelihood_recorder(
    trainer: Any,
    rows: list[dict[str, Any]],
    output_path: Path,
) -> None:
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
    generation_counter = 0

    def audited_generate_and_score(inputs: list[dict[str, Any]]) -> Any:
        nonlocal generation_counter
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
                    "generation_id": generation_counter,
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
        generation_counter += 1
        return output

    trainer._generate_and_score_completions = audited_generate_and_score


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
    prompts, reward_manifest = validate_reward_inputs(
        reward_data, expected_source_type=config.get("expected_prompt_source"),
    )
    if output_path.exists() and not args.preflight_only:
        raise ValueError(f"Adapter output already exists: {output_path}; choose a new adapter_path")
    preflight = {
        "prompt_rows": len(prompts),
        "reward_manifest_sha256": file_hash(reward_data / "manifest.json"),
        "prompt_sha256": file_hash(reward_data / "prompts.jsonl"),
        "reward_table_sha256": file_hash(reward_data / "reward_table.jsonl"),
        "model_artifact": model_artifact,
        "training_backend": config["backend"],
        "requested_device": config["device"],
        "model_hash_status": "checkpoint shards are structurally verified; SHA-256 is computed only for a real training run",
    }
    if args.preflight_only:
        print(json.dumps(preflight, indent=2))
        return

    model_artifact["weight_sha256"] = hash_weights(model_path, model_artifact)
    tables = {
        row["board_hash"]: row
        for row in (json.loads(line) for line in (reward_data / "reward_table.jsonl").read_text().splitlines())
    }
    output_path.mkdir(parents=True)
    run = {
        "config": config,
        "config_sha256": file_hash(args.config),
        "git": git_state(),
        "model": {
            "path": str(model_path), "id": config["model_id"], "revision": config["model_revision"],
            **model_artifact,
        },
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
    write_json(output_path / "run.json", run)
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
        install_behavior_likelihood_recorder(
            trainer, make_dataset_rows(prompts), output_path / "behavior_logprobs.jsonl"
        )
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
        write_json(output_path / "run.json", run)
        started = time.perf_counter()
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
        run.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    except KeyboardInterrupt:
        run["status"] = "interrupted"
        raise
    finally:
        write_json(output_path / "run.json", run)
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
