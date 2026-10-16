"""Native MLX GRPO over exact categorical legal-action policies."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Any, cast

from experiments.common import file_hash, git_state, write_json
from experiments.grpo.config import hash_weights, resolve_path, validate_reward_inputs
from experiments.types import Board, Direction


def load_config(path: Path) -> dict[str, Any]:
    """Load and validate one MLX GRPO run configuration.

    Args:
        path: JSON configuration path.

    Returns:
        Validated configuration mapping.

    Raises:
        ValueError: If a required value or supported setting is invalid.
    """
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError("MLX GRPO config must be a JSON object")
    config = cast(dict[str, Any], value)
    required = {
        "model_path", "sft_adapter_path", "adapter_path", "reward_data",
        "expected_prompt_source", "reward_condition", "run_name", "seed",
        "num_generations", "max_steps", "learning_rate", "temperature",
        "reward_scale_mode", "beta", "clip_epsilon", "max_seq_length",
        "max_grad_norm", "dtype", "save_steps", "logging_steps",
    }
    missing = required - config.keys()
    if missing:
        raise ValueError(f"Missing MLX GRPO config keys: {', '.join(sorted(missing))}")
    if config["expected_prompt_source"] != "openenv_fresh_games":
        raise ValueError("Native MLX GRPO requires fresh OpenEnv training games")
    if config["reward_condition"] not in ("score+corner", "score-only"):
        raise ValueError("reward_condition must be score+corner or score-only")
    if config["reward_scale_mode"] not in ("none", "group", "batch"):
        raise ValueError("reward_scale_mode must be none, group, or batch")
    if config["dtype"] != "float32":
        raise ValueError("Native MLX GRPO currently requires float32 to match evaluation")
    config.setdefault("num_iterations", 2)
    int_fields = ("seed", "num_generations", "max_steps", "max_seq_length", "save_steps", "logging_steps")
    for field in int_fields:
        if type(config[field]) is not int or config[field] < 1:
            raise ValueError(f"{field} must be a positive integer")
    if type(config["num_iterations"]) is not int or config["num_iterations"] < 1:
        raise ValueError("num_iterations must be a positive integer")
    if config["num_generations"] < 2:
        raise ValueError("num_generations must be at least 2")
    float_fields = ("learning_rate", "temperature", "beta", "clip_epsilon", "max_grad_norm")
    for field in float_fields:
        value = config[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{field} must be finite")
    if config["learning_rate"] <= 0 or config["temperature"] <= 0:
        raise ValueError("learning_rate and temperature must be positive")
    if config["beta"] < 0 or not 0 < config["clip_epsilon"] < 1 or config["max_grad_norm"] <= 0:
        raise ValueError("beta must be nonnegative; clip_epsilon in (0, 1); max_grad_norm positive")
    for field in ("model_path", "sft_adapter_path", "adapter_path", "reward_data", "run_name"):
        if not isinstance(config[field], str) or not config[field]:
            raise ValueError(f"{field} must be a nonempty path/name")
    return config


def log_softmax(scores: list[float], temperature: float) -> list[float]:
    """Compute stable categorical log probabilities over legal actions.

    Args:
        scores: Complete-candidate sequence log likelihoods, in legal order.
        temperature: Positive action-level sampling temperature.

    Returns:
        Normalized log probabilities across the supplied candidates.
    """
    if not scores or temperature <= 0:
        raise ValueError("At least one action and a positive temperature are required")
    scaled = [score / temperature for score in scores]
    maximum = max(scaled)
    normalizer = maximum + math.log(sum(math.exp(value - maximum) for value in scaled))
    return [value - normalizer for value in scaled]


def mlx_categorical_logprobs(scores: Any, temperature: float) -> Any:
    """Normalize differentiable MLX candidate scores into an exact action policy.

    Args:
        scores: MLX vector of complete legal-action candidate log likelihoods.
        temperature: Positive action-level sampling temperature.

    Returns:
        Differentiable MLX log probabilities over all candidate actions.
    """
    import mlx.core as mx

    if temperature <= 0:
        raise ValueError("Action temperature must be positive")
    scaled = scores / temperature
    return scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)


def mlx_categorical_grpo_loss(
    scores: Any,
    selected_indices: list[int],
    old_log_probs: list[float],
    advantages: list[float],
    *,
    temperature: float,
    clip_epsilon: float,
    beta: float = 0.0,
    reference_log_probs: Any = None,
) -> Any:
    """Compute differentiable clipped PPO loss over complete legal actions.

    Args:
        scores: Current complete-candidate sequence log likelihoods for every legal action.
        selected_indices: Sampled action indices, including duplicate draws.
        old_log_probs: Frozen behavior categorical log probability for each draw.
        advantages: Frozen centered advantage for each draw.
        temperature: Action-policy temperature used for current and behavior policies.
        clip_epsilon: PPO action-probability ratio clipping radius.
        beta: Weight for exact categorical KL to a frozen reference distribution.
        reference_log_probs: Frozen full legal-action categorical log probabilities.

    Returns:
        Differentiable scalar loss.

    Raises:
        ValueError: If sample vectors are inconsistent or a configured KL lacks reference values.
    """
    import mlx.core as mx

    if not (len(selected_indices) == len(old_log_probs) == len(advantages)) or not selected_indices:
        raise ValueError("PPO sample vectors must have equal nonzero lengths")
    if beta < 0:
        raise ValueError("KL beta must be nonnegative")
    if beta > 0 and reference_log_probs is None:
        raise ValueError("A frozen reference distribution is required when beta is positive")
    current = mlx_categorical_logprobs(scores, temperature)
    indices = mx.array(selected_indices)
    selected_current = mx.take(current, indices, axis=0)
    old = mx.array(old_log_probs, dtype=mx.float32)
    advantage_array = mx.array(advantages, dtype=mx.float32)
    ratio = mx.exp(selected_current - old)
    clipped = mx.clip(ratio, 1 - clip_epsilon, 1 + clip_epsilon)
    loss = -mx.mean(mx.minimum(ratio * advantage_array, clipped * advantage_array))
    if beta > 0:
        probs = mx.exp(current)
        kl = mx.sum(probs * (current - reference_log_probs))
        loss = loss + beta * kl
    return loss


def sample_actions(log_probs: list[float], samples: int, rng: random.Random) -> list[int]:
    """Sample legal-action indices with replacement from their exact policy.

    Args:
        log_probs: Categorical log probabilities over all legal candidates.
        samples: Number of same-state policy draws.
        rng: Dedicated seeded random generator.

    Returns:
        Sampled candidate indices, with duplicates preserved.
    """
    if samples < 1 or not log_probs:
        raise ValueError("samples and legal-action count must be positive")
    weights = [math.exp(value) for value in log_probs]
    return rng.choices(range(len(weights)), weights=weights, k=samples)


def center_rewards(rewards: list[float], mode: str) -> list[float]:
    """Center same-board rewards and optionally normalize their spread.

    Args:
        rewards: Summed candidate reward for each sampled action.
        mode: none, group, or batch scaling.

    Returns:
        Centered advantages; with one prompt, batch and group scales coincide.
    """
    if not rewards:
        raise ValueError("At least one sampled reward is required")
    if mode not in ("none", "group", "batch"):
        raise ValueError("Unknown reward scaling mode")
    mean = statistics.fmean(rewards)
    centered = [reward - mean for reward in rewards]
    if mode == "none":
        return centered
    # One board is deliberately processed per optimizer step, so batch=group.
    std = math.sqrt(statistics.fmean(value * value for value in centered))
    return [value / std for value in centered] if std > 0 else centered


def clipped_surrogate(
    current_log_probs: list[float],
    old_log_probs: list[float],
    advantages: list[float],
    clip_epsilon: float,
) -> float:
    """Evaluate a sequence-level PPO clipped surrogate for categorical actions.

    Args:
        current_log_probs: Current categorical log probabilities for sampled actions.
        old_log_probs: Recorded behavior probabilities from before the update.
        advantages: Group-centered summed-reward advantages.
        clip_epsilon: PPO ratio clipping radius.

    Returns:
        Negative mean clipped policy objective.
    """
    if not (len(current_log_probs) == len(old_log_probs) == len(advantages)) or not advantages:
        raise ValueError("PPO vectors must have equal nonzero lengths")
    losses = []
    for current, old, advantage in zip(current_log_probs, old_log_probs, advantages, strict=True):
        ratio = math.exp(current - old)
        clipped_ratio = min(1 + clip_epsilon, max(1 - clip_epsilon, ratio))
        losses.append(-min(ratio * advantage, clipped_ratio * advantage))
    return statistics.fmean(losses)


def categorical_kl(current_log_probs: list[float], reference_log_probs: list[float]) -> float:
    """Compute exact KL(current || frozen-reference) over legal actions."""
    if len(current_log_probs) != len(reference_log_probs) or not current_log_probs:
        raise ValueError("Current and reference distributions must have equal nonzero lengths")
    return sum(
        math.exp(current) * (current - reference)
        for current, reference in zip(current_log_probs, reference_log_probs, strict=True)
    )


def _model_artifact(model_path: Path) -> dict[str, Any]:
    """Validate the local MLX-compatible SFT model without importing MLX."""
    required = ("config.json", "model.safetensors.index.json", "tokenizer.json", "source.json")
    for name in required:
        if not (model_path / name).is_file():
            raise FileNotFoundError(f"Required local model file is missing: {model_path / name}")
    source = json.loads((model_path / "source.json").read_text())
    config = json.loads((model_path / "config.json").read_text())
    index = json.loads((model_path / "model.safetensors.index.json").read_text())
    if config.get("model_type") != "qwen3" or "Qwen3ForCausalLM" not in config.get("architectures", []):
        raise ValueError("MLX GRPO currently supports the local Qwen3 fused checkpoint")
    weights = index.get("weight_map")
    if not isinstance(weights, dict) or not weights:
        raise ValueError("Safetensors index is missing a weight map")
    shards = sorted({str(name) for name in weights.values()})
    if any(not (model_path / name).is_file() for name in shards):
        raise FileNotFoundError("A model weight shard referenced by the index is missing")
    return {
        "model_id": source.get("id"),
        "model_revision": source.get("revision"),
        "architecture": config["architectures"][0],
        "weight_files": [{"path": name, "bytes": (model_path / name).stat().st_size} for name in shards],
        "metadata_sha256": {name: file_hash(model_path / name) for name in required},
    }


def _adapter_identity(adapter_path: Path) -> dict[str, str]:
    """Hash the selected warm-start adapter files, not checkpoint history."""
    if not adapter_path.is_dir():
        raise FileNotFoundError(f"SFT adapter directory is missing: {adapter_path}")
    required = [adapter_path / "adapter_config.json", adapter_path / "adapters.safetensors"]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"SFT adapter file is missing: {path}")
    return {path.name: file_hash(path) for path in required}


def _validate_lora_compatibility(adapter_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    """Validate optional LoRA overrides against the frozen SFT adapter config."""
    adapter_config = json.loads((adapter_path / "adapter_config.json").read_text())
    lora = adapter_config.get("lora_parameters", {})
    expected = {
        "num_layers": adapter_config.get("num_layers"),
        "lora_rank": lora.get("rank"),
        "lora_scale": lora.get("scale"),
        "lora_dropout": lora.get("dropout"),
        "target_modules": lora.get("keys"),
    }
    for field, actual in expected.items():
        if field in config and config[field] != actual:
            raise ValueError(f"Configured {field}={config[field]!r} differs from SFT adapter {actual!r}")
    return expected


def _reward_tables(reward_data: Path) -> dict[str, dict[str, Any]]:
    """Load the validated prepared action table indexed by board hash."""
    table_path = reward_data / "reward_table.jsonl"
    return {
        row["board_hash"]: row
        for row in (json.loads(line) for line in table_path.read_text().splitlines())
    }


def _tree_norm(tree: Any, mx: Any, tree_flatten: Any) -> float:
    """Calculate an L2 norm for an MLX parameter/gradient tree."""
    total = mx.array(0.0, dtype=mx.float32)
    for _, leaf in tree_flatten(tree):
        total = total + mx.sum(leaf.astype(mx.float32) * leaf.astype(mx.float32))
    mx.eval(total)
    return math.sqrt(float(total.item()))


def _all_finite(tree: Any, mx: Any, tree_flatten: Any) -> bool:
    """Check every gradient leaf before handing it to the optimizer."""
    for _, leaf in tree_flatten(tree):
        mx.eval(leaf)
        if not bool(mx.all(mx.isfinite(leaf)).item()):
            return False
    return True


def _snapshot_adapter(model: Any, mx: Any, tree_flatten: Any, np: Any) -> list[Any]:
    """Copy only trainable LoRA arrays to host for before/after change checks."""
    from experiments.grpo.mlx_policy import adapter_parameters

    mx.eval(model.parameters())
    return [np.asarray(value).copy() for _, value in tree_flatten(adapter_parameters(model))]


def _adapter_delta(before: list[Any], after: list[Any], np: Any) -> dict[str, float]:
    """Summarize actual LoRA parameter movement over the run."""
    delta_sq = 0.0
    before_sq = 0.0
    after_sq = 0.0
    for old, new in zip(before, after, strict=True):
        delta = new - old
        delta_sq += float(np.sum(delta * delta))
        before_sq += float(np.sum(old * old))
        after_sq += float(np.sum(new * new))
    return {
        "lora_l2_before": math.sqrt(before_sq),
        "lora_l2_after": math.sqrt(after_sq),
        "lora_delta_l2": math.sqrt(delta_sq),
    }


def _collector_seeds(manifest: dict[str, Any]) -> list[int]:
    """Extract fresh-game seeds from verified preparation source provenance."""
    for source in manifest.get("sources", []):
        if source.get("role") == "train" and source.get("source_type") == "openenv_fresh_games":
            provenance = source.get("collection_provenance", {})
            seeds = provenance.get("seeds", []) if isinstance(provenance, dict) else []
            return [value for value in seeds if type(value) is int]
    return []


def preflight(config: dict[str, Any]) -> dict[str, Any]:
    """Validate model, SFT adapter, and frozen reward artifacts without MLX."""
    model_path = resolve_path(config["model_path"])
    sft_adapter_path = resolve_path(config["sft_adapter_path"])
    reward_data = resolve_path(config["reward_data"])
    artifact = _model_artifact(model_path)
    adapter_hashes = _adapter_identity(sft_adapter_path)
    lora = _validate_lora_compatibility(sft_adapter_path, config)
    prompts, manifest = validate_reward_inputs(
        reward_data, expected_source_type=config["expected_prompt_source"]
    )
    return {
        "model": artifact,
        "sft_adapter_sha256": adapter_hashes,
        "sft_lora_structure": lora,
        "reward_manifest_sha256": file_hash(reward_data / "manifest.json"),
        "prompt_sha256": file_hash(reward_data / "prompts.jsonl"),
        "reward_table_sha256": file_hash(reward_data / "reward_table.jsonl"),
        "calibration_sha256": file_hash(reward_data / "calibration.jsonl"),
        "prompt_rows": len(prompts),
        "fresh_game_seed_count": len(_collector_seeds(manifest)),
        "mlx_imported": False,
        "base_weight_sha256": "computed only when a real run starts",
    }


def train(
    config: dict[str, Any],
    config_path: Path,
    *,
    max_steps: int | None = None,
    output_override: Path | None = None,
) -> dict[str, Any]:
    """Train a same-board categorical PPO/GRPO policy on native MLX.

    One prompt is processed per step. The trainer samples actions with
    replacement from a categorical softmax over every legal complete JSON+EOS
    candidate, then differentiates through that all-action normalization. This
    is action-level sequence PPO, not token-level unconstrained TRL GRPO.

    Args:
        config: Validated MLX GRPO configuration.
        config_path: Source JSON path for provenance.
        max_steps: Optional positive CLI override for a short run.
        output_override: Optional output-directory override.

    Returns:
        Completed run manifest data.

    Raises:
        RuntimeError: If MLX dependencies are missing or a gradient is non-finite.
        ValueError: If model, adapter, reward data, or sampling inputs disagree.
    """
    steps = config["max_steps"] if max_steps is None else max_steps
    if type(steps) is not int or steps < 1:
        raise ValueError("max_steps override must be a positive integer")
    model_path = resolve_path(config["model_path"])
    sft_adapter_path = resolve_path(config["sft_adapter_path"])
    output_path = output_override or resolve_path(config["adapter_path"])
    reward_data = resolve_path(config["reward_data"])
    if output_path.exists():
        raise FileExistsError(f"Output adapter already exists: {output_path}")
    artifact = _model_artifact(model_path)
    adapter_hashes = _adapter_identity(sft_adapter_path)
    lora_metadata = _validate_lora_compatibility(sft_adapter_path, config)
    prompts, reward_manifest = validate_reward_inputs(
        reward_data, expected_source_type=config["expected_prompt_source"]
    )
    if config.get("model_id") and artifact["model_id"] != config["model_id"]:
        raise ValueError("Local model identifier differs from the configured source model")
    if config.get("model_revision") and artifact["model_revision"] != config["model_revision"]:
        raise ValueError("Local model revision differs from the configured source revision")
    tables = _reward_tables(reward_data)
    reward_field = "score_only_reward" if config["reward_condition"] == "score-only" else "candidate_reward"
    for row in prompts:
        if row["board_hash"] not in tables:
            raise ValueError("Prepared prompt is missing a reward table entry")
        for action in row["legal_moves"]:
            if reward_field not in tables[row["board_hash"]]["actions"][action]:
                raise ValueError(f"Reward table has no {reward_field} for {action}")

    output_path.mkdir(parents=True)
    initial_run: dict[str, Any] = {
        "config": config,
        "config_sha256": file_hash(config_path),
        "git": git_state(),
        "model_path": str(model_path),
        "sft_adapter_path": str(sft_adapter_path),
        "sft_adapter_sha256": adapter_hashes,
        "reward_manifest_sha256": file_hash(reward_data / "manifest.json"),
        "reward_condition": config["reward_condition"],
        "seed": config["seed"],
        "training": {"max_steps": steps, "completed_steps": 0, "status": "starting"},
    }
    write_json(output_path / "run.json", initial_run)
    try:
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        import numpy as np
        from mlx.utils import tree_flatten
    except ImportError as error:
        initial_run["training"].update(
            status="failed", error="Install the Apple Silicon MLX environment before training"
        )
        write_json(output_path / "run.json", initial_run)
        raise RuntimeError("Install the Apple Silicon MLX environment before training") from error

    from experiments.grpo.mlx_policy import candidate_scores, load_policy_model, save_adapters

    random.seed(config["seed"])
    rng = random.Random(config["seed"])
    mx.random.seed(config["seed"])
    try:
        model, tokenizer = load_policy_model(
            model_path, sft_adapter_path, trainable=True, dtype=config["dtype"]
        )
        model.train()
        reference_model = None
        if config["beta"] > 0:
            reference_model, _ = load_policy_model(
                model_path, sft_adapter_path, trainable=False, dtype=config["dtype"]
            )
            reference_model.eval()
        optimizer = optim.Adam(learning_rate=config["learning_rate"])
        before = _snapshot_adapter(model, mx, tree_flatten, np)
        artifact["weight_sha256"] = hash_weights(model_path, artifact)
    except Exception as error:
        initial_run["training"].update(status="failed", error=f"{type(error).__name__}: {error}")
        initial_run["model"] = artifact
        write_json(output_path / "run.json", initial_run)
        raise
    run: dict[str, Any] = {
        "config": config,
        "config_sha256": file_hash(config_path),
        "git": git_state(),
        "model": {**artifact, "path": str(model_path), "sft_adapter_path": str(sft_adapter_path),
                  "sft_adapter_sha256": adapter_hashes, "lora_structure": lora_metadata},
        "reward_manifest_sha256": file_hash(reward_data / "manifest.json"),
        "reward_manifest": reward_manifest,
        "reward_condition": config["reward_condition"],
        "reward_field": reward_field,
        "seed": config["seed"],
        "collector_seeds": _collector_seeds(reward_manifest),
        "sampling": {
            "distribution": "categorical softmax of summed complete assistant JSON+EOS candidate log-likelihoods / action_temperature over all legal actions",
            "action_temperature": config["temperature"],
            "num_generations": config["num_generations"],
            "with_replacement": True,
            "format_constrained_by_construction": True,
            "behavior_likelihoods": "exact categorical log probability of each sampled legal action; saved before each optimizer update",
        },
        "objective": {
            "type": "clipped action-level sequence PPO/GRPO surrogate",
            "ratio": "current categorical action probability / recorded pre-update categorical probability",
            "num_iterations": config["num_iterations"],
            "iteration_note": "Each sampled group is held fixed across inner optimizer updates; iteration 1 starts at ratio 1, later iterations use the frozen behavior probabilities and PPO clipping.",
            "unit_note": "This clips one complete legal action sequence probability, not per-token probabilities as in token-level TRL GRPO.",
            "advantage": "same-board sampled summed reward minus same-board sample mean",
            "reward_scaling": config["reward_scale_mode"],
            "batch_scaling_note": "One prompt per step, so batch scaling equals group scaling.",
            "clip_epsilon": config["clip_epsilon"],
            "exact_categorical_kl_beta": config["beta"],
        },
        "versions": {
            package: importlib.metadata.version(package)
            for package in ("mlx", "mlx-lm", "transformers", "numpy")
            if _has_distribution(package)
        },
        "training": {"max_steps": steps, "completed_steps": 0, "status": "starting"},
        "data": {
            "prompt_rows": len(prompts),
            "reward_data_path": str(reward_data),
            "reward_manifest_sha256": file_hash(reward_data / "manifest.json"),
            "prompt_sha256": file_hash(reward_data / "prompts.jsonl"),
            "reward_table_sha256": file_hash(reward_data / "reward_table.jsonl"),
            "calibration_sha256": file_hash(reward_data / "calibration.jsonl"),
        },
    }
    write_json(output_path / "run.json", run)
    sample_file = output_path / "samples.jsonl"
    metric_file = output_path / "metrics.jsonl"
    start_time = time.perf_counter()
    failure: Exception | None = None

    try:
        optimizer_updates = 0
        for step in range(steps):
            row = prompts[rng.randrange(len(prompts))]
            board = cast(Board, row["board"])
            legal = cast(list[Direction], row["legal_moves"])
            table = tables[row["board_hash"]]
            all_scores = candidate_scores(
                model, tokenizer, board, legal,
                max_length=config["max_seq_length"],
            )
            mx.eval(all_scores)
            score_values = [float(value) for value in np.asarray(all_scores).tolist()]
            behavior_log_probs = log_softmax(score_values, config["temperature"])
            selected = sample_actions(behavior_log_probs, config["num_generations"], rng)
            rewards = [float(table["actions"][legal[index]][reward_field]) for index in selected]
            advantages = center_rewards(rewards, config["reward_scale_mode"])
            selected_old_log_probs = [behavior_log_probs[index] for index in selected]

            reference_log_probs = None
            reference_log_probs_host = None
            if reference_model is not None:
                reference_scores = candidate_scores(
                    reference_model, tokenizer, board, legal,
                    max_length=config["max_seq_length"],
                )
                mx.eval(reference_scores)
                reference_scores_host = [float(value) for value in np.asarray(reference_scores).tolist()]
                reference_log_probs_host = log_softmax(reference_scores_host, config["temperature"])
                reference_log_probs = mx.array(reference_log_probs_host, dtype=mx.float32)

            iteration_losses: list[float] = []
            iteration_metrics: list[dict[str, Any]] = []
            post_update_log_probs = behavior_log_probs
            for inner_iteration in range(config["num_iterations"]):
                loss_fn = lambda current_model: mlx_categorical_grpo_loss(
                    candidate_scores(
                        current_model, tokenizer, board, legal,
                        max_length=config["max_seq_length"],
                    ),
                    selected,
                    selected_old_log_probs,
                    advantages,
                    temperature=config["temperature"],
                    clip_epsilon=config["clip_epsilon"],
                    beta=config["beta"],
                    reference_log_probs=reference_log_probs,
                )
                value_and_grad = nn.value_and_grad(model, loss_fn)
                loss, gradients = value_and_grad(model)
                mx.eval(loss)
                optimizer_updates += 1
                if not math.isfinite(float(loss.item())) or not _all_finite(gradients, mx, tree_flatten):
                    raise RuntimeError(
                        f"Non-finite loss or adapter gradient at optimizer update {optimizer_updates}"
                    )
                loss_value = float(loss.item())
                iteration_losses.append(loss_value)
                grad_norm = _tree_norm(gradients, mx, tree_flatten)
                if grad_norm > config["max_grad_norm"]:
                    from mlx.utils import tree_map

                    clip_scale = config["max_grad_norm"] / (grad_norm + 1e-12)
                    gradients = tree_map(lambda leaf: leaf * clip_scale, gradients)
                optimizer.update(model, gradients)
                mx.eval(model.parameters(), optimizer.state)

                updated_scores = candidate_scores(
                    model, tokenizer, board, legal,
                    max_length=config["max_seq_length"],
                )
                mx.eval(updated_scores)
                updated_score_values = [float(value) for value in np.asarray(updated_scores).tolist()]
                post_update_log_probs = log_softmax(updated_score_values, config["temperature"])
                iteration_metrics.append({
                    "iteration": inner_iteration + 1,
                    "optimizer_update": optimizer_updates,
                    "loss": loss_value,
                    "gradient_l2": grad_norm,
                    "post_update_categorical_log_probabilities": post_update_log_probs,
                })
                metric = {
                    "step": step + 1,
                    "optimizer_update": optimizer_updates,
                    "inner_iteration": inner_iteration + 1,
                    "loss": loss_value,
                    "gradient_l2": grad_norm,
                    "group_reward_mean": statistics.fmean(rewards),
                    "group_reward_std": statistics.pstdev(rewards),
                    "sampled_action_diversity": len(set(selected)),
                    "post_update_categorical_log_probabilities": post_update_log_probs,
                }
                with metric_file.open("a") as stream:
                    stream.write(json.dumps(metric, sort_keys=True) + "\n")
                if optimizer_updates % config["save_steps"] == 0:
                    save_adapters(
                        model, output_path / f"checkpoint-{optimizer_updates}",
                        config_source=sft_adapter_path,
                    )

            sampled_log = []
            for draw_index, action_index in enumerate(selected):
                direction = legal[action_index]
                sampled_log.append({
                    "draw": draw_index,
                    "action_index": action_index,
                    "action": direction,
                    "completion": json.dumps({"direction": direction}, separators=(",", ":")),
                    "behavior_probability": math.exp(behavior_log_probs[action_index]),
                    "behavior_log_probability": behavior_log_probs[action_index],
                    "reward": rewards[draw_index],
                    "advantage": advantages[draw_index],
                })
            sample_record = {
                "step": step + 1,
                "board_hash": row["board_hash"],
                "legal_actions": legal,
                "candidate_complete_json_eos_log_likelihoods": score_values,
                "behavior_categorical_log_probabilities": behavior_log_probs,
                "action_temperature": config["temperature"],
                "samples_with_replacement": sampled_log,
                "group_reward_mean": statistics.fmean(rewards),
                "group_reward_std": statistics.pstdev(rewards),
                "num_iterations": config["num_iterations"],
                "iteration_metrics": iteration_metrics,
                "loss_last": iteration_losses[-1],
                "loss_mean": statistics.fmean(iteration_losses),
                "post_update_categorical_log_probabilities": post_update_log_probs,
                "reference_categorical_log_probabilities": reference_log_probs_host,
            }
            with sample_file.open("a") as stream:
                stream.write(json.dumps(sample_record, sort_keys=True) + "\n")
            run["training"].update(
                completed_steps=step + 1,
                optimizer_updates=optimizer_updates,
                status="running",
            )
            if (step + 1) % config["logging_steps"] == 0 or step + 1 == steps:
                write_json(output_path / "run.json", run)

        save_adapters(model, output_path, config_source=sft_adapter_path)
        after = _snapshot_adapter(model, mx, tree_flatten, np)
        delta = _adapter_delta(before, after, np)
        if delta["lora_delta_l2"] <= 0:
            raise RuntimeError("Training completed without changing any SFT LoRA parameters")
        run["adapter_change"] = {**delta, "nonzero_update": True}
        run["training"].update(
            status="completed", completed_steps=steps, optimizer_updates=optimizer_updates
        )
    except Exception as error:
        failure = error
        run["training"].update(status="failed", error=f"{type(error).__name__}: {error}")
    finally:
        run["training"]["elapsed_seconds"] = time.perf_counter() - start_time
        run["training"]["adapter_path"] = str(output_path)
        write_json(output_path / "run.json", run)
    if failure is not None:
        raise failure
    return run


def _has_distribution(name: str) -> bool:
    """Return whether a package has distribution metadata."""
    try:
        importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


def main() -> None:
    """Validate prepared fresh-game rewards and optionally run MLX training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--max-steps", type=int, help="Short run override for verification")
    parser.add_argument("--output", type=Path, help="Optional adapter output-directory override")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")
    check = preflight(config)
    print(json.dumps(check, indent=2), flush=True)
    if args.preflight_only:
        return
    result = train(config, args.config, max_steps=args.max_steps, output_override=args.output)
    print(json.dumps(result["training"], indent=2), flush=True)


if __name__ == "__main__":
    main()
