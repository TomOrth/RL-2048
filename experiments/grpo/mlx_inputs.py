"""Validate MLX training inputs without loading accelerator libraries."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from experiments.common import file_hash
from experiments.grpo.config import resolve_path, validate_reward_inputs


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
        "model_path",
        "sft_adapter_path",
        "adapter_path",
        "reward_data",
        "expected_prompt_source",
        "reward_condition",
        "run_name",
        "seed",
        "num_generations",
        "max_steps",
        "learning_rate",
        "temperature",
        "reward_scale_mode",
        "beta",
        "clip_epsilon",
        "max_seq_length",
        "max_grad_norm",
        "dtype",
        "save_steps",
        "logging_steps",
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
        raise ValueError(
            "Native MLX GRPO currently requires float32 to match evaluation"
        )
    config.setdefault("num_iterations", 2)
    int_fields = (
        "seed",
        "num_generations",
        "max_steps",
        "max_seq_length",
        "save_steps",
        "logging_steps",
    )
    for field in int_fields:
        if type(config[field]) is not int or config[field] < 1:
            raise ValueError(f"{field} must be a positive integer")
    if type(config["num_iterations"]) is not int or config["num_iterations"] < 1:
        raise ValueError("num_iterations must be a positive integer")
    if config["num_generations"] < 2:
        raise ValueError("num_generations must be at least 2")
    float_fields = (
        "learning_rate",
        "temperature",
        "beta",
        "clip_epsilon",
        "max_grad_norm",
    )
    for field in float_fields:
        value = config[field]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"{field} must be finite")
    if config["learning_rate"] <= 0 or config["temperature"] <= 0:
        raise ValueError("learning_rate and temperature must be positive")
    if (
        config["beta"] < 0
        or not 0 < config["clip_epsilon"] < 1
        or config["max_grad_norm"] <= 0
    ):
        raise ValueError(
            "beta must be nonnegative; clip_epsilon in (0, 1); max_grad_norm positive"
        )
    for field in (
        "model_path",
        "sft_adapter_path",
        "adapter_path",
        "reward_data",
        "run_name",
    ):
        if not isinstance(config[field], str) or not config[field]:
            raise ValueError(f"{field} must be a nonempty path/name")
    return config


def _model_artifact(model_path: Path) -> dict[str, Any]:
    """Validate the local MLX-compatible SFT model without importing MLX."""
    required = (
        "config.json",
        "model.safetensors.index.json",
        "tokenizer.json",
        "source.json",
    )
    for name in required:
        if not (model_path / name).is_file():
            raise FileNotFoundError(
                f"Required local model file is missing: {model_path / name}"
            )
    source = json.loads((model_path / "source.json").read_text())
    config = json.loads((model_path / "config.json").read_text())
    index = json.loads((model_path / "model.safetensors.index.json").read_text())
    if config.get("model_type") != "qwen3" or "Qwen3ForCausalLM" not in config.get(
        "architectures", []
    ):
        raise ValueError("MLX GRPO currently supports the local Qwen3 fused checkpoint")
    weights = index.get("weight_map")
    if not isinstance(weights, dict) or not weights:
        raise ValueError("Safetensors index is missing a weight map")
    shards = sorted({str(name) for name in weights.values()})
    if any(not (model_path / name).is_file() for name in shards):
        raise FileNotFoundError(
            "A model weight shard referenced by the index is missing"
        )
    return {
        "model_id": source.get("id"),
        "model_revision": source.get("revision"),
        "architecture": config["architectures"][0],
        "weight_files": [
            {"path": name, "bytes": (model_path / name).stat().st_size}
            for name in shards
        ],
        "metadata_sha256": {name: file_hash(model_path / name) for name in required},
    }


def _adapter_identity(adapter_path: Path) -> dict[str, str]:
    """Hash the selected warm-start adapter files, not checkpoint history."""
    if not adapter_path.is_dir():
        raise FileNotFoundError(f"SFT adapter directory is missing: {adapter_path}")
    required = [
        adapter_path / "adapter_config.json",
        adapter_path / "adapters.safetensors",
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"SFT adapter file is missing: {path}")
    return {path.name: file_hash(path) for path in required}


def _validate_lora_compatibility(
    adapter_path: Path, config: dict[str, Any]
) -> dict[str, Any]:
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
            raise ValueError(
                f"Configured {field}={config[field]!r} differs from SFT adapter {actual!r}"
            )
    return expected


@dataclass(frozen=True)
class TrainingInputs:
    """Metadata and prepared boards shared by preflight and training."""

    model: dict[str, Any]
    adapter_hashes: dict[str, str]
    lora: dict[str, Any]
    prompts: list[dict[str, Any]]
    manifest: dict[str, Any]


def validate_inputs(config: dict[str, Any]) -> TrainingInputs:
    """Check the model, warm-start adapter and frozen reward package."""
    model_path = resolve_path(config["model_path"])
    sft_adapter_path = resolve_path(config["sft_adapter_path"])
    reward_data = resolve_path(config["reward_data"])
    artifact = _model_artifact(model_path)
    adapter_hashes = _adapter_identity(sft_adapter_path)
    lora_metadata = _validate_lora_compatibility(sft_adapter_path, config)
    prompts, reward_manifest = validate_reward_inputs(
        reward_data, expected_source_type=config["expected_prompt_source"]
    )
    return TrainingInputs(
        artifact, adapter_hashes, lora_metadata, prompts, reward_manifest
    )


def collector_seeds(manifest: dict[str, Any]) -> list[int]:
    """Extract fresh-game seeds from verified preparation source provenance."""
    for source in manifest.get("sources", []):
        if (
            source.get("role") == "train"
            and source.get("source_type") == "openenv_fresh_games"
        ):
            provenance = source.get("collection_provenance", {})
            seeds = provenance.get("seeds", []) if isinstance(provenance, dict) else []
            return [value for value in seeds if type(value) is int]
    return []


def preflight(config: dict[str, Any]) -> dict[str, Any]:
    """Validate model, SFT adapter, and frozen reward artifacts without MLX."""
    inputs = validate_inputs(config)
    reward_data = resolve_path(config["reward_data"])
    return {
        "model": inputs.model,
        "sft_adapter_sha256": inputs.adapter_hashes,
        "sft_lora_structure": inputs.lora,
        "reward_manifest_sha256": file_hash(reward_data / "manifest.json"),
        "prompt_sha256": file_hash(reward_data / "prompts.jsonl"),
        "reward_table_sha256": file_hash(reward_data / "reward_table.jsonl"),
        "calibration_sha256": file_hash(reward_data / "calibration.jsonl"),
        "prompt_rows": len(inputs.prompts),
        "fresh_game_seed_count": len(collector_seeds(inputs.manifest)),
        "mlx_imported": False,
        "base_weight_sha256": "computed only when a real run starts",
    }
