"""Dependency-light configuration and artifact validation for GRPO runs."""

from __future__ import annotations

import json
import math
import hashlib
from pathlib import Path
from typing import Any, cast

from experiments.common import ROOT, file_hash
from app.engine import legal_moves
from app.prompts import PROMPT_VERSION, SYSTEM_PROMPT, messages
from experiments.grpo.rewards import board_hash as compute_board_hash


def load_config(path: Path) -> dict[str, Any]:
    """Load and validate one GRPO experiment configuration.

    Args:
        path: JSON configuration path.

    Returns:
        The validated JSON object.

    Raises:
        ValueError: If required values or ranges are invalid.
    """
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError("GRPO config must be a JSON object")
    config = cast(dict[str, Any], raw)
    required = {
        "model_path", "model_id", "model_revision", "reward_data", "adapter_path",
        "backend", "reward_condition", "seed", "num_generations", "max_steps", "learning_rate",
        "max_prompt_length", "max_completion_length", "lora_rank", "lora_alpha",
        "reward_scale_mode", "invalid_penalty", "temperature", "top_p",
        "run_name", "gradient_accumulation_steps", "lora_dropout", "target_modules",
        "beta", "logging_steps", "save_steps", "save_total_limit",
    }
    missing = required - config.keys()
    if missing:
        raise ValueError(f"Missing GRPO config keys: {', '.join(sorted(missing))}")
    if config["backend"] not in ("unsloth", "trl"):
        raise ValueError("backend must be 'unsloth' or 'trl'")
    config.setdefault("score_weight", 1.0)
    config.setdefault("corner_weight", 0.10)
    config.setdefault("emptiness_weight", 0.0)
    config.setdefault("snake_weight", 0.0)
    config.setdefault("incoming_adapter_path", None)
    config.setdefault("device", "cuda")
    if config["device"] not in ("cuda", "mps"):
        raise ValueError("device must be 'cuda' or 'mps'")
    if config["device"] == "mps" and config["backend"] == "unsloth":
        raise ValueError(
            "Unsloth's Apple Silicon backend does not implement GRPOTrainer; "
            "use backend='trl', device='mps' for upstream TRL on Mac"
        )
    if config["reward_condition"] not in (
        "score+corner", "score-only", "score+corner+emptiness",
    ):
        raise ValueError(
            "reward_condition must be 'score+corner', 'score-only', or 'score+corner+emptiness'"
        )
    if config.get("expected_prompt_source") not in (None, "openenv_fresh_games", "sft_expert_decisions"):
        raise ValueError("expected_prompt_source must identify fresh OpenEnv or SFT records")
    if type(config["num_generations"]) is not int or config["num_generations"] < 2 or config["num_generations"] % 2:
        raise ValueError("num_generations must be an even integer of at least 2")
    for key in ("max_steps", "max_prompt_length", "max_completion_length", "lora_rank", "lora_alpha",
                "gradient_accumulation_steps", "logging_steps", "save_steps", "save_total_limit"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("per_device_train_batch_size", "num_iterations"):
        if key in config and (type(config[key]) is not int or config[key] < 1):
            raise ValueError(f"{key} must be a positive integer")
    batch_size = config.get("per_device_train_batch_size", config["num_generations"])
    if batch_size * config["gradient_accumulation_steps"] % config["num_generations"]:
        raise ValueError("Training batch size times gradient accumulation must be divisible by num_generations")
    if config["reward_scale_mode"] not in ("group", "batch", "none"):
        raise ValueError("reward_scale_mode must be group, batch, or none")
    for key in (
        "learning_rate", "temperature", "invalid_penalty", "beta", "lora_dropout",
        "top_p", "score_weight",
        "corner_weight", "emptiness_weight", "snake_weight",
    ):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{key} must be a finite number")
    if config["learning_rate"] <= 0 or config["temperature"] <= 0 or config["top_p"] != 1.0:
        raise ValueError("Use positive learning_rate/temperature and top_p=1 for behavior logging")
    if config["invalid_penalty"] >= 0:
        raise ValueError("invalid_penalty must be negative")
    if config["beta"] < 0 or not 0 <= config["lora_dropout"] < 1:
        raise ValueError("beta must be nonnegative and lora_dropout must be in [0, 1)")
    for key in ("score_weight", "corner_weight", "emptiness_weight", "snake_weight"):
        if config[key] < 0:
            raise ValueError(f"{key} must be nonnegative")
    if config["reward_condition"] == "score+corner+emptiness" and (
        config["corner_weight"] <= 0 or config["emptiness_weight"] <= 0 or config["snake_weight"] != 0
    ):
        raise ValueError(
            "score+corner+emptiness requires positive corner/emptiness weights and snake_weight=0"
        )
    if type(config["seed"]) is not int or config["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not isinstance(config["target_modules"], list) or not config["target_modules"]:
        raise ValueError("target_modules must be a nonempty list")
    for key in ("model_path", "reward_data", "adapter_path", "run_name"):
        if not isinstance(config[key], str) or not config[key]:
            raise ValueError(f"{key} must be a nonempty string")
    incoming_adapter = config["incoming_adapter_path"]
    if incoming_adapter is not None and (not isinstance(incoming_adapter, str) or not incoming_adapter):
        raise ValueError("incoming_adapter_path must be a nonempty path string or null")
    return config


def validate_adapter_artifact(
    adapter_path: Path,
    *,
    model_path: Path,
    lora_rank: int,
    lora_alpha: int,
    target_modules: list[str],
) -> dict[str, Any]:
    """Validate a saved PEFT LoRA adapter against the configured base and shape.

    This lightweight check does not load the base model. The PEFT/Unsloth loader
    still validates actual tensor names and dimensions when constructing it.
    """
    config_path = adapter_path / "adapter_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Incoming adapter config is missing: {config_path}")
    weight_files = [adapter_path / name for name in (
        "adapter_model.safetensors", "adapter_model.bin",
    ) if (adapter_path / name).is_file()]
    if len(weight_files) != 1:
        raise ValueError("Incoming adapter must contain exactly one supported PEFT weight file")
    saved = json.loads(config_path.read_text())
    if str(saved.get("peft_type", "")).upper() != "LORA":
        raise ValueError("Incoming adapter must be a LoRA adapter")
    if saved.get("task_type") not in (None, "CAUSAL_LM"):
        raise ValueError("Incoming adapter task_type must be CAUSAL_LM")
    if int(saved.get("r", -1)) != lora_rank or int(saved.get("lora_alpha", -1)) != lora_alpha:
        raise ValueError("Incoming adapter LoRA rank/alpha differ from the training config")
    saved_targets = saved.get("target_modules")
    if isinstance(saved_targets, str):
        saved_targets = [saved_targets]
    if not isinstance(saved_targets, list) or set(saved_targets) != set(target_modules):
        raise ValueError("Incoming adapter target_modules differ from the training config")
    base_value = saved.get("base_model_name_or_path")
    if not isinstance(base_value, str) or not base_value:
        raise ValueError("Incoming adapter does not identify its base model")
    base_path = Path(base_value)
    compatible_base_paths = {model_path.resolve()}
    if not base_path.is_absolute():
        compatible_base_paths.add((ROOT / base_path).resolve())
    base_locator_matches = base_path.resolve() in compatible_base_paths
    source_model: dict[str, Any] | None = None
    source_run_path = adapter_path.parent / "run.json"
    if source_run_path.is_file():
        source_run = json.loads(source_run_path.read_text())
        candidate = source_run.get("model")
        if isinstance(candidate, dict):
            source_model = {
                "architecture": candidate.get("architecture"),
                "model_type": candidate.get("model_type"),
                "revision": candidate.get("revision"),
                "weight_sha256": candidate.get("weight_sha256"),
            }
    # A changed absolute path is normal when an adapter is copied to a remote
    # worker. Require its run provenance so training can compare base weights
    # after hashing the configured model artifact.
    if not base_locator_matches and not (
        isinstance(source_model, dict)
        and isinstance(source_model.get("weight_sha256"), dict)
        and source_model["weight_sha256"]
    ):
        raise ValueError("Incoming adapter base path differs and has no source model weight identity")
    return {
        "path": str(adapter_path.resolve()),
        "adapter_config_sha256": file_hash(config_path),
        "weight_files": {path.name: file_hash(path) for path in weight_files},
        "files": {
            path.relative_to(adapter_path).as_posix(): file_hash(path)
            for path in sorted(adapter_path.rglob("*")) if path.is_file()
        },
        "base_model_name_or_path": base_value,
        "base_locator_matches": base_locator_matches,
        "source_model": source_model,
        "lora_rank": lora_rank,
        "lora_alpha": lora_alpha,
        "target_modules": sorted(target_modules),
    }


def resolve_path(value: str) -> Path:
    """Resolve a repository-relative or absolute artifact path.

    Args:
        value: Configured path.

    Returns:
        Absolute artifact path.
    """
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def validate_model_artifact(model_path: Path) -> dict[str, Any]:
    """Validate the lightweight structure of a local fused Transformers model.

    Args:
        model_path: Local Hugging Face model directory.

    Returns:
        Small-file digests and checkpoint shard paths for run provenance.

    Raises:
        FileNotFoundError: If required model artifacts are absent.
        ValueError: If the model architecture or shard index is incompatible.
    """
    config_path = model_path / "config.json"
    index_path = model_path / "model.safetensors.index.json"
    tokenizer_path = model_path / "tokenizer.json"
    template_path = model_path / "chat_template.jinja"
    for path in (config_path, index_path, tokenizer_path, template_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required fused-model file is missing: {path}")

    model_config = json.loads(config_path.read_text())
    if model_config.get("model_type") != "qwen3" or "Qwen3ForCausalLM" not in model_config.get("architectures", []):
        raise ValueError("The configured checkpoint must be a Transformers Qwen3ForCausalLM model")
    index = json.loads(index_path.read_text())
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("Safetensors index has no weight_map")
    shards = sorted({model_path / name for name in weight_map.values()})
    if any(not shard.is_file() for shard in shards):
        raise FileNotFoundError("A checkpoint shard referenced by the safetensors index is missing")

    return {
        "architecture": model_config["architectures"][0],
        "model_type": model_config["model_type"],
        "weight_files": [{"path": shard.name, "bytes": shard.stat().st_size} for shard in shards],
        "metadata_sha256": {
            name: file_hash(path)
            for name, path in (("config.json", config_path), ("index.json", index_path),
                               ("tokenizer.json", tokenizer_path), ("chat_template.jinja", template_path))
        },
    }


def hash_weights(model_path: Path, artifact: dict[str, Any]) -> dict[str, str]:
    """Hash model weight shards after a run is confirmed to start.

    Args:
        model_path: Local Hugging Face model directory.
        artifact: Structure returned by ``validate_model_artifact``.

    Returns:
        SHA-256 hash by checkpoint shard filename.
    """
    return {item["path"]: file_hash(model_path / item["path"]) for item in artifact["weight_files"]}


def validate_reward_inputs(
    reward_data: Path, *, expected_source_type: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read prepared prompts and verify their reward-table provenance.

    Args:
        reward_data: Directory emitted by ``experiments.grpo.rewards``.
        expected_source_type: Optional required provenance of the training boards.

    Returns:
        Dataset rows and the preparation manifest.

    Raises:
        FileNotFoundError: If a prepared input is missing.
        ValueError: If input hashes or board joins disagree.
    """
    manifest_path = reward_data / "manifest.json"
    prompt_path = reward_data / "prompts.jsonl"
    table_path = reward_data / "reward_table.jsonl"
    calibration_path = reward_data / "calibration.jsonl"
    for path in (manifest_path, prompt_path, table_path, calibration_path):
        if not path.is_file():
            raise FileNotFoundError(f"Prepared GRPO input is missing: {path}")
    manifest = json.loads(manifest_path.read_text())
    if expected_source_type is not None:
        train_sources = [source for source in manifest.get("sources", []) if source.get("role") == "train"]
        if len(train_sources) != 1 or train_sources[0].get("source_type") != expected_source_type:
            raise ValueError(f"Expected {expected_source_type} training prompts; prepare a fresh reward package")
        if expected_source_type == "openenv_fresh_games":
            from experiments.grpo.collect import load_reserved_seeds

            source = train_sources[0]
            collection = source.get("collection_provenance", {})
            if not isinstance(collection, dict):
                raise ValueError("Fresh training prompts require their collection provenance")
            seeds = collection.get("seeds", [])
            reserved, _ = load_reserved_seeds()
            if (not isinstance(seeds, list) or not seeds
                    or any(type(seed) is not int or seed < 0 for seed in seeds)
                    or len(seeds) != len(set(seeds)) or set(seeds) & reserved):
                raise ValueError("Fresh prompt provenance uses missing or reserved evaluation seeds")
            if collection.get("outputs", {}).get("train", {}).get("records_sha256") != source.get("sha256"):
                raise ValueError("Fresh collector provenance does not match the prepared training source")
    if manifest.get("prompt_version") != PROMPT_VERSION:
        raise ValueError("Prepared GRPO prompt_version differs from the current prompt contract")
    system_digest = hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()
    if manifest.get("system_prompt_sha256") != system_digest:
        raise ValueError("Prepared system prompt hash differs from the current prompt")
    expected = manifest.get("outputs", {})
    for name, path in (("prompts.jsonl", prompt_path), ("reward_table.jsonl", table_path),
                       ("calibration.jsonl", calibration_path)):
        entry = expected.get(name)
        if not isinstance(entry, dict) or entry.get("sha256") != file_hash(path):
            raise ValueError(f"Prepared {name} hash differs from manifest")

    scale_data = manifest.get("score_scale", {})
    scale = scale_data.get("scale")
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("Reward manifest has no finite positive frozen score scale")
    reward_config = manifest.get("config", {})
    corner_weight = float(reward_config.get("corner_weight", 0.0))
    snake_weight = float(reward_config.get("snake_weight", 0.0))
    emptiness_weight = float(reward_config.get("emptiness_weight", 0.0))
    score_weight = float(reward_config.get("score_weight", 1.0))
    if any(not math.isfinite(value) or value < 0 for value in
           (corner_weight, snake_weight, emptiness_weight, score_weight)):
        raise ValueError("Reward manifest weights must be finite and nonnegative")

    tables: dict[str, dict[str, Any]] = {}
    for line in table_path.read_text().splitlines():
        row = json.loads(line)
        digest = row.get("board_hash")
        if not isinstance(digest, str) or digest in tables:
            raise ValueError("Reward table contains missing or duplicate board_hash")
        board = row.get("board")
        if compute_board_hash(board) != digest:
            raise ValueError("Reward table board_hash does not match its board")
        legal = legal_moves(board)
        action_data = row.get("actions", {})
        if not legal or not isinstance(action_data, dict) or set(action_data) != set(legal):
            raise ValueError("Reward table actions differ from authoritative legal directions")
        if not math.isfinite(float(row.get("scale", math.nan))) or not math.isclose(float(row["scale"]), float(scale)):
            raise ValueError("Reward table scale differs from the frozen calibration constant")
        rollout_counts: set[int] = set()
        for direction in legal:
            action = action_data[direction]
            q_mean = float(action.get("q_mean", math.nan))
            q_samples = action.get("q_samples")
            q_se = float(action.get("q_standard_error", math.nan))
            corner = float(action.get("corner", math.nan))
            snake = float(action.get("snake", math.nan))
            emptiness = float(action.get("emptiness", math.nan))
            score_reward = float(action.get("score_only_reward", math.nan))
            candidate_reward = float(action.get("candidate_reward", math.nan))
            numeric = (q_mean, q_se, corner, snake, emptiness, score_reward, candidate_reward)
            if any(not math.isfinite(value) for value in numeric) or q_se < 0:
                raise ValueError("Reward table has non-finite action estimates")
            if any(not 0 <= value <= 1 for value in (corner, snake, emptiness)):
                raise ValueError("Reward table geometry features must be in [0, 1]")
            if not isinstance(q_samples, list) or len(q_samples) < 2:
                raise ValueError("Reward table requires at least two rollout samples per action")
            if any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in q_samples):
                raise ValueError("Reward table contains a non-finite rollout sample")
            rollout_counts.add(len(q_samples))
            unweighted_score = float(action.get("unweighted_score_reward", q_mean / float(scale)))
            weighted_score = float(action.get("score_reward", score_reward))
            if not math.isclose(unweighted_score, q_mean / float(scale), rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError("Unweighted score reward differs from q_mean / frozen scale")
            if not math.isclose(weighted_score, score_weight * unweighted_score,
                                rel_tol=1e-8, abs_tol=1e-8):
                raise ValueError("Weighted score reward differs from score_weight * q_mean / frozen scale")
            if not math.isclose(score_reward, weighted_score, rel_tol=1e-8, abs_tol=1e-8):
                raise ValueError("Score-only reward differs from the weighted score component")
            expected_reward = (weighted_score + corner_weight * corner
                               + snake_weight * snake + emptiness_weight * emptiness)
            if not math.isclose(candidate_reward, expected_reward, rel_tol=1e-8, abs_tol=1e-8):
                raise ValueError("Candidate reward does not match manifest weights and table features")
        if len(rollout_counts) != 1:
            raise ValueError("Reward table actions do not share a common rollout count")
        tables[digest] = row

    prompts = [json.loads(line) for line in prompt_path.read_text().splitlines()]
    if not prompts:
        raise ValueError("Prepared GRPO prompt set is empty")
    for row in prompts:
        digest = row.get("board_hash")
        if digest not in tables or row.get("board") != tables[digest].get("board"):
            raise ValueError("Prompt board has no matching reward-table row")
        board = row["board"]
        legal = row.get("legal_moves")
        if legal != legal_moves(board):
            raise ValueError("Prompt legal moves differ from the authoritative engine")
        actions = tables[digest].get("actions", {})
        if not isinstance(legal, list) or set(legal) != set(actions):
            raise ValueError("Prompt legal moves differ from prepared reward actions")
        if row.get("messages") != messages(board, legal):
            raise ValueError("Prepared prompt differs from the current system and board prompt")
        if not isinstance(row.get("messages"), list) or len(row["messages"]) != 2:
            raise ValueError("Each GRPO prompt must contain exactly system and user messages")
    return prompts, manifest
