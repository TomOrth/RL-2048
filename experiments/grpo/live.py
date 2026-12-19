"""Crash-safe runner for on-policy, complete-game GRPO updates."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import math
import os
import random
import shutil
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, cast

from experiments.common import ROOT, configure_logging, file_hash
from experiments.grpo.runtime import BudgetExceeded, RunLock, atomic_json, check_work_budget
from experiments.types import Board, Direction, Policy

logger = logging.getLogger(__name__)

CONFIG_DEFAULTS: dict[str, Any] = {
    "schema_version": 1,
    "output_dir": "runs/grpo-live-unsloth",
    "model_path": "artifacts/models/qwen3-1.7b-sft-2048",
    "incoming_adapter_path": "runs/grpo-trl-mps-corner/adapter",
    "scale_source": "data/grpo-trl-mps-rewards/manifest.json",
    "external_curriculum": None,
    "replay_recent_groups": 16,
    "scale": 1164.0,
    "score_weight": 1.0,
    "corner_weight": 0.5,
    "emptiness_weight": 0.8,
    "run_seed": 8192,
    "diagnostic_mode": False,
    "reserved_seed_files": ["experiments/configs/seeds-development.json", "experiments/configs/seeds-final.json"],
    "evaluation_seeds": "experiments/configs/seeds-development.json",
    "evaluation_games": 8,
    "evaluation_every_completed_games": 64,
    "max_trajectory_attempts": 512,
    "max_updates": 64,
    "max_wall_hours": 4.0,
    "group_size": 8,
    "report_every_groups": 8,
    "max_moves": 10000,
    "device": "cuda",
    "dtype": "bfloat16",
    "backend": "unsloth",
    "learning_rate": 5e-6,
    "action_temperature": 1.0,
    "microbatch_size": 8,
    "normalization_moves": 256,
    "clip_epsilon": 0.2,
    "max_grad_norm": 1.0,
    "beta": 0.0,
    "max_candidate_batch_size": 32,
    "max_seq_length": 1056,
    "curriculum": {"fresh_groups_per_block": 6, "learner_groups_per_block": 2},
}


def canonical_hash(value: Any) -> str:
    """Hash JSON-compatible data using stable key and separator ordering."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def load_live_config(path: Path) -> dict[str, Any]:
    """Load and validate the live runner's dependency-light JSON config."""
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict) or set(raw) - CONFIG_DEFAULTS.keys():
        raise ValueError("Live config must be an object with recognized keys")
    config = {**CONFIG_DEFAULTS, **raw}
    if config["schema_version"] != 1:
        raise ValueError("Unsupported live config schema")
    for key in ("group_size", "evaluation_games", "evaluation_every_completed_games", "max_trajectory_attempts",
                "max_updates", "report_every_groups", "max_moves", "microbatch_size", "normalization_moves"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if config["group_size"] != 8:
        raise ValueError("The initial live experiment requires groups of eight trajectories")
    if config["run_seed"] < 0 or type(config["run_seed"]) is not int:
        raise ValueError("run_seed must be a nonnegative integer")
    for key in ("scale", "max_wall_hours", "learning_rate", "action_temperature", "clip_epsilon", "max_grad_norm"):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be positive")
    production = config["backend"] == "unsloth" and config["device"] == "cuda" and config["dtype"] == "bfloat16"
    diagnostic = config["diagnostic_mode"] is True and config["backend"] == "trl" and config["device"] == "cpu" and config["dtype"] == "float32"
    mac = config["backend"] == "trl" and config["device"] == "mps" and config["dtype"] == "float32"
    if not (production or mac or diagnostic):
        raise ValueError("Training requires CUDA BF16 with Unsloth or MPS FP32 with TRL; CPU requires explicit TRL diagnostics")
    if config["evaluation_games"] > 8:
        raise ValueError("Evaluation can use at most the eight reserved development seeds")
    for key in ("max_candidate_batch_size", "max_seq_length", "replay_recent_groups"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("score_weight", "corner_weight", "emptiness_weight"):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if config["score_weight"] <= 0 or config["beta"] != 0.0:
        raise ValueError("Live score_weight must be positive and beta must be 0.0")
    if config["clip_epsilon"] >= 1:
        raise ValueError("clip_epsilon must be less than one")
    if config["curriculum"] != {"fresh_groups_per_block": 6, "learner_groups_per_block": 2}:
        raise ValueError("The initial curriculum uses six fresh and two replay groups per block")
    if not isinstance(config["reserved_seed_files"], list) or not config["reserved_seed_files"]:
        raise ValueError("reserved_seed_files must be a nonempty list")
    for key in ("output_dir", "model_path", "scale_source", "evaluation_seeds"):
        value = config[key]
        if not isinstance(value, str) or not value:
            raise ValueError(f"{key} must be a path")
        p = Path(value)
        config[key] = str((ROOT / p).resolve() if not p.is_absolute() else p.resolve())
    if config["incoming_adapter_path"] is not None:
        value = config["incoming_adapter_path"]
        if not isinstance(value, str) or not value:
            raise ValueError("incoming_adapter_path must be a path or null for fresh SFT initialization")
        p = Path(value)
        config["incoming_adapter_path"] = str((ROOT / p).resolve() if not p.is_absolute() else p.resolve())
    if config["external_curriculum"] is not None:
        p = Path(config["external_curriculum"])
        config["external_curriculum"] = str((ROOT / p).resolve() if not p.is_absolute() else p.resolve())
    config["reserved_seed_files"] = [str((ROOT / Path(p)).resolve() if not Path(p).is_absolute() else Path(p).resolve())
                                     for p in config["reserved_seed_files"]]
    return config


def _directory_hashes(path: Path) -> dict[str, str]:
    files = sorted(p for p in path.rglob("*") if p.is_file())
    if not files:
        raise ValueError(f"Artifact directory is empty: {path}")
    return {p.relative_to(path).as_posix(): file_hash(p) for p in files}


def _seed_sets(config: dict[str, Any]) -> tuple[set[int], list[int]]:
    from experiments.grpo.collect import load_reserved_seeds

    protected, _ = load_reserved_seeds()
    development_path = ROOT / "experiments/configs/seeds-development.json"
    development_data = json.loads(development_path.read_text())
    if development_data.get("purpose") != "development":
        raise ValueError("Canonical development seed file has the wrong purpose")
    development_seeds = set(development_data.get("seeds", []))
    for name in config["reserved_seed_files"]:
        data = json.loads(Path(name).read_text())
        seeds = data.get("seeds")
        expected_purpose = "development" if Path(name).name == "seeds-development.json" else "final" if Path(name).name == "seeds-final.json" else None
        if (expected_purpose is not None and data.get("purpose") != expected_purpose
                or not isinstance(seeds, list) or any(type(seed) is not int or seed < 0 for seed in seeds)
                or len(seeds) != len(set(seeds))):
            raise ValueError(f"Malformed reserved seed file: {name}")
        protected.update(seeds)
    evaluation = json.loads(Path(config["evaluation_seeds"]).read_text())
    seeds = evaluation.get("seeds")
    if (evaluation.get("purpose") != "development" or not isinstance(seeds, list)
            or any(type(seed) is not int or seed < 0 for seed in seeds)
            or len(seeds) < config["evaluation_games"]):
        raise ValueError("Evaluation must use the eight reserved development seeds")
    if len(set(seeds)) != len(seeds) or not set(seeds).issubset(development_seeds):
        raise ValueError("Evaluation seeds must be unique and reserved for development")
    return protected, seeds[:config["evaluation_games"]]


def preflight(config: dict[str, Any]) -> dict[str, Any]:
    """Validate artifact lineage, inherited scale, code/config identity and seed isolation."""
    from experiments.grpo.live_curriculum import training_group_seed

    protected, eval_seeds = _seed_sets(config)
    training_seeds = []
    used = set(protected)
    for group_id in range(config["max_updates"]):
        seed = training_group_seed(config, group_id)
        if seed in used:
            raise ValueError("A live training seed overlaps reserved or prior training seeds")
        used.add(seed)
        training_seeds.append(seed)

    from experiments.grpo.config import hash_weights, validate_adapter_artifact, validate_model_artifact
    from experiments.grpo.train import _validate_incoming_adapter_model_identity
    from experiments.grpo.live_curriculum import training_group_seed

    model_path = Path(config["model_path"])
    model = validate_model_artifact(model_path)
    model["weight_sha256"] = hash_weights(model_path, model)
    adapter: dict[str, str] = {}
    incoming = None
    fresh_lora = None
    if config["incoming_adapter_path"] is not None:
        adapter_path = Path(config["incoming_adapter_path"])
        adapter = _directory_hashes(adapter_path)
        training = json.loads((ROOT / "experiments/configs/grpo-corner.json").read_text())
        incoming = validate_adapter_artifact(adapter_path, model_path=model_path, lora_rank=training["lora_rank"],
                                             lora_alpha=training["lora_alpha"], target_modules=training["target_modules"])
        _validate_incoming_adapter_model_identity(incoming, model)
    else:
        from experiments.grpo.live_policy import fresh_lora_settings
        fresh_lora = fresh_lora_settings()
    scale_path = Path(config["scale_source"])
    scale_manifest = json.loads(scale_path.read_text())
    source_scale = scale_manifest.get("score_scale", {}).get("scale")
    if source_scale is None or float(source_scale) != float(config["scale"]):
        raise ValueError("The inherited score source must declare scale 1164")
    code_paths = [ROOT / "experiments/grpo/live.py", ROOT / "experiments/grpo/live_policy.py",
                  ROOT / "experiments/grpo/live_train.py", ROOT / "experiments/grpo/live_rollouts.py",
                  ROOT / "experiments/grpo/live_curriculum.py", ROOT / "experiments/grpo/policy.py",
                  ROOT / "experiments/grpo/tokenization.py", ROOT / "experiments/grpo/config.py",
                  ROOT / "experiments/grpo/rewards.py", ROOT / "experiments/grpo/runtime.py",
                  ROOT / "experiments/common.py", ROOT / "experiments/evaluation/run.py",
                  ROOT / "experiments/sft/tokenization.py", ROOT / "experiments/grpo/train.py",
                  ROOT / "experiments/openenv/game.py", ROOT / "experiments/openenv/environment.py",
                  ROOT / "backend/app/engine.py", ROOT / "backend/app/prompts.py",
                  ROOT / "experiments/grpo/pyproject.toml", ROOT / "experiments/grpo/uv.lock"]
    if config["device"] == "mps":
        code_paths.extend([ROOT / "experiments/grpo_mps/pyproject.toml", ROOT / "experiments/grpo_mps/uv.lock"])
    code = {p.relative_to(ROOT).as_posix(): file_hash(p) for p in code_paths if p.is_file()}
    versions: dict[str, str | None] = {}
    for package in ("torch", "transformers", "trl", "unsloth", "unsloth-zoo", "peft", "numpy", "safetensors", "accelerate"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    external_hash = None
    if config["external_curriculum"]:
        from experiments.grpo.live_curriculum import load_external_curriculum
        external_path = Path(config["external_curriculum"])
        load_external_curriculum(external_path, reserved_seeds=protected)
        external_hash = file_hash(external_path)
    return {"model": model, "incoming_adapter_sha256": adapter, "validated_adapter": incoming,
            "initialization": "sft_fresh_lora" if fresh_lora is not None else "incoming_adapter",
            "fresh_lora": fresh_lora,
            "scale_source_sha256": file_hash(scale_path), "scale": float(config["scale"]),
            "evaluation_seed_sha256": file_hash(Path(config["evaluation_seeds"])),
            "reserved_seed_hashes": {(p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p)): file_hash(p) for p in (
                ROOT / "experiments/configs/seeds-development.json", ROOT / "experiments/configs/seeds-final.json",
                *(Path(name) for name in config["reserved_seed_files"]))},
            "evaluation_seeds": eval_seeds, "training_seeds": training_seeds, "external_curriculum_sha256": external_hash,
            "code_sha256": code, "dependency_versions": versions}


def _atomic_torch_save(torch: Any, path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(fd)
    try:
        torch.save(value, name)
        with open(name, "rb") as stream:
            os.fsync(stream.fileno())
        Path(name).replace(path)
    finally:
        Path(name).unlink(missing_ok=True)


def _save_commit(policy: Any, optimizer: Any, run_dir: Path, cursor: dict[str, Any], identity: str) -> dict[str, Any]:
    """Write adapter and full optimizer/RNG/cursor state, publishing commit marker last."""
    import torch
    try:
        import numpy as np
        numpy_rng = np.random.get_state()
    except ImportError:
        numpy_rng = None
    number = cursor.get("groups_processed", cursor["updates"])
    checkpoints = run_dir / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    final = checkpoints / f"update-{number:06d}"
    temp = checkpoints / f".update-{number:06d}.tmp"
    if temp.exists():
        shutil.rmtree(temp)
    temp.mkdir()
    policy.model.save_pretrained(temp / "adapter")
    state = {"optimizer": optimizer.state_dict(), "scheduler": None, "cursor": cursor,
             "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
             "mps_rng": torch.mps.get_rng_state() if str(getattr(policy, "device", "cpu")) == "mps" else None,
             "python_rng": random.getstate(), "numpy_rng": numpy_rng, "identity": identity}
    _atomic_torch_save(torch, temp / "training-state.pt", state)
    if final.exists():
        shutil.rmtree(final)
    temp.replace(final)
    marker = {"group": number, "updates": cursor["updates"], "identity": identity,
              "adapter_sha256": _directory_hashes(final / "adapter"),
              "training_state_sha256": file_hash(final / "training-state.pt"),
              "cursor": cursor, "checkpoint": str(final.relative_to(run_dir))}
    atomic_json(final / "commit.json", marker)
    atomic_json(run_dir / "latest.json", {"group": number, "updates": cursor["updates"],
                                           "commit": str(final / "commit.json"), "identity": identity})
    # This root marker is the commit point. A crash before it leaves the prior
    # committed cursor authoritative; a crash after it resumes beyond this group.
    atomic_json(run_dir / "commit.json", marker)
    return marker


def _load_commit(policy: Any, optimizer: Any, run_dir: Path, identity: str) -> tuple[dict[str, Any], dict[str, Any]]:
    import torch
    try:
        import numpy as np
    except ImportError:
        np = None
    marker = json.loads((run_dir / "commit.json").read_text())
    if marker.get("identity") != identity:
        raise ValueError("Committed run identity changed")
    checkpoint = run_dir / marker["checkpoint"]
    if marker.get("identity") != identity or marker.get("adapter_sha256") != _directory_hashes(checkpoint / "adapter"):
        raise ValueError("Committed adapter checksum mismatch")
    state_path = checkpoint / "training-state.pt"
    if marker.get("training_state_sha256") != file_hash(state_path):
        raise ValueError("Committed optimizer state checksum mismatch")
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    if state.get("identity") != identity:
        raise ValueError("Committed training state identity mismatch")
    if hasattr(policy.model, "peft_config"):
        from peft.utils.save_and_load import set_peft_model_state_dict
        adapter_dir = checkpoint / "adapter"
        if (adapter_dir / "adapter_model.safetensors").is_file():
            from safetensors.torch import load_file
            adapter_state = load_file(str(adapter_dir / "adapter_model.safetensors"), device="cpu")
        else:
            adapter_state = torch.load(adapter_dir / "adapter_model.bin", map_location="cpu", weights_only=True)
        active = policy.model.active_adapter
        adapter_name = active[0] if isinstance(active, list) else active
        set_peft_model_state_dict(policy.model, adapter_state, adapter_name=adapter_name)
    else:
        policy.model.load_adapter(str(checkpoint / "adapter"))
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    if state.get("mps_rng") is not None:
        torch.mps.set_rng_state(state["mps_rng"])
    random.setstate(state["python_rng"])
    if np is not None and state.get("numpy_rng") is not None:
        np.random.set_state(state["numpy_rng"])
    policy.policy_hash = canonical_hash(marker["adapter_sha256"])
    return state["cursor"], marker


class _Greedy:
    def __init__(self, policy: Any): self.policy = policy
    def choose(self, board: Board, legal: list[Direction]) -> Direction:
        return self.choose_batch([board], [legal])[0]
    def choose_batch(self, boards: list[Board], legal_actions: list[list[Direction]]) -> list[Direction]:
        distributions = self.policy.logprobs_batch(boards, legal_actions)
        return [actions[max(range(len(actions)), key=lambda i: distribution[i])]
                for actions, distribution in zip(legal_actions, distributions, strict=True)]


class _EvaluationStop(BaseException):
    """Escape evaluation's ordinary policy-failure handlers on a budget stop."""


class _EvaluationPolicy(_Greedy):
    """Check the deadline before inference, after preceding games were persisted."""

    def __init__(self, policy: Any, touch_wall: Callable[[], None]) -> None:
        self.policy = policy
        self.touch_wall = touch_wall

    def choose_batch(self, boards: list[Board], legal_actions: list[list[Direction]]) -> list[Direction]:
        """Choose a batch without turning cancellation into failed game scores."""
        try:
            self.touch_wall()
        except BudgetExceeded as error:
            raise _EvaluationStop(str(error)) from error
        return super().choose_batch(boards, legal_actions)


def _evaluate(policy: Any, seeds: list[int], max_moves: int, run_dir: Path, group: int,
              touch_wall: Callable[[], None]) -> dict[str, Any]:
    from experiments.evaluation.run import evaluate_games, summarize
    from experiments.grpo.live_rollouts import _read_checked, _write_checked

    game_dir = run_dir / "evaluations" / f"group-{group:06d}"
    identity = canonical_hash({"group": group, "policy_hash": policy.policy_hash, "seeds": seeds,
                               "max_moves": max_moves, "decoder": "greedy-normalized-legal-json-eos-v1"})
    games: dict[int, Any] = {}
    for seed in seeds:
        touch_wall()
        result_path = game_dir / f"seed-{seed}.json"
        if result_path.is_file():
            saved = _read_checked(result_path)
            if saved.get("identity") != identity or saved.get("result", {}).get("seed") != seed:
                raise ValueError("Live evaluation cache belongs to a different policy or seed")
            games[seed] = saved["result"]

    def completed(result: Any) -> None:
        """Publish terminal results before checking the next inference deadline."""
        _write_checked(game_dir / f"seed-{result['seed']}.json", {"identity": identity, "result": result})
        games[result["seed"]] = result

    pending = [seed for seed in seeds if seed not in games]
    try:
        if pending:
            evaluate_games(_EvaluationPolicy(policy, touch_wall), pending, max_moves,
                           batch_size=min(8, len(pending)), on_result=completed)
    except _EvaluationStop as error:
        raise BudgetExceeded(str(error)) from error
    ordered = [games[seed] for seed in seeds]
    return {"seeds": seeds, "games": ordered, "mean_score": statistics.mean(g["score"] for g in ordered),
            "completed": sum(g["status"] == "game_over" for g in ordered), "summary": summarize(ordered),
            "decoder": "greedy-normalized-legal-json-eos-v1", "identity": identity}


def _curriculum_history(run_dir: Path, group_id: int, recent: int) -> list[dict[str, Any]]:
    """Read checked groups while retaining only fields needed for start selection."""
    from experiments.grpo.live_rollouts import _read_checked

    history = []
    for prior in range(max(0, group_id - recent), group_id):
        saved = _read_checked(run_dir / "groups" / f"group-{prior:06d}" / "group-ready.json")
        history.append({"group_id": saved["group_id"], "policy_version": saved["policy_version"], "start": saved["start"],
                        "episodes": [{"member_id": episode["member_id"], "status": episode["status"],
                                      "score_start": episode["score_start"], "score_end": episode["score_end"],
                                      "transitions": [{key: transition[key] for key in ("board", "legal_actions", "action", "score_delta")}
                                                      for transition in episode["transitions"]]}
                                     for episode in saved["episodes"]]})
    return history


def run_live(config: dict[str, Any], *, resume: bool = False, preflight_result: dict[str, Any] | None = None,
             policy_factory: Callable[[dict[str, Any]], Any] | None = None,
             collector: Callable[..., dict[str, Any]] | None = None,
             updater: Callable[..., dict[str, Any]] | None = None) -> dict[str, Any]:
    """Run grouped live collection/update cycles, with injectable CPU test seams."""
    proof = preflight_result if preflight_result is not None else preflight(config)
    identity_proof = {key: value for key, value in proof.items() if key != "training_seeds"}
    identity_proof["training_seed_scheme"] = "live-training-group-v1"
    identity = canonical_hash({"config": {k: v for k, v in config.items() if k not in ("max_trajectory_attempts", "max_updates", "max_wall_hours")},
                               "preflight": identity_proof})
    run_dir = Path(config["output_dir"])
    if run_dir.exists() and not resume:
        raise FileExistsError(f"Run already exists: {run_dir}; use --resume")
    run_dir.mkdir(parents=True, exist_ok=True)
    with RunLock(run_dir / ".run.lock"):
        state_path = run_dir / "runner.json"
        budget_path = run_dir / "budget.json"
        if state_path.exists():
            state = json.loads(state_path.read_text())
            if state.get("identity") != identity:
                raise ValueError("Run inputs/config/code changed; use a new output directory")
            if not resume:
                raise FileExistsError("Run exists; use --resume")
        else:
            if resume and any(p.name != ".run.lock" for p in run_dir.iterdir()):
                raise ValueError("Cannot resume an output directory without its runner identity")
            state = {"schema_version": 1, "identity": identity, "status": "starting", "updates": 0, "groups_processed": 0,
                     "attempts": 0, "completed_trajectories": 0, "moves": 0, "groups": [], "evaluations": [], "elapsed_seconds": 0.0}
        budget_state: dict[str, Any] = json.loads(budget_path.read_text()) if budget_path.exists() else {
            "attempts": 0, "moves": 0, "scored_tokens": 0, "attempts_by_group": {},
            "elapsed_seconds": 0.0, "active": False,
        }
        now = time.time()
        elapsed = float(budget_state.get("elapsed_seconds", state.get("elapsed_seconds", 0.0)))
        if budget_state.get("active") and budget_state.get("accounted_at_unix") is not None:
            elapsed += max(0.0, now - float(budget_state["accounted_at_unix"]))
        process_started = time.monotonic()
        deadline = now + max(0.0, config["max_wall_hours"] * 3600 - elapsed)
        previous_deadline = os.environ.get("GRPO_DEADLINE_UNIX")
        os.environ["GRPO_DEADLINE_UNIX"] = str(deadline)
        budget_state.update(active=True, elapsed_seconds=elapsed, accounted_at_unix=now)
        atomic_json(budget_path, budget_state)
        state.update({key: budget_state.get(key, state.get(key, 0)) for key in ("attempts", "moves", "scored_tokens")})
        state["attempts_by_group"] = dict(budget_state.get("attempts_by_group", state.get("attempts_by_group", {})))
        state["elapsed_seconds"] = elapsed
        state["status"] = "running"
        atomic_json(state_path, state)
        if policy_factory is None:
            from experiments.grpo.live_policy import load_live_policy
            policy_factory = load_live_policy
        try:
            policy = policy_factory(config)
            import torch
            trainable = [p for p in policy.model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(trainable, lr=float(config["learning_rate"]))
            atomic_json(run_dir / "model-runtime.json", {
                "backend": config["backend"], "device": config["device"],
                "trainable_parameter_dtype": getattr(policy, "trainable_parameter_dtype", None),
                "trainable_parameter_dtype_counts": getattr(policy, "trainable_parameter_dtype_counts", {}),
                "trainable_parameters": sum(parameter.numel() for parameter in trainable),
            })
        except BaseException:
            budget_state.update(active=False, elapsed_seconds=elapsed + (time.monotonic() - process_started),
                                accounted_at_unix=time.time())
            atomic_json(budget_path, budget_state)
            state.update(status="failed", elapsed_seconds=budget_state["elapsed_seconds"])
            atomic_json(state_path, state)
            if previous_deadline is None:
                os.environ.pop("GRPO_DEADLINE_UNIX", None)
            else:
                os.environ["GRPO_DEADLINE_UNIX"] = previous_deadline
            raise
        if (run_dir / "commit.json").exists():
            accounting = {key: state.get(key, 0) for key in ("attempts", "moves", "scored_tokens", "elapsed_seconds", "attempts_by_group")}
            state_cursor, _ = _load_commit(policy, optimizer, run_dir, identity)
            state.update(state_cursor)
            for key, value in accounting.items():
                if key == "attempts_by_group":
                    merged = dict(state.get(key, {}))
                    for group_key, count in value.items():
                        merged[group_key] = max(merged.get(group_key, 0), count)
                    state[key] = merged
                else:
                    state[key] = max(state.get(key, 0), value) if key != "elapsed_seconds" else value
            state.update({key: budget_state.get(key, state.get(key, 0)) for key in ("attempts", "moves", "scored_tokens")})
            state["attempts_by_group"] = dict(budget_state.get("attempts_by_group", state.get("attempts_by_group", {})))
        else:
            initial_commit = _save_commit(policy, optimizer, run_dir, state, identity)
            policy.policy_hash = canonical_hash(initial_commit["adapter_sha256"])
        if not getattr(policy, "policy_hash", None):
            policy.policy_hash = canonical_hash(proof["incoming_adapter_sha256"])
        if collector is None:
            from experiments.grpo.live_rollouts import collect_group
            collector = collect_group
        if updater is None:
            from experiments.grpo.live_train import update_group
            updater = update_group
        from experiments.grpo.live_curriculum import choose_start
        def touch_wall() -> None:
            check_work_budget()
            budget_state["elapsed_seconds"] = elapsed + (time.monotonic() - process_started)
            budget_state["accounted_at_unix"] = time.time()
            atomic_json(budget_path, budget_state)

        def evaluate_if_due() -> None:
            done = state["completed_trajectories"]
            if not done or done % config["evaluation_every_completed_games"]:
                return
            group = state["groups_processed"]
            if any(item.get("group") == group for item in state["evaluations"]):
                return
            seeds = proof.get("evaluation_seeds") or _seed_sets(config)[1]
            scored_before = int(getattr(policy, "scored_candidate_tokens", 0)) + int(getattr(policy, "scored_prompt_tokens", 0))
            evaluation_started = time.monotonic()
            try:
                evaluation = _evaluate(policy, seeds, config["max_moves"], run_dir, group, touch_wall)
            finally:
                scored_after = int(getattr(policy, "scored_candidate_tokens", 0)) + int(getattr(policy, "scored_prompt_tokens", 0))
                evaluation_tokens = max(0, scored_after - scored_before)
                state["scored_tokens"] = state.get("scored_tokens", 0) + evaluation_tokens
                state["evaluation_scored_tokens"] = state.get("evaluation_scored_tokens", 0) + evaluation_tokens
                budget_state["scored_tokens"] = state["scored_tokens"]
                budget_state["evaluation_scored_tokens"] = state["evaluation_scored_tokens"]
                budget_state["elapsed_seconds"] = elapsed + (time.monotonic() - process_started)
                budget_state["accounted_at_unix"] = time.time()
                atomic_json(budget_path, budget_state)
            evaluation["seconds_this_invocation"] = time.monotonic() - evaluation_started
            evaluation["scored_tokens_this_invocation"] = evaluation_tokens
            evaluation.update(update=state["updates"], group=group, completed_trajectories=done)
            state["evaluations"].append(evaluation)
            atomic_json(run_dir / "evaluations.json", state["evaluations"])
            atomic_json(state_path, state)
        try:
            evaluate_if_due()
            while state["groups_processed"] < config["max_updates"]:
                check_work_budget()
                group_id = int(state["groups_processed"])
                group_started = time.monotonic()
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                group_dir = run_dir / "groups" / f"group-{group_id:06d}"
                from experiments.grpo.live_curriculum import training_group_seed
                seed = training_group_seed(config, group_id)
                recent = int(config["replay_recent_groups"])
                needs_history = group_id % 8 in (6, 7) and not (group_id % 8 == 7 and config["external_curriculum"])
                history = _curriculum_history(run_dir, group_id, recent) if needs_history else []
                start = choose_start(config, group_id, history)
                def budget(event: str, amount: int) -> None:
                    """Persist shared attempt, move and scoring counters."""
                    check_work_budget()
                    key = {"trajectory_attempt": "attempts", "environment_move": "moves",
                           "scored_tokens": "scored_tokens"}.get(event)
                    if key is None or type(amount) is not int or amount < 0:
                        raise ValueError(f"Invalid live budget event: {event}")
                    if key == "attempts" and state[key] + amount > config["max_trajectory_attempts"]:
                        raise BudgetExceeded("Trajectory-attempt budget exhausted")
                    state[key] = state.get(key, 0) + amount
                    if key == "attempts":
                        by_group = budget_state.setdefault("attempts_by_group", {})
                        group_key = str(group_id)
                        by_group[group_key] = by_group.get(group_key, 0) + amount
                    budget_state[key] = state[key]
                    budget_state["elapsed_seconds"] = elapsed + (time.monotonic() - process_started)
                    budget_state["accounted_at_unix"] = time.time()
                    atomic_json(budget_path, budget_state)
                group = collector(policy, start, group_dir, group_id=group_id,
                                  policy_version=group_id, group_size=config["group_size"], seed=seed,
                                  max_moves=config["max_moves"], reward_config={"scale": config["scale"],
                                  "score_weight": config["score_weight"], "corner_weight": config["corner_weight"],
                                  "emptiness_weight": config["emptiness_weight"]}, budget=budget)
                state["attempts_by_group"] = dict(budget_state.get("attempts_by_group", {}))
                if group.get("group_id") != group_id or group.get("policy_version") != group_id or len(group.get("episodes", [])) != config["group_size"]:
                    raise ValueError("Group record is incomplete or belongs to another policy version")
                if any(ep.get("status") != "game_over" for ep in group["episodes"]):
                    raise RuntimeError("A capped or interrupted group is quarantined; it cannot train")
                before_adapter = {name: parameter.detach().float().cpu().clone()
                                  for name, parameter in policy.model.named_parameters() if parameter.requires_grad}
                scored_before_update = int(getattr(policy, "scored_candidate_tokens", 0)) + int(getattr(policy, "scored_prompt_tokens", 0))
                try:
                    metrics = updater(policy, group, optimizer, microbatch_size=config["microbatch_size"],
                                      normalization_moves=config["normalization_moves"], clip_epsilon=config["clip_epsilon"],
                                      max_grad_norm=config["max_grad_norm"])
                finally:
                    scored_after_update = int(getattr(policy, "scored_candidate_tokens", 0)) + int(getattr(policy, "scored_prompt_tokens", 0))
                    update_tokens = max(0, scored_after_update - scored_before_update)
                    state["scored_tokens"] = state.get("scored_tokens", 0) + update_tokens
                    budget_state["scored_tokens"] = state["scored_tokens"]
                    budget_state["elapsed_seconds"] = elapsed + (time.monotonic() - process_started)
                    budget_state["accounted_at_unix"] = time.time()
                    atomic_json(budget_path, budget_state)
                duration = time.monotonic() - group_started
                metrics["group_seconds"] = duration
                metrics["moves_per_second"] = sum(ep["moves"] for ep in group["episodes"]) / max(duration, 1e-9)
                metrics["trajectories_per_second"] = len(group["episodes"]) / max(duration, 1e-9)
                if torch.cuda.is_available():
                    metrics["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
                    metrics["peak_cuda_reserved_bytes"] = torch.cuda.max_memory_reserved()
                squared_delta = 0.0
                max_delta = 0.0
                for name, parameter in policy.model.named_parameters():
                    if name in before_adapter:
                        delta = parameter.detach().float().cpu() - before_adapter[name]
                        squared_delta += float(delta.square().sum().item())
                        if delta.numel():
                            max_delta = max(max_delta, float(delta.abs().max().item()))
                metrics["adapter_delta_l2"] = squared_delta ** 0.5
                metrics["adapter_delta_max_abs"] = max_delta
                state["groups_processed"] += 1
                if metrics.get("optimizer_stepped", True):
                    state["updates"] += 1
                state["completed_trajectories"] += len(group["episodes"])
                group_summary = {"group_id": group_id, "policy_version": group_id, "start": start,
                                 "attempts": budget_state.get("attempts_by_group", {}).get(str(group_id), 0), "completed": len(group["episodes"]),
                                 "reward_mean": statistics.mean(ep["reward"] for ep in group["episodes"]),
                                 "reward_spread": max(ep["reward"] for ep in group["episodes"]) - min(ep["reward"] for ep in group["episodes"]),
                                 "raw_score_mean": statistics.mean(ep["score_end"] - ep["score_start"] for ep in group["episodes"]),
                                 "components": {key: statistics.mean(float(ep.get("components", {}).get(key, 0.0)) for ep in group["episodes"])
                                                for key in ("score", "corner", "emptiness", "corner_mean", "emptiness_mean")},
                                 "moves": sum(ep["moves"] for ep in group["episodes"]), "metrics": metrics}
                from app.engine import max_tile
                boards_seen = {canonical_hash(transition["board"])
                               for ep in group["episodes"] for transition in ep["transitions"]}
                prior_coverage = state.setdefault("coverage", {"unique_decision_boards": 0, "board_hashes": [],
                                                                 "max_tile_counts": {}, "occupancy_counts": {},
                                                                 "game_stage_counts": {}})
                known = set(prior_coverage["board_hashes"])
                prior_coverage["unique_decision_boards"] += len(boards_seen - known)
                prior_coverage["board_hashes"] = sorted(known | boards_seen)
                for ep in group["episodes"]:
                    for move_index, transition in enumerate(ep["transitions"]):
                        tile = max_tile(transition["board"])
                        stratum = str(tile)
                        prior_coverage["max_tile_counts"][stratum] = prior_coverage["max_tile_counts"].get(stratum, 0) + 1
                        occupied = sum(value > 0 for row in transition["board"] for value in row)
                        prior_coverage["occupancy_counts"][str(occupied)] = prior_coverage["occupancy_counts"].get(str(occupied), 0) + 1
                        game_move = int(start.get("moves", 0)) + move_index
                        stage = "early" if game_move < 50 else "mid" if game_move < 200 else "late"
                        prior_coverage["game_stage_counts"][stage] = prior_coverage["game_stage_counts"].get(stage, 0) + 1
                state["groups"].append(group_summary)
                commit = _save_commit(policy, optimizer, run_dir, state, identity)
                policy.policy_hash = canonical_hash(commit["adapter_sha256"])
                atomic_json(state_path, state)
                evaluate_if_due()
                if state["groups_processed"] % config["report_every_groups"] == 0:
                    logger.info("Live training: updates=%d trajectories=%d mean_reward=%.4f moves=%d",
                                state["updates"], state["completed_trajectories"], group_summary["reward_mean"], state["moves"])
        except BudgetExceeded:
            state["status"] = "paused_budget"
            raise
        except BaseException:
            # A Python exception is not a successful final update, even if the
            # in-memory cursor advanced before its durable commit was written.
            state["status"] = "failed"
            raise
        finally:
            state["elapsed_seconds"] = elapsed + (time.monotonic() - process_started)
            budget_state.update(active=False, elapsed_seconds=state["elapsed_seconds"], accounted_at_unix=time.time())
            atomic_json(budget_path, budget_state)
            if previous_deadline is None:
                os.environ.pop("GRPO_DEADLINE_UNIX", None)
            else:
                os.environ["GRPO_DEADLINE_UNIX"] = previous_deadline
            if state.get("status") == "running":
                state["status"] = "completed" if state["groups_processed"] >= config["max_updates"] else "paused"
            atomic_json(state_path, state)
        return cast(dict[str, Any], state)


def main(argv: list[str] | None = None) -> int:
    """Parse the CLI, run preflight, and start or resume a live experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Run with the explicitly selected small smoke config")
    args = parser.parse_args(argv)
    configure_logging()
    config = load_live_config(args.config)
    if args.smoke and not args.config.name.endswith("smoke.json"):
        parser.error("--smoke requires an explicit *smoke.json config")
    proof = preflight(config)
    print(json.dumps({"preflight": "passed", "identity": canonical_hash(proof), "max_updates": config["max_updates"],
                      "max_trajectory_attempts": config["max_trajectory_attempts"]}, indent=2))
    if args.preflight_only:
        return 0
    try:
        run_live(config, resume=args.resume, preflight_result=proof)
    except BudgetExceeded as exc:
        logger.info("Training paused: %s", exc)
        return 75
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
