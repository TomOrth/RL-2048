"""Run versioned collect/prepare/train/evaluate GRPO rounds with safe recovery."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, cast

from experiments.common import ROOT, configure_logging, file_hash, stable_seed
from experiments.grpo.config import hash_weights, load_config, resolve_path, validate_adapter_artifact, validate_model_artifact, validate_reward_inputs
from experiments.grpo.runtime import BudgetExceeded, RunLock, atomic_json

logger = logging.getLogger(__name__)
Executor = Callable[[list[str], Path, dict[str, str]], None]
DEFAULTS: dict[str, Any] = {
    "schema_version": 1, "output_dir": "runs/grpo-iterative-unsloth",
    "training_config": "experiments/configs/grpo-corner.json",
    "incoming_adapter_path": "runs/grpo-trl-mps-corner/adapter",
    "model_path": "artifacts/models/qwen3-1.7b-sft-2048",
    "scale_source": "data/grpo-trl-mps-rewards/manifest.json",
    "score_scale": 1164.0, "score_weight": 1.0, "corner_weight": 0.5,
    "emptiness_weight": 0.8, "rounds": 2, "games": 64,
    "boards_per_game": 8, "train_boards": 64, "rollouts": 8,
    "batch_size": 8, "max_moves": 10000, "seed": 8192,
    "device": "cuda", "dtype": "bfloat16", "backend": "unsloth",
    "exploration_game_fraction": 0.25, "exploration_epsilon": 0.10,
    "evaluation_games": 8, "evaluation_seeds": "experiments/configs/seeds-development.json",
    "max_rollout_attempts": 4096, "max_wall_hours": 24.0,
    "training_overrides": {"per_device_train_batch_size": 8,
                           "gradient_accumulation_steps": 1, "num_iterations": 2},
}


def digest(value: Any) -> str:
    """Hash a canonical JSON value for stable work identities."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def load_iteration_config(path: Path) -> dict[str, Any]:
    """Validate a round configuration without loading numerical/model libraries."""
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict) or set(raw) - DEFAULTS.keys():
        raise ValueError("Iteration config must be an object with recognized keys")
    config = {**DEFAULTS, **raw}
    if config["schema_version"] != 1:
        raise ValueError("Unsupported iteration config schema")
    for key in ("rounds", "games", "boards_per_game", "train_boards", "rollouts", "batch_size",
                "max_moves", "evaluation_games", "max_rollout_attempts"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if config["rollouts"] < 2 or type(config["seed"]) is not int or config["seed"] < 0:
        raise ValueError("Require at least two rollouts and a nonnegative integer seed")
    for key in ("score_scale", "score_weight", "corner_weight", "emptiness_weight", "max_wall_hours"):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if config["score_scale"] <= 0 or config["max_wall_hours"] <= 0 or config["score_weight"] <= 0:
        raise ValueError("Scale, score weight and wall budget must be positive")
    if config["corner_weight"] <= 0 or config["emptiness_weight"] <= 0:
        raise ValueError("The combined condition requires positive corner and emptiness weights")
    for key in ("exploration_game_fraction", "exploration_epsilon"):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{key} must be a probability")
    if (config["device"], config["dtype"], config["backend"]) not in (
        ("cuda", "bfloat16", "unsloth"), ("cuda", "bfloat16", "trl"), ("mps", "float32", "trl")
    ):
        raise ValueError("Use CUDA/BF16 with Unsloth or TRL, or MPS/FP32 with TRL")
    if not isinstance(config["training_overrides"], dict):
        raise ValueError("training_overrides must be an object")
    forbidden = {"model_path", "reward_data", "adapter_path", "incoming_adapter_path", "max_steps",
                 "reward_condition", "seed", "backend", "device", "score_weight"}
    if forbidden & config["training_overrides"].keys():
        raise ValueError("Round-owned fields cannot appear in training_overrides")
    for key in ("output_dir", "training_config", "incoming_adapter_path", "model_path", "scale_source", "evaluation_seeds"):
        if not isinstance(config[key], str) or not config[key]:
            raise ValueError(f"{key} must be a path string")
        config[key] = str(resolve_path(config[key]))
    return config


def directory_hashes(path: Path) -> dict[str, str]:
    """Hash the files defining an adapter, rejecting absent or incomplete artifacts."""
    if not (path / "adapter_config.json").is_file() or not (path / "adapter_model.safetensors").is_file():
        raise ValueError(f"A complete PEFT adapter is required: {path}")
    return {p.relative_to(path).as_posix(): file_hash(p) for p in sorted(path.rglob("*")) if p.is_file()}


def round_seed(config: dict[str, Any], index: int) -> int:
    """Derive a separate collection and sampling root for each round."""
    return stable_seed(config["seed"], "grpo-iterative-round-v1", index) % (2**31 - 1)


def preflight(config: dict[str, Any], *, full_hash: bool = False) -> dict[str, Any]:
    """Check source artifacts, scale, seed isolation and the one-board group contract."""
    from experiments.grpo.collect import generate_training_seeds, load_reserved_seeds

    model = validate_model_artifact(Path(config["model_path"]))
    adapter = directory_hashes(Path(config["incoming_adapter_path"]))
    scale_path = Path(config["scale_source"])
    source = json.loads(scale_path.read_text())
    if not math.isclose(float(source.get("score_scale", {}).get("scale", math.nan)), config["score_scale"]):
        raise ValueError("Inherited score scale differs from its source manifest")
    seeds = json.loads(Path(config["evaluation_seeds"]).read_text())
    if seeds.get("purpose") != "development" or not isinstance(seeds.get("seeds"), list):
        raise ValueError("Small round evaluation requires development seeds")
    if config["evaluation_games"] > len(seeds["seeds"]) or len(set(seeds["seeds"])) != len(seeds["seeds"]):
        raise ValueError("Insufficient or duplicate development seeds")
    protected, _ = load_reserved_seeds()
    if not set(seeds["seeds"]).issubset(protected):
        raise ValueError("Evaluation seeds must belong to the reserved development set")
    used: set[int] = set(protected)
    for index in range(1, config["rounds"] + 1):
        generated = generate_training_seeds(round_seed(config, index), config["games"])
        if used.intersection(generated):
            raise ValueError("Round collection seeds overlap a protected or previous round seed")
        used.update(generated)
    training = load_config(Path(config["training_config"]))
    training.update(config["training_overrides"])
    incoming = validate_adapter_artifact(Path(config["incoming_adapter_path"]), model_path=Path(config["model_path"]),
                                        lora_rank=training["lora_rank"], lora_alpha=training["lora_alpha"],
                                        target_modules=training["target_modules"])
    if training.get("per_device_train_batch_size", training["num_generations"]) * training["gradient_accumulation_steps"] != training["num_generations"]:
        raise ValueError("Round scheduler requires exactly one prompt group per optimizer step")
    if full_hash:
        model["weight_sha256"] = hash_weights(Path(config["model_path"]), model)
        from experiments.grpo.train import _validate_incoming_adapter_model_identity

        _validate_incoming_adapter_model_identity(incoming, model)
    return {"model": model, "incoming_adapter_sha256": adapter,
            "scale_source_sha256": file_hash(scale_path), "evaluation_seeds_sha256": file_hash(Path(config["evaluation_seeds"])),
            "training_config_sha256": file_hash(Path(config["training_config"])),
            "maximum_continuations": config["rounds"] * config["train_boards"] * 4 * config["rollouts"],
            "nominal_optimizer_updates": config["rounds"] * config["train_boards"] * training.get("num_iterations", 1)}


def run_identity(config: dict[str, Any]) -> dict[str, Any]:
    """Bind a run to exact inputs and implementation, allowing budget extensions."""
    immutable = {key: value for key, value in config.items() if key not in ("max_rollout_attempts", "max_wall_hours")}
    files = [*sorted((ROOT / "experiments/grpo").glob("*.py")), ROOT / "backend/app/engine.py",
             ROOT / "backend/app/prompts.py", ROOT / "experiments/evaluation/run.py"]
    return {"config": immutable, "inputs": preflight(config, full_hash=True),
            "implementation_sha256": {p.relative_to(ROOT).as_posix(): file_hash(p) for p in files}}


def execute(command: list[str], log_path: Path, environment: dict[str, str]) -> None:
    """Run a phase in an isolated process and preserve its console output."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as stream:
        # Inherit the parent's flock: an orphaned worker retains ownership if
        # its parent is killed, preventing a second runner from launching work.
        descriptor = environment.get("GRPO_RUN_LOCK_FD")
        passed = (int(descriptor),) if descriptor is not None else ()
        child = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT,
                                 pass_fds=passed)
        try:
            code = child.wait()
        except KeyboardInterrupt:
            child.send_signal(signal.SIGINT)
            try:
                child.wait(timeout=60)
            except subprocess.TimeoutExpired:
                child.terminate()
                child.wait()
            raise
    if code == 75:
        raise BudgetExceeded(f"Worker stopped at its work budget; see {log_path}")
    if code != 0:
        raise RuntimeError(f"GRPO phase exited {code}; see {log_path}")


def _write_once(path: Path, value: Any) -> None:
    """Publish generated configuration without changing an existing work identity."""
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Generated work configuration changed: {path}")
    else:
        atomic_json(path, value)


def _collection_valid(path: Path, config: dict[str, Any], seed: int) -> bool:
    """Verify completed collection contents and the requested collection shape."""
    from experiments.grpo.prepare import verify_manifest_role

    if not (path / "manifest.json").exists():
        return False
    manifest = verify_manifest_role(path / "train.records.jsonl", path / "manifest.json", "train")["manifest"]
    shape = manifest["collection"]
    if shape["seed"] != seed or shape["games_requested"] != config["games"] or shape["boards_per_game"] != config["boards_per_game"]:
        raise ValueError("Completed collection differs from the round configuration")
    if shape.get("games_failed", 0):
        raise RuntimeError("Collection contains failed games; inspect its manifest")
    return True


def _rewards_valid(path: Path, config: dict[str, Any], excluded: set[str]) -> bool:
    """Accept only complete, isolated packages using the declared fixed weights."""
    if not (path / "manifest.json").exists():
        return False
    prompts, manifest = validate_reward_inputs(path, expected_source_type="openenv_fresh_games")
    if not prompts or excluded.intersection(p["board_hash"] for p in prompts):
        raise ValueError("Round rewards are empty or repeat a previous round's board")
    if len(prompts) > config["train_boards"]:
        raise ValueError("Round reward package exceeds the prompt budget")
    for key in ("score_weight", "corner_weight", "emptiness_weight"):
        if not math.isclose(float(manifest["config"].get(key, 1.0 if key == "score_weight" else 0.0)), config[key]):
            raise ValueError(f"Round reward weight changed: {key}")
    if not math.isclose(manifest["score_scale"]["scale"], config["score_scale"]):
        raise ValueError("Round score scale changed")
    inherited = manifest["score_scale"]
    if (inherited.get("mode") != "inherited"
            or inherited.get("source_sha256") != file_hash(Path(config["scale_source"]))
            or inherited.get("source_path") != str(Path(config["scale_source"]).resolve())):
        raise ValueError("Round inherited-scale provenance changed")
    return True


def _training_valid(path: Path, training_config: dict[str, Any]) -> bool:
    """Recognize a verified, completed adapter after worker or parent interruption."""
    if not (path / "run.json").exists():
        return False
    record = json.loads((path / "run.json").read_text())
    if record.get("status") != "completed":
        return False
    if record.get("config") != training_config:
        raise ValueError("Completed training used a different generated config")
    if not record.get("adapter_save_verification", {}).get("exact_tensor_match"):
        raise ValueError("Completed adapter lacks saved-tensor verification")
    if not all((path / name).is_file() for name in ("completions.jsonl", "behavior_logprobs.jsonl")):
        raise ValueError("Completed training is missing its completion/likelihood audits")
    directory_hashes(path / "adapter")
    return True


def training_diagnostics(path: Path, expected_boards: set[str]) -> dict[str, Any]:
    """Report actual generated-board visitation rather than infer it from updates."""
    log = path / "completions.jsonl"
    if not log.exists():
        return {"available": False, "reason": "Completion audit is absent"}
    groups = [json.loads(line) for line in log.read_text().splitlines()]
    visited = {group["board_hash"] for group in groups}
    if visited - expected_boards:
        raise ValueError("Training audit contains boards outside its immutable package")
    samples = [sample for group in groups for sample in group["samples"]]
    return {"available": True, "generation_groups": len(groups), "sampled_completions": len(samples),
            "unique_boards_visited": len(visited), "unvisited_board_hashes": sorted(expected_boards - visited),
            "valid_fraction": statistics.mean(sample["valid"] for sample in samples) if samples else None,
            "zero_spread_groups": sum(group["reward_spread"] == 0 for group in groups),
            "mean_sampled_action_diversity": statistics.mean(group["valid_action_diversity"] for group in groups) if groups else None,
            "mean_sampled_reward": statistics.mean(sample["gameplay_reward"] + sample["protocol_penalty"] for sample in samples) if samples else None}


def run_iterations(config: dict[str, Any], *, resume: bool = False, executor: Executor = execute) -> dict[str, Any]:
    """Execute bounded rounds, committing phases only after artifact verification."""
    output = Path(config["output_dir"])
    if output.exists() and not resume:
        raise FileExistsError(f"Run already exists: {output}; use --resume")
    identity = run_identity(config)
    output.mkdir(parents=True, exist_ok=True)
    with RunLock(output / ".run.lock") as lock:
        state_path = output / "iteration.json"
        if state_path.exists():
            state = cast(dict[str, Any], json.loads(state_path.read_text()))
            if state["identity"] != identity:
                raise ValueError("Run inputs/configuration/code changed; use a new output directory")
        else:
            if resume and any(p.name != ".run.lock" for p in output.iterdir()):
                raise ValueError("Cannot resume an output directory without its run identity")
            state = {"schema_version": 1, "identity": identity, "status": "starting", "rounds": [], "elapsed_seconds": 0.0}
        # Charge unclosed phases conservatively after hard interruption. This
        # includes offline time: extending the budget is explicit rather than
        # silently granting another full work allowance after each crash.
        for entry in state["rounds"]:
            for record in entry.get("phases", {}).values():
                if record.get("started_at_unix") is not None:
                    state["elapsed_seconds"] += max(0.0, time.time() - record.pop("started_at_unix"))
                    record["status"] = "interrupted"
        remaining = config["max_wall_hours"] * 3600 - state["elapsed_seconds"]
        environment = dict(os.environ)
        environment.update(GRPO_DEADLINE_UNIX=str(time.time() + remaining),
                           GRPO_ROLLOUT_LEDGER=str(output / "rollout-budget.json"),
                           GRPO_MAX_ROLLOUTS=str(config["max_rollout_attempts"]))
        assert lock.stream is not None
        environment["GRPO_RUN_LOCK_FD"] = str(lock.stream.fileno())
        state.pop("error", None)
        state.update(status="running", budgets={"max_wall_hours": config["max_wall_hours"], "max_rollout_attempts": config["max_rollout_attempts"]})
        atomic_json(state_path, state)
        incoming = Path(config["incoming_adapter_path"])
        seen: set[str] = set()

        def phase(entry: dict[str, Any], name: str, command: list[str], validator: Callable[[], bool], outputs: list[Path]) -> None:
            """Recover completed artifacts or run and validate one phase."""
            record = entry.setdefault("phases", {}).setdefault(name, {})
            if record.get("status") == "completed":
                if record.get("outputs_sha256") != {str(p): file_hash(p) for p in outputs} or not validator():
                    raise ValueError(f"Completed phase artifacts changed: {name}")
                return
            if not validator():
                if time.time() >= float(environment["GRPO_DEADLINE_UNIX"]):
                    raise BudgetExceeded("Wall-time budget exhausted before phase start")
                record.update(status="running", command=command, started_at_unix=time.time())
                atomic_json(state_path, state)
                started = time.monotonic()
                try:
                    logger.info("Round %s: %s; log %s", entry["index"], name, entry["directory"])
                    executor(command, Path(entry["directory"]) / f"{name}.log", environment)
                finally:
                    state["elapsed_seconds"] += time.monotonic() - started
                    record.pop("started_at_unix", None)
                    atomic_json(state_path, state)
                if not validator():
                    raise RuntimeError(f"Worker finished without a complete {name} artifact")
            record.update(status="completed", outputs_sha256={str(p): file_hash(p) for p in outputs})
            atomic_json(state_path, state)

        try:
            for index in range(1, config["rounds"] + 1):
                directory = output / f"round-{index:03d}"
                directory.mkdir(exist_ok=True)
                lineage = directory_hashes(incoming)
                if len(state["rounds"]) < index:
                    state["rounds"].append({"index": index, "directory": str(directory), "incoming_adapter_path": str(incoming),
                                            "incoming_adapter_sha256": lineage, "phases": {}})
                entry = state["rounds"][index - 1]
                if entry["incoming_adapter_sha256"] != lineage or entry["incoming_adapter_path"] != str(incoming):
                    raise ValueError("Round incoming adapter lineage changed")
                seed = round_seed(config, index)
                excluded_path = directory / "excluded-board-hashes.json"
                _write_once(excluded_path, sorted(seen))
                collection, rewards, training = directory / "collection", directory / "rewards", directory / "training"
                command = [sys.executable, "-m", "experiments.grpo.collect", "--output", str(collection),
                           "--policy", "hf", "--model-path", config["model_path"], "--adapter-path", str(incoming),
                           "--device", config["device"], "--dtype", config["dtype"], "--games", str(config["games"]),
                           "--boards-per-game", str(config["boards_per_game"]), "--batch-size", str(config["batch_size"]),
                           "--max-moves", str(config["max_moves"]), "--seed", str(seed),
                           "--exploration-game-fraction", str(config["exploration_game_fraction"]),
                           "--exploration-epsilon", str(config["exploration_epsilon"]), "--exclude-board-hashes", str(excluded_path)]
                if collection.exists():
                    command.append("--resume")
                phase(entry, "collect", command, lambda: _collection_valid(collection, config, seed),
                      [collection / n for n in ("manifest.json", "train.records.jsonl", "trainingseeds.json")])
                continuation_kwargs = {"device": config["device"], "dtype": config["dtype"], "model_path": config["model_path"],
                                       "adapter_path": str(incoming), "max_candidate_batch_size": max(4, config["batch_size"] * 4)}
                command = [sys.executable, "-m", "experiments.grpo.prepare", "--train-records", str(collection / "train.records.jsonl"),
                           "--train-manifest", str(collection / "manifest.json"), "--output", str(rewards),
                           "--continuation-factory", "experiments.grpo.policy:HFContinuationPolicy",
                           "--continuation-kwargs", json.dumps(continuation_kwargs), "--continuation-id", f"round-{index}-{digest(lineage)}",
                           "--rollouts", str(config["rollouts"]), "--train-limit", str(config["train_boards"]), "--seed", str(seed),
                           "--calibration-seed", str(seed), "--max-moves", str(config["max_moves"]),
                           "--score-weight", str(config["score_weight"]), "--corner-weight", str(config["corner_weight"]),
                           "--emptiness-weight", str(config["emptiness_weight"]), "--fixed-scale", str(config["score_scale"]),
                           "--scale-source", config["scale_source"], "--batch-size", str(config["batch_size"]),
                           "--cache-dir", str(directory / "rollout-cache"), "--exclude-board-hashes", str(excluded_path)]
                phase(entry, "prepare", command, lambda: _rewards_valid(rewards, config, seen),
                      [rewards / n for n in ("manifest.json", "prompts.jsonl", "reward_table.jsonl", "calibration.jsonl")])
                prompts = [json.loads(line) for line in (rewards / "prompts.jsonl").read_text().splitlines()]
                child_config = load_config(Path(config["training_config"]))
                child_config.update(config["training_overrides"])
                child_config.update(model_path=config["model_path"], incoming_adapter_path=str(incoming), reward_data=str(rewards),
                                    adapter_path=str(training), backend=config["backend"], device=config["device"],
                                    reward_condition="score+corner+emptiness", score_weight=config["score_weight"], seed=seed,
                                    corner_weight=config["corner_weight"], emptiness_weight=config["emptiness_weight"],
                                    max_steps=len(prompts) * child_config.get("num_iterations", 1), run_name=f"{output.name}-round-{index:03d}")
                training_config_path = directory / "training.config.json"
                _write_once(training_config_path, child_config)
                entry.update(selected_boards=len(prompts), prompt_shortfall=config["train_boards"] - len(prompts),
                             optimizer_updates=child_config["max_steps"])
                command = [sys.executable, "-m", "experiments.grpo.train", "--config", str(training_config_path)]
                from experiments.grpo.train import complete_training_checkpoints

                checkpoints = complete_training_checkpoints(training)
                if checkpoints and not _training_valid(training, child_config):
                    command.extend(["--resume-from-checkpoint", str(checkpoints[-1])])
                elif training.exists() and not _training_valid(training, child_config):
                    command.append("--restart-incomplete")
                phase(entry, "train", command, lambda: _training_valid(training, child_config),
                      [training / "run.json", training / "adapter/adapter_config.json", training / "adapter/adapter_model.safetensors",
                       training / "completions.jsonl", training / "behavior_logprobs.jsonl"])
                worker_config = {"model_path": config["model_path"], "incoming_adapter_path": str(incoming),
                                 "adapter_path": str(training / "adapter"), "reward_data": str(rewards),
                                 "output_dir": str(directory / "evaluation"), "device": config["device"], "dtype": config["dtype"],
                                 "batch_size": config["batch_size"], "max_moves": config["max_moves"],
                                 "seeds": json.loads(Path(config["evaluation_seeds"]).read_text())["seeds"][:config["evaluation_games"]]}
                evaluation_config_path = directory / "evaluation.config.json"
                _write_once(evaluation_config_path, worker_config)
                report_path = directory / "evaluation/report.json"

                def evaluation_valid() -> bool:
                    if not report_path.exists():
                        return False
                    report = json.loads(report_path.read_text())
                    if report.get("status") != "completed" or report.get("config_sha256") != digest(worker_config):
                        raise ValueError("Completed round evaluation has an incompatible identity")
                    identity_path = report_path.parent / "identity.json"
                    if (not identity_path.is_file()
                            or report.get("identity_sha256") != digest(json.loads(identity_path.read_text()))
                            or [game.get("seed") for game in report.get("games", [])] != worker_config["seeds"]):
                        raise ValueError("Round evaluation identity or game seed coverage changed")
                    if any(game["status"] == "failed" for game in report["games"]):
                        raise RuntimeError("Round evaluation contains failed games")
                    return True

                phase(entry, "evaluate", [sys.executable, "-m", "experiments.grpo.round_evaluation", "--config", str(evaluation_config_path)],
                      evaluation_valid, [report_path, report_path.parent / "identity.json"])
                seen.update(p["board_hash"] for p in prompts)
                incoming = training / "adapter"
                entry["status"] = "completed"
                atomic_json(directory / "round-report.json", {**entry, "evaluation": json.loads(report_path.read_text()),
                                                             "reward_diagnostics": json.loads((rewards / "manifest.json").read_text()).get("reward_diagnostics"),
                                                             "training_diagnostics": training_diagnostics(training, {p["board_hash"] for p in prompts}),
                                                             "training": json.loads((training / "run.json").read_text())})
                atomic_json(state_path, state)
            state.update(status="completed", final_adapter_path=str(incoming), unique_training_boards=len(seen),
                         cumulative_optimizer_updates=sum(r["optimizer_updates"] for r in state["rounds"]))
        except BudgetExceeded as error:
            state.update(status="budget_stopped", error=str(error))
        except KeyboardInterrupt:
            state.update(status="interrupted", error="Interrupted; resume the same run")
        except Exception as error:
            state.update(status="failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            atomic_json(state_path, state)
        return state


def main() -> None:
    """Preflight or execute the one-command round runner in the active environment."""
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "experiments/configs/grpo-iterative-unsloth.json")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--max-wall-hours", type=float, help="Override total active wall hours, including previous invocations")
    parser.add_argument("--max-rollout-attempts", type=int, help="Override total attempted continuations, including interrupted attempts")
    args = parser.parse_args()
    config = load_iteration_config(args.config)
    if args.max_wall_hours is not None:
        if not math.isfinite(args.max_wall_hours) or args.max_wall_hours <= 0:
            parser.error("--max-wall-hours must be finite and positive")
        config["max_wall_hours"] = args.max_wall_hours
    if args.max_rollout_attempts is not None:
        if args.max_rollout_attempts < 1:
            parser.error("--max-rollout-attempts must be positive")
        config["max_rollout_attempts"] = args.max_rollout_attempts
    if args.preflight_only:
        print(json.dumps({"config": config, "preflight": preflight(config)}, indent=2))
        return
    state = run_iterations(config, resume=args.resume)
    print(json.dumps({key: state.get(key) for key in ("status", "final_adapter_path", "unique_training_boards", "cumulative_optimizer_updates", "error")}, indent=2))
    if state["status"] == "budget_stopped":
        raise SystemExit(75)
    if state["status"] == "interrupted":
        raise SystemExit(130)


if __name__ == "__main__":
    main()
