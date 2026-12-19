"""Collect fresh 2048 gameplay decisions for GRPO training."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import math
import os
import random
import time
from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from experiments.common import ROOT, file_hash, git_state, stable_seed
from app.engine import legal_moves, max_tile, slide
from app.prompts import PROMPT_VERSION, SYSTEM_PROMPT
from experiments.openenv.game import Game2048
from experiments.grpo.sampling import SAMPLING_VERSION, select_records
from experiments.types import Board, Direction

logger = logging.getLogger(__name__)
DEFAULT_RESERVED_SEED_FILES = (
    ROOT / "experiments/configs/seeds-development.json",
    ROOT / "experiments/configs/seeds-final.json",
)
ENGINE_PATH = ROOT / "backend/app/engine.py"


class GreedyPolicy:
    """Choose the legal direction with the largest immediate merge score."""

    def choose(self, board: Board, legal: list[Direction], seed: int = 0) -> Direction:
        """Return the best immediate-score move, preserving legal order on ties."""
        del seed
        return max(legal, key=lambda direction: slide(board, direction)[1])


class RandomPolicy:
    """Choose a legal move from a stable per-decision random stream."""

    def choose(self, board: Board, legal: list[Direction], seed: int = 0) -> Direction:
        """Return a uniformly sampled legal direction."""
        del board
        return random.Random(seed).choice(legal)


def generate_training_seeds(seed: int, games: int) -> list[int]:
    """Create unique, deterministic 31-bit seeds for fresh training games.

    Args:
        seed: Root seed for the collection run.
        games: Number of independent game episodes to create.

    Returns:
        One stable seed per game in game-index order.

    Raises:
        ValueError: If the game count or root seed is invalid.
    """
    if type(seed) is not int or seed < 0 or type(games) is not int or games < 1:
        raise ValueError("seed must be nonnegative and games must be positive")
    seeds = [stable_seed(seed, "openenv-grpo-training-game-v1", index) % (2**31 - 1)
             for index in range(games)]
    if len(set(seeds)) != games:
        raise ValueError("Stable training seed collision; choose a different seed or game count")
    return seeds


def load_reserved_seeds(paths: tuple[Path, ...] = DEFAULT_RESERVED_SEED_FILES) -> tuple[set[int], dict[str, str]]:
    """Load development and final seed files before constructing a policy.

    Args:
        paths: Seed files that must remain isolated from collection games.

    Returns:
        Reserved seed values and file hashes keyed by repository-relative path.

    Raises:
        ValueError: If a file has the wrong purpose or invalid seed values.
        FileNotFoundError: If a protected seed file is missing.
    """
    all_seeds: set[int] = set()
    hashes: dict[str, str] = {}
    expected_purposes = {"seeds-development.json": "development", "seeds-final.json": "final"}
    for path in paths:
        data = json.loads(path.read_text())
        expected = expected_purposes.get(path.name)
        if expected is not None and data.get("purpose") != expected:
            raise ValueError(f"Seed file {path} must declare purpose={expected!r}")
        seeds = data.get("seeds")
        if (not isinstance(seeds, list) or any(type(value) is not int or value < 0 for value in seeds)
                or len(seeds) != len(set(seeds))):
            raise ValueError(f"Seed file {path} must contain unique nonnegative integer seeds")
        overlap = all_seeds.intersection(seeds)
        if overlap:
            raise ValueError(f"Protected seed files overlap: {sorted(overlap)[:5]}")
        all_seeds.update(seeds)
        try:
            label = path.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            label = str(path.resolve())
        hashes[label] = file_hash(path)
    return all_seeds, hashes


def _observation(value: Any) -> dict[str, Any]:
    """Convert SDK model or lightweight wrapper result to a plain mapping."""
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "model_dump"):
        result = value.model_dump(mode="json")
        if isinstance(result, dict):
            return cast(dict[str, Any], result)
    raise TypeError("OpenEnv reset/step must return an observation mapping or Pydantic model")


def _default_environment(max_moves: int) -> Any:
    """Construct the official in-process OpenEnv implementation lazily."""
    from experiments.openenv.environment import TwentyFortyEightEnvironment

    return TwentyFortyEightEnvironment(max_moves=max_moves)


class _RemoteEnvironment:
    """Synchronous adapter for a remote OpenEnv endpoint."""

    def __init__(self, base_url: str, max_moves: int) -> None:
        """Connect to one remote game session.

        Args:
            base_url: OpenEnv server URL.
            max_moves: Per-episode cap passed to reset.
        """
        from experiments.openenv.client import TwentyFortyEightEnv
        from experiments.openenv.models import GameAction

        self._client = TwentyFortyEightEnv(base_url=base_url).sync()
        self._action_type = GameAction
        self._max_moves = max_moves
        self._entered = False

    def reset(self, seed: int, max_moves: int) -> Any:
        """Start a fresh remote game and return its observation model."""
        if not self._entered:
            self._client.__enter__()
            self._entered = True
        result = self._client.reset(seed=seed, max_moves=max_moves or self._max_moves)
        return result.observation

    def step_json(self, action: dict[str, str]) -> Any:
        """Apply a strict direction through the typed remote client."""
        result = self._client.step(self._action_type(direction=action["direction"]))
        return result.observation

    def close(self) -> None:
        """Release the remote OpenEnv session."""
        if self._entered:
            self._client.__exit__(None, None, None)
            self._entered = False


def _default_policy(
    policy_name: str, adapter_path: Path | None, model_path: Path | None = None,
    device: str = "cuda", dtype: str = "float32",
) -> Any:
    """Construct the requested policy only after seed isolation is verified."""
    if policy_name == "greedy":
        return GreedyPolicy()
    if policy_name == "random":
        return RandomPolicy()
    if policy_name == "mlx":
        from experiments.grpo.mlx_policy import MLXContinuationPolicy

        return MLXContinuationPolicy(
            model_path=model_path or ROOT / "artifacts/models/qwen3-1.7b",
            adapter_path=adapter_path or ROOT / "runs/sft-pilot",
        )
    if policy_name != "hf":
        raise ValueError(f"Unknown policy {policy_name!r}")
    from experiments.grpo.policy import HFContinuationPolicy

    return HFContinuationPolicy(
        model_path=model_path or ROOT / "artifacts/models/qwen3-1.7b-sft-2048",
        adapter_path=adapter_path,
        dtype=dtype,
        device=device,
    )


def _policy_metadata(policy: Any, policy_name: str, adapter_path: Path | None) -> dict[str, Any]:
    """Return stable model or baseline identity without serializing a live object."""
    if hasattr(policy, "metadata"):
        return cast(dict[str, Any], policy.metadata())
    return {
        "policy": policy_name,
        "adapter_path": str(adapter_path) if adapter_path is not None else None,
        "decoder": "deterministic_legal_action_policy_v1",
    }


def _atomic_write(path: Path, content: bytes) -> None:
    """Replace one file atomically after its complete contents are on disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _require_empty_resume_scaffold(output: Path, checkpoint_dir: Path) -> None:
    """Allow identity initialization only when existing paths are empty scaffolding.

    A crash can occur after ``mkdir`` creates the output/checkpoint directories
    but before the collection identity is published. Resume may recover that
    state because it contains no completed work. Any file, symlink, or unrelated
    directory keeps the missing identity ambiguous and is rejected.
    """
    output = output.absolute()
    checkpoint_dir = checkpoint_dir.absolute()
    if output == checkpoint_dir:
        raise ValueError("Output and checkpoint directories must be distinct")
    if not output.exists() and not checkpoint_dir.exists():
        raise ValueError("No resumable collection scaffold found")
    for path in (output, checkpoint_dir):
        if path.is_symlink():
            raise ValueError(f"Cannot initialize resume identity through a symlink: {path}")
        if path.exists() and not path.is_dir():
            raise ValueError(f"Resume scaffold is not a directory: {path}")

    try:
        relative_checkpoint = checkpoint_dir.relative_to(output)
    except ValueError:
        relative_checkpoint = None

    if output.exists():
        if relative_checkpoint is None:
            if any(output.iterdir()):
                raise ValueError("Cannot initialize resume identity in a nonempty output directory")
        else:
            cursor = output
            for component in relative_checkpoint.parts:
                if cursor.exists():
                    entries = list(cursor.iterdir())
                    if any(entry.name != component for entry in entries):
                        raise ValueError("Cannot initialize resume identity with unknown output files")
                cursor = cursor / component
                if cursor.is_symlink() or (cursor.exists() and not cursor.is_dir()):
                    raise ValueError(f"Resume scaffold is not a directory: {cursor}")

    if checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
        raise ValueError("Cannot initialize resume identity with checkpoint files present")


def _canonical_json(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _hash_directory(path: Path | None) -> dict[str, str]:
    """Hash every file in a local checkpoint directory without loading a model."""
    if path is None:
        return {}
    if not path.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {path}")
    files = sorted(item for item in path.rglob("*") if item.is_file())
    if not files:
        raise ValueError(f"Checkpoint directory contains no files: {path}")
    return {item.relative_to(path).as_posix(): file_hash(item) for item in files}


def _budget_exception_types() -> tuple[type[BaseException], ...]:
    """Load the runner's budget exception lazily to keep collection standalone."""
    try:
        from experiments.grpo.runtime import BudgetExceeded
    except ImportError:
        return ()
    return (BudgetExceeded,)


def _check_work_budget() -> None:
    """Poll the iterative runner's optional wall-clock budget hook."""
    try:
        from experiments.grpo.runtime import check_work_budget
    except ImportError:
        return
    check_work_budget()


def _cache_identity(
    *, games: int, boards_per_game: int, max_moves: int, seed: int,
    policy_name: str, adapter_path: Path | None, model_path: Path | None,
    device: str, dtype: str, environment_url: str | None,
    exploration_game_fraction: float, exploration_epsilon: float,
    batch_size: int, training_seeds: list[int], reserved_hashes: dict[str, str],
    excluded_board_hashes: set[str], policy_factory: Callable[..., Any] | None,
    environment_factory: Callable[..., Any] | None,
) -> dict[str, Any]:
    """Describe all inputs that can change a collected episode or board set."""
    resolved_model = model_path
    if resolved_model is None and policy_name == "hf":
        resolved_model = ROOT / "artifacts/models/qwen3-1.7b-sft-2048"
    elif resolved_model is None and policy_name == "mlx":
        resolved_model = ROOT / "artifacts/models/qwen3-1.7b"
    model_files = _hash_directory(resolved_model) if policy_factory is None else {}
    adapter_files = (
        _hash_directory(adapter_path)
        if adapter_path is not None and policy_factory is None else {}
    )
    custom_policy = None
    if policy_factory is not None:
        custom_policy = f"{policy_factory.__module__}:{getattr(policy_factory, '__qualname__', type(policy_factory).__qualname__)}"
    custom_environment = None
    if environment_factory is not None:
        custom_environment = f"{environment_factory.__module__}:{getattr(environment_factory, '__qualname__', type(environment_factory).__qualname__)}"
    implementation = {
        "collector": file_hash(Path(__file__)),
        "sampling": file_hash(Path(__file__).with_name("sampling.py")),
        "engine": file_hash(ENGINE_PATH),
        "prompt": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "openenv": {
            name: file_hash(ROOT / "experiments/openenv" / name)
            for name in ("game.py", "environment.py", "models.py", "client.py")
        },
        "policy_sources": {
            "hf_policy": file_hash(ROOT / "experiments/grpo/policy.py"),
            "mlx_policy": file_hash(ROOT / "experiments/grpo/mlx_policy.py"),
            "evaluation_policy": file_hash(ROOT / "experiments/evaluation/policies.py"),
            "mlx_evaluation_policy": file_hash(ROOT / "experiments/evaluation/mlx_policy.py"),
        },
    }
    return {
        "schema_version": 1,
        "prompt_version": PROMPT_VERSION,
        "collection": {
            "games": games, "boards_per_game": boards_per_game,
            "max_moves": max_moves, "root_seed": seed,
            "training_seeds": training_seeds,
            "exploration_game_fraction": exploration_game_fraction,
            "exploration_epsilon": exploration_epsilon,
            "batch_size": batch_size,
            "excluded_board_hashes": sorted(excluded_board_hashes),
        },
        "policy": {
            "name": policy_name, "model_path": str(resolved_model.resolve()) if resolved_model else None,
            "model_files_sha256": model_files,
            "adapter_path": str(adapter_path.resolve()) if adapter_path else None,
            "adapter_files_sha256": adapter_files,
            "device": device, "dtype": dtype, "factory": custom_policy,
        },
        "environment": {
            "transport": "websocket" if environment_url else "in-process",
            "url_sha256": hashlib.sha256(environment_url.encode()).hexdigest() if environment_url else None,
            "factory": custom_environment,
        },
        "reserved_seed_file_sha256": reserved_hashes,
        "implementation_sha256": implementation,
        "dependency_versions": {
            package: importlib.metadata.version(package)
            for package in ("openenv", "openenv-core", "pydantic", "torch", "transformers", "mlx-lm", "peft")
            if _has_distribution(package)
        },
    }


def _load_cached_episodes(
    cache_dir: Path, identity: dict[str, Any], training_seeds: list[int], *,
    include_failed: bool = False,
) -> dict[int, _EpisodeResult]:
    """Read and verify durable per-game episode results before resuming."""
    identity_sha = hashlib.sha256(_canonical_json(identity)).hexdigest()
    cached: dict[int, _EpisodeResult] = {}
    expected_names = {f"episode-{index:05d}.json" for index in range(len(training_seeds))}
    unexpected = {
        path.name for path in cache_dir.glob("episode-*.json")
        if path.name not in expected_names
    }
    if unexpected:
        raise ValueError(f"Unexpected episode cache files: {sorted(unexpected)}")
    for game_id, seed in enumerate(training_seeds):
        path = cache_dir / f"episode-{game_id:05d}.json"
        if not path.exists():
            continue
        item = json.loads(path.read_text())
        if item.get("schema_version") != 1 or item.get("identity_sha256") != identity_sha:
            raise ValueError(f"Episode cache identity mismatch: {path}")
        if item.get("game_id") != game_id or item.get("seed") != seed:
            raise ValueError(f"Episode cache seed/index mismatch: {path}")
        episode, rows = item.get("episode"), item.get("records")
        if not isinstance(episode, dict) or not isinstance(rows, list):
            raise ValueError(f"Malformed episode cache: {path}")
        if episode.get("game_id") != game_id or episode.get("seed") != seed:
            raise ValueError(f"Cached episode metadata mismatch: {path}")
        content = {"episode": episode, "records": rows}
        if hashlib.sha256(_canonical_json(content)).hexdigest() != item.get("content_sha256"):
            raise ValueError(f"Episode cache content hash mismatch: {path}")
        if any(row.get("game_id") != game_id or row.get("game_seed") != seed for row in rows):
            raise ValueError(f"Cached record identity mismatch: {path}")
        if episode.get("status") == "failed" and not include_failed:
            continue
        if episode.get("status") not in ("game_over", "capped", "failed"):
            raise ValueError(f"Cached episode has invalid completion status: {path}")
        cached[game_id] = (rows, episode)
    return cached


def _persist_episode(cache_dir: Path, identity: dict[str, Any], result: _EpisodeResult) -> None:
    """Persist one completed game and its selected candidates atomically."""
    rows, episode = result
    content = {"episode": episode, "records": rows}
    identity_sha = hashlib.sha256(_canonical_json(identity)).hexdigest()
    item = {
        "schema_version": 1, "identity_sha256": identity_sha,
        "game_id": episode["game_id"], "seed": episode["seed"],
        **content,
        "content_sha256": hashlib.sha256(_canonical_json(content)).hexdigest(),
    }
    _atomic_write(cache_dir / f"episode-{episode['game_id']:05d}.json", _canonical_json(item))


def _verify_loaded_policy(policy: Any, identity: dict[str, Any], injected: bool) -> None:
    """Check runtime checkpoint metadata against the hashes verified pre-load."""
    if injected or identity["policy"]["name"] not in ("hf", "mlx"):
        return
    metadata_method = getattr(policy, "metadata", None)
    if not callable(metadata_method):
        raise ValueError("Model policy must expose metadata() for resumable collection identity")
    metadata = metadata_method()
    expected_model = identity["policy"]["model_files_sha256"]
    expected_adapter = identity["policy"]["adapter_files_sha256"]
    if "checkpoint" in metadata:
        actual_model = metadata["checkpoint"].get("weight_sha256", {})
        if any(expected_model.get(name) != digest for name, digest in actual_model.items()):
            raise ValueError("Loaded model weights differ from the pre-load collection identity")
        metadata_names = {
            "config.json": "config.json",
            "index.json": "model.safetensors.index.json",
            "model.safetensors.index.json": "model.safetensors.index.json",
            "tokenizer.json": "tokenizer.json",
            "chat_template.jinja": "chat_template.jinja",
        }
        actual_metadata = metadata["checkpoint"].get("metadata_sha256", {})
        if any(expected_model.get(metadata_names[name]) != digest
               for name, digest in actual_metadata.items() if name in metadata_names):
            raise ValueError("Loaded model metadata differs from the pre-load collection identity")
        actual_adapter = metadata.get("adapter_file_sha256", {})
        if actual_adapter != expected_adapter:
            raise ValueError("Loaded adapter files differ from the pre-load collection identity")
    elif "file_sha256" in metadata:
        actual_files = metadata["file_sha256"]
        for name, digest in actual_files.items():
            is_model = name.startswith("model/")
            relative = name.removeprefix("model/").removeprefix("adapter/")
            files = expected_model if is_model else expected_adapter
            if files.get(relative) != digest:
                raise ValueError("Loaded MLX checkpoint files differ from collection identity")
    else:
        raise ValueError("Model policy metadata does not identify checkpoint contents")


def _sample_game_records(
    decisions: list[dict[str, Any]],
    boards_per_game: int,
    root_seed: int,
    game_seed: int,
    game_id: int,
    game_status: str,
    excluded_board_hashes: set[str] | None = None,
) -> dict[str, Any]:
    """Select a bounded, reproducible sample balanced across three game stages."""
    count = len(decisions)
    for decision in decisions:
        stage = min(2, 3 * decision["move_number"] // count)
        decision["stage"] = stage
    candidates = [
        {
            "game_id": game_id,
            **decision,
            "game_seed": game_seed,
            "action_source": "collector_chosen_not_expert",
            "collector_game_status": game_status,
            "episode_terminated": game_status == "game_over",
            "episode_truncated": game_status == "capped",
        }
        for decision in decisions
    ]
    return select_records(
        candidates, boards_per_game,
        stable_seed(root_seed, "openenv-board-sample-v2", game_seed), balance_by="stage",
        excluded_board_hashes=excluded_board_hashes,
    )


@dataclass(frozen=True)
class _Decision:
    """One model-policy request from a suspended, independently seeded game."""

    board: Board
    legal: list[Direction]
    seed: int
    move_number: int


_EpisodeResult = tuple[list[dict[str, Any]], dict[str, Any]]
_EpisodeStream = Generator[_Decision, Direction, _EpisodeResult]


def _episode(
    environment: Any,
    seed: int,
    game_id: int,
    max_moves: int,
    boards_per_game: int,
    root_seed: int,
    exploration_epsilon: float = 0.0,
    collector_mode: str = "base",
    excluded_board_hashes: set[str] | None = None,
) -> _EpisodeStream:
    """Yield policy requests while owning one OpenEnv session and its RNG."""
    decisions: list[dict[str, Any]] = []
    score = 0
    board: Board = []
    status = "failed"
    error: str | None = None
    random_actions = 0
    started = time.perf_counter()
    try:
        observation = _observation(environment.reset(seed=seed, max_moves=max_moves))
        for move_number in range(max_moves):
            _check_work_budget()
            board = observation["board"]
            score = int(observation.get("score", score))
            legal = list(observation["legal_moves"])
            if observation.get("done") or not legal:
                status = str(observation.get("status", "game_over"))
                break
            if legal_moves(board) != legal:
                raise ValueError("OpenEnv legal_moves do not match the shared 2048 engine")
            decision_seed = stable_seed(seed, "collector-policy-decision-v1", move_number)
            decision_rng = random.Random(stable_seed(decision_seed, "collector-exploration-v1"))
            exploratory_action = exploration_epsilon > 0 and decision_rng.random() < exploration_epsilon
            if exploratory_action:
                direction = decision_rng.choice(legal)
                random_actions += 1
            else:
                direction = yield _Decision(board, legal, decision_seed, move_number)
            if direction not in legal:
                raise ValueError(f"Policy selected illegal action {direction!r}; legal moves are {legal}")
            decisions.append({
                "move_number": int(observation.get("moves", move_number)),
                "board": board,
                "direction": direction,
                "legal_moves": legal,
                "collector_mode": collector_mode,
                "exploration_epsilon": exploration_epsilon,
                "action_selection": "uniform_random_legal" if exploratory_action else "base_policy",
            })
            if isinstance(environment, Game2048):
                next_observation = environment.step(direction)
            elif hasattr(environment, "step_json"):
                next_observation = environment.step_json({"direction": direction})
            else:
                action: Any = {"direction": direction}
                try:
                    from experiments.openenv.models import GameAction

                    action = GameAction(direction=direction)
                except ImportError:
                    pass
                next_observation = environment.step(action)
            observation = _observation(next_observation)
            score = int(observation.get("score", score))
            board = observation["board"]
            if observation.get("done"):
                status = str(observation.get("status", "game_over"))
                break
        else:
            status = "capped"
        if status not in ("game_over", "capped"):
            status = "game_over" if not legal_moves(board) else "capped"
    except _budget_exception_types():
        raise
    except Exception as exception:  # Preserve failed games in the output manifest.
        status = "failed"
        error = f"{type(exception).__name__}: {exception}"
    finally:
        if hasattr(environment, "close"):
            try:
                environment.close()
            except Exception as exception:
                status = "failed"
                error = error or f"Environment close failed: {type(exception).__name__}: {exception}"

    moves = int(observation.get("moves", len(decisions))) if "observation" in locals() else len(decisions)
    if board:
        score = int(observation.get("score", score)) if "observation" in locals() else score
        final_tile = max_tile(board)
    else:
        final_tile = 0
    episode = {
        "game_id": game_id,
        "seed": seed,
        "status": status,
        "score": score,
        "max_tile": final_tile,
        "moves": moves,
        "terminated": status == "game_over",
        "truncated": status == "capped",
        "error": error,
        "collected_decisions": len(decisions),
        "selected_decisions": min(boards_per_game, len(decisions)),
        "elapsed_seconds": time.perf_counter() - started,
        "collector_mode": collector_mode,
        "exploration_epsilon": exploration_epsilon,
        "random_legal_actions": random_actions,
    }
    selection = _sample_game_records(
        decisions, boards_per_game, root_seed, seed, game_id, status,
        excluded_board_hashes,
    )
    rows = cast(list[dict[str, Any]], selection["records"])
    episode["selected_decisions"] = len(rows)
    episode["board_selection"] = selection["diagnostics"]
    return rows, episode


def _play_game(
    environment: Any,
    policy: Any,
    seed: int,
    game_id: int,
    max_moves: int,
    boards_per_game: int,
    root_seed: int,
    exploration_epsilon: float = 0.0,
    collector_mode: str = "base",
) -> _EpisodeResult:
    """Drive one episode serially as a reference for scheduler parity checks."""
    stream = _episode(environment, seed, game_id, max_moves, boards_per_game, root_seed,
                      exploration_epsilon, collector_mode)
    try:
        request = next(stream)
        while True:
            try:
                action = policy.choose(request.board, request.legal, request.seed)
            except Exception as error:
                request = stream.throw(error)
            else:
                request = stream.send(action)
    except StopIteration as result:
        return cast(_EpisodeResult, result.value)
    finally:
        stream.close()


@dataclass
class _ActiveEpisode:
    """A live OpenEnv session suspended at its next model decision."""

    index: int
    environment: Any
    stream: _EpisodeStream
    request: _Decision


def _collect_games(
    policy: Any,
    make_environment: Callable[[], Any],
    training_seeds: list[int],
    exploratory_seeds: set[int],
    *,
    batch_size: int,
    max_moves: int,
    boards_per_game: int,
    seed: int,
    exploration_epsilon: float,
    excluded_board_hashes: set[str] | None = None,
    completed: dict[int, _EpisodeResult] | None = None,
    on_episode: Callable[[int, _EpisodeResult], None] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Advance independent episodes, batching only their pending model requests."""
    active: list[_ActiveEpisode] = []
    results: dict[int, _EpisodeResult] = dict(completed or {})
    next_index = 0
    choose_batch = getattr(policy, "choose_batch", None)
    supports_batch = callable(choose_batch)
    inference = {"requested_batch_size": batch_size, "supports_batch_policy": supports_batch,
                 "policy_calls": 0, "policy_decisions": 0, "max_policy_batch": 0}
    started = time.perf_counter()
    last_progress = started

    def finish(index: int, result: _EpisodeResult) -> None:
        """Retain results in seed order while reporting completions immediately."""
        results[index] = result
        if on_episode is not None:
            on_episode(index, result)
        _check_work_budget()
        episode = result[1]
        logger.info(
            "game %d/%d seed=%d status=%s score=%d moves=%d selected=%d%s",
            index + 1, len(training_seeds), training_seeds[index], episode["status"],
            episode["score"], episode["moves"], episode["selected_decisions"],
            f" error={episode['error']}" if episode["error"] else "",
        )

    logger.info("Collecting %d games (%d cached); up to %d active sessions; batched policy=%s",
                len(training_seeds), len(results), min(batch_size, len(training_seeds)), supports_batch and batch_size > 1)
    try:
        while active or next_index < len(training_seeds):
            _check_work_budget()
            while len(active) < batch_size and next_index < len(training_seeds):
                while next_index in results:
                    next_index += 1
                if next_index >= len(training_seeds):
                    break
                index = next_index
                next_index += 1
                game_seed = training_seeds[index]
                environment = make_environment()
                if any(game.environment is environment for game in active):
                    raise ValueError("Batched collection requires an independent environment per active game")
                stream = _episode(
                    environment, game_seed, index, max_moves, boards_per_game, seed,
                    exploration_epsilon if game_seed in exploratory_seeds else 0.0,
                    "exploratory" if game_seed in exploratory_seeds else "base",
                    excluded_board_hashes,
                )
                try:
                    request = next(stream)
                except StopIteration as completed:
                    finish(index, cast(_EpisodeResult, completed.value))
                else:
                    active.append(_ActiveEpisode(index, environment, stream, request))
            if not active:
                continue
            outcomes: list[tuple[_ActiveEpisode, Direction | None, Exception | None]] = []
            if supports_batch and batch_size > 1:
                assert callable(choose_batch)
                inference["policy_calls"] += 1
                inference["policy_decisions"] += len(active)
                inference["max_policy_batch"] = max(inference["max_policy_batch"], len(active))
                try:
                    _check_work_budget()
                    actions = choose_batch([game.request.board for game in active],
                                           [game.request.legal for game in active])
                    if len(actions) != len(active):
                        raise ValueError("Batched policy must return exactly one action per active game")
                    outcomes = [(game, action, None) for game, action in zip(active, actions, strict=True)]
                except _budget_exception_types():
                    raise
                except Exception as error:
                    outcomes = [(game, None, error) for game in active]
            else:
                for game in active:
                    inference["policy_calls"] += 1
                    inference["policy_decisions"] += 1
                    inference["max_policy_batch"] = 1
                    try:
                        _check_work_budget()
                        action = policy.choose(game.request.board, game.request.legal, game.request.seed)
                    except _budget_exception_types():
                        raise
                    except Exception as error:
                        outcomes.append((game, None, error))
                    else:
                        outcomes.append((game, action, None))
            survivors = []
            for game, action, policy_error in outcomes:
                try:
                    game.request = (game.stream.throw(policy_error) if policy_error is not None
                                    else game.stream.send(cast(Direction, action)))
                except StopIteration as completed:
                    finish(game.index, cast(_EpisodeResult, completed.value))
                else:
                    survivors.append(game)
            active = survivors
            now = time.perf_counter()
            if now - last_progress >= 10:
                moves = sum(result[1]["moves"] for result in results.values())
                moves += sum(game.request.move_number for game in active)
                logger.info("Collection progress: %d/%d games finished, %d active, %d moves, elapsed %.1f min",
                            len(results), len(training_seeds), len(active), moves, (now - started) / 60)
                last_progress = now
    finally:
        for game in active:
            game.stream.close()
    ordered = [results[index] for index in range(len(training_seeds))]
    return ([row for rows, _ in ordered for row in rows], [episode for _, episode in ordered], inference)


def collect(
    output: Path,
    *,
    games: int = 16,
    boards_per_game: int = 4,
    max_moves: int = 10000,
    seed: int = 2048,
    policy_name: str = "hf",
    adapter_path: Path | None = None,
    model_path: Path | None = None,
    device: str = "cuda",
    environment_factory: Callable[[int], Any] | None = None,
    policy_factory: Callable[[str, Path | None], Any] | None = None,
    reserved_seed_files: tuple[Path, ...] = DEFAULT_RESERVED_SEED_FILES,
    environment_url: str | None = None,
    exploration_game_fraction: float = 0.25,
    exploration_epsilon: float = 0.10,
    batch_size: int = 8,
    resume: bool = False,
    dtype: str = "float32",
    checkpoint_dir: Path | None = None,
    excluded_board_hashes: set[str] | None = None,
) -> dict[str, Any]:
    """Collect staged decisions from fresh games and write a train manifest.

    Seed files are loaded and checked before ``policy_factory`` runs, so a
    model is never loaded when generated training seeds overlap evaluation sets.
    The output manifest identifies selected actions as collector-generated
    decisions; this data does not contain expert labels.

    Args:
        output: Directory for records, training seeds, and manifest.
        games: Number of independent environment resets.
        boards_per_game: Maximum staged records retained from each episode.
        max_moves: Episode move cap; capped games remain explicitly marked.
        seed: Root used for deterministic training seeds and sampling.
        policy_name: ``mlx``, ``hf``, ``greedy``, or ``random``.
        adapter_path: MLX adapter (defaults to SFT) or optional HF GRPO adapter.
        model_path: Optional local base-model override for model policies.
        device: HF inference accelerator, either ``cuda`` or ``mps``.
        environment_factory: Injectable environment constructor for tests.
        policy_factory: Injectable policy constructor for tests.
        reserved_seed_files: Development/final seed files to protect.
        environment_url: Optional remote OpenEnv URL; local in-process is default.
        exploration_game_fraction: Fraction of games assigned seeded exploratory play.
        exploration_epsilon: Probability of a uniform legal action in those games.
        batch_size: Maximum independent active games; batch-capable policies score them together.
        resume: Resume from verified per-game cache entries in ``checkpoint_dir``.
        dtype: Model inference dtype, either ``float32`` or ``bfloat16``.
        checkpoint_dir: Durable per-episode cache directory; defaults under ``output``.
        excluded_board_hashes: Previously selected boards to omit from this round.

    Returns:
        Collection manifest data.

    Raises:
        FileExistsError: If output/checkpoint state exists without explicit resume.
        ValueError: If arguments are invalid or training seeds overlap protected sets.
    """
    output = Path(output)
    checkpoint_dir = checkpoint_dir or output / ".collection-checkpoints"
    checkpoint_dir = Path(checkpoint_dir)
    if output.exists() and not resume:
        raise FileExistsError(f"Output already exists: {output}")
    if checkpoint_dir.exists() and not resume:
        raise FileExistsError(f"Collection checkpoint directory already exists: {checkpoint_dir}")
    if type(games) is not int or games < 1:
        raise ValueError("games must be a positive integer")
    if type(boards_per_game) is not int or boards_per_game < 1:
        raise ValueError("boards_per_game must be a positive integer")
    if type(max_moves) is not int or max_moves < 1:
        raise ValueError("max_moves must be a positive integer")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if policy_name not in ("mlx", "hf", "greedy", "random"):
        raise ValueError("policy_name must be mlx, hf, greedy, or random")
    if device not in ("cuda", "mps"):
        raise ValueError("device must be cuda or mps")
    if dtype not in ("float32", "bfloat16"):
        raise ValueError("dtype must be float32 or bfloat16")
    if policy_name == "mlx" and dtype != "float32":
        raise ValueError("MLX collection supports float32 only")
    for name, value in (("exploration_game_fraction", exploration_game_fraction),
                        ("exploration_epsilon", exploration_epsilon)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be a finite number in [0, 1]")

    training_seeds = generate_training_seeds(seed, games)
    reserved_seeds, reserved_hashes = load_reserved_seeds(reserved_seed_files)
    overlap = set(training_seeds).intersection(reserved_seeds)
    if overlap:
        raise ValueError(f"Generated training seeds overlap development/final seeds: {sorted(overlap)}")
    exploration_count = math.floor(games * exploration_game_fraction + 0.5)
    exploratory_seeds = set(sorted(
        training_seeds, key=lambda game_seed: stable_seed(seed, "collector-exploration-games-v1", game_seed)
    )[:exploration_count])

    excluded_board_hashes = set(excluded_board_hashes or ())
    if any(not isinstance(digest, str) or len(digest) != 64
           or any(character not in "0123456789abcdef" for character in digest)
           for digest in excluded_board_hashes):
        raise ValueError("excluded_board_hashes must contain lowercase SHA-256 strings")
    identity = _cache_identity(
        games=games, boards_per_game=boards_per_game, max_moves=max_moves, seed=seed,
        policy_name=policy_name, adapter_path=adapter_path, model_path=model_path,
        device=device, dtype=dtype, environment_url=environment_url,
        exploration_game_fraction=exploration_game_fraction,
        exploration_epsilon=exploration_epsilon, batch_size=batch_size,
        training_seeds=training_seeds, reserved_hashes=reserved_hashes,
        excluded_board_hashes=excluded_board_hashes,
        policy_factory=policy_factory, environment_factory=environment_factory,
    )
    identity_sha = hashlib.sha256(_canonical_json(identity)).hexdigest()
    identity_path = checkpoint_dir / "identity.json"
    manifest_path = output / "manifest.json"

    if resume:
        if not identity_path.is_file():
            _require_empty_resume_scaffold(output, checkpoint_dir)
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write(identity_path, _canonical_json({"identity": identity, "identity_sha256": identity_sha}))
            completed = {}
        else:
            saved_identity = json.loads(identity_path.read_text())
            if saved_identity != {"identity": identity, "identity_sha256": identity_sha}:
                raise ValueError("Collection resume identity mismatch; change output/checkpoint directory")
            all_cached = _load_cached_episodes(
                checkpoint_dir, identity, training_seeds, include_failed=True
            )
            if manifest_path.is_file():
                cached_manifest = cast(dict[str, Any], json.loads(manifest_path.read_text()))
                train_file = output / cached_manifest["outputs"]["train"]["records"]
                seed_file = output / cached_manifest["seed_isolation"]["training_seed_file"]
                if (cached_manifest.get("collection_cache", {}).get("identity_sha256") != identity_sha
                        or len(all_cached) != games
                        or not train_file.is_file()
                        or file_hash(train_file) != cached_manifest["outputs"]["train"]["records_sha256"]
                        or not seed_file.is_file()
                        or file_hash(seed_file) != cached_manifest["seed_isolation"]["training_seed_sha256"]):
                    raise ValueError("Completed collection manifest or records failed identity/content validation")
                cache_digests = cached_manifest["collection_cache"].get("episode_content_sha256", {})
                expected_cache_digests = {
                    f"episode-{index:05d}": json.loads(
                        (checkpoint_dir / f"episode-{index:05d}.json").read_text()
                    )["content_sha256"]
                    for index in range(games)
                }
                if cache_digests != expected_cache_digests:
                    raise ValueError("Completed collection episode cache digest mismatch")
                return cached_manifest
            completed = _load_cached_episodes(checkpoint_dir, identity, training_seeds)
    else:
        checkpoint_dir.mkdir(parents=True, exist_ok=False)
        _atomic_write(identity_path, _canonical_json({"identity": identity, "identity_sha256": identity_sha}))

    if output.exists() and not manifest_path.exists():
        allowed = {"train.records.jsonl", "trainingseeds.json"}
        try:
            relative_cache = checkpoint_dir.relative_to(output)
        except ValueError:
            relative_cache = None
        if relative_cache is not None:
            if not relative_cache.parts:
                allowed.update(item.name for item in checkpoint_dir.iterdir())
            else:
                allowed.add(relative_cache.parts[0])
        unexpected = {item.name for item in output.iterdir()} - allowed
        if unexpected:
            raise FileExistsError(f"Output contains uncommitted files without a valid resume manifest: {output}")

    if not resume:
        completed = {}
    if not output.exists():
        output.mkdir(parents=True)
    on_episode = lambda _index, result: _persist_episode(checkpoint_dir, identity, result)

    def make_environment() -> Any:
        """Give each active episode its own local game or remote session."""
        if environment_factory is not None:
            return environment_factory(max_moves)
        if environment_url is not None:
            return _RemoteEnvironment(environment_url, max_moves)
        return _default_environment(max_moves)

    if len(completed) < games:
        # Only load a model after cache identity, seed isolation, and cache entries pass.
        policy = (policy_factory(policy_name, adapter_path) if policy_factory is not None
                  else _default_policy(policy_name, adapter_path, model_path, device, dtype))
        _verify_loaded_policy(policy, identity, policy_factory is not None)
        rows, episodes, inference = _collect_games(
            policy, make_environment, training_seeds, exploratory_seeds, batch_size=batch_size,
            max_moves=max_moves, boards_per_game=boards_per_game, seed=seed,
            exploration_epsilon=exploration_epsilon,
            excluded_board_hashes=excluded_board_hashes,
            completed=completed, on_episode=on_episode,
        )
        model_metadata = _policy_metadata(policy, policy_name, adapter_path)
    else:
        ordered = [completed[index] for index in range(games)]
        rows = [row for episode_rows, _ in ordered for row in episode_rows]
        episodes = [episode for _, episode in ordered]
        inference = {"requested_batch_size": batch_size, "supports_batch_policy": None,
                     "policy_calls": 0, "policy_decisions": 0, "max_policy_batch": 0,
                     "all_episodes_reused": True}
        model_metadata = {
            "identity_only": True,
            "model_path": identity["policy"]["model_path"],
            "model_files_sha256": identity["policy"]["model_files_sha256"],
            "adapter_path": identity["policy"]["adapter_path"],
            "adapter_files_sha256": identity["policy"]["adapter_files_sha256"],
            "device": device, "dtype": dtype,
            "decoder": "recorded_in_collection_identity; model not loaded during cache reuse",
        }

    records_path = output / "train.records.jsonl"
    record_bytes = b"".join(_canonical_json(row) for row in rows)
    _atomic_write(records_path, record_bytes)
    seed_path = output / "trainingseeds.json"
    _atomic_write(seed_path, json.dumps({
        "purpose": "training",
        "algorithm": "sha256_stable_seed_openenv_grpo_training_game_v1_mod_2^31_minus_1",
        "root_seed": seed,
        "seeds": training_seeds,
        "reserved_seed_file_sha256": reserved_hashes,
    }, indent=2, sort_keys=True).encode() + b"\n")
    manifest: dict[str, Any] = {
        "format_version": 2,
        "source_type": "openenv_fresh_games",
        "split": "train",
        "action_semantics": "collector_chosen_not_expert",
        "seeds": training_seeds,
        "prompt_version": PROMPT_VERSION,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "engine_sha256": file_hash(ENGINE_PATH),
        "implementation_sha256": {
            "collector": file_hash(Path(__file__)),
            "sampling": file_hash(Path(__file__).with_name("sampling.py")),
            **{name: file_hash(ROOT / "experiments/openenv" / name)
               for name in ("game.py", "environment.py", "models.py", "client.py")},
        },
        "environment_transport": "websocket" if environment_url else "in-process",
        "git": git_state(),
        "collection": {
            "seed": seed,
            "games_requested": games,
            "games_completed": sum(item["status"] == "game_over" for item in episodes),
            "games_capped": sum(item["status"] == "capped" for item in episodes),
            "games_failed": sum(item["status"] == "failed" for item in episodes),
            "boards_per_game": boards_per_game,
            "max_moves": max_moves,
            "policy": policy_name,
            "inference": inference,
            "behavior": {
                "type": "seeded_episode_mixture_epsilon_greedy_v1",
                "exploration_game_fraction": exploration_game_fraction,
                "exploration_epsilon": exploration_epsilon,
                "exploratory_games": exploration_count,
                "effective_exploration_game_fraction": exploration_count / games,
                "exploratory_game_seeds": sorted(exploratory_seeds),
                "rounding": "nearest integer, half rounded up",
                "random_action_distribution": "uniform over all legal moves, including the base choice",
                "rng": "per-decision SHA-256 stream independent of tile spawning",
            },
            "board_sampling": {
                "version": SAMPLING_VERSION, "balance_by": "stage",
                "minimum_legal_moves": 2, "exact_board_deduplication": True,
                "excluded_board_hashes": sorted(excluded_board_hashes),
                "excluded_candidate_rows": sum(
                    item.get("board_selection", {}).get("previous_round_board_rows_excluded", 0)
                    for item in episodes
                ),
            },
            "episode_outcomes": episodes,
            "claim": "training examples only; capped and failed episodes are disclosed and are not final-score evaluation",
        },
        "policy": model_metadata,
        "collection_cache": {
            "identity_sha256": identity_sha,
            "checkpoint_dir": str(checkpoint_dir.resolve()),
            "cached_episode_count": games,
            "episode_content_sha256": {
                f"episode-{index:05d}": json.loads(
                    (checkpoint_dir / f"episode-{index:05d}.json").read_text()
                )["content_sha256"]
                for index in range(games)
            },
        },
        "seed_isolation": {
            "training_seed_file": seed_path.name,
            "training_seed_sha256": file_hash(seed_path),
            "reserved_seed_file_sha256": reserved_hashes,
            "training_seed_count": len(training_seeds),
            "overlap_count": 0,
        },
        "outputs": {
            "train": {
                "records": records_path.name,
                "records_sha256": file_hash(records_path),
                "rows": len(rows),
            },
        },
        "versions": {
            package: importlib.metadata.version(package)
            for package in ("openenv", "openenv-core", "pydantic")
            if _has_distribution(package)
        },
    }
    _atomic_write(manifest_path, json.dumps(manifest, indent=2, sort_keys=True).encode() + b"\n")
    return manifest


def _has_distribution(name: str) -> bool:
    """Return whether an installed distribution exposes package metadata."""
    try:
        importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


def main() -> None:
    """Run bounded fresh-game collection from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--games", type=int, default=16)
    parser.add_argument("--boards-per-game", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8, help="Maximum active games per policy batch (default: 8)")
    parser.add_argument("--max-moves", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2048)
    parser.add_argument("--policy", choices=("mlx", "hf", "greedy", "random"), default="hf")
    parser.add_argument("--adapter-path", type=Path)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--device", choices=("cuda", "mps"), default="cuda", help="HF policy accelerator")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--checkpoint-dir", type=Path,
                        help="Per-episode resume cache (default: OUTPUT/.collection-checkpoints)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume only after cache input identity and contents validate")
    parser.add_argument("--exclude-board-hashes", type=Path,
                        help="JSON file containing previously selected board hash strings")
    parser.add_argument("--env-url", help="Remote OpenEnv server URL; local in-process by default")
    parser.add_argument("--exploration-game-fraction", type=float, default=0.25,
                        help="Fraction of games with exploration (default: 0.25; 0 disables it)")
    parser.add_argument("--exploration-epsilon", type=float, default=0.10,
                        help="Random legal-action probability in exploratory games (default: 0.10)")
    args = parser.parse_args()
    excluded: set[str] = set()
    if args.exclude_board_hashes is not None:
        parsed_hashes = json.loads(args.exclude_board_hashes.read_text())
        if (not isinstance(parsed_hashes, list)
                or any(not isinstance(item, str) or len(item) != 64
                       or any(character not in "0123456789abcdef" for character in item)
                       for item in parsed_hashes)):
            parser.error("--exclude-board-hashes must contain a JSON list of SHA-256 strings")
        excluded = set(parsed_hashes)
    try:
        manifest = collect(
            args.output, games=args.games, boards_per_game=args.boards_per_game,
            max_moves=args.max_moves, seed=args.seed, policy_name=args.policy,
            adapter_path=args.adapter_path, model_path=args.model_path, environment_url=args.env_url,
            device=args.device, dtype=args.dtype,
            exploration_game_fraction=args.exploration_game_fraction,
            exploration_epsilon=args.exploration_epsilon,
            batch_size=args.batch_size, resume=args.resume,
            checkpoint_dir=args.checkpoint_dir, excluded_board_hashes=excluded,
        )
    except _budget_exception_types() as error:
        cache_path = args.checkpoint_dir or args.output / ".collection-checkpoints"
        print(json.dumps({"status": "budget_stopped", "resumable": True,
                          "checkpoint_dir": str(cache_path), "error": str(error)}, indent=2))
        raise SystemExit(75) from None
    print(json.dumps({
        "output": str(args.output),
        "rows": manifest["outputs"]["train"]["rows"],
        "episodes": manifest["collection"]["games_requested"],
        "failed": manifest["collection"]["games_failed"],
        "capped": manifest["collection"]["games_capped"],
        "exploratory_games": manifest["collection"]["behavior"]["exploratory_games"],
    }, indent=2))
    if manifest["collection"]["games_failed"] or manifest["outputs"]["train"]["rows"] == 0:
        raise SystemExit(2)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
