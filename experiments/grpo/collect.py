"""Collect fresh 2048 gameplay decisions for GRPO training."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import random
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, cast

from experiments.common import ROOT, file_hash, git_state, stable_seed, write_json
from app.engine import legal_moves, max_tile, slide
from app.prompts import PROMPT_VERSION, SYSTEM_PROMPT
from experiments.openenv.game import Game2048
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


def _default_policy(policy_name: str, adapter_path: Path | None) -> Any:
    """Construct the requested policy only after seed isolation is verified."""
    if policy_name == "greedy":
        return GreedyPolicy()
    if policy_name == "random":
        return RandomPolicy()
    if policy_name != "hf":
        raise ValueError(f"Unknown policy {policy_name!r}")
    from experiments.grpo.policy import HFContinuationPolicy

    return HFContinuationPolicy(
        adapter_path=adapter_path,
        dtype="float32",
        device="cuda",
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


def _sample_game_records(
    decisions: list[dict[str, Any]],
    boards_per_game: int,
    root_seed: int,
    game_seed: int,
    game_id: int,
    game_status: str,
) -> list[dict[str, Any]]:
    """Select a bounded, reproducible sample balanced across three game stages."""
    if not decisions or boards_per_game < 1:
        return []
    count = len(decisions)
    buckets: list[list[dict[str, Any]]] = [[], [], []]
    for decision in decisions:
        stage = min(2, 3 * decision["move_number"] // count)
        decision["stage"] = stage
        buckets[stage].append(decision)
    rng = random.Random(stable_seed(root_seed, "openenv-board-sample-v1", game_seed))
    quotas = [boards_per_game // 3 + int(stage < boards_per_game % 3) for stage in range(3)]
    selected: list[dict[str, Any]] = []
    for bucket, quota in zip(buckets, quotas, strict=True):
        selected.extend(rng.sample(bucket, min(quota, len(bucket))))
    selected.sort(key=lambda item: item["move_number"])
    return [
        {
            "game_id": game_id,
            **decision,
            "game_seed": game_seed,
            "action_source": "collector_chosen_not_expert",
            "collector_game_status": game_status,
            "episode_terminated": game_status == "game_over",
            "episode_truncated": game_status == "capped",
        }
        for decision in selected
    ]


def _play_game(
    environment: Any,
    policy: Any,
    seed: int,
    game_id: int,
    max_moves: int,
    boards_per_game: int,
    root_seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Play one fresh episode and retain every outcome, including failures."""
    decisions: list[dict[str, Any]] = []
    score = 0
    board: Board = []
    status = "failed"
    error: str | None = None
    started = time.perf_counter()
    try:
        observation = _observation(environment.reset(seed=seed, max_moves=max_moves))
        for move_number in range(max_moves):
            board = observation["board"]
            score = int(observation.get("score", score))
            legal = list(observation["legal_moves"])
            if observation.get("done") or not legal:
                status = str(observation.get("status", "game_over"))
                break
            if legal_moves(board) != legal:
                raise ValueError("OpenEnv legal_moves do not match the shared 2048 engine")
            decision_seed = stable_seed(seed, "collector-policy-decision-v1", move_number)
            direction = policy.choose(board, legal, decision_seed)
            if direction not in legal:
                raise ValueError(f"Policy selected illegal action {direction!r}; legal moves are {legal}")
            decisions.append({
                "move_number": int(observation.get("moves", move_number)),
                "board": board,
                "direction": direction,
                "legal_moves": legal,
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
    except Exception as exception:  # Preserve failed games in the output manifest.
        status = "failed"
        error = f"{type(exception).__name__}: {exception}"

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
    }
    rows = _sample_game_records(
        decisions, boards_per_game, root_seed, seed, game_id, status
    )
    episode["selected_decisions"] = len(rows)
    return rows, episode


def collect(
    output: Path,
    *,
    games: int = 8,
    boards_per_game: int = 32,
    max_moves: int = 10000,
    seed: int = 2048,
    policy_name: str = "hf",
    adapter_path: Path | None = None,
    environment_factory: Callable[[int], Any] | None = None,
    policy_factory: Callable[[str, Path | None], Any] | None = None,
    reserved_seed_files: tuple[Path, ...] = DEFAULT_RESERVED_SEED_FILES,
    environment_url: str | None = None,
) -> dict[str, Any]:
    """Collect staged decisions from fresh games and write a train manifest.

    Seed files are loaded and checked before ``policy_factory`` runs, so a CUDA
    model is never loaded when generated training seeds overlap evaluation sets.
    The output manifest identifies selected actions as collector-generated
    decisions; this data does not contain expert labels.

    Args:
        output: New directory for records, training seeds, and manifest.
        games: Number of independent environment resets.
        boards_per_game: Maximum staged records retained from each episode.
        max_moves: Episode move cap; capped games remain explicitly marked.
        seed: Root used for deterministic training seeds and sampling.
        policy_name: ``hf``, ``greedy``, or ``random``.
        adapter_path: Optional GRPO adapter layered over the frozen SFT model.
        environment_factory: Injectable environment constructor for tests.
        policy_factory: Injectable policy constructor for tests.
        reserved_seed_files: Development/final seed files to protect.
        environment_url: Optional remote OpenEnv URL; local in-process is default.

    Returns:
        Collection manifest data.

    Raises:
        FileExistsError: If the output directory already exists.
        ValueError: If arguments are invalid or training seeds overlap protected sets.
    """
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if type(games) is not int or games < 1:
        raise ValueError("games must be a positive integer")
    if type(boards_per_game) is not int or boards_per_game < 1:
        raise ValueError("boards_per_game must be a positive integer")
    if type(max_moves) is not int or max_moves < 1:
        raise ValueError("max_moves must be a positive integer")
    if policy_name not in ("hf", "greedy", "random"):
        raise ValueError("policy_name must be hf, greedy, or random")

    training_seeds = generate_training_seeds(seed, games)
    reserved_seeds, reserved_hashes = load_reserved_seeds(reserved_seed_files)
    overlap = set(training_seeds).intersection(reserved_seeds)
    if overlap:
        raise ValueError(f"Generated training seeds overlap development/final seeds: {sorted(overlap)}")

    # Only create/load potentially heavyweight model dependencies after isolation checks.
    policy = (policy_factory or _default_policy)(policy_name, adapter_path)
    if environment_factory is not None:
        environment = environment_factory(max_moves)
    elif environment_url is not None:
        environment = _RemoteEnvironment(environment_url, max_moves)
    else:
        environment = _default_environment(max_moves)
    rows: list[dict[str, Any]] = []
    episodes: list[dict[str, Any]] = []
    try:
        for game_id, game_seed in enumerate(training_seeds):
            game_rows, episode = _play_game(
                environment, policy, game_seed, game_id, max_moves,
                boards_per_game, seed,
            )
            rows.extend(game_rows)
            episodes.append(episode)
            logger.info(
                "game %d/%d seed=%d status=%s score=%d moves=%d selected=%d%s",
                game_id + 1, games, game_seed, episode["status"], episode["score"],
                episode["moves"], episode["selected_decisions"],
                f" error={episode['error']}" if episode["error"] else "",
            )
    finally:
        if hasattr(environment, "close"):
            environment.close()

    output.mkdir(parents=True)
    records_path = output / "train.records.jsonl"
    with records_path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    seed_path = output / "trainingseeds.json"
    write_json(seed_path, {
        "purpose": "training",
        "algorithm": "sha256_stable_seed_openenv_grpo_training_game_v1_mod_2^31_minus_1",
        "root_seed": seed,
        "seeds": training_seeds,
        "reserved_seed_file_sha256": reserved_hashes,
    })
    model_metadata = _policy_metadata(policy, policy_name, adapter_path)
    manifest: dict[str, Any] = {
        "format_version": 1,
        "source_type": "openenv_fresh_games",
        "split": "train",
        "action_semantics": "collector_chosen_not_expert",
        "seeds": training_seeds,
        "prompt_version": PROMPT_VERSION,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "engine_sha256": file_hash(ENGINE_PATH),
        "implementation_sha256": {
            "collector": file_hash(Path(__file__)),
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
            "episode_outcomes": episodes,
            "claim": "training examples only; capped and failed episodes are disclosed and are not final-score evaluation",
        },
        "policy": model_metadata,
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
    write_json(output / "manifest.json", manifest)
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
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("--boards-per-game", type=int, default=32)
    parser.add_argument("--max-moves", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2048)
    parser.add_argument("--policy", choices=("hf", "greedy", "random"), default="hf")
    parser.add_argument("--adapter-path", type=Path)
    parser.add_argument("--env-url", help="Remote OpenEnv server URL; local in-process by default")
    args = parser.parse_args()
    manifest = collect(
        args.output, games=args.games, boards_per_game=args.boards_per_game,
        max_moves=args.max_moves, seed=args.seed, policy_name=args.policy,
        adapter_path=args.adapter_path, environment_url=args.env_url,
    )
    print(json.dumps({
        "output": str(args.output),
        "rows": manifest["outputs"]["train"]["rows"],
        "episodes": manifest["collection"]["games_requested"],
        "failed": manifest["collection"]["games_failed"],
        "capped": manifest["collection"]["games_capped"],
    }, indent=2))
    if manifest["collection"]["games_failed"] or manifest["outputs"]["train"]["rows"] == 0:
        raise SystemExit(2)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
