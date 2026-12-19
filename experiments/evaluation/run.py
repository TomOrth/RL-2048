"""Offline benchmarks using the same engine as the game API."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from typing import Any, Literal, cast
from itertools import islice
from pathlib import Path
from random import Random

from experiments.common import ROOT, configure_logging, file_hash, git_state, stable_seed, write_json
from experiments.evaluation.policies import make_policy
from experiments.types import (
    BatchPolicy,
    BatchRawGenerationPolicy,
    Board,
    Direction,
    GameResult,
    Policy,
    RawGenerationPolicy,
)
from app.engine import legal_moves, max_tile, new_board, play
from app.prompts import PROMPT_VERSION, SYSTEM_PROMPT

logger = logging.getLogger(__name__)

ResultCallback = Callable[[GameResult], None]
GameProgressCallback = Callable[[int, int], None]


class _ActiveGame:
    """Mutable state needed while one game is in the batch scheduler."""

    def __init__(self, index: int, seed: int, max_moves: int):
        self.seed = seed
        self.index = index
        self.max_moves = max_moves
        self.spawn_rng = Random(seed)
        self.board = new_board(self.spawn_rng)
        self.score = 0
        self.steps = 0
        self.latencies: list[float] = []
        self.error: str | None = None


class _GameProgress:
    """Show game completion and occasional live scheduler activity."""

    def __init__(self, total: int, enabled: bool) -> None:
        """Create a progress display for a fixed number of games."""
        self.total = total
        self.enabled = enabled
        self.completed = 0
        self.started = 0.0
        self.last_report = 0.0
        self.bar: Any = None

    def start(self) -> None:
        """Start the bar when interactive, otherwise announce the run."""
        self.started = self.last_report = time.monotonic()
        if self.enabled and sys.stderr.isatty():
            try:
                from tqdm import tqdm
            except ImportError:
                pass
            else:
                self.bar = tqdm(total=self.total, desc="Game evaluation", unit="game", dynamic_ncols=True)
        if self.bar is None and self.total:
            logger.info("Games 0/%s: starting; active 0", f"{self.total:,}")

    def move(self, active: int, moves: int) -> None:
        """Report active-game details at a low frequency."""
        now = time.monotonic()
        interval = 1 if self.bar is not None else 10
        if now - self.last_report < interval:
            return
        elapsed = now - self.started
        if self.bar is not None:
            self.bar.set_postfix_str(f"active={active} active_moves={moves} elapsed={elapsed / 60:.1f}m")
        else:
            logger.info("Games %s/%s: active %d, active moves %d; elapsed %.1f min",
                        f"{self.completed:,}", f"{self.total:,}", active, moves, elapsed / 60)
        self.last_report = now

    def result(self) -> None:
        """Advance completed-game count and report sparse plain updates."""
        self.completed += 1
        if self.bar is not None:
            self.bar.update(1)
        elif self.completed == 1 or self.completed % 25 == 0 or self.completed == self.total:
            elapsed = time.monotonic() - self.started
            rate = self.completed / elapsed if elapsed else 0
            eta = (self.total - self.completed) / rate if rate else 0
            logger.info("Games %s/%s: elapsed %.1f min, %.2f games/s, ETA %.1f min",
                        f"{self.completed:,}", f"{self.total:,}", elapsed / 60, rate, eta / 60)

    def write_result(self, result: GameResult) -> None:
        """Write JSON between bar redraws when stdout and stderr share a terminal."""
        serialized = json.dumps(result)
        if self.bar is not None:
            self.bar.write(serialized, file=sys.stdout, end="\n")
            sys.stdout.flush()
        else:
            print(serialized, flush=True)

    def close(self, *, stopped: bool = False) -> None:
        """Close the terminal display and report whether evaluation stopped."""
        if self.bar is not None:
            if stopped:
                self.bar.set_description_str("Game evaluation stopped")
            self.bar.close()
        elif self.total:
            status = "stopped" if stopped else "finished"
            logger.info("Game evaluation %s: %s/%s games; elapsed %.1f min", status,
                        f"{self.completed:,}", f"{self.total:,}",
                        (time.monotonic() - self.started) / 60)


def _batch_chooser(policy: Policy) -> BatchPolicy | None:
    """Return a policy's optional batched decision method."""
    return policy if isinstance(policy, BatchPolicy) else None


def _batch_generator(policy: Policy) -> BatchRawGenerationPolicy | None:
    """Return a policy's optional batched raw-generation method."""
    return policy if isinstance(policy, BatchRawGenerationPolicy) else None


def _finish_game(game: _ActiveGame) -> GameResult:
    """Create the stable result record for a completed scheduled game."""
    status: Literal["failed", "game_over", "capped"] = (
        "failed" if game.error else "game_over" if not legal_moves(game.board) else "capped"
    )
    return {
        "seed": game.seed,
        "score": game.score,
        "max_tile": max_tile(game.board),
        "moves": game.steps,
        "status": status,
        "error": game.error,
        "mean_latency_seconds": statistics.mean(game.latencies) if game.latencies else 0,
    }


def parse_action(raw: str, legal: list[Direction]) -> Direction | None:
    """Parse a unique, exact action object and require its direction to be legal.

    Args:
        raw: Raw JSON text produced by a model.
        legal: Engine-provided legal directions.

    Returns:
        The action direction, or ``None`` for malformed, duplicate, or illegal JSON.
    """
    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        """Reject duplicate object keys while decoding the model response."""
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON field")
            result[key] = value

        return result

    try:
        parsed = json.loads(raw, object_pairs_hook=unique_object)
        if isinstance(parsed, dict) and set(parsed) == {"direction"}:
            return next((direction for direction in legal if parsed["direction"] == direction), None)
    except (ValueError, TypeError):
        pass

    return None


def evaluate_game(
    policy: Policy, seed: int, max_moves: int = 10000, *,
    on_progress: GameProgressCallback | None = None,
) -> GameResult:
    """Play one game and retain policy failures as an explicit result status.

    Args:
        policy: Policy implementing the legal-action interface.
        seed: Independent tile-spawn seed for this game.
        max_moves: Hard move cap used to prevent unbounded evaluation.
        on_progress: Optional callback invoked after each move with active-game
            count (one) and this game's move count.

    Returns:
        Scores, move count, latency, and completion/failure status for the game.
    """
    spawn_rng = Random(seed)
    board = new_board(spawn_rng)
    score, steps, latency = 0, 0, []
    error = None

    for _ in range(max_moves):
        legal = legal_moves(board)
        if not legal:
            break

        start = time.perf_counter()
        try:
            direction = policy.choose(board, legal)
            if direction not in legal:
                raise ValueError(f"Illegal policy action: {direction!r}")
        except Exception as exc:
            error = str(exc)
            break

        latency.append(time.perf_counter() - start)
        outcome = play(board, direction, spawn_rng)
        board, score = outcome.board, score + outcome.score_delta
        steps += 1
        if on_progress is not None:
            on_progress(1, steps)

    status: Literal["failed", "game_over", "capped"] = (
        "failed" if error else "game_over" if not legal_moves(board) else "capped"
    )

    return {
        "seed": seed,
        "score": score,
        "max_tile": max_tile(board),
        "moves": steps,
        "status": status,
        "error": error,
        "mean_latency_seconds": statistics.mean(latency) if latency else 0,
    }


def evaluate_games(
    policy: Policy,
    seeds: Sequence[int],
    max_moves: int = 10000,
    *,
    batch_size: int = 8,
    on_result: ResultCallback | None = None,
    on_progress: GameProgressCallback | None = None,
) -> list[GameResult]:
    """Evaluate games independently, batching compatible policies across active boards.

    Args:
        policy: Legal-action policy, optionally implementing ``BatchPolicy``.
        seeds: Ordered, unique game-spawn seeds.
        max_moves: Per-game move cap.
        batch_size: Maximum active boards sent to one policy call.
        on_result: Optional callback invoked as each game completes.
        on_progress: Optional callback invoked after progress in active games,
            with the active-game count and active games' move total, which may
            change when a finished game's slot is refilled.

    Returns:
        Game results in the same order as ``seeds``. Each participating action
        records the full wall latency of its policy batch call; latency is not
        divided by the number of boards.

    Raises:
        ValueError: If move/batch sizes are not positive integers or seeds are
            repeated.
    """
    if type(max_moves) is not int or max_moves < 1:
        raise ValueError("max_moves must be a positive integer")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Game evaluation requires unique seeds to preserve result association")

    batch_policy = _batch_chooser(policy) if batch_size > 1 else None
    if batch_policy is None:
        results = []
        for seed in seeds:
            result = evaluate_game(policy, seed, max_moves, on_progress=on_progress)
            results.append(result)
            if on_result is not None:
                on_result(result)
        return results

    ordered_results: list[GameResult | None] = [None] * len(seeds)
    pending = iter(enumerate(seeds))
    active: list[_ActiveGame] = []
    exhausted = False

    def finish(game: _ActiveGame) -> None:
        result = _finish_game(game)
        ordered_results[game.index] = result
        if on_result is not None:
            on_result(result)

    while active or not exhausted:
        while len(active) < batch_size and not exhausted:
            try:
                index, seed = next(pending)
            except StopIteration:
                exhausted = True
            else:
                active.append(_ActiveGame(index, seed, max_moves))

        unfinished: list[_ActiveGame] = []
        batch_games: list[_ActiveGame] = []
        batch_legal: list[list[Direction]] = []
        for game in active:
            legal = legal_moves(game.board)
            if game.steps >= game.max_moves or not legal:
                finish(game)
            else:
                unfinished.append(game)
                batch_games.append(game)
                batch_legal.append(legal)
        active = unfinished
        if on_progress is not None:
            on_progress(len(active), sum(game.steps for game in active))
        if not batch_games:
            continue

        boards = [game.board for game in batch_games]
        started = time.perf_counter()
        try:
            actions = batch_policy.choose_batch(boards, batch_legal)
        except Exception as exc:
            for game in batch_games:
                game.error = f"Batch policy failed: {exc}"
                finish(game)
            active = [game for game in active if game not in batch_games]
            continue

        if len(actions) != len(batch_games):
            raise ValueError(
                "Batch policy returned "
                f"{len(actions)} actions for {len(batch_games)} active boards"
            )

        batch_latency = time.perf_counter() - started
        failed_games: set[int] = set()
        for game, legal, direction in zip(batch_games, batch_legal, actions, strict=True):
            game.latencies.append(batch_latency)
            if direction not in legal:
                game.error = f"Illegal policy action: {direction!r}"
                failed_games.add(game.index)
                finish(game)
                continue

            outcome = play(game.board, direction, game.spawn_rng)
            game.board = outcome.board
            game.score += outcome.score_delta
            game.steps += 1

        if on_progress is not None:
            on_progress(len(active), sum(game.steps for game in active))

        if failed_games:
            active = [game for game in active if game.index not in failed_games]

        survivors = []
        for game in active:
            if game.steps >= game.max_moves or not legal_moves(game.board):
                finish(game)
            else:
                survivors.append(game)
        active = survivors

    return [result for result in ordered_results if result is not None]


def summarize(games: list[GameResult]) -> dict[str, Any]:
    """Aggregate score, move, tile, and failure counts over complete results.

    Args:
        games: Game results to summarize; callers omit an empty collection.

    Returns:
        Aggregate values matching the evaluation report schema.
    """
    scores = sorted(g["score"] for g in games)
    return {
        "games": len(games),
        "mean_score": statistics.mean(scores),
        "median_score": statistics.median(scores),
        "score_p10": scores[int((len(scores) - 1) * 0.1)],
        "score_p90": scores[int((len(scores) - 1) * 0.9)],
        "mean_moves": statistics.mean(g["moves"] for g in games),
        "reached": {
            str(tile): sum(g["max_tile"] >= tile for g in games) / len(games)
            for tile in (512, 1024, 2048)
        },
        "max_tile_counts": {
            str(tile): sum(g["max_tile"] == tile for g in games)
            for tile in sorted({g["max_tile"] for g in games})
        },
        "failed": sum(g["status"] == "failed" for g in games),
        "capped": sum(g["status"] == "capped" for g in games),
    }


def evaluate_boards(
    policy: Policy,
    path: Path,
    limit: int,
    *,
    batch_size: int = 8,
    raw_generation: bool = False,
    progress: bool = True,
) -> dict[str, Any]:
    """Compare policy decisions with canonical expert labels.

    Args:
        policy: Policy used to score each board.
        path: Canonical ``.records.jsonl`` file.
        limit: Maximum number of board rows to read.
        batch_size: Maximum number of records passed to optional batch methods.
        raw_generation: Also invoke the optional raw text-generation interface.
        progress: Show terminal progress when the output supports it.

    Returns:
        Action agreement, source hash, and optional raw-generation metrics.

    Raises:
        ValueError: If the board file is empty, batch size is invalid, or a batch
            method returns a different number of outputs than inputs.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")

    with path.open() as stream:
        total = sum(1 for _ in islice(stream, limit))
    if not total:
        raise ValueError("Board file is empty")

    checks = (
        "candidate scoring + greedy raw generation (up to 64 tokens each)"
        if raw_generation else "action agreement"
    )
    logger.info(
        "Board evaluation: %s boards; batch size %s; %s.",
        f"{total:,}", batch_size, checks,
    )

    bar = None
    if progress and sys.stderr.isatty():
        try:
            from tqdm import tqdm
        except ImportError:
            pass  # Random/greedy baselines also work in the app's lightweight environment.
        else:
            bar = tqdm(total=total, desc="Board evaluation", unit="board", dynamic_ncols=True)

    decisions: list[dict[str, Any]] = []
    started = time.perf_counter()
    batch_policy = _batch_chooser(policy) if batch_size > 1 else None
    batch_generator = _batch_generator(policy) if raw_generation and batch_size > 1 else None
    uses_batch_calls = batch_policy is not None or batch_generator is not None
    if raw_generation and not callable(getattr(policy, "generate_action", None)):
        raise TypeError("raw_generation requires a policy with generate_action")

    try:
        with path.open() as stream:
            rows = iter(islice(stream, limit))
            while records := list(islice(rows, batch_size)):
                previous_decisions = len(decisions)
                parsed_records = [json.loads(line) for line in records]
                boards = [record["board"] for record in parsed_records]
                legal_moves_for_records = [record["legal_moves"] for record in parsed_records]
                if batch_policy is not None:
                    predictions = batch_policy.choose_batch(boards, legal_moves_for_records)
                    if len(predictions) != len(parsed_records):
                        raise ValueError(
                            "Batch policy returned "
                            f"{len(predictions)} actions for {len(parsed_records)} boards"
                        )
                else:
                    predictions = [
                        policy.choose(board, legal)
                        for board, legal in zip(boards, legal_moves_for_records, strict=True)
                    ]

                if raw_generation:
                    if batch_generator is not None:
                        raw_outputs = batch_generator.generate_actions(boards, legal_moves_for_records)
                        if len(raw_outputs) != len(parsed_records):
                            raise ValueError(
                                "Batch raw generator returned "
                                f"{len(raw_outputs)} outputs for {len(parsed_records)} boards"
                            )
                    else:
                        raw_policy = cast(RawGenerationPolicy, policy)
                        raw_outputs = [
                            raw_policy.generate_action(board, legal)
                            for board, legal in zip(boards, legal_moves_for_records, strict=True)
                        ]
                else:
                    raw_outputs = []

                for record, predicted, raw in zip(
                    parsed_records,
                    predictions,
                    raw_outputs if raw_generation else [None] * len(parsed_records),
                    strict=True,
                ):
                    decision: dict[str, Any] = {
                        "game_id": record["game_id"],
                        "move_number": record["move_number"],
                        "target": record["direction"],
                        "prediction": predicted,
                    }

                    if raw_generation:
                        action = parse_action(cast(str, raw), record["legal_moves"])
                        decision.update(raw_output=raw, raw_valid=action is not None, raw_action=action)

                    decisions.append(decision)

                    if (
                        bar is None
                        and not uses_batch_calls
                        and (len(decisions) == 1 or len(decisions) % 25 == 0 or len(decisions) == total)
                    ):
                        elapsed = time.perf_counter() - started
                        remaining = elapsed / len(decisions) * (total - len(decisions))
                        logger.info(
                            "Boards %s/%s: elapsed %.1f min, ETA %.1f min",
                            f"{len(decisions):,}", f"{total:,}", elapsed / 60, remaining / 60,
                        )

                if bar is not None:
                    bar.update(len(parsed_records))
                elif uses_batch_calls and (
                    previous_decisions == 0
                    or len(decisions) // 25 > previous_decisions // 25
                    or len(decisions) == total
                ):
                    elapsed = time.perf_counter() - started
                    remaining = elapsed / len(decisions) * (total - len(decisions))
                    logger.info(
                        "Boards %s/%s: elapsed %.1f min, ETA %.1f min",
                        f"{len(decisions):,}", f"{total:,}", elapsed / 60, remaining / 60,
                    )
    finally:
        if bar is not None:
            bar.close()

    agreement = {
        "rows": len(decisions),
        "accuracy": sum(d["target"] == d["prediction"] for d in decisions) / len(decisions),
        "decisions": decisions,
        "source_sha256": file_hash(path),
    }
    if raw_generation:
        agreement.update(raw_valid_rate=sum(d["raw_valid"] for d in decisions) / len(decisions),
                         raw_action_accuracy=(
                             sum(d["raw_action"] == d["target"] for d in decisions) / len(decisions)
                         ),
                         raw_decode={"temperature": 0.0, "max_tokens": 64, "thinking": False})
    agreement.update(batch_size=batch_size)

    return agreement


def main() -> None:
    """Parse CLI options and write one offline evaluation report."""
    configure_logging()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=["random", "greedy", "mlx", "hf"], required=True)
    parser.add_argument("--seeds", type=Path, default=Path("experiments/configs/seeds-development.json"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-moves", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Maximum active games/boards per batch-capable policy call")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--adapter-path", type=Path)
    parser.add_argument("--device", choices=("cuda", "mps"), default="cuda", help="HF policy accelerator")
    parser.add_argument("--boards", type=Path, help="Optional canonical .records.jsonl for action agreement")
    parser.add_argument("--board-limit", type=int, default=100)
    parser.add_argument(
        "--raw-generation", action="store_true",
        help="Also assess greedy 64-token JSON generation on boards",
    )
    parser.add_argument(
        "--no-progress", action="store_true",
        help="Disable terminal progress bars and retain sparse plain-text updates",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if (args.output.exists() or args.max_moves < 1 or args.board_limit < 1 or args.batch_size < 1
            or (args.limit is not None and args.limit < 0)):
        parser.error("Use a new output file, positive move/board/batch limits, and nonnegative game limit")
    if args.raw_generation and (args.policy not in ("mlx", "hf") or not args.boards):
        parser.error("Raw generation requires --policy mlx or hf and --boards")

    seeds = json.loads(args.seeds.read_text())["seeds"]
    if not seeds or any(type(seed) is not int for seed in seeds) or len(set(seeds)) != len(seeds):
        parser.error("Seed file must contain unique integer seeds")
    if args.limit is not None:
        seeds = seeds[:args.limit]

    started = time.perf_counter()
    policy = None
    results: list[GameResult] = []
    logger.info("Gameplay evaluation: %s games.%s", f"{len(seeds):,}",
                " Board evaluation runs afterward." if args.boards else "")

    progress = _GameProgress(len(seeds), enabled=not args.no_progress)
    progress.start()

    def report_game(result: GameResult) -> None:
        """Print one completed result immediately for progress monitoring."""
        progress.result()
        progress.write_result(result)

    try:
        if args.policy == "random":
            # A fresh selector per seed preserves the existing independent RNG streams.
            for seed in seeds:
                policy = make_policy(
                    args.policy, stable_seed("selector", seed), args.model_path, args.adapter_path, args.device
                )
                result = evaluate_game(policy, seed, args.max_moves, on_progress=progress.move)
                results.append(result)
                report_game(result)
        elif seeds:
            policy = make_policy(
                args.policy, stable_seed("selector", seeds[0]), args.model_path, args.adapter_path, args.device
            )
            results = evaluate_games(
                policy,
                seeds,
                args.max_moves,
                batch_size=args.batch_size,
                on_result=report_game,
                on_progress=progress.move,
            )
    finally:
        progress.close(stopped=len(results) != len(seeds))

    agreement = None
    logger.info("Gameplay finished: %s games.", f"{len(results):,}")
    if args.boards:
        if policy is None:
            policy = make_policy(args.policy, 2048, args.model_path, args.adapter_path, args.device)
        agreement = evaluate_boards(
            policy, args.boards, args.board_limit,
            batch_size=args.batch_size,
            raw_generation=args.raw_generation, progress=not args.no_progress,
        )

    elapsed = time.perf_counter() - started
    report = {
        "schema_version": 1,
        "policy": args.policy,
        "inference_policy": (
            "summed-JSON-completion-logprob-with-EOS"
            if args.policy in ("mlx", "hf") else args.policy
        ),
        "model_path": str(args.model_path) if args.model_path else None,
        "adapter_path": str(args.adapter_path) if args.adapter_path else None,
        "seed_file_sha256": file_hash(args.seeds),
        "max_moves": args.max_moves,
        "batch_size": args.batch_size,
        "latency_semantics": (
            "Each game action in a policy batch records the full wall latency of that batch call; "
            "latency is not divided by the number of boards."
        ),
        "games": results,
        "summary": summarize(results) if results else None,
        "board_agreement": agreement,
        "elapsed_seconds": elapsed,
        "git": git_state(),
    }
    report.update(prompt_version=PROMPT_VERSION, system_prompt_sha256=hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest())

    if args.policy == "mlx":
        path = args.model_path or ROOT / "artifacts/models/qwen3-1.7b"
        report["model_path"] = str(path.resolve())
        report["model_source"] = json.loads((path / "source.json").read_text())
        report["evaluation_dtype"] = "float32"
        report["versions"] = {name: importlib.metadata.version(name) for name in ("mlx", "mlx-lm", "transformers")}
        if args.adapter_path:
            report["adapter_sha256"] = file_hash(args.adapter_path / "adapters.safetensors")
            report["adapter_config_sha256"] = file_hash(args.adapter_path / "adapter_config.json")

    if args.policy == "hf":
        from experiments.grpo.config import hash_weights, validate_model_artifact

        path = args.model_path or ROOT / "artifacts/models/qwen3-1.7b-sft-2048"
        artifact = validate_model_artifact(path)
        report["model_path"] = str(path.resolve())
        report["model_source"] = {
            "config_sha256": file_hash(path / "config.json"),
            "tokenizer_sha256": file_hash(path / "tokenizer.json"),
            "weight_sha256": hash_weights(path, artifact),
        }
        report["evaluation_dtype"] = "float32"
        report["versions"] = {
            name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft")
        }
        report["device"] = args.device
        if args.adapter_path:
            report["adapter_sha256"] = file_hash(args.adapter_path / "adapter_model.safetensors")
            report["adapter_config_sha256"] = file_hash(args.adapter_path / "adapter_config.json")

    logger.info("Saving evaluation report: %s", args.output)
    write_json(args.output, report)
    logger.info("Evaluation complete: %s", args.output)
    print(json.dumps({
        "summary": report["summary"],
        "agreement": agreement["accuracy"] if agreement else None,
    }, indent=2))

    if any(g["status"] == "failed" for g in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
