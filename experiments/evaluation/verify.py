"""Verify MLX candidate scoring batches against sequential inference."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import time
from pathlib import Path
from typing import Any

from experiments.common import file_hash, git_state, write_json
from experiments.evaluation.mlx_policy import MLXPolicy
from experiments.sft.tokenization import encode_example
from experiments.sft.train import decision_loss
from app.prompts import messages
from experiments.types import Board, Direction


class UniformModel:
    """Return uniform logits for checking exact loss-mask boundaries."""

    def __init__(self, mx: Any) -> None:
        """Store the MLX module used by the test-only callable.

        Args:
            mx: Lazily imported MLX core module.
        """
        self.mx = mx

    def __call__(self, tokens: Any) -> Any:
        """Return zero logits with the same batch and sequence dimensions."""
        return self.mx.zeros((tokens.shape[0], tokens.shape[1], 10))


def select_board_sample(path: Path, limit: int) -> list[dict[str, Any]]:
    """Select a bounded sample containing more than one legal-move set when available.

    The first two distinct legal sets take priority, then earlier file rows fill the
    remaining slots. Only ``limit`` records are retained in memory.

    Args:
        path: Canonical board-record JSONL file.
        limit: Maximum number of records to retain; must allow two board samples.

    Returns:
        A bounded sample containing two legal-move sets when the source has them.

    Raises:
        ValueError: If the limit is too small, the file is empty, or rows lack legal moves.
    """
    if limit < 2:
        raise ValueError("Board limit must be at least 2 to check mixed legal sets")

    leading: list[dict[str, Any]] = []
    diverse: list[dict[str, Any]] = []
    seen_sets: set[tuple[str, ...]] = set()

    with path.open() as stream:
        for line in stream:
            record = json.loads(line)
            if len(leading) < limit:
                leading.append(record)

            legal = record.get("legal_moves")
            if not isinstance(legal, list) or not legal:
                raise ValueError("Every board row must contain a non-empty legal_moves list")

            signature = tuple(sorted(legal))
            if signature not in seen_sets and len(diverse) < 2:
                seen_sets.add(signature)
                diverse.append(record)

            if len(diverse) == 2 and len(leading) == limit:
                break

    if not leading:
        raise ValueError("Board file is empty")

    selected = list(diverse)
    selected_ids = {id(record) for record in selected}
    selected.extend(
        record for record in leading if id(record) not in selected_ids
    )
    return selected[:limit]


def compare_batch_scores(
    sequential: list[dict[Direction, float]],
    batched: list[dict[Direction, float]],
    legal_sets: list[list[Direction]],
    *,
    score_atol: float,
    sequential_raw: list[str] | None = None,
    batched_raw: list[str] | None = None,
) -> dict[str, Any]:
    """Compare sequential and batched scores, choices, and optional raw generations.

    Scores pass when every legal action is within ``score_atol``. Chosen actions use
    the supplied legal order to resolve ties, matching the policy's ``max`` behavior.
    When raw completions are supplied, they must match byte-for-byte.

    Args:
        sequential: Per-board scores from the reference implementation.
        batched: Per-board scores from the batch implementation.
        legal_sets: Ordered legal directions for each board.
        score_atol: Maximum permitted absolute score error per legal action.
        sequential_raw: Optional greedy text results from sequential generation.
        batched_raw: Optional greedy text results from batch generation.

    Returns:
        Per-board differences, match rates, and the combined pass result.

    Raises:
        ValueError: If result counts differ, a legal action is missing, or tolerance is invalid.
    """
    count = len(legal_sets)
    if count == 0:
        raise ValueError("At least one board is required for comparison")
    if len(sequential) != count or len(batched) != count:
        raise ValueError("Score result counts must match the legal-set count")
    if score_atol < 0 or not math.isfinite(score_atol):
        raise ValueError("Score tolerance must be finite and non-negative")
    if (sequential_raw is None) != (batched_raw is None):
        raise ValueError("Provide both sequential and batched raw results, or neither")
    if sequential_raw is not None and (
        len(sequential_raw) != count or len(batched_raw or []) != count
    ):
        raise ValueError("Raw result counts must match the legal-set count")

    board_results = []
    score_errors: list[float] = []
    choice_matches = 0
    raw_matches = 0

    for index, legal in enumerate(legal_sets):
        if not legal:
            raise ValueError("Every legal set must contain at least one direction")
        if any(direction not in sequential[index] or direction not in batched[index] for direction in legal):
            raise ValueError(f"Score results are missing legal actions for board {index}")

        errors = {
            direction: abs(sequential[index][direction] - batched[index][direction])
            for direction in legal
        }
        score_errors.extend(errors.values())
        sequential_choice = max(legal, key=sequential[index].__getitem__)
        batched_choice = max(legal, key=batched[index].__getitem__)
        choices_match = sequential_choice == batched_choice
        choice_matches += choices_match

        board_result: dict[str, Any] = {
            "sequential_scores": sequential[index],
            "batched_scores": batched[index],
            "score_absolute_errors": errors,
            "max_score_absolute_error": max(errors.values()),
            "sequential_choice": sequential_choice,
            "batched_choice": batched_choice,
            "choice_match": choices_match,
        }
        if sequential_raw is not None and batched_raw is not None:
            raw_match = sequential_raw[index] == batched_raw[index]
            raw_matches += raw_match
            board_result["raw_generation_match"] = raw_match
            board_result["sequential_raw"] = sequential_raw[index]
            board_result["batched_raw"] = batched_raw[index]
        board_results.append(board_result)

    score_within_tolerance = sum(error <= score_atol for error in score_errors)
    summary: dict[str, Any] = {
        "boards": count,
        "score_atol": score_atol,
        "score_comparisons": len(score_errors),
        "scores_within_tolerance": score_within_tolerance,
        "score_match_rate": score_within_tolerance / len(score_errors),
        "mean_score_absolute_error": sum(score_errors) / len(score_errors),
        "max_score_absolute_error": max(score_errors),
        "choices_exact": choice_matches,
        "choice_match_rate": choice_matches / count,
        "board_results": board_results,
    }
    passed = score_within_tolerance == len(score_errors) and choice_matches == count

    if sequential_raw is not None and batched_raw is not None:
        summary.update(
            raw_generation_exact=raw_matches,
            raw_generation_exact_rate=raw_matches / count,
        )
        passed = passed and raw_matches == count

    summary["passed"] = passed
    return summary


def verify_legacy_checks(
    mx: Any,
    model_path: Path,
    adapter_path: Path,
    board: dict[str, Any],
) -> tuple[dict[str, Any], MLXPolicy]:
    """Run the original cache/full-forward score and adapter-reload checks.

    Args:
        mx: MLX core module used for the loss and full-forward comparisons.
        model_path: Base model directory used by the previous verifier.
        adapter_path: Saved adapter directory to reload and compare.
        board: First source board retained for the original one-board checks.

    Returns:
        The legacy check report and the loaded adapted policy for batch verification.
    """
    _, count = decision_loss(
        UniformModel(mx), mx.array([[9, 8, 1, 2, 7, 7, 7, 7]]), mx.array([[2, 4]])
    )
    if count.item() != 2:
        raise ValueError("Loss boundary includes prompt or padding tokens")

    base = MLXPolicy(model_path)
    base_scores = base.scores(board["board"], board["legal_moves"])

    differences = {}
    for direction in board["legal_moves"]:
        chat = messages(board["board"], board["legal_moves"])
        chat.append({
            "role": "assistant",
            "content": json.dumps({"direction": direction}, separators=(",", ":")),
        })
        tokens, offset = encode_example(base.tokenizer, chat)

        logits = base.model(mx.array([tokens[:-1]]))[:, offset - 1 :, :].astype(mx.float32)
        log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        score = mx.take_along_axis(
            log_probs, mx.array(tokens[offset:])[None, :, None], axis=-1
        ).sum().item()
        differences[direction] = abs(score - base_scores[direction])

    if max(differences.values()) > 0.05:
        raise ValueError(f"Cached scoring differs from full forward pass: {differences}")

    adapted = MLXPolicy(model_path, adapter_path)
    adapted_scores = adapted.scores(board["board"], board["legal_moves"])
    changes = {direction: adapted_scores[direction] - base_scores[direction] for direction in base_scores}
    if max(abs(value) for value in changes.values()) < 1e-5:
        raise ValueError("Reloaded adapter has no measurable effect")

    return (
        {
            "cache_score_absolute_errors": differences,
            "base_scores": base_scores,
            "reloaded_adapter_scores": adapted_scores,
            "adapter_score_changes": changes,
            "scope": "one development board; numerical and reload check only",
        },
        adapted,
    )


def timed_sequential_scores(
    policy: MLXPolicy,
    boards: list[Board],
    legal_sets: list[list[Direction]],
) -> tuple[list[dict[Direction, float]], float]:
    """Score boards one at a time and return results with elapsed wall time.

    Args:
        policy: Loaded MLX policy used for all sequential calls.
        boards: Boards in the order to evaluate.
        legal_sets: Legal directions corresponding to each board.

    Returns:
        Sequential scores and elapsed wall-clock seconds.
    """
    started = time.perf_counter()
    scores = [policy.scores(board, legal) for board, legal in zip(boards, legal_sets)]
    return scores, time.perf_counter() - started


def timed_batched_scores(
    policy: MLXPolicy,
    boards: list[Board],
    legal_sets: list[list[Direction]],
    batch_size: int,
) -> tuple[list[dict[Direction, float]], float]:
    """Score bounded board chunks with the policy's order-preserving batch API.

    Args:
        policy: Loaded MLX policy used for all batch calls.
        boards: Boards in the order to evaluate.
        legal_sets: Legal directions corresponding to each board.
        batch_size: Maximum boards passed to one batch call.

    Returns:
        Batched scores in input order and elapsed wall-clock seconds.
    """
    started = time.perf_counter()
    results: list[dict[Direction, float]] = []
    for start in range(0, len(boards), batch_size):
        end = start + batch_size
        results.extend(policy.scores_batch(boards[start:end], legal_sets[start:end]))
    return results, time.perf_counter() - started


def timed_sequential_generation(
    policy: MLXPolicy,
    boards: list[Board],
    legal_sets: list[list[Direction]],
) -> tuple[list[str], float]:
    """Generate greedy raw completions one board at a time with elapsed time.

    Args:
        policy: Loaded MLX policy used for all sequential calls.
        boards: Boards in the order to evaluate.
        legal_sets: Legal directions corresponding to each board.

    Returns:
        Sequential completions and elapsed wall-clock seconds.
    """
    started = time.perf_counter()
    outputs = [policy.generate_action(board, legal) for board, legal in zip(boards, legal_sets)]
    return outputs, time.perf_counter() - started


def timed_batched_generation(
    policy: MLXPolicy,
    boards: list[Board],
    legal_sets: list[list[Direction]],
    batch_size: int,
) -> tuple[list[str], float]:
    """Generate greedy raw completions in chunks with the policy's batch API.

    Args:
        policy: Loaded MLX policy used for all batch calls.
        boards: Boards in the order to evaluate.
        legal_sets: Legal directions corresponding to each board.
        batch_size: Maximum boards passed to one batch call.

    Returns:
        Batched completions in input order and elapsed wall-clock seconds.
    """
    started = time.perf_counter()
    outputs: list[str] = []
    for start in range(0, len(boards), batch_size):
        end = start + batch_size
        outputs.extend(policy.generate_actions(boards[start:end], legal_sets[start:end]))
    return outputs, time.perf_counter() - started


def rate(count: int, seconds: float) -> float:
    """Return items per second, guarding the unlikely zero-duration timer result.

    Args:
        count: Number of completed boards.
        seconds: Measured elapsed wall time.

    Returns:
        Throughput in boards per second, or zero when elapsed time is zero.
    """
    return count / seconds if seconds > 0 else 0.0


def main() -> None:
    """Compare sequential and batched scoring and optionally retain adapter checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=Path("artifacts/models/qwen3-1.7b"))
    parser.add_argument("--adapter-path", type=Path)
    parser.add_argument("--boards", type=Path, default=Path("data/sft-smoke/valid.records.jsonl"))
    parser.add_argument("--board-limit", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--score-atol", type=float, default=1e-4)
    parser.add_argument("--batch-only", action="store_true", help="Skip loss-mask and adapter-reload checks")
    parser.add_argument("--raw-generation", action="store_true", help="Also compare sequential and batched greedy text generation")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.output.exists():
        parser.error("Use a new output file")
    if args.board_limit < 2 or args.batch_size < 1:
        parser.error("--board-limit must be at least 2 and --batch-size must be positive")
    if args.score_atol < 0 or not math.isfinite(args.score_atol):
        parser.error("--score-atol must be finite and non-negative")
    if not args.batch_only and args.adapter_path is None:
        parser.error("--adapter-path is required unless --batch-only is set")

    try:
        records = select_board_sample(args.boards, args.board_limit)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        parser.error(str(exc))

    legal_sets: list[list[Direction]] = [record["legal_moves"] for record in records]
    boards: list[Board] = [record["board"] for record in records]
    mixed_legal_sets = len({tuple(sorted(legal)) for legal in legal_sets}) > 1
    if not mixed_legal_sets:
        parser.error("Selected boards do not contain multiple legal-move sets")

    import mlx.core as mx

    result: dict[str, Any] = {
        "model_path": str(args.model_path),
        "batch_size": args.batch_size,
        "board_limit": args.board_limit,
        "boards": len(records),
        "legal_move_sets": sorted({tuple(sorted(legal)) for legal in legal_sets}),
        "score_atol": args.score_atol,
        "raw_generation_enabled": args.raw_generation,
        "adapter_path": str(args.adapter_path) if args.adapter_path else None,
        "board_source_sha256": file_hash(args.boards),
        "evaluation_dtype": "float32",
        "git": git_state(),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("mlx", "mlx-lm", "transformers")
        },
        "selected_boards": [
            {"game_id": record.get("game_id"), "move_number": record.get("move_number")}
            for record in records
        ],
        "scope": "bounded sequential-versus-batch verification; not end-to-end serving throughput or model generalization",
    }

    source_path = args.model_path / "source.json"
    if source_path.exists():
        result["model_source"] = json.loads(source_path.read_text())
    if args.adapter_path:
        result["adapter_sha256"] = file_hash(args.adapter_path / "adapters.safetensors")

    if not args.batch_only:
        assert args.adapter_path is not None
        with args.boards.open() as stream:
            first_board = json.loads(next(stream))
        result["legacy_checks"], policy = verify_legacy_checks(
            mx, args.model_path, args.adapter_path, first_board
        )
    else:
        policy = MLXPolicy(args.model_path, args.adapter_path)

    score_batch_count = min(args.batch_size, len(boards))
    policy.scores(boards[0], legal_sets[0])
    policy.scores_batch(boards[:score_batch_count], legal_sets[:score_batch_count])
    warmup: dict[str, int] = {
        "sequential_score_boards": 1,
        "batch_score_boards": score_batch_count,
    }

    if args.raw_generation:
        policy.generate_action(boards[0], legal_sets[0])
        policy.generate_actions(
            boards[:score_batch_count], legal_sets[:score_batch_count]
        )
        warmup["sequential_generation_boards"] = 1
        warmup["batch_generation_boards"] = score_batch_count

    sequential_scores, sequential_seconds = timed_sequential_scores(
        policy, boards, legal_sets
    )
    batch_scores, batch_seconds = timed_batched_scores(
        policy, boards, legal_sets, args.batch_size
    )

    sequential_raw = None
    batched_raw = None
    sequential_raw_seconds = None
    batch_raw_seconds = None
    if args.raw_generation:
        sequential_raw, sequential_raw_seconds = timed_sequential_generation(
            policy, boards, legal_sets
        )
        batched_raw, batch_raw_seconds = timed_batched_generation(
            policy, boards, legal_sets, args.batch_size
        )

    comparison = compare_batch_scores(
        sequential_scores,
        batch_scores,
        legal_sets,
        score_atol=args.score_atol,
        sequential_raw=sequential_raw,
        batched_raw=batched_raw,
    )
    result["comparison"] = comparison
    result["warmup"] = warmup
    result["scoring_timing"] = {
        "sequential_seconds": sequential_seconds,
        "batch_seconds": batch_seconds,
        "sequential_boards_per_second": rate(len(boards), sequential_seconds),
        "batch_boards_per_second": rate(len(boards), batch_seconds),
        "speedup": sequential_seconds / batch_seconds if batch_seconds > 0 else None,
    }

    if args.raw_generation:
        assert sequential_raw_seconds is not None and batch_raw_seconds is not None
        result["raw_generation_timing"] = {
            "sequential_seconds": sequential_raw_seconds,
            "batch_seconds": batch_raw_seconds,
            "sequential_boards_per_second": rate(len(boards), sequential_raw_seconds),
            "batch_boards_per_second": rate(len(boards), batch_raw_seconds),
            "speedup": (
                sequential_raw_seconds / batch_raw_seconds if batch_raw_seconds > 0 else None
            ),
        }

    write_json(args.output, result)
    print(json.dumps(result, indent=2))
    if not comparison["passed"]:
        raise SystemExit("Sequential and batched outputs differ beyond the configured contract")


if __name__ == "__main__":
    main()
