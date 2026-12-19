"""Generate reachable later-game curriculum starts with a CPU expectimax teacher."""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
import logging
import math
from pathlib import Path
import time
from typing import Any

from experiments.common import configure_logging, file_hash, stable_seed
from experiments.grpo.collect import load_reserved_seeds
from experiments.grpo.live_curriculum import load_external_curriculum
from experiments.grpo.runtime import atomic_json
from experiments.openenv.game import Game2048
from experiments.types import Board, Direction

logger = logging.getLogger(__name__)
Flat = tuple[int, ...]
_DIRECTIONS: tuple[Direction, ...] = ("up", "down", "left", "right")
_WEIGHTS = tuple(2.0 ** (15 - i) for i in range(16))
_SNAKE = (0, 1, 2, 3, 7, 6, 5, 4, 8, 9, 10, 11, 15, 14, 13, 12)
_PHASES = ("512-established", "before-1024", "1024-established", "before-2048", "2048-established")


@lru_cache(maxsize=65536)
def _merge_row(row: tuple[int, ...]) -> tuple[tuple[int, ...], int]:
    occupied = [value for value in row if value]
    merged: list[int] = []
    score = 0
    index = 0
    while index < len(occupied):
        value = occupied[index]
        if index + 1 < len(occupied) and value == occupied[index + 1]:
            value *= 2
            score += value
            index += 1
        merged.append(value)
        index += 1
    return tuple(merged + [0] * (4 - len(merged))), score


def _slide(board: Flat, direction: Direction) -> tuple[Flat, int]:
    result = [0] * 16
    score = 0
    for line in range(4):
        if direction == "left":
            positions = tuple(line * 4 + column for column in range(4))
        elif direction == "right":
            positions = tuple(line * 4 + column for column in range(3, -1, -1))
        elif direction == "up":
            positions = tuple(row * 4 + line for row in range(4))
        else:
            positions = tuple(row * 4 + line for row in range(3, -1, -1))
        merged, delta = _merge_row(tuple(board[position] for position in positions))
        score += delta
        for position, value in zip(positions, merged):
            result[position] = value
    return tuple(result), score


@lru_cache(maxsize=100000)
def _heuristic(board: Flat) -> float:
    # Prefer free cells, adjacent similar tiles and large tiles along a fixed
    # snake ending at the top-left corner. No access to a game's spawn RNG.
    ranks = tuple(math.log2(value) if value else 0.0 for value in board)
    snake = sum(_WEIGHTS[i] * board[position] for i, position in enumerate(_SNAKE)) / sum(_WEIGHTS)
    smoothness = sum(abs(ranks[i] - ranks[j]) for i in range(16) if board[i]
                     for j in (i + 1, i + 4) if j < 16 and (j == i + 4 or i // 4 == j // 4) and board[j])
    return 2.0 * snake + 250.0 * board.count(0) - 12.0 * smoothness


def _chance(board: Flat, depth: int) -> float:
    empty = [i for i, value in enumerate(board) if value == 0]
    if not empty:
        return _best_value(board, depth)
    total = 0.0
    for position in empty:
        for value, probability in ((2, 0.9), (4, 0.1)):
            spawned = board[:position] + (value,) + board[position + 1:]
            total += probability * (_best_value(spawned, depth) if depth else _heuristic(spawned))
    return total / len(empty)


def _best_value(board: Flat, depth: int) -> float:
    values = []
    for direction in _DIRECTIONS:
        after, score = _slide(board, direction)
        if after != board:
            values.append(0.05 * score + (_chance(after, depth - 1) if depth else _heuristic(after)))
    return max(values) if values else -1e6


def choose_action(board: Board, legal: list[Direction], depth: int = 2) -> Direction:
    """Choose a legal action using exact 90/10 spawn expectations to bounded depth."""
    if not legal or type(depth) is not int or depth < 1:
        raise ValueError("Teacher requires legal moves and a positive search depth")
    flat = tuple(value for row in board for value in row)
    def value(direction: Direction) -> float:
        after, score = _slide(flat, direction)
        return 0.05 * score + _chance(after, depth - 1)
    return max(legal, key=value)


def _record(seed: int, actions: list[str], observation: dict[str, Any], phase: str) -> dict[str, Any]:
    return {"seed": seed, "actions": list(actions), "board": observation["board"],
            "score": observation["score"], "moves": len(actions), "phase": phase}


def collect_game(seed: int, depth: int = 2, max_moves: int = 3000) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Play one real game and retain milestone and immediately preceding starts."""
    game = Game2048(max_moves=max_moves)
    observation = game.reset(seed=seed)
    actions: list[str] = []
    records: list[dict[str, Any]] = []
    captured: set[str] = set()
    while not observation["done"]:
        before = observation
        action = choose_action(before["board"], before["legal_moves"], depth)
        actions.append(action)
        observation = game.step(action)
        for target in (512, 1024, 2048):
            if before["max_tile"] < target <= observation["max_tile"]:
                pre_phase = f"before-{target}"
                if target >= 1024 and pre_phase not in captured and before["max_tile"] >= 512:
                    records.append(_record(seed, actions[:-1], before, pre_phase))
                    captured.add(pre_phase)
                phase = f"{target}-established"
                if observation["legal_moves"] and phase not in captured:
                    records.append(_record(seed, actions, observation, phase))
                    captured.add(phase)
        if observation["max_tile"] >= 2048 and "2048-established" in captured:
            break
    return records, {"seed": seed, "moves": len(actions), "score": observation["score"],
                     "max_tile": observation["max_tile"], "status": observation["status"],
                     "stop_reason": "target_reached" if "2048-established" in captured else observation["status"]}


def interleave_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Expose different stages and source games even when only eight starts are used."""
    buckets = {phase: [record for record in records if record["phase"] == phase] for phase in _PHASES}
    result: list[dict[str, Any]] = []
    used: set[int] = set()
    while any(buckets.values()):
        for phase in _PHASES:
            bucket = buckets[phase]
            if bucket:
                index = next((i for i, record in enumerate(bucket) if record["seed"] not in used), 0)
                record = bucket.pop(index)
                used.add(record["seed"])
                result.append(record)
    return result


def generate(output: Path, *, games: int = 16, seed: int = 16384, depth: int = 2) -> dict[str, Any]:
    """Generate training-only teacher traces, replay-validate, and publish the package."""
    if output.exists():
        raise ValueError("Choose a new curriculum output path")
    if type(games) is not int or games < 1 or type(seed) is not int or seed < 0:
        raise ValueError("Teacher games must be positive and seed nonnegative")
    protected, _ = load_reserved_seeds()
    records: list[dict[str, Any]] = []
    results = []
    started = time.monotonic()
    for index in range(games):
        nonce = 0
        while True:
            game_seed = stable_seed(seed, "teacher-curriculum-v1", index, nonce) % (2**31 - 1)
            if game_seed not in protected:
                break
            nonce += 1
        selected, result = collect_game(game_seed, depth)
        records.extend(selected)
        results.append(result)
        logger.info("Teacher game %d/%d: max tile=%d score=%d moves=%d starts=%d elapsed=%.1fs",
                    index + 1, games, result["max_tile"], result["score"], result["moves"], len(selected), time.monotonic() - started)
    if not records or not any(max(value for row in r["board"] for value in row) >= 1024 for r in records):
        raise RuntimeError("Teacher did not produce any playable 1024+ starts; do not label this later-game coverage")
    package: dict[str, Any] = {"schema_version": 1, "solver": {"name": "snake-expectimax", "version": "1",
               "depth": depth, "source_sha256": file_hash(Path(__file__))}, "records": interleave_records(records),
               "generation": {"seed": seed, "games": games, "seconds": time.monotonic() - started,
                              "results": results, "note": "CPU solver traces; no model or evaluation games used"}}
    temporary = output.with_name(output.name + ".validating")
    try:
        atomic_json(temporary, package)
        verified = load_external_curriculum(temporary)
        if len(verified) != len(package["records"]):
            raise RuntimeError("Teacher generated duplicate boards; package requires deduplication")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return package


def main() -> None:
    """Generate an external curriculum using CPU search and the canonical engine."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--games", type=int, default=16)
    parser.add_argument("--seed", type=int, default=16384)
    parser.add_argument("--depth", type=int, choices=(1, 2, 3), default=2)
    args = parser.parse_args()
    configure_logging()
    package = generate(args.output, games=args.games, seed=args.seed, depth=args.depth)
    print(json.dumps({"output": str(args.output), "records": len(package["records"]),
                      "source_games": len({r["seed"] for r in package["records"]})}))


if __name__ == "__main__":
    main()
