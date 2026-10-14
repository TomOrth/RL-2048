"""Stream source games into validated, reproducible MLX decision datasets."""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import logging
import shutil
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from random import Random
from typing import Any, Literal

from app.engine import legal_moves, slide
from app.prompts import PROMPT_VERSION, SYSTEM_PROMPT, messages
from experiments.common import configure_logging, file_hash, git_state, stable_seed, write_json
from experiments.types import Board, DatasetSplit, DecisionRecord

logger = logging.getLogger(__name__)

DATASET_ID = "yethdev/2048-gameplay-dataset"
DATASET_REVISION = "6361134aa2ee0fb1f9097a45775878734e21fa62"
ACTIONS = {0: "up", 1: "right", 2: "down", 3: "left"}


def source_board(flat: list[int]) -> Board:
    """Convert the dataset's column-major flat cells to engine row-major form.

    Args:
        flat: Sixteen zero-or-power-of-two cells from the source record.

    Returns:
        A 4-by-4 board indexed as ``board[row][column]``.

    Raises:
        ValueError: If the source cells do not describe a valid board.
    """
    if not isinstance(flat, list) or len(flat) != 16:
        raise ValueError("Expected exactly 16 source cells")
    if any(type(v) is not int or v < 0 or (v and v & (v - 1)) for v in flat):
        raise ValueError("Cells must be zero or positive powers of two")

    return [[flat[4 * c + r] for c in range(4)] for r in range(4)]


def canonical_key(board: Board) -> tuple[int, ...]:
    """Return an orientation-independent key for split-isolation checks.

    Args:
        board: Board whose rotations and reflections should share one key.

    Returns:
        The lexicographically smallest flattened symmetry variant.
    """
    variants = []
    current = board

    for _ in range(4):
        variants.append(tuple(v for row in current for v in row))
        variants.append(tuple(v for row in current for v in reversed(row)))
        current = [list(row) for row in zip(*current[::-1])]

    return min(variants)


def validate_game(game: dict[str, Any]) -> list[DecisionRecord]:
    """Validate every source transition and convert it to a decision record.

    Args:
        game: One raw source game decoded from JSONL.

    Returns:
        Canonical expert decisions with legal moves and stage labels.

    Raises:
        ValueError: If a move, score, transition, orientation, or board is invalid.
    """
    game_id = game["game_id"]
    if type(game_id) is not int:
        raise ValueError("game_id must be an integer")

    moves = game["moves"]
    if not moves or len(moves) != game["num_moves"]:
        raise ValueError(f"Game {game_id}: empty moves or incorrect num_moves")

    records: list[DecisionRecord] = []
    total = 0

    for index, move in enumerate(moves):
        context = f"Game {game_id}, move {index}"
        board = source_board(move["board"])
        if type(move["action"]) is not int or move["action"] not in ACTIONS:
            raise ValueError(f"{context}: invalid numeric action")
        direction = ACTIONS[move["action"]]
        if move["action_name"] != direction or move["move_number"] != index:
            raise ValueError(f"{context}: action name or move number mismatch")

        legal = legal_moves(board)
        if direction not in legal:
            raise ValueError(f"{context}: illegal/no-op label; check orientation")

        after, reward, _ = slide(board, direction)
        if type(move["reward"]) is not int or reward != move["reward"]:
            raise ValueError(f"{context}: merge reward mismatch; check orientation")
        total += reward

        if index + 1 < len(moves):
            following = source_board(moves[index + 1]["board"])
            differences = [
                (after[r][c], following[r][c])
                for r in range(4)
                for c in range(4)
                if after[r][c] != following[r][c]
            ]
            if len(differences) != 1 or differences[0][0] != 0 or differences[0][1] not in (2, 4):
                raise ValueError(f"{context}: next board is not slide plus one spawn")

        records.append({
            "game_id": game_id,
            "move_number": index,
            "board": board,
            "direction": direction,
            "legal_moves": legal,
            "stage": min(2, 3 * index // len(moves)),
        })

    if total != game["score"]:
        raise ValueError(f"Game {game_id}: reward total differs from score")

    return records


def game_split(
    game_id: int,
    source: Literal["train", "val"],
    seed: int,
    development_ids: set[int],
) -> DatasetSplit:
    """Assign a source game to train, development, or held-out test.

    Args:
        game_id: Stable source identifier.
        source: Source file role; source validation is reserved for test.
        seed: Split seed used when no explicit development IDs are supplied.
        development_ids: Optional development game override.

    Returns:
        Dataset split name.
    """
    if source == "val":
        return "test"
    if development_ids:
        return "valid" if game_id in development_ids else "train"

    return "valid" if stable_seed(seed, "split", game_id) % 10 == 0 else "train"


def sampled_records(
    records: list[DecisionRecord], cap: int, seed: int
) -> list[DecisionRecord]:
    """Sample a bounded, reproducible number of records across game stages.

    Args:
        records: Validated decisions from one game.
        cap: Maximum number of records to select.
        seed: Seed mixed with the game ID to isolate sampling choices.

    Returns:
        Deterministically sampled decisions, with stage quotas balanced.
    """
    rng = Random(stable_seed(seed, "game", records[0]["game_id"]))
    selected = []

    for stage in range(3):
        bucket = [r for r in records if r["stage"] == stage]
        count = cap // 3 + (stage < cap % 3)
        selected.extend(rng.sample(bucket, min(count, len(bucket))))

    return selected


def iter_games(
    path: Path, allow_truncated: bool, stats: Counter[str]
) -> Iterator[dict[str, Any]]:
    """Stream JSONL games, optionally ignoring one incomplete final line.

    Args:
        path: Source JSONL file.
        allow_truncated: Whether an invalid non-newline-terminated final row is allowed.
        stats: Counter updated when an incomplete final line is discarded.

    Yields:
        Decoded source game objects.

    Raises:
        ValueError: If a malformed row appears before the final truncated row.
    """
    with path.open("rb") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                if allow_truncated and not line.endswith(b"\n") and not stream.read(1):
                    stats["incomplete_final_lines"] += 1
                    return
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error


def prepare(
    train_source: Path,
    val_source: Path,
    output: Path,
    *,
    targets: dict[DatasetSplit, int],
    per_game: int = 64,
    seed: int = 2048,
    development_ids: set[int] | None = None,
    allow_truncated: bool = False,
    min_train_games: int = 200,
) -> dict[str, Any]:
    """Build deterministic, validated train/valid/test decision datasets.

    Args:
        train_source: Source games used for train and development assignments.
        val_source: Source games reserved for the held-out test split.
        output: New directory for prepared JSONL files and provenance manifest.
        targets: Required output decision count for each split.
        per_game: Maximum candidate decisions sampled from each game.
        seed: Seed used for split, sampling, and output shuffling.
        development_ids: Optional explicit development game IDs.
        allow_truncated: Permit a bounded smoke sample's incomplete final source line.
        min_train_games: Minimum number of distinct games represented in train.

    Returns:
        Dataset manifest containing source, split, hash, and output provenance.

    Raises:
        ValueError: If output exists, input validation fails, or isolated targets
            cannot be met from the available source games.
    """
    if output.exists():
        raise ValueError(f"Output already exists: {output}; choose a new directory")
    if per_game < 3 or any(v < 1 for v in targets.values()):
        raise ValueError("Positive split sizes and per-game >= 3 are required")

    stats: Counter[str] = Counter()
    heaps: dict[DatasetSplit, list[tuple[int, int, DecisionRecord]]] = {
        split: [] for split in targets
    }
    game_ids = set()
    serial = 0

    source_rows: tuple[tuple[Literal["train", "val"], Path], ...] = (
        ("train", train_source),
        ("val", val_source),
    )
    for source, path in source_rows:
        for game in iter_games(path, allow_truncated, stats):
            if game["game_id"] in game_ids:
                raise ValueError(f"Duplicate or cross-source game ID: {game['game_id']}")

            game_ids.add(game["game_id"])
            split = game_split(game["game_id"], source, seed, development_ids or set())
            records = validate_game(game)
            stats[f"{split}_source_games"] += 1
            stats[f"{split}_validated_moves"] += len(records)

            for record in sampled_records(records, per_game, seed):
                serial += 1
                record["source_file"] = source + ".jsonl"
                priority = stable_seed(seed, "record", record["game_id"], record["move_number"])
                item = (-priority, serial, record)
                heap = heaps[split]
                capacity = targets[split] * 3

                if len(heap) < capacity:
                    heapq.heappush(heap, item)
                elif item > heap[0]:
                    heapq.heapreplace(heap, item)

            if len(game_ids) % 100 == 0:
                logger.info("Validated %s games", f"{len(game_ids):,}")

    # Preserve held-out data first. Overlapping boards are removed from lower-priority
    # splits without moving games; symmetry dedup never transforms the label.
    used: set[tuple[int, ...]] = set()
    result: dict[DatasetSplit, list[DecisionRecord]] = {}

    split_order: tuple[DatasetSplit, ...] = ("test", "valid", "train")
    for split in split_order:
        pool = [x[2] for x in sorted(heaps[split], reverse=True)]
        exact_labels: dict[tuple[int, ...], set[str]] = {}
        for r in pool:
            key = tuple(v for row in r["board"] for v in row)
            exact_labels.setdefault(key, set()).add(r["direction"])

        selected: list[DecisionRecord] = []
        seen: set[tuple[int, ...]] = set()

        for record in pool:
            exact = tuple(v for row in record["board"] for v in row)
            key = canonical_key(record["board"])
            if len(exact_labels[exact]) > 1:
                stats[f"{split}_conflicting_label_candidates"] += 1
                continue
            if key in used or key in seen:
                stats[f"{split}_duplicate_or_overlap_candidates"] += 1
                continue
            if len(selected) < targets[split]:
                selected.append(record)
                seen.add(key)
        if len(selected) < targets[split]:
            raise ValueError(
                f"Not enough isolated {split} decisions: {len(selected)}/{targets[split]}; "
                "use more source games or lower explicit targets"
            )

        used.update(seen)
        result[split] = selected

    train_games = {r["game_id"] for r in result["train"]}
    if len(train_games) < min_train_games:
        raise ValueError(f"Only {len(train_games)} training games, need {min_train_games}")

    license_path = Path(__file__).with_name("dataset-LICENSE.txt")
    if not license_path.exists():
        raise ValueError("Missing dataset-LICENSE.txt; preserve the upstream license before preparation")

    output.mkdir(parents=True)
    shutil.copyfile(license_path, output / "LICENSE.txt")

    outputs: dict[str, Any] = {}
    for split, records in result.items():
        Random(stable_seed(seed, "shuffle", split)).shuffle(records)
        data_path = output / f"{split}.jsonl"
        provenance = output / f"{split}.records.jsonl"
        with data_path.open("w") as data, provenance.open("w") as metadata:
            for r in records:
                chat = messages(r["board"], r["legal_moves"])
                chat.append({
                    "role": "assistant",
                    "content": json.dumps({"direction": r["direction"]}, separators=(",", ":")),
                })
                data.write(json.dumps({"messages": chat}, separators=(",", ":")) + "\n")
                metadata.write(json.dumps(r, separators=(",", ":")) + "\n")

        outputs[split] = {
            "rows": len(records),
            "games": len({r["game_id"] for r in records}),
            "sha256": file_hash(data_path),
            "records_sha256": file_hash(provenance),
            "directions": dict(Counter(r["direction"] for r in records)),
            "stages": dict(Counter(str(r["stage"]) for r in records)),
        }

    manifest: dict[str, Any] = {"schema_version": 1, "dataset_id": DATASET_ID, "revision": DATASET_REVISION,
                "scope": "bounded-smoke-samples" if allow_truncated else "provided-source-files",
                "source_files": [{"role": role, "path": str(path.resolve()), "bytes": path.stat().st_size,
                                  "sha256": file_hash(path)} for role, path in (("train", train_source), ("val", val_source))],
                "orientation": "board[r][c] = flat[4*c+r]; action names unchanged",
                "split_policy": "source val -> test; source train game hash -> train/valid",
                "development_game_ids_override": sorted(development_ids or set()),
                "overlap_priority": ["test", "valid", "train"], "sampling_seed": seed,
                "per_game_cap": per_game, "stats": dict(stats), "outputs": outputs,
                "prompt_version": PROMPT_VERSION, "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
                "git": git_state(), "attribution": "2048 dataset by Yeth (yeth.dev); preserve source LICENSE.txt"}
    write_json(output / "manifest.json", manifest)

    return manifest


def main() -> None:
    """Parse preparation options and write datasets and a provenance manifest."""
    configure_logging()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-source", type=Path, required=True)
    parser.add_argument("--val-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-size", type=int, default=10000)
    parser.add_argument("--valid-size", type=int, default=2000)
    parser.add_argument("--test-size", type=int, default=5000)
    parser.add_argument("--per-game", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2048)
    parser.add_argument("--development-game-id", action="append", type=int, default=[])
    parser.add_argument("--allow-truncated", action="store_true", help="Only for bounded smoke samples")
    parser.add_argument("--min-train-games", type=int, default=200)
    args = parser.parse_args()

    targets: dict[DatasetSplit, int] = {
        "train": args.train_size,
        "valid": args.valid_size,
        "test": args.test_size,
    }
    result = prepare(
        args.train_source,
        args.val_source,
        args.output,
        targets=targets,
        per_game=args.per_game,
        seed=args.seed,
        development_ids=set(args.development_game_id),
        allow_truncated=args.allow_truncated,
        min_train_games=args.min_train_games,
    )

    print(json.dumps(result["outputs"], indent=2))


if __name__ == "__main__":
    main()
