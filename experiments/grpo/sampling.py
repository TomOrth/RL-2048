"""Deterministic, reward-independent selection of diverse reachable boards."""

from __future__ import annotations

from collections import Counter
from typing import Any

from experiments.common import stable_seed
from experiments.grpo.rewards import board_hash

SAMPLING_VERSION = "balanced-reachable-boards-v2-exact-256-512"


def _features(row: dict[str, Any]) -> tuple[str, str, str, str]:
    """Describe game identity, occupancy, largest tile, and game stage."""
    board = row["board"]
    game = f"seed:{row['game_seed']}" if "game_seed" in row else f"id:{row['game_id']}"
    empty = sum(value == 0 for line in board for value in line)
    lower = 4 * (empty // 4)
    occupancy = f"{lower}-{min(lower + 3, 15)}"
    largest = max(value for line in board for value in line)
    tile = ("<=32" if largest <= 32 else "64-128" if largest <= 128
            else str(largest) if largest in (256, 512) else ">=1024")
    return game, occupancy, tile, str(row.get("stage", "unknown"))


def _coverage(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Summarize the source or selected distribution using fixed bucket labels."""
    names = ("games", "empty_cells", "max_tile", "stages")
    counters: dict[str, Counter[str]] = {name: Counter() for name in (*names, "collector_modes")}
    for row in rows:
        for name, value in zip(names, _features(row), strict=True):
            counters[name][value] += 1
        counters["collector_modes"][str(row.get("collector_mode", "unspecified"))] += 1
    return {name: dict(sorted(values.items())) for name, values in counters.items()}


def select_records(
    records: list[dict[str, Any]],
    limit: int | None,
    seed: int,
    *,
    balance_by: str = "game",
    excluded_board_hashes: set[str] | None = None,
) -> dict[str, Any]:
    """Select unique boards with at least two legal actions using coverage counts.

    Prefer the least represented game (or stage for per-game collection), then
    the fewest remaining distinct boards, occupancy/tile margins, their joint
    bucket, and stage.
    Stable SHA-256 priorities break ties. This is a greedy coverage heuristic;
    unavailable combinations cannot be balanced. Rewards and chosen actions are
    never used. Duplicate owners are chosen during selection so a first source
    occurrence cannot unnecessarily monopolize coverage of multiple games.

    Args:
        records: Validated reachable decision records.
        limit: Maximum selected count, or all distinct eligible boards.
        seed: Seed used only for deterministic selection priorities.
        balance_by: ``game`` for final preparation or ``stage`` within one game.
        excluded_board_hashes: Exact board identities already used in another round.

    Returns:
        Selected records in source order, auditable IDs, and coverage diagnostics.

    Raises:
        ValueError: If the limit or balancing mode is invalid.
    """
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("Selection limit must be a positive integer or None")
    if balance_by not in ("game", "stage"):
        raise ValueError("balance_by must be game or stage")
    excluded_board_hashes = excluded_board_hashes or set()
    failed = [row for row in records if row.get("collector_game_status") == "failed"]
    single = [row for row in records if row.get("collector_game_status") != "failed"
              and len(row["legal_moves"]) < 2]
    excluded = [row for row in records if board_hash(row["board"]) in excluded_board_hashes]
    eligible = [row for row in records if row.get("collector_game_status") != "failed"
                and len(row["legal_moves"]) >= 2
                and board_hash(row["board"]) not in excluded_board_hashes]
    # Keep every owner of a repeated board until that board is selected.
    candidates = []
    for index, row in enumerate(records):
        if (row.get("collector_game_status") == "failed" or len(row["legal_moves"]) < 2
                or board_hash(row["board"]) in excluded_board_hashes):
            continue
        digest = board_hash(row["board"])
        features = _features(row)
        tie_priority = stable_seed(seed, SAMPLING_VERSION, features[0], row["move_number"], digest)
        candidates.append((index, digest, features, tie_priority))
    chosen: set[int] = set()
    games: Counter[str] = Counter()
    occupancy: Counter[str] = Counter()
    tiles: Counter[str] = Counter()
    joint: Counter[tuple[str, str]] = Counter()
    stages: Counter[str] = Counter()
    target = len(candidates) if limit is None else limit
    while candidates and len(chosen) < target:
        available: dict[str, set[str]] = {}
        for _, digest, (game, _, _, stage), _ in candidates:
            available.setdefault(game if balance_by == "game" else stage, set()).add(digest)

        def priority(item: tuple[int, str, tuple[str, str, str, str], int]) -> tuple[Any, ...]:
            """Favor coverage using counts, with reproducible semantic tie breaks."""
            index, digest, (game, empty, tile, stage), tie = item
            return (
                games[game] if balance_by == "game" else stages[stage],
                len(available[game if balance_by == "game" else stage]),
                occupancy[empty] + tiles[tile], joint[(empty, tile)], stages[stage],
                tie, game, records[index]["move_number"], digest,
            )

        index, digest, (game, empty, tile, stage), _ = min(candidates, key=priority)
        chosen.add(index)
        games[game] += 1
        occupancy[empty] += 1
        tiles[tile] += 1
        joint[(empty, tile)] += 1
        stages[stage] += 1
        candidates = [item for item in candidates if item[1] != digest]
    selected = [row for index, row in enumerate(records) if index in chosen]
    unique_count = len({board_hash(row["board"]) for row in eligible})
    return {
        "records": selected,
        "record_ids": [{"game_id": row["game_id"], "move_number": row["move_number"],
                        "board_hash": board_hash(row["board"])} for row in selected],
        "diagnostics": {
            "selection_policy": SAMPLING_VERSION,
            "balance_by": balance_by,
            "minimum_legal_moves": 2,
            "failed_episode_rows_excluded": len(failed),
            "single_action_rows_excluded": len(single),
            "previous_round_board_rows_excluded": len(excluded),
            "eligible_source_rows": len(eligible),
            "unique_eligible_boards": unique_count,
            "duplicate_eligible_rows": len(eligible) - unique_count,
            "requested_limit": limit,
            "selected_rows": len(selected),
            "shortfall": max(0, limit - len(selected)) if limit is not None else 0,
            "available_coverage": _coverage(eligible),
            "selected_coverage": _coverage(selected),
            "priority_order": [balance_by, "remaining_unique_boards_in_group", "empty_cells_plus_max_tile_counts",
                               "joint_bucket_count", "stage_count", "stable_hash"],
        },
    }
