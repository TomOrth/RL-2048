"""Coverage and isolation checks for mixed collection and frozen board selection."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from experiments.grpo.collect import GreedyPolicy, collect
from experiments.grpo.sampling import select_records
from experiments.grpo.rewards import RewardConfig, RewardEvaluator, board_hash
from experiments.grpo.prepare import prepare_reward_data
from experiments.openenv.game import Game2048
from app.engine import legal_moves


def row(game: int, empty: int = 5, largest: int = 32, stage: int = 0) -> dict[str, Any]:
    """Construct a legal board with independent identity and difficulty features."""
    cells = [2, 2, *[2 << ((game >> bit) & 1) for bit in range(4)], largest, *([2] * 9)]
    cells[16 - empty:] = [0] * empty
    board = [cells[index:index + 4] for index in range(0, 16, 4)]
    legal = legal_moves(board)
    assert len(legal) >= 2
    return {"board": board, "game_id": game, "game_seed": 1000 + game,
            "move_number": empty * 100 + largest, "legal_moves": legal,
            "direction": legal[0], "stage": stage}


def test_final_subset_preserves_games_and_difficulty_coverage() -> None:
    """A 32-board budget covers sixteen games and available occupancy/tile bands."""
    records = [row(game, empty, tile, (e + t) % 3)
               for game in range(16)
               for e, empty in enumerate((1, 5, 9))
               for t, tile in enumerate((32, 128, 512))]
    result = select_records(records, 32, 2048)
    selected = result["records"]
    assert len(selected) == 32
    assert Counter(record["game_id"] for record in selected) == {game: 2 for game in range(16)}
    assert len({board_hash(record["board"]) for record in selected}) == 32
    coverage = result["diagnostics"]["selected_coverage"]
    for name in ("empty_cells", "max_tile"):
        assert len(coverage[name]) == 3
        assert max(coverage[name].values()) - min(coverage[name].values()) <= 1
    repeated = select_records(records, 32, 2048)
    assert result == repeated
    reordered = select_records(list(reversed(records)), 32, 2048)
    assert {item["board_hash"] for item in reordered["record_ids"]} == {
        item["board_hash"] for item in result["record_ids"]
    }


def test_exact_tile_coverage_separates_256_from_512() -> None:
    """The collection report exposes naturally reached 256 and 512 tiles separately."""
    records = [row(game, empty=5, largest=tile) for game, tile in enumerate((256, 512))]
    result = select_records(records, None, 2048)
    coverage = result["diagnostics"]["selected_coverage"]["max_tile"]
    assert coverage == {"256": 1, "512": 1}


def test_previous_round_board_hashes_are_excluded_and_reported() -> None:
    """Round-level exclusions remove exact repeats before selection and expose counts."""
    reused, fresh = row(0), row(1, empty=9)
    digest = board_hash(reused["board"])
    result = select_records(
        [reused, fresh], 2, 2048, excluded_board_hashes={digest},
    )
    assert [item["board"] for item in result["records"]] == [fresh["board"]]
    assert result["diagnostics"]["previous_round_board_rows_excluded"] == 1
    assert result["diagnostics"]["shortfall"] == 1


def test_deduplication_filters_single_action_and_failed_rows_with_shortfall(tmp_path: Path) -> None:
    """Do not fill a requested budget with duplicates or uninformative boards."""
    original = row(0)
    duplicate = {**original, "game_id": 99, "game_seed": 1999}
    single_board = [[2, 4, 8, 16], [4, 8, 16, 32], [8, 16, 32, 64], [0, 0, 0, 0]]
    assert legal_moves(single_board) == ["down"]
    single = {**row(1), "board": single_board, "legal_moves": ["down"], "direction": "down"}
    failed = {**row(2), "collector_game_status": "failed"}
    result = select_records([original, duplicate, single, failed], 32, 2048)
    assert len(result["records"]) == 1
    details = result["diagnostics"]
    assert details["duplicate_eligible_rows"] == 1
    assert details["single_action_rows_excluded"] == 1
    assert details["failed_episode_rows_excluded"] == 1
    assert details["shortfall"] == 31
    with pytest.raises(ValueError, match="two legal moves"):
        prepare_reward_data(
            [single], RewardEvaluator(GreedyPolicy(), RewardConfig(rollouts=2), continuation_id="test"),
            tmp_path / "should-not-write",
        )


def test_duplicate_owner_does_not_starve_a_game_with_one_available_board() -> None:
    """Give a shared board to the game that has no other unique candidate."""
    first = row(0)
    only = {**first, "game_id": 1, "game_seed": 1001}
    alternate = row(0, empty=9)
    result = select_records([first, only, alternate], 2, 2048)
    assert {item["game_id"] for item in result["records"]} == {0, 1}


def test_selection_ignores_chosen_moves_and_reward_values() -> None:
    """Board selection cannot favor the collector's answers or favorable rewards."""
    records = [row(game, empty) for game in range(4) for empty in (1, 5, 9)]
    changed = [{**item, "direction": item["legal_moves"][-1], "reward": index * 1000,
                "candidate_reward": -index * 1000} for index, item in enumerate(records)]
    assert select_records(records, 8, 42)["record_ids"] == select_records(changed, 8, 42)["record_ids"]


def test_exploration_is_seeded_legal_and_limited_to_assigned_games(tmp_path: Path) -> None:
    """Exploration changes collector behavior only in the reproducible episode subset."""
    calls: list[int] = []

    class BasePolicy:
        def choose(self, board: Any, legal: Any, seed: int = 0) -> Any:
            calls.append(seed)
            return legal[0]

    def run(output: Path) -> dict[str, Any]:
        return collect(
            output, games=4, boards_per_game=4, max_moves=12, seed=123,
            policy_name="greedy", exploration_game_fraction=0.5, exploration_epsilon=1.0,
            environment_factory=lambda cap: Game2048(max_moves=cap),
            policy_factory=lambda *_: BasePolicy(),
        )

    first, second = tmp_path / "first", tmp_path / "second"
    manifest = run(first)
    assert len(calls) == 24
    run(second)
    assert (first / "train.records.jsonl").read_bytes() == (second / "train.records.jsonl").read_bytes()
    assert manifest["collection"]["behavior"]["exploratory_games"] == 2
    episodes = manifest["collection"]["episode_outcomes"]
    assert Counter(item["collector_mode"] for item in episodes) == {"base": 2, "exploratory": 2}
    for item in episodes:
        assert item["random_legal_actions"] == (12 if item["collector_mode"] == "exploratory" else 0)
    records = [json.loads(line) for line in (first / "train.records.jsonl").read_text().splitlines()]
    for record in records:
        assert record["direction"] in legal_moves(record["board"])
        assert record["action_selection"] == (
            "uniform_random_legal" if record["collector_mode"] == "exploratory" else "base_policy"
        )


def test_zero_epsilon_keeps_base_trajectories_and_selection(tmp_path: Path) -> None:
    """Assigning episodes alone does not consume the game's tile-spawn RNG."""
    outcomes = []
    records = []
    for index, fraction in enumerate((0.0, 1.0)):
        output = tmp_path / str(index)
        manifest = collect(
            output, games=4, boards_per_game=4, max_moves=30, seed=123,
            policy_name="greedy", exploration_game_fraction=fraction, exploration_epsilon=0.0,
            environment_factory=lambda cap: Game2048(max_moves=cap),
        )
        outcomes.append([(item["seed"], item["score"], item["moves"], item["max_tile"])
                         for item in manifest["collection"]["episode_outcomes"]])
        records.append([(item["board"], item["direction"], item["move_number"])
                        for item in map(json.loads, (output / "train.records.jsonl").read_text().splitlines())])
    assert outcomes[0] == outcomes[1]
    assert records[0] == records[1]


@pytest.mark.parametrize("field,value", [
    ("exploration_game_fraction", float("nan")), ("exploration_game_fraction", -0.1),
    ("exploration_game_fraction", 1.1), ("exploration_game_fraction", True),
    ("exploration_epsilon", float("inf")), ("exploration_epsilon", -0.1),
    ("exploration_epsilon", 1.1), ("exploration_epsilon", True),
])
def test_bad_exploration_settings_fail_before_model_load(tmp_path: Path, field: str, value: float) -> None:
    """Reject invalid probabilities before loading a model or writing artifacts."""
    def fail_if_loaded(*args: Any) -> Any:
        raise AssertionError("Model must not be loaded")

    with pytest.raises(ValueError, match=field):
        kwargs: dict[str, Any] = {field: value}
        collect(tmp_path / "invalid", policy_factory=fail_if_loaded, **kwargs)
