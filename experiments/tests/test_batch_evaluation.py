"""Checks for bounded multi-board and multi-game evaluation."""

from __future__ import annotations

import json
import io
import sys
from random import Random
from pathlib import Path
from typing import Any, cast

import pytest

from app.engine import new_board
from experiments.evaluation.policies import GreedyPolicy
from experiments.evaluation.run import (
    _GameProgress,
    evaluate_boards,
    evaluate_game,
    evaluate_games,
    main as evaluation_main,
)
from experiments.types import Board, Direction, GameResult


class CountingBatchPolicy:
    """Small deterministic batch policy that records scheduler call sizes."""

    def __init__(self, failed_board: Board | None = None) -> None:
        self.failed_board = failed_board
        self.batch_sizes: list[int] = []

    def choose(self, board: Board, legal: list[Direction]) -> Direction:
        """Choose the first legal direction for serial fallback calls."""
        return legal[0]

    def choose_batch(
        self,
        boards: list[Board],
        legal: list[list[Direction]],
    ) -> list[Direction]:
        """Choose independently in order and optionally fail one known board."""
        self.batch_sizes.append(len(boards))
        actions = [moves[0] for moves in legal]
        if self.failed_board is not None:
            for index, board in enumerate(boards):
                if board == self.failed_board:
                    actions[index] = cast(Direction, "invalid")
        return actions


class CountingRawBatchPolicy(CountingBatchPolicy):
    """Batch policy with predictable raw JSON completions."""

    def __init__(self) -> None:
        super().__init__()
        self.generation_batch_sizes: list[int] = []

    def generate_action(self, board: Board, legal: list[Direction]) -> str:
        """Generate a valid JSON action for serial fallback calls."""
        return json.dumps({"direction": legal[0]})

    def generate_actions(
        self,
        boards: list[Board],
        legal: list[list[Direction]],
    ) -> list[str]:
        """Generate one JSON action per board in input order."""
        self.generation_batch_sizes.append(len(boards))
        return [json.dumps({"direction": moves[0]}) for moves in legal]


def test_evaluate_games_refills_slots_keeps_seed_order_and_reports_batch_failures():
    seeds = [11, 12, 13, 14, 15]
    failed_seed_board = new_board(Random(seeds[0]))
    policy = CountingBatchPolicy(failed_board=failed_seed_board)
    completed: list[GameResult] = []

    results = evaluate_games(
        policy,
        seeds,
        max_moves=3,
        batch_size=2,
        on_result=completed.append,
    )

    assert [result["seed"] for result in results] == seeds
    assert [result["seed"] for result in completed] == seeds
    assert results[0]["status"] == "failed"
    assert "Illegal policy action" in cast(str, results[0]["error"])
    assert all(result["moves"] <= 3 for result in results)
    assert 1 in policy.batch_sizes  # The final active group is a partial batch.
    assert policy.batch_sizes[1] == 2  # Seed 13 refills seed 11's failed slot.


def test_evaluate_games_serial_fallback_matches_single_game_reference():
    class LegacyPolicy:
        def choose(self, board: Board, legal: list[Direction]) -> Direction:
            return legal[0]

    seeds = [3, 5]
    expected = [evaluate_game(LegacyPolicy(), seed, 20) for seed in seeds]
    actual = evaluate_games(LegacyPolicy(), seeds, 20, batch_size=4)
    fields = ("seed", "score", "max_tile", "moves", "status", "error")
    assert [
        (result["seed"], result["score"], result["max_tile"], result["moves"], result["status"], result["error"])
        for result in actual
    ] == [
        (result["seed"], result["score"], result["max_tile"], result["moves"], result["status"], result["error"])
        for result in expected
    ]


def test_game_progress_observes_moves_before_completion():
    class SlowLegacyPolicy:
        def choose(self, board: Board, legal: list[Direction]) -> Direction:
            return legal[0]

    events: list[tuple[int, int]] = []
    events_seen_at_completion: list[int] = []
    evaluate_games(SlowLegacyPolicy(), [3], max_moves=1, batch_size=1,
                   on_progress=lambda active, moves: events.append((active, moves)),
                   on_result=lambda _: events_seen_at_completion.append(len(events)))
    assert events == [(1, 1)]
    assert events_seen_at_completion == [1]


def test_game_progress_terminal_plain_disabled_and_cleanup(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    class FakeBar:
        def __init__(self, **kwargs: Any) -> None:
            self.updates = 0
            self.closed = False
            self.postfix: list[str] = []

        def update(self, amount: int) -> None:
            self.updates += amount

        def set_postfix_str(self, value: str) -> None:
            self.postfix.append(value)

        def close(self) -> None:
            self.closed = True

        def set_description_str(self, value: str) -> None:
            pass

        def write(self, value: str, *, file: Any, end: str) -> None:
            print(value, file=file, end=end)

    class TTY(io.StringIO):
        def isatty(self) -> bool:
            return True

    import types
    tracked: list[FakeBar] = []

    def make_bar(**kwargs: Any) -> FakeBar:
        bar = FakeBar(**kwargs)
        tracked.append(bar)
        return bar

    monkeypatch.setitem(sys.modules, "tqdm", types.SimpleNamespace(tqdm=make_bar))
    monkeypatch.setattr(sys, "stderr", TTY())
    display = _GameProgress(2, True)
    display.start()
    bar = tracked[0]
    display.last_report = 0
    display.move(2, 7)
    display.result()
    display.close(stopped=True)
    assert bar.updates == 1 and bar.closed and "active_moves=7" in bar.postfix[0]

    monkeypatch.setattr(sys, "stderr", io.StringIO())
    caplog.set_level("INFO", logger="experiments.evaluation.run")
    plain = _GameProgress(30, True)
    plain.start()
    plain.last_report = 0
    plain.move(3, 19)
    plain.result()
    plain.close()
    assert "Games 1/30" in caplog.text and "ETA" in caplog.text and "active moves 19" in caplog.text

    caplog.clear()
    disabled = _GameProgress(2, False)
    disabled.start()
    assert disabled.bar is None
    assert "Games 0/2" in caplog.text


def test_cli_closes_game_bar_when_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    class InterruptPolicy:
        def choose(self, board: Board, legal: list[Direction]) -> Direction:
            raise KeyboardInterrupt

    class FakeBar:
        closed = False

        def __init__(self, **kwargs: Any) -> None:
            pass

        def close(self) -> None:
            self.closed = True

        def set_description_str(self, value: str) -> None:
            pass

    class TTY(io.StringIO):
        def isatty(self) -> bool:
            return True

    bars: list[FakeBar] = []

    def make_bar(**kwargs: Any) -> FakeBar:
        bar = FakeBar(**kwargs)
        bars.append(bar)
        return bar

    seed_path = tmp_path / "seeds.json"
    seed_path.write_text(json.dumps({"seeds": [1]}))
    monkeypatch.setattr(sys, "argv", ["evaluation.run", "--policy", "greedy", "--seeds",
                                       str(seed_path), "--output", str(tmp_path / "out.json")])
    monkeypatch.setattr(sys, "stderr", TTY())
    monkeypatch.setitem(sys.modules, "tqdm", types.SimpleNamespace(tqdm=make_bar))
    import experiments.evaluation.run as evaluation_run
    monkeypatch.setattr(evaluation_run, "make_policy", lambda *args: InterruptPolicy())

    with pytest.raises(KeyboardInterrupt):
        evaluation_main()

    assert len(bars) == 1 and bars[0].closed


def test_evaluate_games_rejects_batch_output_count_mismatch():
    class BadBatchPolicy(CountingBatchPolicy):
        def choose_batch(
            self,
            boards: list[Board],
            legal: list[list[Direction]],
        ) -> list[Direction]:
            return []

    with pytest.raises(ValueError, match="0 actions for 2 active boards"):
        evaluate_games(BadBatchPolicy(), [1, 2], max_moves=1, batch_size=2)


def test_evaluate_boards_batches_actions_and_raw_generation_in_order(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("INFO", logger="experiments.evaluation.run")
    records = [
        {
            "game_id": i,
            "move_number": i,
            "board": [[2, 0, 0, 0], [0] * 4, [0] * 4, [0] * 4],
            "legal_moves": ["right", "down"],
            "direction": "right",
        }
        for i in range(5)
    ]
    path = tmp_path / "boards.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    policy = CountingRawBatchPolicy()

    report = evaluate_boards(
        policy,
        path,
        limit=5,
        batch_size=2,
        raw_generation=True,
        progress=False,
    )

    assert policy.batch_sizes == [2, 2, 1]
    assert policy.generation_batch_sizes == [2, 2, 1]
    assert [item["game_id"] for item in report["decisions"]] == list(range(5))
    assert report["rows"] == 5
    assert report["accuracy"] == 1
    assert report["raw_valid_rate"] == 1
    assert report["raw_action_accuracy"] == 1
    assert report["batch_size"] == 2
    logs = "\n".join(record.getMessage() for record in caplog.records)
    assert "batch size 2" in logs
    assert "Boards 2/5" in logs


def test_cli_defaults_batch_size_to_eight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seed_path = tmp_path / "seeds.json"
    seed_path.write_text(json.dumps({"seeds": [1]}))
    output = tmp_path / "evaluation.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluation.run",
            "--policy",
            "greedy",
            "--seeds",
            str(seed_path),
            "--limit",
            "0",
            "--output",
            str(output),
        ],
    )

    evaluation_main()

    report: dict[str, Any] = json.loads(output.read_text())
    assert report["batch_size"] == 8
    assert "full wall latency" in report["latency_semantics"]


def test_batch_size_must_be_positive():
    with pytest.raises(ValueError, match="batch_size must be a positive integer"):
        evaluate_games(CountingBatchPolicy(), [1], batch_size=0)


@pytest.mark.parametrize("max_moves", [0, -1, 1.5, True])
def test_max_moves_must_be_a_positive_integer(max_moves: Any) -> None:
    with pytest.raises(ValueError, match="max_moves must be a positive integer"):
        evaluate_games(CountingBatchPolicy(), [1], max_moves=max_moves)


def test_active_game_batching_preserves_complete_seeded_game_outcomes():
    class BatchGreedyPolicy(GreedyPolicy):
        def choose_batch(self, boards: list[Board], legal: list[list[Direction]]) -> list[Direction]:
            return [self.choose(board, moves) for board, moves in zip(boards, legal, strict=True)]

    seeds = list(range(100000, 100009))
    expected = [evaluate_game(GreedyPolicy(), seed) for seed in seeds]
    actual = evaluate_games(BatchGreedyPolicy(), seeds, batch_size=8)

    for reference, batched in zip(expected, actual, strict=True):
        assert reference["status"] == batched["status"] == "game_over"
        for field in ("seed", "score", "max_tile", "moves", "error"):
            assert reference[field] == batched[field]


def test_batch_exception_reports_all_affected_games_without_losing_remaining_seeds():
    class BrokenPolicy(CountingBatchPolicy):
        def choose_batch(self, boards: list[Board], legal: list[list[Direction]]) -> list[Direction]:
            raise RuntimeError("inference failed")

    seeds = list(range(9))
    results = evaluate_games(BrokenPolicy(), seeds, batch_size=8)
    assert [result["seed"] for result in results] == seeds
    assert all(result["status"] == "failed" and result["moves"] == 0 for result in results)
    assert all("inference failed" in cast(str, result["error"]) for result in results)
