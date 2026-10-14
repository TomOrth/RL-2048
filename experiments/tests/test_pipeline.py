from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from random import Random
from typing import Any, cast

import pytest

from app.engine import legal_moves, new_board, play
from app.prompts import SYSTEM_PROMPT, board_prompt, messages
from app.llm import router
from experiments.evaluation.policies import GreedyPolicy, RandomPolicy
from experiments.evaluation.run import evaluate_boards, evaluate_game, main as evaluation_main, parse_action
from experiments.evaluation.compare import compare
from experiments.sft.prepare import canonical_key, prepare, source_board, validate_game
from experiments.sft.train import Metrics
from experiments.types import Board, DatasetSplit, Direction

ROUTER_PROMPT = getattr(router, "SYSTEM_PROMPT")
router_board_prompt = getattr(router, "_board_prompt")


def test_metrics_callback_persists_and_plots_reports_before_rejecting_nonfinite(tmp_path):
    class PlotRecorder:
        def __init__(self):
            self.events = []

        def update(self, event, value):
            self.events.append((event, value))

    plots = PlotRecorder()
    metrics = Metrics(tmp_path, plots)
    train = {"train_loss": 1.25, "iteration": 2}
    validation = {"val_loss": 1.0, "iteration": 2}
    metrics.on_train_loss_report(train)
    metrics.on_val_loss_report(validation)

    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert rows == [
        {"event": "train", **train},
        {"event": "valid", **validation},
    ]
    assert plots.events == [("train", train), ("valid", validation)]

    with pytest.raises(ValueError, match="Non-finite loss"):
        metrics.on_train_loss_report({"train_loss": float("nan")})
    assert len((tmp_path / "metrics.jsonl").read_text().splitlines()) == 2
    assert len(plots.events) == 2


def source_game(game_id: int, seed: int, length: int = 24) -> dict[str, Any]:
    rng = Random(seed)
    selector = Random(seed + 9)
    board = new_board(rng)
    records, score = [], 0
    ids = {"up": 0, "right": 1, "down": 2, "left": 3}
    for index in range(length):
        direction = selector.choice(legal_moves(board))
        outcome = play(board, direction, rng)
        records.append({"board": [board[r][c] for c in range(4) for r in range(4)],
                        "action": ids[direction], "action_name": direction,
                        "move_number": index, "reward": outcome.score_delta})
        score += outcome.score_delta
        board = outcome.board
    return {"game_id": game_id, "num_moves": length, "moves": records, "score": score}


def write_games(path: Path, games: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(g) + "\n" for g in games))


def test_shared_prompt_is_identical_to_connector():
    board = [[0, 2, 4, 0], [0]*4, [0]*4, [0]*4]
    legal = legal_moves(board)
    assert SYSTEM_PROMPT == ROUTER_PROMPT
    assert board_prompt(board, legal) == router_board_prompt(board, legal)
    assert messages(board, legal)[1]["content"] == board_prompt(board, legal)


def test_source_orientation_and_transition_audit():
    game = source_game(1, 37)
    records = validate_game(game)
    assert len(records) == 24
    original = source_board(game["moves"][0]["board"])
    wrong = deepcopy(game)
    wrong["moves"][0]["board"] = [v for row in original for v in row]
    with pytest.raises(ValueError, match="orientation|next board"):
        validate_game(wrong)


@pytest.mark.parametrize("cell", [True, -2, 3, 2.0])
def test_source_cells_are_strict(cell):
    with pytest.raises(ValueError):
        source_board([cell] + [0]*15)


def test_corrupt_reward_and_action_are_rejected():
    game = source_game(1, 37)
    game["moves"][1]["reward"] += 4
    with pytest.raises(ValueError, match="reward"):
        validate_game(game)
    game = source_game(1, 37)
    game["moves"][0]["action_name"] = "incorrect"
    with pytest.raises(ValueError, match="action name"):
        validate_game(game)


def test_symmetry_key_preserves_board_equivalence():
    board = [[2,4,0,0],[8,16,0,0],[0]*4,[0]*4]
    rotated = [list(row) for row in zip(*board[::-1])]
    reflected = [row[::-1] for row in board]
    assert canonical_key(board) == canonical_key(rotated) == canonical_key(reflected)


def test_prepare_is_deterministic_and_isolates_games_and_symmetries(tmp_path):
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    write_games(train, [source_game(i, i+37) for i in range(1,5)])
    write_games(val, [source_game(9, 91), source_game(10, 102)])
    targets: dict[DatasetSplit, int] = {"train": 8, "valid": 4, "test": 4}
    first = prepare(
        train, val, tmp_path / "a", targets=targets, per_game=18,
        development_ids={2}, min_train_games=1,
    )
    second = prepare(
        train, val, tmp_path / "b", targets=targets, per_game=18,
        development_ids={2}, min_train_games=1,
    )
    assert first["outputs"] == second["outputs"]
    game_sets, board_sets = [], []
    for split in ("train", "valid", "test"):
        records = [json.loads(line) for line in (tmp_path / "a" / f"{split}.records.jsonl").read_text().splitlines()]
        game_sets.append({r["game_id"] for r in records})
        board_sets.append({canonical_key(r["board"]) for r in records})
    for sets in (game_sets, board_sets):
        assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])


def test_cross_source_game_id_is_rejected(tmp_path):
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    write_games(train, [source_game(1,37)])
    write_games(val, [source_game(1,37)])
    with pytest.raises(ValueError, match="game ID"):
        prepare(train, val, tmp_path / "out", targets={"train":1,"valid":1,"test":1}, min_train_games=1)


def test_random_game_reproducibility_and_no_engine_rng_consumption():
    a = evaluate_game(RandomPolicy(123), 999, 200)
    b = evaluate_game(RandomPolicy(123), 999, 200)
    for key in ("seed", "score", "max_tile", "moves", "status"):
        assert a[key] == b[key]
    rng = Random(12)
    board = new_board(rng)
    state = rng.getstate()
    GreedyPolicy().choose(board, legal_moves(board))
    assert rng.getstate() == state


def test_illegal_policy_failure_is_visible():
    class Illegal:
        def choose(self, board: Board, legal: list[Direction]) -> Direction:
            return cast(Direction, "invalid")
    result = evaluate_game(Illegal(), 999)
    assert result["status"] == "failed"
    assert result["moves"] == 0
    assert result["error"] is not None
    assert "Illegal" in result["error"]


def test_paired_comparison_requires_matching_complete_games():
    base: dict[str, Any] = {
        "inference_policy": "same",
        "seed_file_sha256": "same",
        "max_moves": 10000,
        "games": [
            {"seed": 1, "score": 100, "status": "game_over"},
            {"seed": 2, "score": 200, "status": "game_over"},
        ],
    }
    candidate = deepcopy(base)
    candidate["games"][0]["score"] = 120
    candidate["games"][1]["score"] = 260
    result = compare(base, candidate, resamples=100)
    assert result["mean_score_difference"] == 40
    assert result["bootstrap_95_percent_interval"][0] >= 20
    candidate["evaluation_dtype"] = "float32"
    with pytest.raises(ValueError, match="evaluation_dtype"):
        compare(base, candidate)
    del candidate["evaluation_dtype"]
    candidate["games"][1]["status"] = "capped"
    with pytest.raises(ValueError, match="censored"):
        compare(base, candidate)


@pytest.mark.parametrize("raw", ['{"direction":"left","direction":"left"}',
                                '{"direction":"left","reason":"merge"}',
                                '```json\n{"direction":"left"}\n```',
                                '{"direction":"up"}', '{"direction":true}'])
def test_raw_generation_rejects_invalid_or_illegal_responses(raw):
    assert parse_action(raw, ["left"]) is None


def test_raw_generation_accepts_exact_json_with_whitespace():
    assert parse_action(' {"direction":"left"}\n', ["left"]) == "left"


def test_board_progress_preserves_limits_and_raw_metric_denominators(tmp_path, caplog):
    caplog.set_level("INFO", logger="experiments.evaluation.run")
    records = [{"game_id": 1, "move_number": i, "board": [[2, 0, 0, 0], [0]*4, [0]*4, [0]*4],
                "legal_moves": ["right", "down"], "direction": direction}
               for i, direction in enumerate(["right", "down", "right", "down"])]
    path = tmp_path / "boards.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records))

    class Policy:
        choices = 0
        generations = 0

        def choose(self, board, legal):
            self.choices += 1
            return "right"

        def generate_action(self, board, legal):
            outputs = ['{"direction":"right"}', "invalid JSON", '{"direction":"down"}']
            raw = outputs[self.generations]
            self.generations += 1
            return raw

    policy = Policy()
    agreement = evaluate_boards(policy, path, 3, raw_generation=True, progress=False)
    assert policy.choices == policy.generations == agreement["rows"] == 3
    assert agreement["accuracy"] == 2 / 3
    assert agreement["raw_valid_rate"] == 2 / 3
    assert agreement["raw_action_accuracy"] == 1 / 3
    assert agreement["decisions"][1]["raw_action"] is None
    messages = "\n".join(record.getMessage() for record in caplog.records)
    assert "candidate scoring + greedy raw generation" in messages
    assert "Boards 1/3" in messages and "Boards 3/3" in messages
    assert "4/3" not in messages


def test_board_only_cli_announces_phases_and_saves_report(tmp_path, monkeypatch, caplog):
    caplog.set_level("INFO", logger="experiments.evaluation.run")
    import sys
    path = tmp_path / "boards.jsonl"
    path.write_text(json.dumps({"game_id": 1, "move_number": 0,
                               "board": [[2, 0, 0, 0], [0]*4, [0]*4, [0]*4],
                               "legal_moves": ["right", "down"], "direction": "right"}) + "\n")
    output = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["evaluation.run", "--policy", "greedy", "--limit", "0",
                                     "--boards", str(path), "--board-limit", "2000",
                                     "--output", str(output)])
    evaluation_main()
    report = json.loads(output.read_text())
    assert report["games"] == [] and report["summary"] is None
    assert report["board_agreement"]["rows"] == 1
    assert report["board_agreement"]["accuracy"] == 1
    logs = "\n".join(record.getMessage() for record in caplog.records)
    assert logs.index("Gameplay finished") < logs.index("Board evaluation:") < logs.index("Saving evaluation report")
    assert "Boards 1/1" in logs
    assert "Evaluation complete" in logs
