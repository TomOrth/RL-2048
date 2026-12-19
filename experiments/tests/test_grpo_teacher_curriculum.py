"""Check that CPU teacher starts preserve real engine transitions and provenance."""

from random import Random

from experiments.common import stable_seed
from experiments.grpo.teacher_curriculum import _slide, choose_action, collect_game, interleave_records
from experiments.openenv.game import Game2048
from app.engine import slide


def test_cached_teacher_slides_match_canonical_engine():
    rng = Random(16384)
    for _ in range(100):
        board = [[rng.choice([0, 2, 4, 8, 16, 512, 1024]) for _ in range(4)] for _ in range(4)]
        flat = tuple(value for row in board for value in row)
        for direction in ("up", "down", "left", "right"):
            expected, score, _ = slide(board, direction)
            actual, actual_score = _slide(flat, direction)
            assert actual == tuple(value for row in expected for value in row)
            assert actual_score == score


def test_teacher_is_deterministic_and_does_not_use_or_advance_game_rng():
    game = Game2048()
    obs = game.reset(seed=16384)
    original = game.snapshot()
    action = choose_action(obs["board"], obs["legal_moves"], depth=1)
    assert action in obs["legal_moves"]
    assert action == choose_action(obs["board"], obs["legal_moves"], depth=1)
    assert original == game.snapshot()


def test_teacher_record_replays_to_claimed_board_and_merge_boundary():
    seed = stable_seed(16384, "teacher-curriculum-v1", 0, 0) % (2**31 - 1)
    records, _ = collect_game(seed, depth=2)
    assert {r["phase"] for r in records} >= {"512-established", "before-1024", "1024-established"}
    for record in records:
        game = Game2048()
        obs = game.reset(seed=record["seed"])
        for action in record["actions"]:
            obs = game.step(action)
        assert obs["board"] == record["board"]
        assert obs["score"] == record["score"]
        assert len(record["actions"]) == record["moves"]
        assert obs["legal_moves"]
        if record["phase"] == "before-1024":
            assert obs["max_tile"] == 512
            assert any(max(value for row in slide(obs["board"], action)[0] for value in row) >= 1024
                       for action in obs["legal_moves"])


def test_teacher_order_interleaves_stages_and_distinct_source_games():
    phases = ("512-established", "before-1024", "1024-established", "before-2048", "2048-established")
    records = [{"seed": seed, "phase": phase} for seed in range(16) for phase in phases]
    ordered = interleave_records(records)
    assert len(ordered) == len(records)
    assert {r["phase"] for r in ordered[:8]} == set(phases)
    assert len({r["seed"] for r in ordered[:8]}) == 8
