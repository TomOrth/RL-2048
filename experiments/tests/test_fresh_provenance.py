"""Protect evaluation seeds when consuming fresh OpenEnv training records."""

import json

import pytest

from experiments.common import ROOT, file_hash
from experiments.grpo.collect import collect
from experiments.grpo.config import validate_reward_inputs
from experiments.grpo.prepare import prepare_reward_data, read_records, verify_manifest_role
from experiments.grpo.rewards import RewardConfig, RewardEvaluator
from experiments.openenv.game import Game2048
from app.engine import slide


def test_fresh_records_keep_seed_provenance_and_reject_reserved_seed(tmp_path):
    output = tmp_path / "fresh"
    manifest = collect(
        output, games=1, boards_per_game=3, max_moves=6, policy_name="greedy",
        environment_factory=lambda cap: Game2048(max_moves=cap),
    )
    records = output / "train.records.jsonl"
    manifest_path = output / "manifest.json"
    assert verify_manifest_role(records, manifest_path, "train")["split"] == "train"
    protected = json.loads((ROOT / "experiments/configs/seeds-final.json").read_text())["seeds"][0]
    manifest["seeds"] = [protected]
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="reserved development/final"):
        verify_manifest_role(records, manifest_path, "train")


def test_fresh_record_seed_must_belong_to_its_collection(tmp_path):
    output = tmp_path / "fresh"
    manifest = collect(
        output, games=1, boards_per_game=3, max_moves=6, policy_name="random",
        environment_factory=lambda cap: Game2048(max_moves=cap),
    )
    records = output / "train.records.jsonl"
    rows = [json.loads(line) for line in records.read_text().splitlines()]
    rows[0]["game_seed"] = -1
    records.write_text("".join(json.dumps(row) + "\n" for row in rows))
    manifest["outputs"]["train"]["records_sha256"] = file_hash(records)
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="matching training game seed"):
        verify_manifest_role(records, manifest_path, "train")


def test_fresh_collection_preparation_and_trainer_source_gate(tmp_path, monkeypatch):
    from experiments.grpo.collect import GreedyPolicy

    collected = tmp_path / "collected"
    collect(
        collected, games=1, boards_per_game=3, max_moves=6, policy_name="greedy",
        environment_factory=lambda cap: Game2048(max_moves=cap),
    )
    evaluator = RewardEvaluator(GreedyPolicy(), RewardConfig(rollouts=2))

    def synthetic_return(board, direction, seed, *, rollout_index=1):
        # Deterministic evaluator seam: this test checks provenance, not gameplay.
        return float(slide(board, direction)[1] + {"up": 100, "down": 200, "left": 300, "right": 400}[direction])

    monkeypatch.setattr(evaluator, "_rollout", synthetic_return)
    prepared = tmp_path / "prepared"
    prepare_reward_data(
        read_records(collected / "train.records.jsonl"), evaluator, prepared,
        train_source=collected / "train.records.jsonl", train_manifest=collected / "manifest.json",
        calibration_size=3, min_reliable_gaps=1,
    )
    rows, manifest = validate_reward_inputs(prepared, expected_source_type="openenv_fresh_games")
    assert len(rows) == 3
    assert manifest["sources"][0]["collection_provenance"]["collection"]["policy"] == "greedy"
    manifest["sources"][0]["source_type"] = "sft_expert_decisions"
    (prepared / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Expected openenv_fresh_games"):
        validate_reward_inputs(prepared, expected_source_type="openenv_fresh_games")
