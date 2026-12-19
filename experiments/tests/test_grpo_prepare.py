"""Tests for train-only GRPO prompts and frozen reward artifacts."""

from __future__ import annotations

import json
import time

import pytest

from app.engine import legal_moves
from experiments.grpo.config import validate_reward_inputs
from experiments.grpo.prepare import prepare_reward_data, verify_manifest_role
from experiments.grpo.runtime import BudgetExceeded
from experiments.grpo.rewards import RewardConfig, RewardEvaluator
from experiments.types import Board, Direction


class FixedPolicy:
    """Deterministic continuation used by the small synthetic preparation test."""

    def choose(self, board: Board, legal: list[Direction], seed: int) -> Direction:
        return legal[0]

    def metadata(self) -> dict:
        return {"policy": "fixed-first-legal-v1", "model_revision": "test-v1",
                "adapter_path": None, "device": "cpu", "dtype": "float32",
                "candidate_decoder": "first-legal-v1"}


def record(game_id: int, move_number: int = 0) -> dict:
    board = [[2, 2, 4, 8], [0] * 4, [0] * 4, [0] * 4]
    return {"game_id": game_id, "move_number": move_number, "board": board,
            "direction": "left", "legal_moves": legal_moves(board), "stage": 0}


def test_prepare_uses_train_for_prompts_and_records_frozen_shared_scale(tmp_path):
    train = [record(1), record(2, 1)]
    development = [record(99)]
    evaluator = RewardEvaluator(
        FixedPolicy(),
        RewardConfig(rollouts=3, horizon=1),
        continuation_id="synthetic-v1",
        value_estimator=lambda _: 0.0,
    )
    output = tmp_path / "rewards"
    manifest = prepare_reward_data(
        train, evaluator, output, development_records=development,
        calibration_size=1, train_limit=1, min_reliable_gaps=1,
    )
    prompts = [json.loads(line) for line in (output / "prompts.jsonl").read_text().splitlines()]
    table = [json.loads(line) for line in (output / "reward_table.jsonl").read_text().splitlines()]
    calibration = [json.loads(line) for line in (output / "calibration.jsonl").read_text().splitlines()]
    assert len(prompts) == 1
    assert prompts[0]["game_id"] in {1, 2}
    assert len(table) == 1
    assert table[0]["scale"] == manifest["score_scale"]["scale"]
    assert table[0]["actions"]["left"]["candidate_reward"] == table[0]["actions"]["left"]["score_only_reward"]
    assert calibration[0]["game_id"] in {1, 2, 99}
    assert manifest["continuation_id"] == "synthetic-v1"
    assert manifest["training_selection"]["source_rows"] == 2
    assert manifest["training_selection"]["selected_rows"] == 1
    assert manifest["training_selection"]["reduced"] is True
    assert "train_records_content_sha256" in manifest["source_hashes"]
    assert manifest["outputs"]["prompts.jsonl"]["sha256"]


def test_manifest_role_check_rejects_test_records_even_if_caller_labels_train(tmp_path):
    records = tmp_path / "test.records.jsonl"
    records.write_text("{}\n")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "outputs": {"test": {"records_sha256": __import__("hashlib").sha256(records.read_bytes()).hexdigest()}},
    }))
    with pytest.raises(ValueError, match="Refusing test records"):
        verify_manifest_role(records, manifest, "train")


def test_prepare_inherits_scale_without_calibration_and_records_diagnostics(tmp_path):
    train = [record(1), record(2, 1)]
    source = tmp_path / "prior-manifest.json"
    source.write_text(json.dumps({"score_scale": {"scale": 1164.0}}))
    evaluator = RewardEvaluator(
        FixedPolicy(),
        RewardConfig(rollouts=2, horizon=1, corner_weight=0.5, emptiness_weight=0.8),
        continuation_id="synthetic-v1",
        value_estimator=lambda _: 0.0,
    )
    output = tmp_path / "rewards-inherited"
    manifest = prepare_reward_data(
        train, evaluator, output, calibration_size=1, train_limit=1,
        fixed_scale=1164.0, scale_source=source,
    )
    rows = [json.loads(line) for line in (output / "reward_table.jsonl").read_text().splitlines()]
    calibration = (output / "calibration.jsonl").read_text()
    assert manifest["score_scale"]["mode"] == "inherited"
    assert manifest["score_scale"]["source_sha256"]
    assert manifest["calibration"]["inherited"] is True
    assert calibration == ""
    assert rows[0]["scale"] == 1164.0
    assert manifest["reward_diagnostics"]["board_count"] == 1
    assert manifest["config"]["score_weight"] == 1.0
    prompts, validated_manifest = validate_reward_inputs(output)
    assert len(prompts) == 1
    assert validated_manifest["score_scale"]["mode"] == "inherited"


def test_prepare_excludes_prior_board_hashes_without_repeating_records(tmp_path):
    first, second = record(1), record(2, 1)
    second["board"] = [[4, 4, 8, 16], [0] * 4, [0] * 4, [0] * 4]
    second["legal_moves"] = legal_moves(second["board"])
    second["direction"] = second["legal_moves"][0]
    train = [first, second]
    from experiments.grpo.rewards import board_hash

    duplicate = board_hash(train[0]["board"])
    evaluator = RewardEvaluator(
        FixedPolicy(), RewardConfig(rollouts=2, horizon=1),
        value_estimator=lambda _: 0.0,
    )
    prior = tmp_path / "prior.json"
    prior.write_text(json.dumps({"score_scale": {"scale": 1.0}}))
    manifest = prepare_reward_data(
        train, evaluator, tmp_path / "deduplicated", calibration_size=1,
        fixed_scale=1.0, scale_source=prior, exclude_board_hashes={duplicate},
    )
    assert manifest["training_selection"]["excluded_board_hashes"] == [duplicate]
    assert manifest["training_selection"]["excluded_source_rows"] == 1
    assert manifest["training_selection"]["selected_rows"] == 1




def test_budget_stop_keeps_partial_work_out_of_final_package(tmp_path, monkeypatch):
    training = [record(1)]
    prior = tmp_path / "prior.json"
    prior.write_text(json.dumps({"score_scale": {"scale": 1.0}}))
    cache = tmp_path / "cache"
    output = tmp_path / "must-not-publish"
    evaluator = RewardEvaluator(FixedPolicy(), RewardConfig(rollouts=2, max_moves=1000),
                                cache_dir=cache)
    monkeypatch.setenv("GRPO_DEADLINE_UNIX", str(time.time() - 1))
    with pytest.raises(BudgetExceeded):
        prepare_reward_data(training, evaluator, output, fixed_scale=1.0, scale_source=prior)
    assert not output.exists()
    assert evaluator.cached_rollout_count == 0
