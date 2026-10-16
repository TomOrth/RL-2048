"""Check that GRPO adapters use the shared offline gameplay evaluator."""

from pathlib import Path
import json

import pytest

from experiments.common import ROOT
from experiments.evaluation.policies import make_policy
from experiments.evaluation.run import evaluate_game
from experiments.grpo.config import validate_reward_inputs
from experiments.grpo.prepare import prepare_reward_data
from experiments.grpo.rewards import RewardConfig, RewardEvaluator
from experiments.grpo.train import make_reward_functions
from app.engine import legal_moves


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_hf_factory_uses_fused_sft_and_grpo_adapter(monkeypatch, device):
    from experiments.grpo import policy

    calls = []

    class FakeHFPolicy:
        def __init__(self, model_path, adapter_path=None, device="cuda"):
            calls.append((model_path, adapter_path, device))

        def choose(self, board, legal, seed=0):
            return legal[0]

    monkeypatch.setattr(policy, "HFContinuationPolicy", FakeHFPolicy)
    adapter = Path("runs/grpo-corner/adapter")
    selected = make_policy("hf", 2048, None, adapter, device)
    assert calls == [(ROOT / "artifacts/models/qwen3-1.7b-sft-2048", adapter, device)]
    result = evaluate_game(selected, seed=42, max_moves=3)
    assert result["moves"] == 3
    assert result["status"] == "capped"
    assert result["error"] is None


def test_prepared_table_trains_both_conditions_and_detects_tampering(tmp_path):
    class FixedPolicy:
        def choose(self, board, legal, seed):
            return legal[0]

    board = [[0, 2, 2, 0], [0] * 4, [0] * 4, [0] * 4]
    record = {"game_id": 1, "move_number": 0, "board": board,
              "direction": "left", "legal_moves": legal_moves(board), "stage": 0}
    evaluator = RewardEvaluator(
        FixedPolicy(), RewardConfig(rollouts=2, horizon=1),
        continuation_id="synthetic-integration", value_estimator=lambda _: 0.0,
    )
    output = tmp_path / "prepared"
    prepare_reward_data([record], evaluator, output,
                        calibration_size=1, min_reliable_gaps=1)
    prompts, manifest = validate_reward_inputs(output)
    assert manifest["config"]["corner_weight"] == 0.10
    tables = {row["board_hash"]: row for row in map(
        json.loads, (output / "reward_table.jsonl").read_text().splitlines())}
    digest = prompts[0]["board_hash"]
    candidate, _ = make_reward_functions(tables, -1.0, "candidate_reward")
    control, _ = make_reward_functions(tables, -1.0, "score_only_reward")
    completion = ['{"direction":"left"}']
    assert candidate(completion, [digest])[0] - control(completion, [digest])[0] == pytest.approx(0.10)
    with (output / "calibration.jsonl").open("a") as stream:
        stream.write("{}\n")
    with pytest.raises(ValueError, match="calibration.jsonl hash"):
        validate_reward_inputs(output)
