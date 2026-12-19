"""Exercise round lineage and recovery with real game/reward code and no model."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from experiments.common import ROOT
from experiments.evaluation.run import evaluate_games
from experiments.grpo import iterate, round_evaluation
from experiments.grpo.collect import collect
from experiments.grpo.prepare import prepare_reward_data, read_records
from experiments.grpo.rewards import RewardConfig, RewardEvaluator
from experiments.grpo.runtime import BudgetExceeded, RunLock, atomic_json, begin_rollout
from experiments.openenv.game import Game2048
from app.engine import legal_moves, slide


class SyntheticPolicy:
    """Provide deterministic choices and full identity without tensor dependencies."""

    def __init__(self, adapter: str = "synthetic") -> None:
        self.adapter = adapter

    def choose(self, board: Any, legal: Any, seed: int = 0) -> Any:
        return max(legal, key=lambda action: slide(board, action)[1])

    def choose_batch(self, boards: Any, legal: Any) -> Any:
        return [self.choose(board, moves) for board, moves in zip(boards, legal, strict=True)]

    def scores(self, board: Any, legal: Any) -> dict[str, float]:
        return {action: float(slide(board, action)[1]) / 16 for action in legal}

    def scores_batch(self, boards: Any, legal: Any) -> Any:
        return [self.scores(board, moves) for board, moves in zip(boards, legal, strict=True)]

    def metadata(self) -> dict[str, Any]:
        return {"model_revision": "synthetic-v1", "adapter_path": self.adapter,
                "device": "cpu", "dtype": "float32", "candidate_decoder": "greedy-immediate-test"}


def _adapter(path: Path, marker: str) -> None:
    path.mkdir(parents=True, exist_ok=True)
    atomic_json(path / "adapter_config.json", {"marker": marker})
    (path / "adapter_model.safetensors").write_text(marker)


@pytest.fixture
def small_config(tmp_path, monkeypatch):
    initial = tmp_path / "initial-adapter"
    _adapter(initial, "original-trained-adapter")
    source = tmp_path / "scale-source.json"
    atomic_json(source, {"score_scale": {"scale": 1164.0}})
    path = tmp_path / "config.json"
    atomic_json(path, {"output_dir": str(tmp_path / "run"), "incoming_adapter_path": str(initial),
                       "scale_source": str(source), "rounds": 2, "games": 2, "boards_per_game": 4,
                       "train_boards": 2, "rollouts": 2, "batch_size": 2, "evaluation_games": 2,
                       "max_rollout_attempts": 64})
    config = iterate.load_iteration_config(path)

    def identity(settings):
        return {"config": {k: v for k, v in settings.items() if k not in ("max_wall_hours", "max_rollout_attempts")},
                "incoming": iterate.directory_hashes(Path(settings["incoming_adapter_path"]))}

    monkeypatch.setattr(iterate, "run_identity", identity)
    monkeypatch.setattr(round_evaluation, "_work_identity", lambda settings: {
        "config": settings, "incoming": iterate.directory_hashes(Path(settings["incoming_adapter_path"])),
        "outgoing": iterate.directory_hashes(Path(settings["adapter_path"]))})
    return config


class PhaseExecutor:
    """Run real lightweight stages while substituting only model training/loading."""

    def __init__(self, monkeypatch):
        self.monkeypatch = monkeypatch
        self.calls = []
        self.training_inputs = []
        self.stop_evaluation_once = False

    def __call__(self, command, log_path, environment):
        module = command[2]
        self.calls.append(module)
        values = command[3:]

        def value(flag):
            return values[values.index(flag) + 1]

        with self.monkeypatch.context() as context:
            for key, item in environment.items():
                if key.startswith("GRPO_"):
                    context.setenv(key, item)
            if module.endswith(".collect"):
                collect(Path(value("--output")), games=int(value("--games")), boards_per_game=int(value("--boards-per-game")),
                        max_moves=int(value("--max-moves")), seed=int(value("--seed")), policy_name="hf",
                        adapter_path=Path(value("--adapter-path")), model_path=Path(value("--model-path")),
                        device=value("--device"), dtype=value("--dtype"), batch_size=int(value("--batch-size")),
                        exploration_game_fraction=float(value("--exploration-game-fraction")),
                        exploration_epsilon=float(value("--exploration-epsilon")), resume="--resume" in values,
                        excluded_board_hashes=set(json.loads(Path(value("--exclude-board-hashes")).read_text())),
                        environment_factory=lambda cap: Game2048(max_moves=cap),
                        policy_factory=lambda name, adapter: SyntheticPolicy(str(adapter)))
            elif module.endswith(".prepare"):
                metadata = json.loads(value("--continuation-kwargs"))
                policy = SyntheticPolicy(metadata["adapter_path"])
                evaluator = RewardEvaluator(policy, RewardConfig(rollouts=int(value("--rollouts")),
                    seed=int(value("--seed")), corner_weight=float(value("--corner-weight")),
                    emptiness_weight=float(value("--emptiness-weight"))),
                    continuation_id=value("--continuation-id"), cache_dir=Path(value("--cache-dir")), batch_size=2)
                prepare_reward_data(read_records(Path(value("--train-records"))), evaluator, Path(value("--output")),
                    train_source=Path(value("--train-records")), train_manifest=Path(value("--train-manifest")),
                    train_limit=int(value("--train-limit")), calibration_seed=int(value("--calibration-seed")),
                    fixed_scale=float(value("--fixed-scale")), scale_source=Path(value("--scale-source")),
                    exclude_board_hashes=set(json.loads(Path(value("--exclude-board-hashes")).read_text())), progress=False)
            elif module.endswith(".train"):
                settings = json.loads(Path(value("--config")).read_text())
                self.training_inputs.append(settings["incoming_adapter_path"])
                output = Path(settings["adapter_path"])
                _adapter(output / "adapter", f"updated-{len(self.training_inputs)}")
                prompts = [json.loads(line) for line in (Path(settings["reward_data"]) / "prompts.jsonl").read_text().splitlines()]
                groups = [{"board_hash": row["board_hash"], "reward_spread": 0.0, "valid_action_diversity": 1,
                           "samples": [{"valid": True, "gameplay_reward": 1.0, "protocol_penalty": 0.0}]} for row in prompts]
                (output / "completions.jsonl").write_text("".join(json.dumps(group) + "\n" for group in groups))
                (output / "behavior_logprobs.jsonl").write_text("{}\n")
                atomic_json(output / "run.json", {"status": "completed", "config": settings,
                    "adapter_update": {"nonzero": True}, "adapter_save_verification": {"exact_tensor_match": True}})
            elif module.endswith(".round_evaluation"):
                settings = json.loads(Path(value("--config")).read_text())
                if self.stop_evaluation_once:
                    self.stop_evaluation_once = False
                    actual = evaluate_games

                    def interrupt_after_completion(policy, seeds, max_moves, **kwargs):
                        callback = kwargs["on_result"]

                        def completed(result):
                            callback(result)
                            context.setenv("GRPO_DEADLINE_UNIX", "0")

                        kwargs["on_result"] = completed
                        return actual(policy, seeds, max_moves, **kwargs)

                    context.setattr(round_evaluation, "evaluate_games", interrupt_after_completion)
                round_evaluation.evaluate_round(settings, policy_factory=lambda cfg, adapter: SyntheticPolicy(adapter))
            else:
                raise AssertionError(module)


def test_two_rounds_preserve_lineage_and_revalidate_completed_run(small_config, monkeypatch):
    executor = PhaseExecutor(monkeypatch)
    result = iterate.run_iterations(small_config, executor=executor)
    assert result["status"] == "completed"
    assert result["unique_training_boards"] == 4
    assert result["cumulative_optimizer_updates"] == 8
    assert executor.training_inputs == [small_config["incoming_adapter_path"],
                                      str(Path(small_config["output_dir"]) / "round-001/training/adapter")]
    assert len(executor.calls) == 8
    iterate.run_iterations(small_config, resume=True, executor=executor)
    assert len(executor.calls) == 8
    state_path = Path(small_config["output_dir"]) / "iteration.json"
    interrupted = json.loads(state_path.read_text())
    elapsed = interrupted["elapsed_seconds"]
    interrupted["rounds"][0]["phases"]["collect"]["started_at_unix"] = time.time() - 30
    atomic_json(state_path, interrupted)
    recovered = iterate.run_iterations(small_config, resume=True, executor=executor)
    assert recovered["elapsed_seconds"] >= elapsed + 30
    assert len(executor.calls) == 8
    final = Path(result["final_adapter_path"]) / "adapter_model.safetensors"
    final.write_text("tampered")
    with pytest.raises(ValueError, match="artifacts changed"):
        iterate.run_iterations(small_config, resume=True, executor=executor)


def test_rollout_cap_resumes_without_recollecting_or_replaying_cached_returns(small_config, monkeypatch):
    executor = PhaseExecutor(monkeypatch)
    small_config["max_rollout_attempts"] = 2
    paused = iterate.run_iterations(small_config, executor=executor)
    assert paused["status"] == "budget_stopped"
    root = Path(small_config["output_dir"])
    assert not (root / "round-001/rewards").exists()
    ledger = json.loads((root / "rollout-budget.json").read_text())
    assert ledger["started_rollouts"] == 2
    small_config["max_rollout_attempts"] = 64
    result = iterate.run_iterations(small_config, resume=True, executor=executor)
    assert result["status"] == "completed"
    assert executor.calls.count("experiments.grpo.collect") == 2
    # One complete collection per round; the stopped preparation is the only repeated stage.
    assert executor.calls.count("experiments.grpo.prepare") == 3
    assert json.loads((root / "rollout-budget.json").read_text())["started_rollouts"] <= 32


def test_evaluation_budget_stop_retains_finished_games_and_skips_training_on_resume(small_config, monkeypatch):
    executor = PhaseExecutor(monkeypatch)
    executor.stop_evaluation_once = True
    result = iterate.run_iterations(small_config, executor=executor)
    assert result["status"] == "budget_stopped"
    game_dir = Path(small_config["output_dir"]) / "round-001/evaluation/games"
    assert len(list(game_dir.glob("*.json"))) == 1
    result = iterate.run_iterations(small_config, resume=True, executor=executor)
    assert result["status"] == "completed"
    assert executor.calls.count("experiments.grpo.train") == 2
    assert len(list(game_dir.glob("*.json"))) == 2


def test_candidate_diagnostic_keeps_authoritative_prompt_action_order(tmp_path):
    board = [[2, 2, 4, 8], [0] * 4, [0] * 4, [0] * 4]
    actions = {action: {"candidate_reward": 1.0} for action in sorted(legal_moves(board))}
    row = {"board": board, "board_hash": "board", "actions": actions}

    class AssertingPolicy:
        def scores(self, received_board, received_legal):
            assert received_legal == legal_moves(board)
            return {action: 0.0 for action in received_legal}

    result = round_evaluation._score_boards(AssertingPolicy(), [row], tmp_path, "identity", 1)
    assert result[0]["greedy_action"] == legal_moves(board)[0]


def test_run_lock_and_rollout_attempt_budget_are_persistent(tmp_path, monkeypatch):
    lock = tmp_path / "run.lock"
    with RunLock(lock):
        with pytest.raises(RuntimeError, match="Another process"):
            with RunLock(lock):
                pass
    ledger = tmp_path / "rollouts.json"
    monkeypatch.setenv("GRPO_ROLLOUT_LEDGER", str(ledger))
    monkeypatch.setenv("GRPO_MAX_ROLLOUTS", "1")
    monkeypatch.delenv("GRPO_DEADLINE_UNIX", raising=False)
    begin_rollout()
    with pytest.raises(BudgetExceeded, match="Rollout-attempt"):
        begin_rollout()
    assert json.loads(ledger.read_text())["started_rollouts"] == 1


def test_default_cloud_config_preflight_has_no_model_import_or_launch():
    config = iterate.load_iteration_config(ROOT / "experiments/configs/grpo-iterative-unsloth.json")
    assert (config["games"], config["train_boards"], config["rounds"]) == (64, 64, 2)
    assert (config["score_weight"], config["corner_weight"], config["emptiness_weight"]) == (1.0, 0.5, 0.8)
    assert config["backend"] == "unsloth" and config["dtype"] == "bfloat16"


def test_smoke_package_reweights_existing_targets_without_mutation(small_config, monkeypatch, tmp_path):
    from experiments.grpo.smoke import reweight_smoke_package
    from experiments.common import file_hash

    executor = PhaseExecutor(monkeypatch)
    iterate.run_iterations(small_config, executor=executor)
    source = Path(small_config["output_dir"]) / "round-001/rewards"
    before = file_hash(source / "manifest.json")
    changed = {**small_config, "score_weight": 2.0, "corner_weight": 0.25, "emptiness_weight": 0.4}
    manifest = reweight_smoke_package(source, tmp_path / "smoke", changed)
    rows = [json.loads(line) for line in (tmp_path / "smoke/reward_table.jsonl").read_text().splitlines()]
    for row in rows:
        for action in row["actions"].values():
            assert action["candidate_reward"] == pytest.approx(2 * action["q_mean"] / 1164 + 0.25 * action["corner"] + 0.4 * action["emptiness"])
    assert manifest["smoke_only"]["original_manifest_sha256"] == before
    assert file_hash(source / "manifest.json") == before
