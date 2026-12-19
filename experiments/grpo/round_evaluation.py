"""Persist round gameplay and canonical-action diagnostics without extra Q rollouts."""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Callable

from experiments.common import ROOT, configure_logging, file_hash
from experiments.evaluation.run import evaluate_games, summarize
from experiments.grpo.config import hash_weights, validate_model_artifact, validate_reward_inputs
from experiments.grpo.iterate import digest, directory_hashes
from experiments.grpo.runtime import BudgetExceeded, RunLock, atomic_json, check_work_budget
from app.engine import legal_moves


class _EvaluationBudgetStop(BaseException):
    """Escape gameplay's ordinary policy-error handlers without caching failures."""


class _BudgetPolicy:
    """Check at inference boundaries after prior games have been persisted."""

    def __init__(self, policy: Any) -> None:
        self.policy = policy

    @staticmethod
    def _check() -> None:
        try:
            check_work_budget()
        except BudgetExceeded as error:
            raise _EvaluationBudgetStop(str(error)) from error

    def choose(self, board: Any, legal: Any) -> Any:
        """Choose one action while preserving budget cancellation semantics."""
        self._check()
        return self.policy.choose(board, legal)

    def choose_batch(self, boards: Any, legal: Any) -> Any:
        """Choose a batch, escaping ordinary policy-failure exception handling."""
        self._check()
        if callable(getattr(self.policy, "choose_batch", None)):
            return self.policy.choose_batch(boards, legal)
        return [self.choose(board, moves) for board, moves in zip(boards, legal, strict=True)]


def _work_identity(config: dict[str, Any]) -> dict[str, Any]:
    """Bind all persisted decisions to the checkpoint, engine, prompts and scorer."""
    model = validate_model_artifact(Path(config["model_path"]))
    return {"config": config, "weights_sha256": hash_weights(Path(config["model_path"]), model),
            "model_metadata": model,
            "incoming_adapter_sha256": directory_hashes(Path(config["incoming_adapter_path"])),
            "adapter_sha256": directory_hashes(Path(config["adapter_path"])),
            "reward_manifest_sha256": file_hash(Path(config["reward_data"]) / "manifest.json"),
            "source_sha256": {str(p.relative_to(ROOT)): file_hash(p) for p in (
                Path(__file__), ROOT / "experiments/evaluation/run.py", ROOT / "experiments/grpo/policy.py",
                ROOT / "backend/app/engine.py", ROOT / "backend/app/prompts.py")}}


def _read_result(path: Path, identity: str) -> Any:
    """Read a content-checked result, rejecting incompatible or corrupted caches."""
    saved = json.loads(path.read_text())
    if saved.get("identity") != identity or saved.get("result_sha256") != digest(saved.get("result")):
        raise ValueError(f"Round evaluation cache changed: {path}")
    return saved["result"]


def _save_result(path: Path, identity: str, result: Any) -> None:
    """Persist one finished board or game before further inference."""
    atomic_json(path, {"identity": identity, "result_sha256": digest(result), "result": result})


def _default_policy(config: dict[str, Any], adapter_path: str) -> Any:
    """Load the same CUDA/BF16 or MPS/FP32 candidate scorer as collection/Q."""
    from experiments.grpo.policy import HFContinuationPolicy

    return HFContinuationPolicy(model_path=config["model_path"], adapter_path=adapter_path,
                                device=config["device"], dtype=config["dtype"],
                                max_candidate_batch_size=max(4, config["batch_size"] * 4))


def _candidate_record(row: dict[str, Any], scores: dict[str, float]) -> dict[str, Any]:
    """Describe legal-candidate scores without calling them raw-generation probabilities."""
    actions = row["actions"]
    if set(scores) != set(actions) or not all(math.isfinite(value) for value in scores.values()):
        raise ValueError("Candidate scoring returned missing, extra or nonfinite values")
    largest = max(scores.values())
    weights = {action: math.exp(value - largest) for action, value in scores.items()}
    total = sum(weights.values())
    probabilities = {action: value / total for action, value in weights.items()}
    chosen = max(legal_moves(row["board"]), key=lambda action: scores[action])
    best = max(float(a["candidate_reward"]) for a in actions.values())
    return {"board_hash": row["board_hash"], "sequence_logprobs": scores,
            "canonical_legal_probabilities": probabilities, "greedy_action": chosen,
            "canonical_expected_reward": sum(probabilities[a] * actions[a]["candidate_reward"] for a in actions),
            "greedy_reward_regret": best - actions[chosen]["candidate_reward"],
            "probability_note": "Normalized over canonical legal JSON+EOS candidates; distinct from unconstrained text generation"}


def _score_boards(policy: Any, rows: list[dict[str, Any]], output: Path, identity: str, batch_size: int) -> list[dict[str, Any]]:
    """Score missing boards in batches and retain every completed board result."""
    results = {}
    missing = []
    for row in rows:
        path = output / f"{row['board_hash']}.json"
        if path.exists():
            result = _read_result(path, identity)
            if result["board_hash"] != row["board_hash"]:
                raise ValueError("Cached score is attached to a different board")
            results[row["board_hash"]] = result
        else:
            missing.append(row)
    for start in range(0, len(missing), batch_size):
        check_work_budget()
        group = missing[start:start + batch_size]
        boards = [row["board"] for row in group]
        legal = [legal_moves(row["board"]) for row in group]
        if callable(getattr(policy, "scores_batch", None)):
            scores = policy.scores_batch(boards, legal)
        else:
            scores = [policy.scores(board, moves) for board, moves in zip(boards, legal, strict=True)]
        if len(scores) != len(group):
            raise ValueError("Candidate scorer returned the wrong batch size")
        for row, values in zip(group, scores, strict=True):
            result = _candidate_record(row, values)
            _save_result(output / f"{row['board_hash']}.json", identity, result)
            results[row["board_hash"]] = result
    return [results[row["board_hash"]] for row in rows]


def evaluate_round(config: dict[str, Any], *, policy_factory: Callable[[dict[str, Any], str], Any] = _default_policy) -> dict[str, Any]:
    """Resume canonical-action diagnostics and the small per-round gameplay report."""
    if not config["seeds"] or len(set(config["seeds"])) != len(config["seeds"]):
        raise ValueError("Require unique nonempty round evaluation seeds")
    if type(config["batch_size"]) is not int or config["batch_size"] < 1:
        raise ValueError("Evaluation batch size must be positive")
    output = Path(config["output_dir"])
    identity = _work_identity(config)
    identity_hash = digest(identity)
    output.mkdir(parents=True, exist_ok=True)
    with RunLock(output / ".evaluation.lock"):
        identity_path = output / "identity.json"
        if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
            raise ValueError("Round evaluation identity changed")
        atomic_json(identity_path, identity)
        validate_reward_inputs(Path(config["reward_data"]), expected_source_type="openenv_fresh_games")
        rows = [json.loads(line) for line in (Path(config["reward_data"]) / "reward_table.jsonl").read_text().splitlines()]
        games: dict[int, Any] = {}
        for seed in config["seeds"]:
            path = output / "games" / f"{seed}.json"
            if path.exists():
                result = _read_result(path, identity_hash)
                if result.get("seed") != seed:
                    raise ValueError("Cached game has a different seed")
                games[seed] = result
        diagnostics: dict[str, list[dict[str, Any]]] = {}
        for label, adapter in (("incoming", config["incoming_adapter_path"]), ("trained", config["adapter_path"])):
            score_dir = output / f"scores-{label}"
            all_scored = all((score_dir / f"{row['board_hash']}.json").exists() for row in rows)
            pending = [seed for seed in config["seeds"] if seed not in games] if label == "trained" else []
            policy = None
            if not all_scored or pending:
                check_work_budget()
                policy = policy_factory(config, adapter)
            try:
                diagnostics[label] = _score_boards(policy, rows, score_dir, identity_hash, config["batch_size"])
                if pending:
                    def completed(result: Any) -> None:
                        _save_result(output / "games" / f"{result['seed']}.json", identity_hash, result)
                        games[result["seed"]] = result

                    # Cancellation escapes ordinary policy-error handlers, and
                    # occurs before inference, never between terminal play and
                    # the scheduler's on_result callback.
                    assert policy is not None
                    try:
                        evaluate_games(_BudgetPolicy(policy), pending, config["max_moves"], batch_size=config["batch_size"], on_result=completed)
                    except _EvaluationBudgetStop as error:
                        raise BudgetExceeded(str(error)) from error
            finally:
                del policy
                gc.collect()
                torch = sys.modules.get("torch")
                if torch is not None:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    elif hasattr(torch, "mps") and torch.backends.mps.is_available():
                        torch.mps.empty_cache()
        ordered_games = [games[seed] for seed in config["seeds"]]
        before, after = diagnostics["incoming"], diagnostics["trained"]
        report = {"status": "completed", "config_sha256": digest(config), "identity_sha256": identity_hash,
                  "games": ordered_games, "summary": summarize(ordered_games), "candidate_diagnostics": diagnostics,
                  "candidate_changes": {
                      "boards": len(rows),
                      "greedy_action_changes": sum(a["greedy_action"] != b["greedy_action"] for a, b in zip(before, after, strict=True)),
                      "mean_canonical_expected_reward_before": statistics.mean(r["canonical_expected_reward"] for r in before),
                      "mean_canonical_expected_reward_after": statistics.mean(r["canonical_expected_reward"] for r in after),
                      "mean_greedy_regret_before": statistics.mean(r["greedy_reward_regret"] for r in before),
                      "mean_greedy_regret_after": statistics.mean(r["greedy_reward_regret"] for r in after)},
                  "interpretation": "Training-board target diagnostics and a small development-game progress sample; no claim of statistical superiority or reward-component causality"}
        atomic_json(output / "report.json", report)
        return report


def main() -> None:
    """Execute one resumable evaluation worker using the runner's saved config."""
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = evaluate_round(json.loads(args.config.read_text()))
    except BudgetExceeded as error:
        print(json.dumps({"status": "budget_stopped", "error": str(error)}))
        raise SystemExit(75) from error
    print(json.dumps({"status": report["status"], "summary": report["summary"]}, indent=2))


if __name__ == "__main__":
    main()
