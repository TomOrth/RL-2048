"""Check the target training stack with existing rewards and four optimizer steps."""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from experiments.common import ROOT, configure_logging, file_hash
from experiments.grpo.config import load_config, validate_reward_inputs
from experiments.grpo.iterate import load_iteration_config, preflight
from experiments.grpo.prepare import reward_diagnostics
from experiments.grpo.rewards import RewardConfig
from experiments.grpo.runtime import atomic_json


def reweight_smoke_package(source: Path, output: Path, config: dict[str, Any]) -> dict[str, Any]:
    """Copy two existing boards with explicit new weights, without estimating Q.

    This package only checks runtime integration. Its original continuation
    provenance is retained; it is never presented as fresh incoming-policy Q.
    """
    if output.exists():
        raise FileExistsError(f"Smoke package exists: {output}")
    prompts, original = validate_reward_inputs(source, expected_source_type="openenv_fresh_games")
    manifest = copy.deepcopy(original)
    chosen = prompts[:2]
    if not chosen:
        raise ValueError("Smoke source has no boards")
    selected = {row["board_hash"] for row in chosen}
    rows = [json.loads(line) for line in (source / "reward_table.jsonl").read_text().splitlines()]
    rows = [row for row in rows if row["board_hash"] in selected]
    if not all(row["scale"] == config["score_scale"] for row in rows):
        raise ValueError("Smoke must retain the original package's score scale")
    weights = RewardConfig(score_weight=config["score_weight"], corner_weight=config["corner_weight"],
                           emptiness_weight=config["emptiness_weight"], snake_weight=0,
                           rollouts=original["config"]["rollouts"])
    for row in rows:
        for action in row["actions"].values():
            raw = action["q_mean"] / row["scale"]
            action["unweighted_score_reward"] = raw
            action["score_reward"] = action["score_only_reward"] = weights.score_weight * raw
            reward = weights.score_weight * raw + weights.corner_weight * action["corner"] + weights.emptiness_weight * action["emptiness"]
            action["candidate_reward"] = action["reward"] = reward
    output.mkdir(parents=True)
    payloads = {"prompts.jsonl": chosen, "reward_table.jsonl": rows,
                "calibration.jsonl": [json.loads(line) for line in (source / "calibration.jsonl").read_text().splitlines()]}
    for name, values in payloads.items():
        (output / name).write_text("".join(json.dumps(value, sort_keys=True) + "\n" for value in values))
    manifest["config"].update(score_weight=weights.score_weight, corner_weight=weights.corner_weight,
                              emptiness_weight=weights.emptiness_weight, snake_weight=0.0)
    manifest["reward_condition"] = "score+corner+emptiness"
    manifest["smoke_only"] = {"original_manifest_sha256": file_hash(source / "manifest.json"),
                              "original_package": str(source), "claim": "Runtime check only; existing continuation estimates reused"}
    manifest["training_selection"] = {"source_rows": len(prompts), "selected_rows": len(chosen), "smoke_subset": True}
    manifest["outputs"] = {name: {"rows": len(values), "sha256": file_hash(output / name)} for name, values in payloads.items()}
    manifest["reward_diagnostics"] = reward_diagnostics(rows, config["score_scale"], weights)
    atomic_json(output / "manifest.json", manifest)
    validate_reward_inputs(output, expected_source_type="openenv_fresh_games")
    return manifest


def main() -> None:
    """Run a bounded GPU/MPS integration check before an expensive round launch."""
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "experiments/configs/grpo-iterative-unsloth.json")
    parser.add_argument("--source-rewards", type=Path, default=ROOT / "data/grpo-trl-mps-rewards")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = load_iteration_config(args.config)
    preflight(config)
    output = args.output.resolve() if args.output else Path(config["output_dir"] + "-smoke")
    if output.exists():
        raise FileExistsError(f"Smoke output already exists: {output}; choose --output")
    rewards = output / "rewards"
    reweight_smoke_package(args.source_rewards.resolve(), rewards, config)
    child = load_config(Path(config["training_config"]))
    child.update(config["training_overrides"])
    child.update(model_path=config["model_path"], incoming_adapter_path=config["incoming_adapter_path"],
                 reward_data=str(rewards), adapter_path=str(output / "training"), backend=config["backend"],
                 device=config["device"], reward_condition="score+corner+emptiness", score_weight=config["score_weight"],
                 corner_weight=config["corner_weight"], emptiness_weight=config["emptiness_weight"],
                 seed=config["seed"], max_steps=4, save_steps=1, logging_steps=1, run_name=output.name)
    config_path = output / "training.config.json"
    atomic_json(config_path, child)
    subprocess.run([sys.executable, "-m", "experiments.grpo.train", "--config", str(config_path)], cwd=ROOT, check=True)
    record = json.loads((output / "training/run.json").read_text())
    if (record.get("status") != "completed" or not record.get("adapter_update", {}).get("nonzero")
            or not record.get("adapter_save_verification", {}).get("exact_tensor_match")):
        raise RuntimeError("Smoke did not establish a nonzero adapter update and exact tensor save")
    print(json.dumps({"status": "passed", "runtime": record["runtime"], "adapter_update": record["adapter_update"],
                      "claim": "Runtime integration only; no gameplay or reward-precision conclusion"}, indent=2))


if __name__ == "__main__":
    main()
