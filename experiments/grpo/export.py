"""Merge an evaluated GRPO adapter into its verified SFT base and check reload parity."""

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import importlib.metadata
import json
from pathlib import Path
import shutil
import time
from typing import Any

from experiments.common import ROOT, configure_logging, file_hash
from experiments.grpo.config import hash_weights, validate_model_artifact
from experiments.grpo.policy import HFContinuationPolicy
from experiments.grpo.runtime import atomic_json
from experiments.openenv.game import Game2048
from app.prompts import PROMPT_VERSION, SYSTEM_PROMPT


def validate_export_inputs(model_path: Path, adapter_path: Path, evaluation: dict[str, Any], commit: dict[str, Any]) -> dict[str, Any]:
    """Require exact evaluated base, adapter and committed checkpoint hashes."""
    actual_base = hash_weights(model_path, validate_model_artifact(model_path))
    expected_base = evaluation["model_source"]["weight_sha256"]
    if actual_base != expected_base:
        raise ValueError("Base weights do not match the evaluated SFT model")
    for name, key in (("config.json", "config_sha256"), ("tokenizer.json", "tokenizer_sha256")):
        if file_hash(model_path / name) != evaluation["model_source"][key]:
            raise ValueError(f"Base {name} does not match the evaluation")
    actual_adapter = {name: file_hash(adapter_path / name) for name in commit["adapter_sha256"]}
    if actual_adapter != commit["adapter_sha256"]:
        raise ValueError("Adapter differs from the committed checkpoint")
    if actual_adapter["adapter_model.safetensors"] != evaluation["adapter_sha256"]:
        raise ValueError("Adapter is not the evaluated candidate")
    if actual_adapter["adapter_config.json"] != evaluation["adapter_config_sha256"]:
        raise ValueError("Adapter configuration differs from the evaluation")
    if evaluation.get("evaluation_dtype") != "float32":
        raise ValueError("This FP32 export expects an FP32 evaluation reference")
    import hashlib
    if hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest() != evaluation["system_prompt_sha256"]:
        raise ValueError("Current system prompt differs from evaluation")
    return {"base_weight_sha256": actual_base, "adapter_sha256": actual_adapter,
            "evaluation_summary": evaluation["summary"], "checkpoint": commit["checkpoint"],
            "completed_updates": commit["updates"]}


def verification_boards(records_path: Path, count: int = 64) -> list[dict[str, Any]]:
    """Mix fresh boards with validation boards across observed maximum-tile strata."""
    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for line in records_path.read_text().splitlines():
        record = json.loads(line)
        if len(record["legal_moves"]) >= 2:
            groups[max(value for row in record["board"] for value in row)].append(record)
    selected = []
    for seed in range(42000, 42008):
        observation = Game2048().reset(seed=seed)
        selected.append({"board": observation["board"], "legal_moves": observation["legal_moves"], "source": "fresh"})
    while len(selected) < count and any(groups.values()):
        for tile in sorted(groups):
            if groups[tile] and len(selected) < count:
                record = groups[tile].pop(0)
                selected.append({"board": record["board"], "legal_moves": record["legal_moves"], "source": "sft-validation"})
    if len(selected) != count:
        raise ValueError("Not enough verification boards")
    return selected


def export(model_path: Path, adapter_path: Path, evaluation_path: Path, commit_path: Path,
           records_path: Path, output: Path, device: str = "mps") -> dict[str, Any]:
    """Merge in FP32, save standalone weights and verify their reloaded action scores."""
    import torch

    staging = output.with_name(output.name + ".staging")
    if output.exists() or staging.exists():
        raise ValueError("Choose a new export directory; existing exports are never overwritten")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging.mkdir()
    started = time.time()
    evaluation = json.loads(evaluation_path.read_text())
    commit = json.loads(commit_path.read_text())
    proof = validate_export_inputs(model_path, adapter_path, evaluation, commit)
    records = verification_boards(records_path)
    print("Verified exact evaluated SFT base and final adapter hashes", flush=True)
    policy = HFContinuationPolicy(model_path, adapter_path, device=device, dtype="float32")
    expected = []
    for start in range(0, len(records), 8):
        batch = records[start:start + 8]
        expected.extend(policy.scores_batch([r["board"] for r in batch], [r["legal_moves"] for r in batch]))
    print(f"Recorded unmerged action scores on {len(records)} boards", flush=True)
    policy.model.to("cpu")
    merged = policy.model.merge_and_unload(safe_merge=True)
    if any("lora_" in name for name, _ in merged.named_parameters()):
        raise RuntimeError("Merged model still contains adapter parameters")
    if any(parameter.dtype != torch.float32 for parameter in merged.parameters()):
        raise RuntimeError("Export weights must stay FP32 to retain small RL updates")
    merged.save_pretrained(staging, safe_serialization=True, max_shard_size="4GB")
    policy.tokenizer.save_pretrained(staging)
    for name in ("LICENSE", "LICENSE.dataset.txt"):
        shutil.copy2(model_path / name, staging / name)
    shutil.copy2(evaluation_path, staging / "evaluation-development-100.json")
    atomic_json(staging / "prompt_template.json", {"version": PROMPT_VERSION, "system_prompt": SYSTEM_PROMPT,
                "user_template": "Board (rows top to bottom; columns left to right; 0 means empty):\n{board_rows}\nLegal moves: {legal_moves}",
                "enable_thinking": False, "output": {"direction": "one of the supplied legal moves"}})
    del merged, policy
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    reloaded = HFContinuationPolicy(staging, device=device, dtype="float32")
    actual = []
    for start in range(0, len(records), 8):
        batch = records[start:start + 8]
        actual.extend(reloaded.scores_batch([r["board"] for r in batch], [r["legal_moves"] for r in batch]))
    rows = []
    for record, before, after in zip(records, expected, actual):
        error = max(abs(before[direction] - after[direction]) for direction in before)
        rows.append({**record, "unmerged_scores": before, "merged_scores": after,
                     "max_absolute_logprob_error": error,
                     "unmerged_choice": max(before, key=lambda direction: before[direction]),
                     "merged_choice": max(after, key=lambda direction: after[direction])})
    max_error = max(row["max_absolute_logprob_error"] for row in rows)
    matches = sum(row["unmerged_choice"] == row["merged_choice"] for row in rows)
    if max_error > 2e-4 or matches != len(records):
        atomic_json(staging / "verification-failed.json", {"max_error": max_error, "matches": matches, "boards": rows})
        raise RuntimeError(f"Merge/reload action parity failed: max error={max_error}, matches={matches}/{len(records)}")
    proof.update({"status": "verified", "export_dtype": "float32", "merge": "peft.merge_and_unload(safe_merge=True)",
                  "verification_device": device, "verification_board_count": len(records),
                  "greedy_action_matches": matches, "max_absolute_logprob_error": max_error,
                  "logprob_atol": 2e-4, "verification": rows, "exported_at_unix": time.time(),
                  "elapsed_seconds": time.time() - started,
                  "versions": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft", "safetensors")},
                  "merged_weight_sha256": hash_weights(staging, validate_model_artifact(staging)),
                  "full_game_evaluation": "Pre-merge base-plus-adapter evaluation; no new 100-game merged-model evaluation"})
    atomic_json(staging / "merge-verification.json", proof)
    staging.rename(output)
    print(json.dumps({key: proof[key] for key in ("status", "export_dtype", "greedy_action_matches", "verification_board_count", "max_absolute_logprob_error", "elapsed_seconds")}), flush=True)
    return proof


def main() -> None:
    """Export a standalone evaluated GRPO checkpoint without any Hub side effects."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--adapter-path", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--checkpoint-commit", type=Path, required=True)
    parser.add_argument("--boards", type=Path, default=Path("data/sft-pilot/valid.records.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    args = parser.parse_args()
    configure_logging()
    export(args.model_path, args.adapter_path, args.evaluation, args.checkpoint_commit, args.boards, args.output, args.device)


if __name__ == "__main__":
    main()
