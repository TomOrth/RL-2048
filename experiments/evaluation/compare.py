"""Paired score differences with a deterministic game-level bootstrap."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from random import Random
from typing import Any

from experiments.common import write_json


def compare(
    base: dict[str, Any], candidate: dict[str, Any], *, resamples: int = 10000
) -> dict[str, Any]:
    """Compare paired game scores and estimate a seeded bootstrap interval.

    Args:
        base: Evaluation report for the original policy or model.
        candidate: Evaluation report for the candidate policy or model.
        resamples: Number of game-level bootstrap samples.

    Returns:
        Paired score differences and their bootstrap 95% interval.

    Raises:
        ValueError: If settings, seeds, or game completion statuses do not match.
    """
    for field in ("inference_policy", "seed_file_sha256", "max_moves"):
        if base[field] != candidate[field]:
            raise ValueError(f"Comparison settings differ: {field}")
    for field in ("evaluation_dtype", "system_prompt_sha256", "model_source"):
        if base.get(field) != candidate.get(field):
            raise ValueError(f"Comparison settings differ: {field}")
    if base.get("batch_size", 1) != candidate.get("batch_size", 1):
        raise ValueError("Comparison settings differ: batch_size")

    first = {g["seed"]: g for g in base["games"]}
    second = {g["seed"]: g for g in candidate["games"]}
    if not first or first.keys() != second.keys() or len(first) != len(base["games"]) or len(second) != len(candidate["games"]):
        raise ValueError("Expected identical nonempty seed sets without duplicates")
    if any(g["status"] != "game_over" for g in list(first.values()) + list(second.values())):
        raise ValueError("Failed or capped games require a separate censored analysis")

    differences = [second[seed]["score"] - first[seed]["score"] for seed in sorted(first)]
    rng = Random(2048)
    means = sorted(statistics.mean(rng.choices(differences, k=len(differences))) for _ in range(resamples))

    return {"games": len(differences), "mean_score_difference": statistics.mean(differences),
            "median_score_difference": statistics.median(differences),
            "bootstrap_95_percent_interval": [means[int(resamples*0.025)], means[int(resamples*0.975)]],
            "resamples": resamples, "bootstrap_seed": 2048}


def main() -> None:
    """Compare two evaluation report files and write the result JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.output.exists():
        parser.error("Use a new output file")

    result = compare(json.loads(args.base.read_text()), json.loads(args.candidate.read_text()))
    write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
