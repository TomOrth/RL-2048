"""Freeze GRPO rewards and train-only prompts from prepared decision records."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import logging
import math
import os
import shutil
import statistics
import tempfile
import time
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

from experiments.common import ROOT, configure_logging, file_hash, git_state, write_json
from app import engine
from app.engine import legal_moves
from app.prompts import PROMPT_VERSION, SYSTEM_PROMPT, messages
from experiments.grpo.rewards import (
    ContinuationPolicy,
    RewardConfig,
    RewardEvaluator,
    RewardResult,
    board_hash,
    estimate_score_scale,
)
from experiments.types import Board, Direction
from experiments.grpo.sampling import SAMPLING_VERSION, select_records
from experiments.grpo.progress import RewardProgress

logger = logging.getLogger(__name__)


def read_records(path: Path) -> list[dict[str, Any]]:
    """Read prepared decision records from JSONL.

    Args:
        path: Prepared ``*.records.jsonl`` source.

    Returns:
        Decoded records in source order.

    Raises:
        ValueError: If a row is malformed or not a decision record.
    """
    records = []
    with path.open() as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
            _validate_record(row, f"{path}:{line_number}")
            records.append(row)
    if not records:
        raise ValueError(f"No decision records in {path}")
    return records


def verify_manifest_role(path: Path, manifest_path: Path, expected: str) -> dict[str, Any]:
    """Verify the record file is the named split in its prepared manifest.

    Args:
        path: Records JSONL file.
        manifest_path: SFT preparation manifest that owns the records file.
        expected: Permitted split name (``train`` or ``valid``).

    Returns:
        Manifest plus the detected split name.

    Raises:
        ValueError: If the file hash/path does not match a manifest split or the
            matched split differs from ``expected``.
    """
    manifest = json.loads(manifest_path.read_text())
    outputs = manifest.get("outputs", {})
    digest = file_hash(path)
    matches = []
    for split, details in outputs.items():
        expected_path = manifest_path.parent / f"{split}.records.jsonl"
        if details.get("records_sha256") == digest and expected_path.resolve() == path.resolve():
            matches.append(split)
    if len(matches) != 1:
        raise ValueError(f"{path} is not uniquely identified by {manifest_path} outputs")
    if matches[0] != expected:
        raise ValueError(f"Refusing {matches[0]} records where {expected} records are required: {path}")
    if manifest.get("source_type") == "openenv_fresh_games":
        _verify_fresh_source(path, manifest_path, manifest)
    return {"manifest": manifest, "split": matches[0], "records_sha256": digest,
            "manifest_sha256": file_hash(manifest_path)}


def _verify_fresh_source(path: Path, manifest_path: Path, manifest: dict[str, Any]) -> None:
    """Protect evaluation seeds and verify the fresh collector's provenance.

    Args:
        path: Fresh training records owned by the manifest.
        manifest_path: Collector manifest file.
        manifest: Decoded collection metadata.

    Raises:
        ValueError: If seed provenance, prompt identity, or source records differ.
    """
    from experiments.grpo.collect import load_reserved_seeds

    seeds = manifest.get("seeds")
    if (not isinstance(seeds, list) or not seeds
            or any(type(seed) is not int or seed < 0 for seed in seeds)
            or len(seeds) != len(set(seeds))):
        raise ValueError("Fresh collection requires unique nonnegative training seeds")
    reserved, _ = load_reserved_seeds()
    if set(seeds) & reserved:
        raise ValueError("Fresh training games overlap reserved development/final seeds")
    if manifest.get("prompt_version") != PROMPT_VERSION or manifest.get("system_prompt_sha256") != hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest():
        raise ValueError("Fresh collector prompt differs from the current prompt")
    if manifest.get("engine_sha256") != file_hash(ROOT / "backend/app/engine.py"):
        raise ValueError("Fresh collector engine differs from the current engine")
    isolation = manifest.get("seed_isolation", {})
    name = isolation.get("training_seed_file")
    if not isinstance(name, str) or Path(name).name != name:
        raise ValueError("Fresh training seed file must be inside its collection directory")
    seed_path = manifest_path.parent / name
    if isolation.get("training_seed_sha256") != file_hash(seed_path):
        raise ValueError("Fresh training seed file hash differs from its manifest")
    seed_data = json.loads(seed_path.read_text())
    if seed_data.get("purpose") != "training" or seed_data.get("seeds") != seeds:
        raise ValueError("Fresh training seed file disagrees with the collection manifest")
    for row in read_records(path):
        if type(row.get("game_seed")) is not int or row["game_seed"] not in seeds:
            raise ValueError("Fresh decision has no matching training game seed")
        if row.get("action_source") != "collector_chosen_not_expert":
            raise ValueError("Fresh decision action must be identified as collector behavior")


def prepare_reward_data(
    train_records: list[dict[str, Any]],
    evaluator: RewardEvaluator,
    output: Path,
    *,
    development_records: list[dict[str, Any]] | None = None,
    train_source: Path | None = None,
    train_manifest: Path | None = None,
    development_source: Path | None = None,
    development_manifest: Path | None = None,
    calibration_size: int = 64,
    calibration_seed: int = 2048,
    train_limit: int | None = None,
    min_reliable_gaps: int = 3,
    z_threshold: float = 2.0,
    fixed_scale: float | None = None,
    scale_source: Path | None = None,
    exclude_board_hashes: set[str] | None = None,
    cache_dir: Path | None = None,
    batch_size: int | None = None,
    continuation_factory: str | None = None,
    continuation_config_sha256: str | None = None,
    progress: bool = True,
) -> dict[str, Any]:
    """Build frozen Q/reward rows and GRPO prompt rows from training records.

    The prompt and reward table include only ``train_records``. Optional
    ``development_records`` join train data for calibration only. The CLI
    verifies their manifest roles before calling this function; programmatic
    callers must preserve the same train/development distinction.

    Args:
        train_records: Training split decision rows used for GRPO prompts.
        evaluator: Fixed continuation evaluator shared by candidate and control.
        output: New output directory for table, prompts, diagnostics, and manifest.
        development_records: Optional verified development rows for frozen C.
        train_source: Optional source file for hash provenance.
        train_manifest: Optional verified split manifest for provenance.
        development_source: Optional development source file for provenance.
        development_manifest: Optional development manifest for provenance.
        calibration_size: Maximum number of distinct calibration boards.
        calibration_seed: Seed for fixed calibration-subset selection.
        train_limit: Optional deterministic maximum number of GRPO training prompts.
        min_reliable_gaps: Minimum reliable paired Q differences needed for C.
        z_threshold: Paired-uncertainty multiplier for reliable gaps.
        fixed_scale: Inherited score scale; skips calibration rollouts.
        scale_source: Prior reward manifest documenting an inherited scale.
        exclude_board_hashes: Exact board digests excluded from this round.
        cache_dir: Durable per-sample rollout cache directory.
        batch_size: Optional maximum number of live continuation games scored together.
        continuation_factory: Optional import path used to construct the policy.
        continuation_config_sha256: Hash of canonical continuation factory kwargs.
        progress: Show tqdm in interactive terminals; plain-text updates remain enabled.

    Returns:
        Frozen run manifest.

    Raises:
        ValueError: If data is invalid, calibration is unreliable, or output exists.
    """
    if output.exists():
        raise ValueError(f"Output already exists: {output}; choose a new directory")
    if not train_records or calibration_size < 1:
        raise ValueError("Training records and a positive calibration_size are required")
    if batch_size is not None and batch_size < 1:
        raise ValueError("batch_size must be positive")
    if (fixed_scale is None) != (scale_source is None):
        raise ValueError("--fixed-scale and --scale-source must be supplied together")
    if fixed_scale is not None and (not isinstance(fixed_scale, (int, float))
                                    or isinstance(fixed_scale, bool)
                                    or not 0 < fixed_scale < float("inf")):
        raise ValueError("fixed_scale must be finite and positive")
    excluded = set(exclude_board_hashes or ())
    if any(not isinstance(value, str) or len(value) != 64
           or any(c not in "0123456789abcdef" for c in value) for value in excluded):
        raise ValueError("exclude_board_hashes must contain lowercase SHA-256 board hashes")
    scale_source_manifest = None
    scale_source_hash = None
    if scale_source is not None:
        scale_source_manifest = json.loads(scale_source.read_text())
        scale_source_hash = file_hash(scale_source)
        prior_scale = scale_source_manifest.get("score_scale", {}).get("scale")
        assert fixed_scale is not None
        if (isinstance(prior_scale, bool) or not isinstance(prior_scale, (int, float))
                or float(prior_scale) != fixed_scale):
            raise ValueError("scale_source manifest does not declare the requested fixed_scale")
    if train_limit is not None and train_limit < 1:
        raise ValueError("train_limit must be positive when supplied")
    if train_manifest is None and train_source is not None:
        raise ValueError("A train source requires its verified manifest")
    if development_source is not None and development_manifest is None:
        raise ValueError("A development source requires its verified manifest")
    if train_source is not None:
        assert train_manifest is not None
        verify_manifest_role(train_source, train_manifest, "train")
    if development_source is not None:
        assert development_manifest is not None
        verify_manifest_role(development_source, development_manifest, "valid")
    for index, record in enumerate(train_records):
        _validate_record(record, f"train record {index}")
    if batch_size is not None:
        evaluator.batch_size = batch_size
    if cache_dir is not None:
        evaluator.configure_cache(cache_dir)

    eligible_train = [record for record in train_records
                      if board_hash(record["board"]) not in excluded]
    if not eligible_train:
        raise ValueError("All training boards were excluded by cross-round deduplication")
    calibration_pool = eligible_train + list(development_records or [])
    for index, record in enumerate(calibration_pool):
        _validate_record(record, f"calibration record {index}")
    calibration_selection = (select_records(calibration_pool, calibration_size, calibration_seed)
                             if fixed_scale is None else {"records": [], "diagnostics": {}})
    selected = [(board_hash(row["board"]), row) for row in calibration_selection["records"]]
    if fixed_scale is None and not selected:
        raise ValueError("No distinct boards with at least two legal moves available for calibration")

    train_selection = _select_training_records(eligible_train, train_limit, calibration_seed)
    selected_train = train_selection["records"]
    if not selected_train:
        raise ValueError("No distinct training boards with at least two legal moves available")

    started = time.perf_counter()
    calibration_results: list[dict[Direction, RewardResult]] = []
    calibration_rows = []
    if fixed_scale is None:
        for calibration_index, (digest, record) in enumerate(selected, 1):
            with RewardProgress(evaluator, "Calibration", calibration_index, len(selected),
                                len(legal_moves(record["board"])), progress=progress):
                actions = evaluator.evaluate_board(record["board"], scale=1.0)
            calibration_results.append(actions)
            calibration_rows.append({
                "board_hash": digest,
                "board": record["board"],
                "game_id": record["game_id"],
                "move_number": record["move_number"],
                "legal_moves": list(actions),
                "q": {direction: _q_diagnostics(result) for direction, result in actions.items()},
            })
        calibration: dict[str, Any] = estimate_score_scale(
            calibration_results, min_reliable_gaps=min_reliable_gaps, z_threshold=z_threshold
        )
        raw_scale = calibration["scale"]
        if isinstance(raw_scale, bool) or not isinstance(raw_scale, (int, float)):
            raise RuntimeError("Calibration returned an invalid score scale")
        scale = float(raw_scale)
        calibration["mode"] = "calibrated"
        calibration_inherited = False
    else:
        assert fixed_scale is not None and scale_source is not None
        scale = float(fixed_scale)
        calibration = {"scale": scale, "mode": "inherited", "source_path": str(scale_source.resolve()),
                       "source_sha256": scale_source_hash, "reliable_gap_count": 0,
                       "compared_pair_count": 0, "reliable_gaps": [], "z_threshold": None}
        calibration_inherited = True

    prompt_rows = []
    reward_rows: dict[str, dict[str, Any]] = {}
    for train_index, record in enumerate(selected_train, 1):
        board = record["board"]
        legal = legal_moves(board)
        digest = board_hash(board)
        if digest not in reward_rows:
            with RewardProgress(evaluator, "Training rewards", train_index, len(selected_train),
                                len(legal), progress=progress):
                actions = evaluator.evaluate_board(board, scale=scale)
            reward_rows[digest] = {
                "board_hash": digest,
                "board": board,
                "scale": scale,
                "actions": {
                    direction: {
                        **_q_diagnostics(result),
                        "unweighted_score_reward": result.q_mean / scale,
                        "score_reward": evaluator.config.score_weight * result.q_mean / scale,
                        "reward": result.reward,
                        "candidate_reward": result.reward,
                        "score_only_reward": evaluator.config.score_weight * result.q_mean / scale,
                    }
                    for direction, result in actions.items()
                },
            }
        prompt_rows.append({
            "board_hash": digest,
            "board": board,
            "game_id": record["game_id"],
            "move_number": record["move_number"],
            "messages": messages(board, legal),
            "legal_moves": legal,
        })

    provenance_sources = []
    for role, source, manifest_path in (
        ("train", train_source, train_manifest),
        ("development", development_source, development_manifest),
    ):
        if source is None:
            continue
        assert manifest_path is not None
        role_info = verify_manifest_role(source, manifest_path, "train" if role == "train" else "valid")
        provenance_sources.append({
            "role": role, "path": str(source.resolve()), "sha256": role_info["records_sha256"],
            "manifest_path": str(manifest_path.resolve()),
            "manifest_sha256": role_info["manifest_sha256"],
            "source_type": role_info["manifest"].get("source_type", "sft_expert_decisions"),
            "collection_provenance": (
                role_info["manifest"]
                if role_info["manifest"].get("source_type") == "openenv_fresh_games" else None
            ),
        })
    source_hashes = {
        "rewards.py": file_hash(Path(__file__).with_name("rewards.py")),
        "rollout_cache.py": file_hash(Path(__file__).with_name("rollout_cache.py")),
        "prepare.py": file_hash(Path(__file__)),
        "sampling.py": file_hash(Path(__file__).with_name("sampling.py")),
        "engine.py": file_hash(Path(engine.__file__)),
        "prompts.py": file_hash(Path(__file__).resolve().parents[2] / "backend/app/prompts.py"),
        "reward_design.md": file_hash(Path(__file__).resolve().parents[2] / "docs/grpo-reward-design.md"),
        "train_records_content_sha256": _records_hash(train_records),
        "selected_train_records_content_sha256": _records_hash(selected_train),
        "development_records_content_sha256": _records_hash(development_records or []),
        "excluded_board_hashes_sha256": hashlib.sha256(
            "\n".join(sorted(excluded)).encode()
        ).hexdigest(),
    }
    metadata_method = getattr(evaluator.continuation, "metadata", None)
    continuation_metadata = metadata_method() if callable(metadata_method) else {}
    if not isinstance(continuation_metadata, dict):
        raise ValueError("Continuation metadata() must return a dictionary")
    # Validate serializability before writing the artifact directory.
    json.dumps(continuation_metadata, sort_keys=True)

    if output.exists():
        raise ValueError(f"Output already exists: {output}; choose a new directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(prefix=f".{output.name}.incomplete-", dir=output.parent))
    _write_jsonl(staged / "prompts.jsonl", prompt_rows)
    _write_jsonl(staged / "reward_table.jsonl", list(reward_rows.values()))
    _write_jsonl(staged / "calibration.jsonl", calibration_rows)
    result: dict[str, Any] = {
        "schema_version": 1,
        "elapsed_seconds": time.perf_counter() - started,
        "prompt_version": PROMPT_VERSION,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "continuation_id": evaluator.continuation_id,
        "continuation_provenance": {
            "factory": continuation_factory,
            "factory_kwargs_sha256": continuation_config_sha256,
            "metadata": continuation_metadata,
            "metadata_available": callable(metadata_method),
        },
        "config": asdict(evaluator.config),
        "score_scale": calibration,
        "calibration": {
            "inherited": calibration_inherited,
            "source_path": str(scale_source.resolve()) if scale_source is not None else None,
            "source_sha256": scale_source_hash,
            "selection_seed": calibration_seed,
            "requested_max_boards": calibration_size,
            "candidate_train_rows": len(train_records),
            "candidate_development_rows": len(development_records or []),
            "selected_board_count": len(selected),
            "selection": calibration_selection["diagnostics"],
            "selected_boards": [
                {"board_hash": digest,
                 "source_split": _record_split(row, train_records, development_records)}
                for digest, row in selected
            ],
            "reliability_rule": f"abs(mean paired Q gap) >= {z_threshold} * paired standard error",
        },
        "training_selection": {
            "source_rows": len(train_records),
            "excluded_board_hashes": sorted(excluded),
            "excluded_source_rows": len(train_records) - len(eligible_train),
            "selected_rows": len(selected_train),
            "limit": train_limit,
            "selection_seed": calibration_seed,
            "selection_policy": SAMPLING_VERSION,
            "diagnostics": train_selection["diagnostics"],
            "selected_record_ids": train_selection["record_ids"],
            "reduced": len(selected_train) < len(train_records),
        },
        "sources": provenance_sources,
        "source_hashes": source_hashes,
        "reward_diagnostics": reward_diagnostics(
            list(reward_rows.values()), scale, evaluator.config
        ),
        "rollout_cache": {
            "enabled": evaluator.rollout_cache is not None,
            "identity_hash": evaluator.rollout_cache.identity_hash if evaluator.rollout_cache else None,
            "cached_sample_count": evaluator.cached_rollout_count,
            "batch_size": evaluator.batch_size,
        },
        "outputs": {
            name: {"rows": count, "sha256": file_hash(staged / name)}
            for name, count in (("prompts.jsonl", len(prompt_rows)),
                                ("reward_table.jsonl", len(reward_rows)),
                                ("calibration.jsonl", len(calibration_rows)))
        },
        "git": git_state(),
    }
    write_json(staged / "manifest.json", result)
    if output.exists():
        shutil.rmtree(staged)
        raise ValueError(f"Output already exists: {output}; choose a new directory")
    try:
        os.replace(staged, output)
    except BaseException:
        shutil.rmtree(staged, ignore_errors=True)
        raise
    return result


def _record_split(
    row: dict[str, Any], train: list[dict[str, Any]], calibration: list[dict[str, Any]] | None
) -> str:
    """Describe whether a selected calibration board came from train or valid."""
    if calibration is None:
        return "train"
    digest = board_hash(row["board"])
    if any(board_hash(item["board"]) == digest for item in train):
        return "train"
    return "valid"


def _records_hash(records: list[dict[str, Any]]) -> str:
    """Hash normalized record JSON for provenance when records are in memory."""
    content = "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
                       for row in records).encode()
    return hashlib.sha256(content).hexdigest()


def _select_training_records(
    records: list[dict[str, Any]], limit: int | None, seed: int
) -> dict[str, Any]:
    """Choose a fixed subset balancing game, occupancy, tile, and stage coverage.

    Args:
        records: Complete verified training rows.
        limit: Maximum selected count, or ``None`` for all rows.
        seed: Seed mixed into stable tie-breaking priorities.

    Returns:
        Selected records and their auditable identifiers.
    """
    return select_records(records, limit, seed)


def _validate_record(record: Any, context: str) -> None:
    """Check a prepared decision row against current engine legality."""
    if not isinstance(record, dict):
        raise ValueError(f"{context}: expected a JSON object")
    board = record.get("board")
    if (not isinstance(board, list) or len(board) != 4
            or any(not isinstance(row, list) or len(row) != 4 for row in board)
            or any(type(value) is not int or value < 0 or (value and value & (value - 1))
                   for row in board for value in row)):
        raise ValueError(f"{context}: invalid 4-by-4 board")
    legal = legal_moves(board)
    if record.get("legal_moves") != legal:
        raise ValueError(f"{context}: legal_moves do not match the current engine")
    if record.get("direction") not in legal:
        raise ValueError(f"{context}: direction is not legal")
    if type(record.get("game_id")) is not int or type(record.get("move_number")) is not int:
        raise ValueError(f"{context}: game_id and move_number must be integers")


def _q_diagnostics(result: RewardResult) -> dict[str, Any]:
    """Serialize reusable Q estimates and pre-spawn feature values."""
    return {
        "q_mean": result.q_mean,
        "q_samples": list(result.q_samples),
        "q_standard_error": result.q_standard_error,
        "corner": result.corner,
        "snake": result.snake,
        "emptiness": result.emptiness,
        "candidate_reward": result.reward,
    }


def reward_diagnostics(rows: list[dict[str, Any]], scale: float,
                       config: RewardConfig) -> dict[str, Any]:
    """Summarize paired uncertainty and component effects from saved samples."""
    pair_count = reliable_pairs = 0
    top_gap_reliable = split_half_agree = split_half_count = 0
    components: dict[str, list[float]] = {"score": [], "corner": [], "emptiness": []}
    effects = {name: {"pair_count": 0, "pair_order_flips": 0,
                      "best_action_changes": 0} for name in ("corner", "emptiness")}
    for row in rows:
        actions = row["actions"]
        directions = list(actions)
        if not directions:
            continue
        base = {direction: float(actions[direction]["score_reward"]) for direction in directions}
        corner = {direction: float(actions[direction]["corner"]) * config.corner_weight
                  for direction in directions}
        emptiness = {direction: float(actions[direction]["emptiness"]) * config.emptiness_weight
                     for direction in directions}
        for name, contribution in (("score", {d: float(actions[d]["score_reward"]) for d in directions}),
                                   ("corner", corner), ("emptiness", emptiness)):
            components[name].append(max(contribution.values()) - min(contribution.values()))
        qmeans = {direction: float(actions[direction]["q_mean"]) for direction in directions}
        q_samples = {direction: actions[direction]["q_samples"] for direction in directions}
        if len(directions) > 1:
            ordered = sorted(directions, key=lambda direction: qmeans[direction], reverse=True)
            gap_actions = actions[ordered[0]]
            runner_actions = actions[ordered[1]]
            paired = [a - b for a, b in zip(gap_actions["q_samples"],
                                             runner_actions["q_samples"], strict=True)]
            paired_gap = sum(paired) / len(paired)
            paired_se = (statistics.stdev(paired) / math.sqrt(len(paired))
                         if len(paired) > 1 else float("inf"))
            if abs(paired_gap) >= 2 * paired_se:
                top_gap_reliable += 1
            n = len(paired) // 2
            if n:
                first = {d: sum(q_samples[d][:n]) / n for d in directions}
                second = {d: sum(q_samples[d][n:]) / (len(q_samples[d]) - n)
                          for d in directions if len(q_samples[d]) > n}
                if len(second) == len(directions):
                    split_half_count += 1
                    if max(directions, key=lambda d: first[d]) == max(directions, key=lambda d: second[d]):
                        split_half_agree += 1
        for i, first in enumerate(directions):
            for second in directions[i + 1:]:
                samples_a = q_samples[first]
                samples_b = q_samples[second]
                paired = [a - b for a, b in zip(samples_a, samples_b, strict=True)]
                gap = abs(sum(paired) / len(paired))
                se = statistics.stdev(paired) / math.sqrt(len(paired)) if len(paired) > 1 else float("inf")
                pair_count += 1
                reliable_pairs += int(gap > 0 and gap >= 2 * se)
                for name, contribution in (("corner", corner), ("emptiness", emptiness)):
                    effects[name]["pair_count"] += 1
                    before = base[first] - base[second]
                    after = before + contribution[first] - contribution[second]
                    if before * after < 0:
                        effects[name]["pair_order_flips"] += 1
        for name, contribution in (("corner", corner), ("emptiness", emptiness)):
            if max(directions, key=lambda d: base[d]) != max(
                    directions, key=lambda d: base[d] + contribution[d]):
                effects[name]["best_action_changes"] += 1
    return {
        "board_count": len(rows),
        "action_pair_count": pair_count,
        "paired_q_gaps_reliable_at_2se": reliable_pairs,
        "top_gap_reliable_boards": top_gap_reliable,
        "split_half_top_action_agreement": split_half_agree,
        "split_half_boards": split_half_count,
        "component_spans": {
            name: {"mean": sum(values) / len(values) if values else 0.0,
                   "max": max(values, default=0.0), "nonzero_boards": sum(v > 0 for v in values)}
            for name, values in components.items()
        },
        "component_ranking_effects": effects,
        "scale": scale,
        "weights": {"score": config.score_weight, "corner": config.corner_weight,
                    "emptiness": config.emptiness_weight, "snake": config.snake_weight},
    }


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    """Write deterministic compact JSONL rows."""
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")


def _load_factory(specification: str, kwargs_json: str) -> ContinuationPolicy:
    """Import a model-backed policy factory only when the CLI requests one."""
    if ":" not in specification:
        raise ValueError("Continuation factory must use module:callable syntax")
    module_name, attribute = specification.split(":", 1)
    factory = getattr(importlib.import_module(module_name), attribute)
    kwargs = json.loads(kwargs_json)
    if not isinstance(kwargs, dict):
        raise ValueError("Continuation kwargs must decode to a JSON object")
    return cast(ContinuationPolicy, factory(**kwargs))


def main() -> None:
    """Validate data roles, evaluate Q, and write a frozen GRPO training package."""
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-records", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--development-records", type=Path)
    parser.add_argument("--development-manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--continuation-factory", required=True, help="module:callable returning a policy")
    parser.add_argument("--continuation-kwargs", default="{}", help="JSON object passed to factory")
    parser.add_argument("--continuation-id", required=True)
    parser.add_argument("--rollouts", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2048)
    parser.add_argument("--max-moves", type=int, default=10000)
    parser.add_argument("--train-limit", type=int, default=32)
    parser.add_argument("--calibration-size", type=int, default=8)
    parser.add_argument("--calibration-seed", type=int, default=2048)
    parser.add_argument("--min-reliable-gaps", type=int, default=3)
    parser.add_argument("--z-threshold", type=float, default=2.0)
    parser.add_argument("--fixed-scale", type=float,
                        help="Reuse a prior scale and skip calibration rollouts")
    parser.add_argument("--scale-source", type=Path,
                        help="Prior reward manifest that records --fixed-scale provenance")
    parser.add_argument("--exclude-board-hashes", type=Path,
                        help="JSON list of exact board hashes excluded from this round")
    parser.add_argument("--cache-dir", type=Path,
                        help="Durable per-sample rollout cache directory")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Maximum independent continuation games scored together")
    parser.add_argument("--score-weight", type=float, default=1.0)
    parser.add_argument("--corner-weight", type=float, default=0.10)
    parser.add_argument("--snake-weight", type=float, default=0.0)
    parser.add_argument("--emptiness-weight", type=float, default=0.0)
    parser.add_argument("--no-progress", action="store_true",
                        help="Disable terminal progress bars; retain plain-text progress updates")
    args = parser.parse_args()

    verify_manifest_role(args.train_records, args.train_manifest, "train")
    train_records = read_records(args.train_records)
    development_records = None
    if args.development_records is not None:
        if args.development_manifest is None:
            raise ValueError("--development-records requires --development-manifest")
        verify_manifest_role(args.development_records, args.development_manifest, "valid")
        development_records = read_records(args.development_records)
    elif args.development_manifest is not None:
        raise ValueError("--development-manifest requires --development-records")

    config = RewardConfig(
        rollouts=args.rollouts, seed=args.seed, max_moves=args.max_moves,
        score_weight=args.score_weight,
        corner_weight=args.corner_weight,
        snake_weight=args.snake_weight, emptiness_weight=args.emptiness_weight,
    )
    logger.info("Loading frozen continuation policy: %s", args.continuation_factory)
    continuation = _load_factory(args.continuation_factory, args.continuation_kwargs)
    logger.info("Continuation policy loaded; preparing frozen rewards")
    evaluator = RewardEvaluator(continuation, config, continuation_id=args.continuation_id,
                                cache_dir=args.cache_dir, batch_size=args.batch_size)
    excluded = None
    if args.exclude_board_hashes is not None:
        excluded_data = json.loads(args.exclude_board_hashes.read_text())
        if not isinstance(excluded_data, list) or any(not isinstance(v, str) for v in excluded_data):
            raise ValueError("--exclude-board-hashes must point to a JSON list of hashes")
        excluded = set(excluded_data)
    try:
        result = prepare_reward_data(
            train_records, evaluator, args.output, development_records=development_records,
            train_source=args.train_records, train_manifest=args.train_manifest,
            development_source=args.development_records,
            development_manifest=args.development_manifest,
            calibration_size=args.calibration_size, calibration_seed=args.calibration_seed,
            train_limit=args.train_limit,
            min_reliable_gaps=args.min_reliable_gaps, z_threshold=args.z_threshold,
            fixed_scale=args.fixed_scale, scale_source=args.scale_source,
            exclude_board_hashes=excluded, cache_dir=args.cache_dir,
            batch_size=args.batch_size,
            progress=not args.no_progress,
            continuation_factory=args.continuation_factory,
            continuation_config_sha256=hashlib.sha256(
                json.dumps(json.loads(args.continuation_kwargs), sort_keys=True,
                           separators=(",", ":")).encode()
            ).hexdigest(),
        )
    except Exception as error:
        from experiments.grpo.runtime import BudgetExceeded

        if isinstance(error, BudgetExceeded):
            print(f"Reward preparation paused: {error}. Completed returns are cached; rerun with the same inputs to resume.")
            raise SystemExit(75) from None
        raise
    diagnostics = result["training_selection"]["diagnostics"]
    coverage = diagnostics["selected_coverage"]
    print(json.dumps({
        "outputs": result["outputs"], "scale": result["score_scale"]["scale"],
        "training_selection": {
            "rows": diagnostics["selected_rows"], "games": len(coverage["games"]),
            "duplicate_source_rows": diagnostics["duplicate_eligible_rows"],
            "single_action_rows_excluded": diagnostics["single_action_rows_excluded"],
            "shortfall": diagnostics["shortfall"], "empty_cells": coverage["empty_cells"],
            "max_tile": coverage["max_tile"],
        },
    }, indent=2))


if __name__ == "__main__":
    main()
