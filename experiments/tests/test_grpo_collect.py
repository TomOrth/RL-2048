"""Lightweight tests for fresh-game GRPO collection."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from experiments.common import ROOT
from experiments.grpo.collect import GreedyPolicy, _default_policy, collect, generate_training_seeds
from experiments.grpo.prepare import verify_manifest_role
from experiments.openenv.game import Game2048


def test_training_seeds_are_stable_unique_and_disjoint_from_reserved_sets(tmp_path: Path) -> None:
    """Generate repeatable training seeds and reject a protected-seed collision."""
    seeds = generate_training_seeds(77, 8)
    assert seeds == generate_training_seeds(77, 8)
    assert len(set(seeds)) == len(seeds)

    protected = tmp_path / "reserved.json"
    protected.write_text(json.dumps({"purpose": "training", "seeds": [seeds[2]]}))
    loaded_policy: list[bool] = []
    with pytest.raises(ValueError, match="overlap"):
        collect(
            tmp_path / "blocked",
            games=8,
            seed=77,
            reserved_seed_files=(protected,),
            policy_factory=lambda *_: loaded_policy.append(True),
        )
    assert loaded_policy == []


def _small_game_collect(output: Path) -> dict[str, Any]:
    """Collect short capped episodes with the dependency-free game wrapper."""
    return collect(
        output,
        games=2,
        boards_per_game=6,
        max_moves=12,
        seed=321,
        policy_name="greedy",
        exploration_game_fraction=0.0,
        environment_factory=lambda max_moves: Game2048(max_moves=max_moves),
    )


def test_collection_is_repeatable_independent_and_stage_balanced(tmp_path: Path) -> None:
    """Fresh seeded episodes reproduce records without sharing game state."""
    first = tmp_path / "first"
    second = tmp_path / "second"
    first_manifest = _small_game_collect(first)
    _small_game_collect(second)

    first_records = (first / "train.records.jsonl").read_bytes()
    second_records = (second / "train.records.jsonl").read_bytes()
    assert first_records == second_records
    rows = [json.loads(line) for line in first_records.decode().splitlines()]
    assert len(rows) == 12
    assert {row["game_id"] for row in rows} == {0, 1}
    for game_id in (0, 1):
        game_rows = [row for row in rows if row["game_id"] == game_id]
        assert {row["stage"] for row in game_rows} == {0, 1, 2}
        assert len({tuple(tuple(line) for line in row["board"]) for row in game_rows}) > 1
        assert {row["action_source"] for row in game_rows} == {"collector_chosen_not_expert"}
        assert {row["collector_game_status"] for row in game_rows} == {"capped"}
        assert {row["episode_terminated"] for row in game_rows} == {False}
        assert {row["episode_truncated"] for row in game_rows} == {True}

    assert first_manifest["collection"]["games_capped"] == 2
    assert first_manifest["collection"]["games_failed"] == 0
    assert first_manifest["seed_isolation"]["overlap_count"] == 0
    verified = verify_manifest_role(
        first / "train.records.jsonl", first / "manifest.json", "train"
    )
    assert verified["split"] == "train"
    assert verified["records_sha256"] == first_manifest["outputs"]["train"]["records_sha256"]


def test_existing_output_is_rejected(tmp_path: Path) -> None:
    """Do not overwrite prior collection records or provenance."""
    output = tmp_path / "exists"
    output.mkdir()
    with pytest.raises(FileExistsError):
        collect(output, policy_name="greedy")


def test_mlx_collection_loads_sft_by_default_and_accepts_updated_adapter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """The Mac collection path warm-starts from SFT and records custom checkpoints."""
    loaded: list[dict[str, Path]] = []

    def factory(**kwargs: Path) -> GreedyPolicy:
        loaded.append(kwargs)
        return GreedyPolicy()

    monkeypatch.setitem(
        sys.modules, "experiments.grpo.mlx_policy", SimpleNamespace(MLXContinuationPolicy=factory)
    )
    _default_policy("mlx", None)
    assert loaded == [{
        "model_path": ROOT / "artifacts/models/qwen3-1.7b",
        "adapter_path": ROOT / "runs/sft-pilot",
    }]
    model_path, adapter_path = tmp_path / "base", tmp_path / "updated"
    result = collect(
        tmp_path / "mlx", games=1, max_moves=3, policy_name="mlx",
        model_path=model_path, adapter_path=adapter_path,
        environment_factory=lambda max_moves: Game2048(max_moves=max_moves),
    )
    assert loaded[-1] == {"model_path": model_path, "adapter_path": adapter_path}
    assert result["collection"]["policy"] == "mlx"
    assert result["collection"]["games_failed"] == 0


def test_failed_episodes_are_preserved_even_without_training_rows(tmp_path: Path) -> None:
    """Keep failures visible in a manifest instead of dropping the run."""
    class FailingPolicy:
        def choose(self, board: list[list[int]], legal: list[str], seed: int = 0) -> str:
            raise RuntimeError("synthetic policy failure")

    output = tmp_path / "failed"
    manifest = collect(
        output,
        games=1,
        max_moves=5,
        seed=5,
        policy_name="greedy",
        environment_factory=lambda max_moves: Game2048(max_moves=max_moves),
        policy_factory=lambda *_: FailingPolicy(),
    )
    episode = manifest["collection"]["episode_outcomes"][0]
    assert episode["status"] == "failed"
    assert episode["error"] == "RuntimeError: synthetic policy failure"
    assert manifest["collection"]["games_failed"] == 1
    assert manifest["outputs"]["train"]["rows"] == 0
    assert (output / "train.records.jsonl").read_text() == ""
