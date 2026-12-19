"""Construct evaluation policies without loading optional training backends."""

from __future__ import annotations

from pathlib import Path
from random import Random
from typing import Literal

from experiments.common import ROOT
from app.engine import slide
from experiments.types import Board, Direction, Policy


class RandomPolicy:
    """Choose legal moves using a private, reproducible random stream."""

    def __init__(self, seed: int):
        """Initialize this policy's independent move selector.

        Args:
            seed: Seed that does not affect the game engine's spawn RNG.
        """
        self.rng = Random(seed)

    def choose(self, board: Board, legal: list[Direction]) -> Direction:
        """Select one legal direction uniformly."""
        return self.rng.choice(legal)


class GreedyPolicy:
    """Choose the legal move with the largest immediate merge reward."""

    def choose(self, board: Board, legal: list[Direction]) -> Direction:
        """Return the legal direction with the greatest one-step score."""
        return max(legal, key=lambda direction: slide(board, direction)[1])


def make_policy(
    name: Literal["random", "greedy", "mlx", "hf"],
    selector_seed: int,
    model_path: Path | None,
    adapter_path: Path | None,
    device: str = "cuda",
) -> Policy:
    """Construct a policy, importing model libraries only for the selected backend.

    Args:
        name: Policy implementation to construct.
        selector_seed: Isolated RNG seed for the random policy.
        model_path: Optional local model path for model evaluation.
        adapter_path: Optional local adapter path for model evaluation.
        device: Torch accelerator for the HF policy.

    Returns:
        A policy implementing the shared legal-action interface.
    """
    if name == "random":
        return RandomPolicy(selector_seed)

    if name == "greedy":
        return GreedyPolicy()

    if name == "hf":
        from experiments.grpo.policy import HFContinuationPolicy

        return HFContinuationPolicy(
            model_path or ROOT / "artifacts/models/qwen3-1.7b-sft-2048",
            adapter_path=adapter_path,
            device=device,
        )

    from .mlx_policy import MLXPolicy

    return MLXPolicy(model_path or ROOT / "artifacts/models/qwen3-1.7b", adapter_path)
