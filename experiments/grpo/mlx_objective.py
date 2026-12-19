"""Sample legal moves and compute the categorical GRPO loss for MLX."""

from __future__ import annotations

import math
import random
import statistics
from typing import Any


def log_softmax(scores: list[float], temperature: float) -> list[float]:
    """Compute stable categorical log probabilities over legal actions.

    Args:
        scores: Complete-candidate sequence log likelihoods, in legal order.
        temperature: Positive action-level sampling temperature.

    Returns:
        Normalized log probabilities across the supplied candidates.
    """
    if not scores or temperature <= 0:
        raise ValueError("At least one action and a positive temperature are required")
    scaled = [score / temperature for score in scores]
    maximum = max(scaled)
    normalizer = maximum + math.log(sum(math.exp(value - maximum) for value in scaled))
    return [value - normalizer for value in scaled]


def mlx_categorical_logprobs(scores: Any, temperature: float) -> Any:
    """Normalize differentiable MLX candidate scores into an exact action policy.

    Args:
        scores: MLX vector of complete legal-action candidate log likelihoods.
        temperature: Positive action-level sampling temperature.

    Returns:
        Differentiable MLX log probabilities over all candidate actions.
    """
    import mlx.core as mx

    if temperature <= 0:
        raise ValueError("Action temperature must be positive")
    scaled = scores / temperature
    return scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)


def mlx_categorical_grpo_loss(
    scores: Any,
    selected_indices: list[int],
    old_log_probs: list[float],
    advantages: list[float],
    *,
    temperature: float,
    clip_epsilon: float,
    beta: float = 0.0,
    reference_log_probs: Any = None,
) -> Any:
    """Compute differentiable clipped PPO loss over complete legal actions.

    Args:
        scores: Current complete-candidate sequence log likelihoods for every legal action.
        selected_indices: Sampled action indices, including duplicate draws.
        old_log_probs: Frozen behavior categorical log probability for each draw.
        advantages: Frozen centered advantage for each draw.
        temperature: Action-policy temperature used for current and behavior policies.
        clip_epsilon: PPO action-probability ratio clipping radius.
        beta: Weight for exact categorical KL to a frozen reference distribution.
        reference_log_probs: Frozen full legal-action categorical log probabilities.

    Returns:
        Differentiable scalar loss.

    Raises:
        ValueError: If sample vectors are inconsistent or a configured KL lacks reference values.
    """
    import mlx.core as mx

    if (
        not (len(selected_indices) == len(old_log_probs) == len(advantages))
        or not selected_indices
    ):
        raise ValueError("PPO sample vectors must have equal nonzero lengths")
    if beta < 0:
        raise ValueError("KL beta must be nonnegative")
    if beta > 0 and reference_log_probs is None:
        raise ValueError(
            "A frozen reference distribution is required when beta is positive"
        )
    current = mlx_categorical_logprobs(scores, temperature)
    indices = mx.array(selected_indices)
    selected_current = mx.take(current, indices, axis=0)
    old = mx.array(old_log_probs, dtype=mx.float32)
    advantage_array = mx.array(advantages, dtype=mx.float32)
    ratio = mx.exp(selected_current - old)
    clipped = mx.clip(ratio, 1 - clip_epsilon, 1 + clip_epsilon)
    loss = -mx.mean(mx.minimum(ratio * advantage_array, clipped * advantage_array))
    if beta > 0:
        probs = mx.exp(current)
        kl = mx.sum(probs * (current - reference_log_probs))
        loss = loss + beta * kl
    return loss


def sample_actions(
    log_probs: list[float], samples: int, rng: random.Random
) -> list[int]:
    """Sample legal-action indices with replacement from their exact policy.

    Args:
        log_probs: Categorical log probabilities over all legal candidates.
        samples: Number of same-state policy draws.
        rng: Dedicated seeded random generator.

    Returns:
        Sampled candidate indices, with duplicates preserved.
    """
    if samples < 1 or not log_probs:
        raise ValueError("samples and legal-action count must be positive")
    weights = [math.exp(value) for value in log_probs]
    return rng.choices(range(len(weights)), weights=weights, k=samples)


def center_rewards(rewards: list[float], mode: str) -> list[float]:
    """Center same-board rewards and optionally normalize their spread.

    Args:
        rewards: Summed candidate reward for each sampled action.
        mode: none, group, or batch scaling.

    Returns:
        Centered advantages; with one prompt, batch and group scales coincide.
    """
    if not rewards:
        raise ValueError("At least one sampled reward is required")
    if mode not in ("none", "group", "batch"):
        raise ValueError("Unknown reward scaling mode")
    mean = statistics.fmean(rewards)
    centered = [reward - mean for reward in rewards]
    if mode == "none":
        return centered
    # One board is deliberately processed per optimizer step, so batch=group.
    std = math.sqrt(statistics.fmean(value * value for value in centered))
    return [value / std for value in centered] if std > 0 else centered


def clipped_surrogate(
    current_log_probs: list[float],
    old_log_probs: list[float],
    advantages: list[float],
    clip_epsilon: float,
) -> float:
    """Evaluate a sequence-level PPO clipped surrogate for categorical actions.

    Args:
        current_log_probs: Current categorical log probabilities for sampled actions.
        old_log_probs: Recorded behavior probabilities from before the update.
        advantages: Group-centered summed-reward advantages.
        clip_epsilon: PPO ratio clipping radius.

    Returns:
        Negative mean clipped policy objective.
    """
    if (
        not (len(current_log_probs) == len(old_log_probs) == len(advantages))
        or not advantages
    ):
        raise ValueError("PPO vectors must have equal nonzero lengths")
    losses = []
    for current, old, advantage in zip(
        current_log_probs, old_log_probs, advantages, strict=True
    ):
        ratio = math.exp(current - old)
        clipped_ratio = min(1 + clip_epsilon, max(1 - clip_epsilon, ratio))
        losses.append(-min(ratio * advantage, clipped_ratio * advantage))
    return statistics.fmean(losses)


def categorical_kl(
    current_log_probs: list[float], reference_log_probs: list[float]
) -> float:
    """Compute exact KL(current || frozen-reference) over legal actions."""
    if len(current_log_probs) != len(reference_log_probs) or not current_log_probs:
        raise ValueError(
            "Current and reference distributions must have equal nonzero lengths"
        )
    return sum(
        math.exp(current) * (current - reference)
        for current, reference in zip(
            current_log_probs, reference_log_probs, strict=True
        )
    )
