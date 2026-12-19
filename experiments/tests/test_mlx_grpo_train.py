"""CPU-only tests for native MLX categorical GRPO math and config."""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path

import pytest

from experiments.grpo.mlx_inputs import load_config
from experiments.grpo.mlx_objective import (
    categorical_kl,
    center_rewards,
    clipped_surrogate,
    log_softmax,
    mlx_categorical_grpo_loss,
    mlx_categorical_logprobs,
    sample_actions,
)


def test_policy_normalizes_every_legal_candidate_at_action_temperature() -> None:
    """The legal action distribution is a categorical softmax over all scores."""
    log_probs = log_softmax([-2.0, -3.0, -4.0, -6.0], temperature=0.5)
    probs = [math.exp(value) for value in log_probs]
    assert len(probs) == 4
    assert sum(probs) == pytest.approx(1.0)
    assert probs[0] > probs[1] > probs[2] > probs[3]
    assert log_softmax([-2.0, -3.0], temperature=1.0) != pytest.approx(
        log_softmax([-2.0, -3.0], temperature=0.5)
    )


def test_sampling_is_seeded_with_replacement_and_keeps_duplicates() -> None:
    """Same-board GRPO draws use a reproducible categorical sampler."""
    probabilities = log_softmax([0.0, 0.0], temperature=1.0)
    first = sample_actions(probabilities, 8, random.Random(2048))
    second = sample_actions(probabilities, 8, random.Random(2048))
    assert first == second
    assert len(first) == 8
    assert len(set(first)) < len(first)


def test_reward_advantages_are_group_centered_and_scaling_is_explicit() -> None:
    """Centered summed rewards preserve signs and scaling mode behavior."""
    rewards = [1.0, 3.0, 3.0, 5.0]
    centered = center_rewards(rewards, "none")
    assert centered == [-2.0, 0.0, 0.0, 2.0]
    normalized = center_rewards(rewards, "group")
    assert sum(normalized) == pytest.approx(0.0)
    assert math.sqrt(sum(value * value for value in normalized) / len(normalized)) == pytest.approx(1.0)
    assert center_rewards([2.0, 2.0], "batch") == [0.0, 0.0]


def test_clipped_action_surrogate_uses_old_categorical_log_probability() -> None:
    """PPO clipping constrains the action-level probability ratio."""
    old = [math.log(0.25), math.log(0.25)]
    current = [math.log(0.5), math.log(0.125)]
    advantages = [1.0, -1.0]
    loss = clipped_surrogate(current, old, advantages, clip_epsilon=0.2)
    # Positive ratio 2 clips to 1.2; negative ratio .5 clips to .8.
    assert loss == pytest.approx(-0.2)


def test_exact_categorical_kl_is_zero_for_equal_distributions() -> None:
    """The optional KL term is computed over the entire legal action set."""
    current = log_softmax([1.0, -1.0, 0.5], temperature=1.0)
    assert categorical_kl(current, current) == pytest.approx(0.0, abs=1e-12)
    reference = log_softmax([0.0, 0.0, 0.0], temperature=1.0)
    assert categorical_kl(current, reference) > 0


def test_config_requires_fresh_games_and_supported_scaling(tmp_path: Path) -> None:
    """Reject CUDA-style or expert-data configuration for this trainer."""
    config = {
        "model_path": "model",
        "sft_adapter_path": "sft-adapter",
        "adapter_path": "output",
        "reward_data": "rewards",
        "expected_prompt_source": "openenv_fresh_games",
        "reward_condition": "score+corner",
        "run_name": "test",
        "seed": 2048,
        "num_generations": 8,
        "max_steps": 2,
        "learning_rate": 5e-6,
        "temperature": 1.0,
        "reward_scale_mode": "none",
        "beta": 0.0,
        "clip_epsilon": 0.2,
        "max_seq_length": 1024,
        "max_grad_norm": 1.0,
        "dtype": "float32",
        "save_steps": 1,
        "logging_steps": 1,
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    loaded = load_config(path)
    assert loaded["expected_prompt_source"] == "openenv_fresh_games"
    assert loaded["num_iterations"] == 2
    config["num_iterations"] = 3
    path.write_text(json.dumps(config))
    assert load_config(path)["num_iterations"] == 3
    config["num_iterations"] = 0
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="num_iterations"):
        load_config(path)
    config.pop("num_iterations")
    config["expected_prompt_source"] = "sft_expert_decisions"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="fresh OpenEnv"):
        load_config(path)


@pytest.mark.skipif(
    os.environ.get("RUN_MLX_RUNTIME_TESTS") != "1",
    reason="Set RUN_MLX_RUNTIME_TESTS=1 on an Apple Silicon host to run MLX autodiff tests",
)
def test_mlx_loss_optimizer_and_frozen_reference_path() -> None:
    """Exercise MLX autodiff, optimizer movement, clipping, and frozen-reference KL."""
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    optimizers = pytest.importorskip("mlx.optimizers")
    mlx_utils = pytest.importorskip("mlx.utils")

    class TinyCategoricalPolicy(nn.Module):  # type: ignore[misc, name-defined]
        """Two-action differentiable policy for a Metal runtime smoke test."""

        def __init__(self, values: list[float]) -> None:
            super().__init__()
            self.logits = mx.array(values, dtype=mx.float32)

        def __call__(self) -> object:
            return self.logits

    mx.random.seed(17)
    initial = TinyCategoricalPolicy([0.0, 0.0])
    frozen_old = [float(value) for value in mx.array([-math.log(2), -math.log(2)]).tolist()]
    frozen_reference = mlx_categorical_logprobs(
        mx.array([-0.2, -1.7], dtype=mx.float32), 1.0
    )
    mx.eval(frozen_reference)
    reference_before = [float(value) for value in frozen_reference.tolist()]

    # A first positive-reward update increases action zero above its old p=0.5.
    ppo_model = TinyCategoricalPolicy([0.0, 0.0])
    ppo_optimizer = optimizers.SGD(learning_rate=0.75)
    ppo_loss = lambda model: mlx_categorical_grpo_loss(
        model(), [0], [frozen_old[0]], [1.0],
        temperature=1.0, clip_epsilon=0.2,
    )
    ppo_value_and_grad = nn.value_and_grad(ppo_model, ppo_loss)
    first_loss, first_grad = ppo_value_and_grad(ppo_model)
    mx.eval(first_loss, first_grad)
    ppo_optimizer.update(ppo_model, first_grad)
    mx.eval(ppo_model.parameters(), ppo_optimizer.state)
    moved_log_probs = mlx_categorical_logprobs(ppo_model(), 1.0)
    mx.eval(moved_log_probs)
    ratio = math.exp(float(moved_log_probs[0].item()) - frozen_old[0])
    assert ratio > 1.2

    # The second frozen-behavior PPO update is beyond the clip boundary, so its
    # policy gradient is zero; this catches missing or ineffective clipping.
    clipped_loss, clipped_grad = nn.value_and_grad(
        ppo_model,
        lambda model: mlx_categorical_grpo_loss(
            model(), [0], [frozen_old[0]], [1.0],
            temperature=1.0, clip_epsilon=0.2,
        ),
    )(ppo_model)
    mx.eval(clipped_loss, clipped_grad)
    flat_grad = mlx_utils.tree_flatten(clipped_grad)
    clipped_grad_norm = math.sqrt(sum(float(mx.sum(value * value).item()) for _, value in flat_grad))
    assert clipped_grad_norm == pytest.approx(0.0, abs=1e-6)

    # A separate loss includes exact KL(current || frozen-reference). The
    # reference is a constant distribution and the update remains differentiable.
    kl_model = TinyCategoricalPolicy([0.0, 0.0])
    kl_optimizer = optimizers.SGD(learning_rate=0.1)
    kl_loss = lambda model: mlx_categorical_grpo_loss(
        model(), [0], [frozen_old[0]], [1.0],
        temperature=1.0, clip_epsilon=0.2, beta=0.3,
        reference_log_probs=frozen_reference,
    )
    kl_value_and_grad = nn.value_and_grad(kl_model, kl_loss)
    loss_before, kl_grad = kl_value_and_grad(kl_model)
    mx.eval(loss_before, kl_grad)
    grad_leaves = mlx_utils.tree_flatten(kl_grad)
    grad_norm = math.sqrt(sum(float(mx.sum(value * value).item()) for _, value in grad_leaves))
    assert math.isfinite(float(loss_before.item()))
    assert grad_norm > 0
    kl_optimizer.update(kl_model, kl_grad)
    mx.eval(kl_model.parameters(), kl_optimizer.state)
    post_kl_log_probs = mlx_categorical_logprobs(kl_model(), 1.0)
    mx.eval(post_kl_log_probs)
    assert [float(value) for value in frozen_reference.tolist()] == reference_before
    assert [float(value) for value in post_kl_log_probs.tolist()] != pytest.approx(frozen_old)
