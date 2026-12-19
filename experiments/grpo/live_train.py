"""Small action-level clipped update for complete live trajectory groups."""

from __future__ import annotations

import math
from typing import Any

from experiments.grpo.runtime import BudgetExceeded, check_work_budget


def update_group(
    policy: Any,
    group: dict[str, Any],
    optimizer: Any,
    *,
    microbatch_size: int = 8,
    normalization_moves: int = 256,
    clip_epsilon: float = 0.2,
    max_grad_norm: float = 1.0,
) -> dict[str, float | int | bool]:
    """Apply one clipped policy update over all eligible decisions in a group.

    Backward runs in transition chunks, while every chunk uses the same global
    denominator. The optimizer advances at most once, after all gradients are
    accumulated.
    """
    torch = policy.torch
    if type(microbatch_size) is not int or microbatch_size < 1:
        raise ValueError("microbatch_size must be a positive integer")
    if type(normalization_moves) is not int or normalization_moves < 1:
        raise ValueError("normalization_moves must be a positive integer")
    if clip_epsilon < 0 or max_grad_norm <= 0:
        raise ValueError("clip_epsilon must be nonnegative and max_grad_norm positive")
    episodes = group.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("Group must contain completed episodes")
    if group.get("status") not in (None, "group_ready"):
        raise ValueError("Only a group_ready record can be optimized")
    expected_version = group.get("policy_version")
    if expected_version is not None and (type(expected_version) is not int or expected_version < 0):
        raise ValueError("policy_version must be a nonnegative integer")
    expected_group_id = group.get("group_id")
    if expected_group_id is not None and (type(expected_group_id) is not int or expected_group_id < 0):
        raise ValueError("group_id must be a nonnegative integer")
    rewards = [float(episode["reward"]) for episode in episodes]
    if not all(math.isfinite(value) for value in rewards):
        raise ValueError("Episode rewards must be finite")
    group_size = int(group.get("group_size", len(episodes)))
    if group_size != len(episodes):
        raise ValueError("group_size must match the episode count")
    center = sum(rewards) / len(rewards)
    advantages = [value - center for value in rewards]
    observed_versions = set()
    transitions = []
    for episode_index, episode in enumerate(episodes):
        if episode.get("status") not in (None, "game_over"):
            raise ValueError("Only completed game_over episodes can be optimized")
        version = episode.get("policy_version")
        if version is not None:
            if type(version) is not int or version < 0:
                raise ValueError("Episode policy_version must be a nonnegative integer")
            observed_versions.add(version)
            if expected_version is not None and version != expected_version:
                raise ValueError("Episode policy_version differs from its group")
        episode_transitions = episode.get("transitions", [])
        if not isinstance(episode_transitions, list):
            raise ValueError("Episode transitions must be a list")
        for transition in episode_transitions:
            transition_version = transition.get("policy_version")
            if transition_version is not None:
                if type(transition_version) is not int or transition_version < 0:
                    raise ValueError("Transition policy_version must be a nonnegative integer")
                observed_versions.add(transition_version)
                if expected_version is not None and transition_version != expected_version:
                    raise ValueError("Transition policy_version differs from its group")
            if (expected_group_id is not None and transition.get("group_id") is not None
                    and transition["group_id"] != expected_group_id):
                raise ValueError("Transition group_id differs from its group")
            transitions.append((transition, advantages[episode_index]))
    if len(observed_versions) > 1:
        raise ValueError("A live update cannot mix policy versions")
    if not transitions:
        raise ValueError("Group contains no legal decisions")

    scored_before = int(getattr(policy, "scored_candidate_tokens", 0))
    prompt_scored_before = int(getattr(policy, "scored_prompt_tokens", 0))
    optimizer.zero_grad(set_to_none=True)
    denominator = float(group_size * normalization_moves)
    totals: dict[str, float] = {
        "loss": 0.0, "entropy": 0.0, "kl": 0.0, "ratio": 0.0,
        "clip_fraction": 0.0, "approx_kl": 0.0,
    }
    eligible = 0
    for start in range(0, len(transitions), microbatch_size):
        try:
            check_work_budget()
        except BudgetExceeded:
            optimizer.zero_grad(set_to_none=True)
            raise
        chunk = transitions[start:start + microbatch_size]
        boards = [item[0]["board"] for item in chunk]
        legal = [item[0]["legal_actions"] for item in chunk]
        current = policy.candidate_logprobs_batch(boards, legal)
        chunk_loss = None
        for (transition, advantage), log_probs in zip(chunk, current, strict=True):
            if not bool(torch.isfinite(log_probs).all()):
                raise FloatingPointError("Current action log probabilities contain nonfinite values")
            actions = transition["legal_actions"]
            action = transition["action"]
            try:
                action_index = actions.index(action)
            except ValueError as error:
                raise ValueError("Chosen action is not in its recorded legal_actions") from error
            old_chosen = float(transition["old_log_prob"])
            if not math.isfinite(old_chosen):
                raise ValueError("old_log_prob must be finite")
            selected = log_probs[action_index]
            log_ratio = selected - selected.new_tensor(old_chosen)
            ratio = log_ratio.exp()
            if not bool(torch.isfinite(ratio).all()):
                raise FloatingPointError("Current/behavior action ratio is nonfinite")
            adv = selected.new_tensor(advantage)
            clipped = ratio.clamp(1.0 - clip_epsilon, 1.0 + clip_epsilon)
            objective = torch.minimum(ratio * adv, clipped * adv)
            loss = -objective / denominator
            if not bool(torch.isfinite(loss).all()):
                raise FloatingPointError("Live policy loss is nonfinite")
            chunk_loss = loss if chunk_loss is None else chunk_loss + loss
            detached = log_probs.detach().float()
            probability = detached.exp()
            entropy = -(probability * detached).sum()
            totals["entropy"] += float(entropy.item())
            totals["ratio"] += float(ratio.detach().item())
            totals["clip_fraction"] += float((ratio.detach() != clipped.detach()).item())
            totals["approx_kl"] += float((old_chosen - selected.detach()).item())
            old_all = transition.get("old_log_probs")
            if old_all is not None:
                if len(old_all) != len(actions):
                    raise ValueError("old_log_probs must align with legal_actions")
                old = torch.as_tensor(old_all, dtype=detached.dtype, device=detached.device)
                if not bool(torch.isfinite(old).all()):
                    raise ValueError("old_log_probs must be finite")
                if abs(float(old.logsumexp(dim=0).item())) > 1e-4:
                    raise ValueError("old_log_probs must be normalized categorical log probabilities")
                if abs(float(old[action_index].item()) - old_chosen) > 1e-4:
                    raise ValueError("old_log_prob must match the selected entry in old_log_probs")
                exact_kl = (old.exp() * (old - detached)).sum()
                totals["kl"] += float(exact_kl.item())
            eligible += 1
        if chunk_loss is not None:
            if not bool(torch.isfinite(chunk_loss).all()):
                raise FloatingPointError("Accumulated microbatch loss is nonfinite")
            chunk_loss.backward()
            totals["loss"] += float(chunk_loss.detach().item())

    all_zero_advantage = all(value == 0.0 for value in advantages)
    if all_zero_advantage:
        optimizer.zero_grad(set_to_none=True)
        grad_norm = 0.0
        optimizer_stepped = False
    else:
        grad_norm_value = torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in policy.model.parameters() if parameter.requires_grad], max_grad_norm,
            error_if_nonfinite=True,
        )
        grad_norm = float(grad_norm_value.detach().item() if hasattr(grad_norm_value, "detach") else grad_norm_value)
        if not math.isfinite(grad_norm):
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("Live policy gradient norm is nonfinite")
        if grad_norm == 0.0:
            optimizer.zero_grad(set_to_none=True)
            optimizer_stepped = False
        else:
            try:
                check_work_budget()
            except BudgetExceeded:
                optimizer.zero_grad(set_to_none=True)
                raise
            optimizer.step()
            optimizer_stepped = True
    if eligible:
        for key in totals:
            if key != "loss":
                totals[key] /= eligible
    return {
        **totals,
        "moves": eligible,
        "group_reward_mean": center,
        "group_reward_spread": max(rewards) - min(rewards),
        "advantage_mean": sum(advantages) / len(advantages),
        "zero_spread": max(rewards) == min(rewards),
        "grad_norm": grad_norm,
        "optimizer_stepped": optimizer_stepped,
        "candidate_tokens_scored": int(getattr(policy, "scored_candidate_tokens", 0)) - scored_before,
        "prompt_tokens_scored": int(getattr(policy, "scored_prompt_tokens", 0)) - prompt_scored_before,
    }
