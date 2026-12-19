"""Resumable complete-game collection with reward schema v1.

The trajectory reward is ``score_weight * score_gain / score_divisor`` plus
weighted averages of the pre-spawn corner and empty-cell features. Defaults are
score weight 1.0, divisor C=1164, corner weight 0.50, and emptiness weight 0.80.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import random
from pathlib import Path
from typing import Any, Callable, Protocol, cast

from app.engine import legal_moves
from experiments.grpo.rewards import board_features
from experiments.grpo.runtime import BudgetExceeded, atomic_json
from experiments.openenv.game import Game2048
from experiments.types import Board, Direction

SCHEMA_VERSION = 1
REWARD_SCHEMA = "live-trajectory-score-corner-emptiness-v1"
DEFAULT_REWARD_CONFIG = {
    "schema": REWARD_SCHEMA,
    "score_divisor": 1164.0,
    "score_weight": 1.0,
    "corner_weight": 0.50,
    "emptiness_weight": 0.80,
}


class BatchedLogprobPolicy(Protocol):
    """Policy that returns one token-log-probability per supplied legal action."""

    def logprobs_batch(
        self, boards: list[Board], legal_actions: list[list[Direction]],
    ) -> list[list[float]]:
        """Return token-sequence log probabilities aligned to each legal list."""
        ...


class RolloutCappedError(RuntimeError):
    """A group reached its safety cap and was quarantined from training."""


def collect_group(
    policy: BatchedLogprobPolicy,
    start: dict[str, Any],
    directory: Path,
    *,
    group_id: int,
    policy_version: int,
    group_size: int = 8,
    seed: int,
    max_moves: int = 10000,
    reward_config: dict[str, Any] | None = None,
    budget: Callable[[str, int], None] | None = None,
) -> dict[str, Any]:
    """Collect and durably checkpoint a batch of full games from one start.

    Every sibling shares the initial board and spawn seed. Policy samples use
    separate deterministic streams. The callable is invoked with the shared
    active frontier at each decision round; all actions at that frontier are
    scored in one policy batch. Reward schema ``live-trajectory-score-corner-
    emptiness-v1`` uses actual score gain scaled by ``score_weight / C`` with
    C=1164 by default, plus weighted means of the pre-spawn board features.
    """
    if type(group_id) is not int or group_id < 0:
        raise ValueError("group_id must be a nonnegative integer")
    if type(policy_version) is not int or policy_version < 0:
        raise ValueError("policy_version must be a nonnegative integer")
    if type(group_size) is not int or group_size < 1:
        raise ValueError("group_size must be a positive integer")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if type(max_moves) is not int or max_moves < 1:
        raise ValueError("max_moves must be a positive integer")
    normalized_start = _validate_start(start)
    rewards = _normalize_reward_config(reward_config)
    policy_identity = _policy_identity(policy)
    collector_source = inspect.getsourcefile(collect_group)
    if collector_source is None:
        raise RuntimeError("Cannot resolve source path for live collector identity")
    identity = {
        "schema_version": SCHEMA_VERSION,
        "group_id": group_id,
        "policy_version": policy_version,
        "group_size": group_size,
        "start": normalized_start,
        "start_sha256": _hash(normalized_start),
        "seed": seed,
        "max_moves": max_moves,
        "reward_config": rewards,
        "policy_identity": policy_identity,
        "collector_code_sha256": hashlib.sha256(Path(collector_source).read_bytes()).hexdigest(),
    }
    identity_hash = _hash(identity)
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "group.json"
    if manifest_path.exists():
        manifest = _read_checked(manifest_path)
        if manifest.get("identity") != identity or manifest.get("identity_sha256") != identity_hash:
            raise ValueError("Existing live group has changed identity")
    else:
        _write_checked(manifest_path, {"identity": identity, "identity_sha256": identity_hash})

    ready_path = root / "group-ready.json"
    if ready_path.exists():
        ready = _read_checked(ready_path)
        _validate_group_ready(ready, identity, identity_hash)
        return ready

    members = []
    for member_id in range(group_size):
        checkpoint_path = _member_path(root, member_id)
        cached_path = _completed_path(root, member_id)
        checkpoint = _read_checked(checkpoint_path) if checkpoint_path.exists() else None
        if checkpoint is not None:
            _validate_member(checkpoint, identity_hash, member_id)
            checkpoint_transitions = _read_member_transitions(
                root, identity_hash, member_id, checkpoint.get("transition_count"),
                checkpoint.get("last_transition_sha256"),
            )
        if cached_path.exists():
            cached = _read_checked(cached_path)
            _validate_member(cached, identity_hash, member_id)
            if cached["episode"]["status"] != "game_over":
                raise ValueError("Completed-game cache contains a nonterminal episode")
            if checkpoint is not None and (
                    checkpoint.get("status") != "game_over"
                    or checkpoint.get("transition_count") != cached.get("transition_count")
                    or checkpoint.get("last_transition_sha256") != cached.get("last_transition_sha256")
                    or checkpoint_transitions != cached["episode"].get("transitions")):
                raise ValueError("Completed-game cache disagrees with its member checkpoint")
            members.append(_restore_member(cached, max_moves))
        elif checkpoint is not None:
            state = _restore_member(checkpoint, max_moves, root, identity, identity_hash)
            if state["status"] == "game_over":
                _write_checked(cached_path, _completed_record(
                    identity_hash, member_id, state["episode"], state["last_transition_sha256"],
                ))
            members.append(state)
        else:
            new_game = Game2048(max_moves=max_moves)
            observation = new_game.reset(
                seed=seed,
                board=normalized_start["board"],
                score=normalized_start["score"],
                moves=0,
                episode_id=f"live-{group_id}-{member_id}",
            )
            policy_rng = random.Random(_member_policy_seed(seed, group_id, member_id))
            state = {
                "game": new_game,
                "observation": observation,
                "policy_rng": policy_rng,
                "transitions": [],
                "last_transition_sha256": None,
                "status": observation["status"],
                "episode": None,
            }
            if observation["status"] == "game_over":
                state["episode"] = _episode(identity, member_id, normalized_start, [],
                                             observation["score"])
            members.append(state)
            _persist_member(checkpoint_path, identity_hash, member_id, state)
            if state["status"] == "game_over":
                _write_checked(_completed_path(root, member_id),
                               _completed_record(identity_hash, member_id, state["episode"],
                                                 state["last_transition_sha256"]))

    unfinished = [state for state in members if state["status"] == "ongoing"]
    if budget is not None:
        for _ in unfinished:
            budget("trajectory_attempt", 1)
    scored_total_before = getattr(policy, "scored_candidate_tokens", None)

    while True:
        active = [state for state in members if state["status"] == "ongoing"]
        if not active:
            break
        boards = [state["observation"]["board"] for state in active]
        legal = [state["observation"]["legal_moves"] for state in active]
        logprobs = policy.logprobs_batch(boards, legal)
        if len(logprobs) != len(active):
            raise ValueError("Policy returned the wrong number of batched action distributions")
        scored_tokens = getattr(policy, "last_scored_tokens", 0)
        if callable(scored_tokens):
            scored_tokens = scored_tokens()
        cumulative_tokens = getattr(policy, "scored_candidate_tokens", None)
        if scored_tokens in (None, 0) and type(cumulative_tokens) is int:
            if type(scored_total_before) is int:
                scored_tokens = max(0, cumulative_tokens - scored_total_before)
            else:
                scored_tokens = cumulative_tokens
        if type(cumulative_tokens) is int:
            scored_total_before = cumulative_tokens
        if scored_tokens is None:
            scored_tokens = 0
        if type(scored_tokens) is not int or scored_tokens < 0:
            raise ValueError("policy.last_scored_tokens must be a nonnegative integer")
        if budget is not None:
            budget("scored_tokens", scored_tokens)
        for active_index, (state, moves, action_logprobs) in enumerate(
                zip(active, legal, logprobs, strict=True)):
            normalized = _normalize_logprobs(action_logprobs, len(moves))
            probabilities = [math.exp(value) for value in normalized]
            policy_rng = state["policy_rng"]
            policy_rng_before = _json_rng_state(policy_rng.getstate())
            selected_index = _sample_index(probabilities, policy_rng)
            action = moves[selected_index]
            game: Game2048 = state["game"]
            pre_move_snapshot = game.snapshot()
            transition = {
                "policy_version": policy_version,
                "group_id": group_id,
                "member_id": _member_id(members, state),
                "board": boards[active_index],
                "legal_actions": list(moves),
                "action": action,
                "old_log_prob": normalized[selected_index],
                "old_log_probs": normalized,
                "policy_rng_state_before": policy_rng_before,
                "policy_rng_state_after": _json_rng_state(policy_rng.getstate()),
                "spawn_rng_state": pre_move_snapshot["spawn_rng_state"],
                "score_before": state["observation"]["score"],
            }
            if budget is not None:
                budget("environment_move", 1)
            observation = game.step(action)
            transition.update({
                "score_delta": observation["score_delta"],
                "score_after": observation["score"],
                "corner": board_features(observation["pre_spawn_board"])["corner"],
                "emptiness": board_features(observation["pre_spawn_board"])["emptiness"],
                "pre_spawn_board": observation["pre_spawn_board"],
                "spawned_tile": observation["spawned_tile"],
            })
            transition_hash = _write_transition(
                root, identity_hash, _member_id(members, state), len(state["transitions"]),
                state["last_transition_sha256"], transition,
            )
            state["transitions"].append(transition)
            state["last_transition_sha256"] = transition_hash
            state["observation"] = observation
            state["status"] = observation["status"]
            if state["status"] == "game_over":
                state["episode"] = _episode(
                    identity, _member_id(members, state), normalized_start, state["transitions"],
                    observation["score"],
                )
            elif state["status"] == "capped":
                state["episode"] = _capped_episode(identity, _member_id(members, state), normalized_start,
                                                    observation["score"], state["transitions"])
            member_id = _member_id(members, state)
            checkpoint_path = _member_path(root, member_id)
            _persist_member(checkpoint_path, identity_hash, member_id, state)
            if state["status"] == "game_over":
                _write_checked(_completed_path(root, member_id),
                               _completed_record(identity_hash, member_id, state["episode"], transition_hash))

    capped = [state["episode"] for state in members
              if state["status"] == "capped"]
    if capped:
        raise RolloutCappedError(
            f"Group {group_id} quarantined: {len(capped)} member(s) reached max_moves={max_moves}"
        )
    episodes = [state["episode"] for state in members]
    if any(not episode or episode["status"] != "game_over" for episode in episodes):
        raise RuntimeError("Live group ended without every complete game")
    ready = {
        "schema_version": SCHEMA_VERSION,
        "group_id": group_id,
        "policy_version": policy_version,
        "group_size": group_size,
        "identity_sha256": identity_hash,
        "start": normalized_start,
        "episodes": episodes,
        "status": "group_ready",
    }
    _write_checked(ready_path, ready)
    return _read_checked(ready_path)


def _episode(identity: dict[str, Any], member_id: int, start: dict[str, Any],
             transitions: list[dict[str, Any]], score_end: int) -> dict[str, Any]:
    score_gain = score_end - start["score"]
    count = len(transitions)
    corner_mean = sum(item["corner"] for item in transitions) / count if count else 0.0
    emptiness_mean = sum(item["emptiness"] for item in transitions) / count if count else 0.0
    config = identity["reward_config"]
    score_component = config["score_weight"] * score_gain / config["score_divisor"]
    corner_component = config["corner_weight"] * corner_mean
    emptiness_component = config["emptiness_weight"] * emptiness_mean
    return {
        "member_id": member_id,
        "policy_version": identity["policy_version"],
        "status": "game_over",
        "reward": score_component + corner_component + emptiness_component,
        "score_start": start["score"],
        "score_end": score_end,
        "score_gain": score_gain,
        "moves": count,
        "components": {
            "score": score_component,
            "score_gain": score_gain,
            "corner_mean": corner_mean,
            "corner": corner_component,
            "emptiness_mean": emptiness_mean,
            "emptiness": emptiness_component,
        },
        "transitions": transitions,
    }


def _capped_episode(identity: dict[str, Any], member_id: int, start: dict[str, Any],
                    score_end: int, transitions: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "member_id": member_id,
        "policy_version": identity["policy_version"],
        "status": "capped",
        "score_start": start["score"],
        "score_end": score_end,
        "moves": len(transitions),
        "transitions": transitions,
    }


def _validate_start(start: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(start, dict):
        raise ValueError("start must be a mapping")
    board = start.get("board")
    if (not isinstance(board, list) or len(board) != 4
            or any(not isinstance(row, list) or len(row) != 4 for row in board)
            or any(type(value) is not int or value < 0 for row in board for value in row)):
        raise ValueError("start.board must be a 4-by-4 nonnegative integer board")
    if type(start.get("score")) is not int or start["score"] < 0:
        raise ValueError("start.score must be a nonnegative integer")
    if type(start.get("moves")) is not int or start["moves"] < 0:
        raise ValueError("start.moves must be a nonnegative integer")
    if not isinstance(start.get("source"), str) or not isinstance(start.get("provenance"), dict):
        raise ValueError("start requires source and provenance fields")
    return cast(dict[str, Any], json.loads(json.dumps(start, sort_keys=True, allow_nan=False)))


def _normalize_reward_config(value: dict[str, Any] | None) -> dict[str, Any]:
    if value is None:
        config = dict(DEFAULT_REWARD_CONFIG)
    else:
        config = dict(value)
        # Keep the runner's concise experiment-config spelling readable while
        # persisting the fully versioned reward definition in every artifact.
        if "schema" not in config and "scale" in config:
            scale = config.pop("scale")
            config["score_divisor"] = scale
            config["schema"] = REWARD_SCHEMA
    if config.get("schema") != REWARD_SCHEMA:
        raise ValueError(f"reward_config.schema must be {REWARD_SCHEMA!r}")
    config.setdefault("score_weight", 1.0)
    for name in ("score_divisor", "score_weight", "corner_weight", "emptiness_weight"):
        number = config.get(name)
        if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number):
            raise ValueError(f"reward_config.{name} must be finite")
        if (name == "score_divisor" and number <= 0) or (name != "score_divisor" and number < 0):
            raise ValueError(f"reward_config.{name} is out of range")
        config[name] = float(number)
    return config


def _policy_identity(policy: Any) -> dict[str, Any]:
    metadata = getattr(policy, "metadata", None)
    if callable(metadata):
        value = metadata()
        if not isinstance(value, dict):
            raise ValueError("policy.metadata() must return a mapping")
        return {"kind": "metadata", "sha256": _hash(value), "metadata": value}
    fingerprint = getattr(policy, "policy_hash", getattr(policy, "fingerprint", None))
    return {
        "kind": f"{type(policy).__module__}.{type(policy).__qualname__}",
        "fingerprint": fingerprint,
    }


def _normalize_logprobs(values: list[float], count: int) -> list[float]:
    if not isinstance(values, (list, tuple)) or len(values) != count:
        raise ValueError("Policy returned a distribution with the wrong legal-action count")
    scores = [float(value) for value in values]
    if any(not math.isfinite(value) for value in scores):
        raise ValueError("Policy action log probabilities must be finite")
    maximum = max(scores)
    normalizer = maximum + math.log(sum(math.exp(value - maximum) for value in scores))
    return [value - normalizer for value in scores]


def _sample_index(probabilities: list[float], rng: random.Random) -> int:
    target = rng.random()
    running = 0.0
    for index, probability in enumerate(probabilities):
        running += probability
        if target < running or index == len(probabilities) - 1:
            return index
    raise RuntimeError("Categorical sampling failed")


def _member_policy_seed(seed: int, group_id: int, member_id: int) -> int:
    value = f"live-policy-rng-v1:{seed}:{group_id}:{member_id}".encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "big")


def _hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _write_checked(path: Path, value: dict[str, Any]) -> None:
    payload = dict(value)
    payload.pop("artifact_sha256", None)
    payload["artifact_sha256"] = _hash(payload)
    atomic_json(path, payload)


def _read_checked(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read live rollout artifact {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Malformed live rollout artifact {path}")
    digest = value.get("artifact_sha256")
    payload = dict(value)
    payload.pop("artifact_sha256", None)
    if not isinstance(digest, str) or digest != _hash(payload):
        raise ValueError(f"Live rollout artifact checksum mismatch: {path}")
    return value


def _member_path(root: Path, member_id: int) -> Path:
    return root / "checkpoints" / f"member-{member_id:02d}.json"


def _completed_path(root: Path, member_id: int) -> Path:
    return root / "completed" / f"member-{member_id:02d}.json"


def _transition_dir(root: Path, member_id: int) -> Path:
    return root / "transitions" / f"member-{member_id:02d}"


def _transition_path(root: Path, member_id: int, transition_index: int) -> Path:
    return _transition_dir(root, member_id) / f"step-{transition_index:06d}.json"


def _member_id(members: list[dict[str, Any]], state: dict[str, Any]) -> int:
    return next(index for index, member in enumerate(members) if member is state)


def _persist_member(path: Path, identity_hash: str, member_id: int, state: dict[str, Any]) -> None:
    value = {
        "identity_sha256": identity_hash,
        "member_id": member_id,
        "status": state["status"],
        "environment_snapshot": state["game"].snapshot(),
        "observation": state["observation"],
        "transition_count": len(state["transitions"]),
        "last_transition_sha256": state["last_transition_sha256"],
        "policy_rng_state": _json_rng_state(state["policy_rng"].getstate()),
    }
    _write_checked(path, value)


def _completed_record(identity_hash: str, member_id: int, episode: dict[str, Any],
                      last_transition_sha256: str | None) -> dict[str, Any]:
    return {"identity_sha256": identity_hash, "member_id": member_id,
            "transition_count": len(episode["transitions"]),
            "last_transition_sha256": last_transition_sha256, "episode": episode}


def _validate_member(value: dict[str, Any], identity_hash: str, member_id: int) -> None:
    if value.get("identity_sha256") != identity_hash or value.get("member_id") != member_id:
        raise ValueError("Live rollout member artifact identity mismatch")


def _write_transition(root: Path, identity_hash: str, member_id: int, transition_index: int,
                      previous_hash: str | None, transition: dict[str, Any]) -> str:
    """Publish one immutable transition before advancing the member checkpoint."""
    path = _transition_path(root, member_id, transition_index)
    value = {"identity_sha256": identity_hash, "member_id": member_id,
             "transition_index": transition_index, "previous_sha256": previous_hash,
             "transition": transition}
    if path.exists():
        existing = _read_checked(path)
        if {key: item for key, item in existing.items() if key != "artifact_sha256"} != value:
            raise ValueError("Orphan live transition does not match deterministic replay")
        digest = existing.get("artifact_sha256")
        if not isinstance(digest, str):
            raise ValueError("Transition artifact is missing its checksum")
        return digest
    _write_checked(path, value)
    digest = _read_checked(path).get("artifact_sha256")
    if not isinstance(digest, str):
        raise ValueError("Transition artifact is missing its checksum")
    return digest


def _read_member_transitions(root: Path, identity_hash: str, member_id: int,
                             transition_count: Any, last_hash: Any) -> list[dict[str, Any]]:
    """Read and validate the append-only transition chain for one member."""
    if type(transition_count) is not int or transition_count < 0:
        raise ValueError("Live member checkpoint has an invalid transition cursor")
    if (transition_count == 0 and last_hash is not None) or (transition_count > 0 and not isinstance(last_hash, str)):
        raise ValueError("Live member checkpoint has an invalid transition hash")
    folder = _transition_dir(root, member_id)
    paths = sorted(folder.glob("step-*.json")) if folder.exists() else []
    indexes = set()
    for path in paths:
        try:
            indexes.add(int(path.stem.removeprefix("step-")))
        except ValueError as error:
            raise ValueError("Malformed live transition filename") from error
    if any(index > transition_count for index in indexes):
        raise ValueError("Live transition directory contains a record beyond its checkpoint cursor")
    previous_hash = None
    transitions = []
    for index in range(transition_count):
        path = _transition_path(root, member_id, index)
        record = _read_checked(path)
        if (record.get("identity_sha256") != identity_hash or record.get("member_id") != member_id
                or record.get("transition_index") != index
                or record.get("previous_sha256") != previous_hash
                or not isinstance(record.get("transition"), dict)):
            raise ValueError("Live transition chain identity or order mismatch")
        previous_hash = record["artifact_sha256"]
        transitions.append(record["transition"])
    if previous_hash != last_hash:
        raise ValueError("Live member transition cursor hash mismatch")
    # A crash after publishing a transition and before advancing the checkpoint
    # may leave exactly one valid orphan. The next deterministic move must match it.
    orphan_path = _transition_path(root, member_id, transition_count)
    if orphan_path.exists():
        orphan = _read_checked(orphan_path)
        if (orphan.get("identity_sha256") != identity_hash or orphan.get("member_id") != member_id
                or orphan.get("transition_index") != transition_count
                or orphan.get("previous_sha256") != previous_hash
                or not isinstance(orphan.get("transition"), dict)):
            raise ValueError("Orphan live transition does not match its checkpoint")
    return transitions


def _restore_member(value: dict[str, Any], max_moves: int, root: Path | None = None,
                    identity: dict[str, Any] | None = None,
                    identity_hash: str | None = None) -> dict[str, Any]:
    if "episode" in value and "environment_snapshot" not in value:
        episode = value["episode"]
        return {"status": episode["status"], "episode": episode,
                "transitions": episode["transitions"],
                "last_transition_sha256": value.get("last_transition_sha256")}
    if root is None or identity is None or identity_hash is None:
        raise ValueError("Member checkpoint restoration requires its collection identity")
    game = Game2048(max_moves=max_moves)
    observation = game.reset(snapshot=value["environment_snapshot"])
    policy_rng = random.Random()
    policy_rng.setstate(_tuple_rng_state(value["policy_rng_state"]))
    transitions = _read_member_transitions(
        root, identity_hash, value["member_id"], value.get("transition_count"),
        value.get("last_transition_sha256"),
    )
    status = value.get("status")
    if status not in {"ongoing", "game_over", "capped"}:
        raise ValueError("Live member checkpoint has invalid status")
    if len(transitions) != observation["moves"]:
        raise ValueError("Live member transition count disagrees with environment snapshot")
    episode = None
    if status == "game_over":
        episode = _episode(identity, value["member_id"], identity["start"], transitions, observation["score"])
    elif status == "capped":
        episode = _capped_episode(identity, value["member_id"], identity["start"], observation["score"], transitions)
    return {"game": game, "observation": observation, "policy_rng": policy_rng,
            "transitions": transitions, "status": status, "episode": episode,
            "last_transition_sha256": value.get("last_transition_sha256")}


def _validate_group_ready(ready: dict[str, Any], identity: dict[str, Any], identity_hash: str) -> None:
    if (ready.get("identity_sha256") != identity_hash
            or ready.get("group_id") != identity["group_id"]
            or ready.get("policy_version") != identity["policy_version"]
            or ready.get("group_size") != identity["group_size"]
            or ready.get("schema_version") != SCHEMA_VERSION
            or ready.get("start") != identity["start"]
            or ready.get("status") != "group_ready"
            or len(ready.get("episodes", [])) != identity["group_size"]
            or any(episode.get("status") != "game_over"
                   or episode.get("policy_version") != identity["policy_version"]
                   or episode.get("member_id") != index
                   for index, episode in enumerate(ready.get("episodes", [])) if isinstance(episode, dict))
            or any(not isinstance(episode, dict) for episode in ready.get("episodes", []))):
        raise ValueError("Group-ready record does not match current collection identity")


def _json_rng_state(state: tuple[Any, ...]) -> list[Any]:
    return [state[0], list(state[1]), state[2]]


def _tuple_rng_state(state: list[Any]) -> tuple[Any, ...]:
    if not isinstance(state, list) or len(state) != 3 or not isinstance(state[1], list):
        raise ValueError("Invalid policy RNG state in checkpoint")
    return (state[0], tuple(state[1]), state[2])
