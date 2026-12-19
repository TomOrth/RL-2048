"""Select reproducible live-training starts with explicit game provenance."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from experiments.common import ROOT, file_hash, stable_seed
from experiments.grpo.collect import load_reserved_seeds
from experiments.openenv.game import Game2048
from app.engine import legal_moves


def _digest(value: Any) -> str:
    """Hash a JSON game record independently of object identity."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _protected() -> set[int]:
    """Return all development and final seeds reserved by the experiment."""
    return load_reserved_seeds()[0]


def training_group_seed(config: dict[str, Any], group_id: int) -> int:
    """Derive a deterministic training-only seed for one generation group."""
    root = config.get("run_seed", config.get("seed", 8192))
    if type(root) is not int or root < 0 or type(group_id) is not int or group_id < 0:
        raise ValueError("Live seeds and group IDs must be nonnegative integers")
    protected = _protected()
    nonce = 0
    while True:
        seed = stable_seed(root, "live-training-group-v1", group_id, nonce) % (2**31 - 1)
        if seed not in protected:
            return seed
        nonce += 1


def _validate_ancestors(start: dict[str, Any], protected: set[int]) -> list[int]:
    """Reject replay sources that originate in a protected evaluation game."""
    provenance = start.get("provenance")
    ancestors = provenance.get("ancestor_seeds") if isinstance(provenance, dict) else None
    if (not isinstance(ancestors, list) or not ancestors
            or any(type(seed) is not int or seed < 0 for seed in ancestors)):
        raise ValueError("Every live start requires nonempty training ancestor seeds")
    if protected.intersection(ancestors):
        raise ValueError("Live curriculum contains a reserved evaluation ancestor")
    return sorted(set(ancestors))


def load_external_curriculum(
    path: Path | str, reserved_seeds: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Replay teacher traces and validate their claimed reachable start boards.

    Args:
        path: JSON file with schema_version, solver name/version and records.
        reserved_seeds: Optional explicit protected set, primarily for tests.

    Returns:
        Nonterminal starts of at least tile 512, with source hashes and traces.

    Raises:
        ValueError: If provenance, a trace, or its claimed board is invalid.
    """
    source = Path(path)
    if not source.is_absolute():
        source = ROOT / source
    raw = json.loads(source.read_text())
    solver = raw.get("solver") if isinstance(raw, dict) else None
    if (not isinstance(raw, dict) or raw.get("schema_version") != 1
            or not isinstance(solver, dict)
            or any(not isinstance(solver.get(key), str) or not solver[key].strip() for key in ("name", "version"))
            or not isinstance(raw.get("records"), list) or not raw["records"]):
        raise ValueError("External curriculum requires a named/versioned solver and nonempty records")
    protected = _protected() if reserved_seeds is None else reserved_seeds
    starts: list[dict[str, Any]] = []
    seen: set[str] = set()
    source_hash = file_hash(source)
    for index, record in enumerate(raw["records"]):
        if not isinstance(record, dict):
            raise ValueError("External curriculum records must be objects")
        seed, actions = record.get("seed"), record.get("actions")
        if (type(seed) is not int or seed < 0 or seed in protected or not isinstance(actions, list)
                or not actions or len(actions) > 10000 or any(not isinstance(action, str) for action in actions)):
            raise ValueError("Teacher trace has an invalid or reserved seed or invalid actions")
        game = Game2048(max_moves=10001)
        observation = game.reset(seed=seed)
        for action in actions:
            observation = game.step(action)
        if (record.get("board") != observation["board"] or type(record.get("score")) is not int
                or record["score"] != observation["score"] or type(record.get("moves")) is not int
                or record["moves"] != len(actions)):
            raise ValueError("Teacher trace does not reproduce its claimed board, score and move count")
        if not observation["legal_moves"] or observation["max_tile"] < 512:
            raise ValueError("Teacher starts must be nonterminal and contain a tile of at least 512")
        board_hash = _digest(observation["board"])
        if board_hash in seen:
            continue
        seen.add(board_hash)
        starts.append({
            "board": observation["board"], "score": observation["score"], "moves": len(actions),
            "source": "teacher", "provenance": {
                "root_seed": seed, "ancestor_seeds": [seed], "solver": solver,
                "source_path": str(source.resolve()), "source_sha256": source_hash,
                "record_index": index, "trace_sha256": _digest(actions), "actions": actions,
            },
        })
    return starts


def _replay_starts(history: list[dict[str, Any]], recent: int, protected: set[int]) -> list[dict[str, Any]]:
    """Build a deduplicated pool from real nonterminal learner decision boards."""
    pool: dict[str, dict[str, Any]] = {}
    for group in history[-recent:]:
        start = group["start"]
        ancestors = _validate_ancestors(start, protected)
        group_seed = start["provenance"].get("group_seed")
        if type(group_seed) is not int or group_seed < 0 or group_seed in protected:
            raise ValueError("Replay group has an invalid or reserved spawn seed")
        ancestors = sorted(set([*ancestors, group_seed]))
        for episode in group["episodes"]:
            if episode.get("status") != "game_over":
                raise ValueError("Only completed learner games can supply curriculum starts")
            score = int(episode["score_start"])
            for index, transition in enumerate(episode["transitions"]):
                board = transition["board"]
                legal = transition["legal_actions"]
                # The authoritative wrapper validates tile values, dimensions and counters.
                verified = Game2048().reset(seed=group_seed, board=board, score=score)
                if legal != verified["legal_moves"] or not legal or transition["action"] not in legal:
                    raise ValueError("Learner replay transition contains an invalid legal-action record")
                board_hash = _digest(board)
                pool[board_hash] = {
                    "board": copy.deepcopy(board), "score": score, "moves": int(start.get("moves", 0)) + index,
                    "source": "learner_replay", "provenance": {
                        "root_seed": start["provenance"].get("root_seed", ancestors[0]),
                        "ancestor_seeds": ancestors, "parent_group_id": group["group_id"],
                        "parent_policy_version": group["policy_version"], "parent_member_id": episode["member_id"],
                        "transition_index": index, "parent_start_sha256": _digest(start),
                    },
                }
                delta = transition["score_delta"]
                if type(delta) is not int or delta < 0:
                    raise ValueError("Learner replay has an invalid merge score increment")
                score += delta
            if score != episode["score_end"]:
                raise ValueError("Learner replay merge increments do not match its final score")
    return list(pool.values())


def choose_start(config: dict[str, Any], group_id: int, history_groups: list[dict[str, Any]]) -> dict[str, Any]:
    """Choose six fresh and two stratified replay starts per eight-group block.

    An explicitly supplied teacher file replaces the last replay slot. Replay
    only selects starting states; every subsequent action is sampled live.
    """
    seed = training_group_seed(config, group_id)
    slot = group_id % 8
    recent = config.get("replay_recent_groups", 16)
    if type(recent) is not int or recent < 1:
        raise ValueError("replay_recent_groups must be a positive integer")
    selected: dict[str, Any] | None = None
    fallback: str | None = None
    external = config.get("external_curriculum")
    if slot == 7 and external:
        candidates = load_external_curriculum(external)
        selected = copy.deepcopy(candidates[(group_id // 8) % len(candidates)])
    elif slot in (6, 7):
        pool = _replay_starts(history_groups, recent, _protected())
        if pool:
            strata: dict[tuple[int, int], list[dict[str, Any]]] = {}
            for item in pool:
                values = [value for row in item["board"] for value in row]
                key = (max(values), values.count(0) // 4)
                strata.setdefault(key, []).append(item)
            ordered = sorted(strata)
            stratum = ordered[stable_seed(seed, "live-replay-stratum-v1") % len(ordered)]
            members = sorted(strata[stratum], key=lambda item: _digest(item["board"]))
            selected = copy.deepcopy(members[stable_seed(seed, "live-replay-board-v1") % len(members)])
        else:
            fallback = "empty_learner_snapshot_pool"
    if selected is None:
        game = Game2048()
        observation = game.reset(seed=seed)
        selected = {"board": observation["board"], "score": 0, "moves": 0, "source": "fresh",
                    "provenance": {"root_seed": seed, "ancestor_seeds": [seed]}}
        if fallback:
            selected["provenance"]["requested_source"] = "learner_replay"
            selected["provenance"]["fallback_reason"] = fallback
    selected["provenance"]["group_seed"] = seed
    _validate_ancestors(selected, _protected())
    if not legal_moves(selected["board"]):
        raise ValueError("A live training start must have legal moves")
    return selected
