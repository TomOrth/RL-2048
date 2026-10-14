"""Lightweight, deterministic 2048 game wrapper for local RL rollouts."""

from __future__ import annotations

import copy
from random import Random
from typing import Any, cast

from experiments import common as _common  # Adds the backend package path for shared engine imports.
from experiments.types import Board, Direction

from app.engine import legal_moves, max_tile, new_board, play, slide
from app.prompts import SYSTEM_PROMPT, messages

SNAPSHOT_SCHEMA_VERSION = 1
DEFAULT_MAX_MOVES = 10000
_DIRECTIONS = frozenset({"up", "down", "left", "right"})


class Game2048:
    """Mutable single-episode wrapper over the authoritative game engine.

    This core has no OpenEnv, model, or tensor-library dependency. Each instance
    owns its own :class:`random.Random`, board, and counters.
    """

    def __init__(self, max_moves: int = DEFAULT_MAX_MOVES) -> None:
        """Create a game wrapper without starting an episode.

        Args:
            max_moves: Safety cap. Reaching it marks the episode truncated.

        Raises:
            ValueError: If ``max_moves`` is not a positive integer.
        """
        if type(max_moves) is not int or max_moves < 1:
            raise ValueError("max_moves must be a positive integer")
        self.max_moves = max_moves
        self._rng = Random()
        self._seed: int | None = None
        self._episode_id: str | None = None
        self._board: Board = [[0] * 4 for _ in range(4)]
        self._score = 0
        self._moves = 0
        self._last_score_delta = 0
        self._last_pre_spawn_board: Board | None = None
        self._last_spawned_tile: dict[str, int] | None = None
        self._initialized = False

    def reset(
        self,
        seed: int | None = None,
        *,
        board: Board | None = None,
        score: int = 0,
        moves: int = 0,
        snapshot: dict[str, Any] | None = None,
        episode_id: str | None = None,
        max_moves: int | None = None,
    ) -> dict[str, Any]:
        """Start or restore an episode and return its initial observation.

        Passing ``snapshot`` restores the board, counters, move cap, and exact
        spawn RNG position. Passing ``board`` instead starts a branch from that
        board with a fresh ``Random(seed)`` stream, which is useful for matched
        counterfactual directions.

        Args:
            seed: Seed for a new episode or new board branch.
            board: Optional valid board to branch from.
            score: Starting score when ``board`` is supplied.
            moves: Starting move count when ``board`` is supplied.
            snapshot: JSON-safe state previously returned by :meth:`snapshot`.
            episode_id: Optional stable episode identifier.
            max_moves: Optional safety-cap override for the new episode.

        Returns:
            Initial observation with board, legal actions, state, and prompt.

        Raises:
            ValueError: If reset arguments or snapshot contents are invalid.
        """
        if episode_id is not None and not isinstance(episode_id, str):
            raise ValueError("episode_id must be a string or None")
        if snapshot is not None:
            if (board is not None or score != 0 or moves != 0 or seed is not None
                    or max_moves is not None):
                raise ValueError(
                    "snapshot cannot be combined with board, score, moves, seed, or max_moves"
                )
            self.restore(snapshot)
            if episode_id is not None:
                self._episode_id = episode_id
            self._last_score_delta = 0
            self._last_pre_spawn_board = None
            self._last_spawned_tile = None
            return self.observation()

        if seed is not None and (type(seed) is not int or seed < 0):
            raise ValueError("seed must be a nonnegative integer or None")
        if type(score) is not int or score < 0 or type(moves) is not int or moves < 0:
            raise ValueError("score and moves must be nonnegative integers")
        next_max_moves = self.max_moves
        if max_moves is not None:
            if type(max_moves) is not int or max_moves < 1:
                raise ValueError("max_moves must be a positive integer")
            next_max_moves = max_moves
        if moves > next_max_moves:
            raise ValueError("moves cannot exceed max_moves")
        if board is not None:
            _validate_board(board)
        if board is None and (score or moves):
            raise ValueError("score or moves require a supplied board")

        self.max_moves = next_max_moves
        self._seed = seed
        self._rng = Random(seed)
        self._episode_id = episode_id or (f"2048-{seed}" if seed is not None else "2048")
        if board is None:
            self._board = new_board(self._rng)
        else:
            self._board = _copy_board(board)
        self._score = score
        self._moves = moves
        self._last_score_delta = 0
        self._last_pre_spawn_board = None
        self._last_spawned_tile = None
        self._initialized = True
        return self.observation()

    def step(self, action: str | dict[str, Any]) -> dict[str, Any]:
        """Apply one legal direction and return the resulting observation.

        ``action`` may be a direction string or the strict JSON object
        ``{"direction": "left"}``. No code, aliases, repairs, or no-op moves are
        accepted. Validation completes before the engine or RNG can be mutated.

        Args:
            action: A legal direction or exact one-field JSON action.

        Returns:
            Observation after the slide and one random spawn.

        Raises:
            ValueError: If the action is malformed, unknown, or illegal.
            RuntimeError: If the game is uninitialized or already finished.
        """
        self._require_initialized()
        status = self._status()
        if status != "ongoing":
            raise RuntimeError(f"Cannot step a {status} episode; reset first")
        direction = _parse_action(action)
        legal = legal_moves(self._board)
        if direction not in legal:
            raise ValueError(f"Illegal or no-op direction {direction!r}; legal moves are {legal}")

        pre_spawn, _, _ = slide(self._board, direction)
        outcome = play(self._board, direction, self._rng)
        if not outcome.moved:
            # Defensive engine invariant; legal validation above should prevent this.
            raise RuntimeError("Authoritative engine returned a no-op for a legal direction")
        self._board = outcome.board
        self._score += outcome.score_delta
        self._moves += 1
        self._last_score_delta = outcome.score_delta
        self._last_pre_spawn_board = pre_spawn
        self._last_spawned_tile = (
            outcome.spawned_tile.model_dump(mode="json") if outcome.spawned_tile is not None else None
        )
        return self.observation()

    def step_json(self, action: dict[str, Any]) -> dict[str, Any]:
        """Step with the exact JSON action object used by the OpenEnv client."""
        return self.step(action)

    def observation(self) -> dict[str, Any]:
        """Return a fresh JSON-compatible view of the current episode."""
        self._require_initialized()
        legal = legal_moves(self._board)
        status = self._status()
        prompt_messages = messages(self._board, legal)
        return {
            "episode_id": self._episode_id,
            "board": _copy_board(self._board),
            "legal_moves": legal,
            "score": self._score,
            "score_delta": self._last_score_delta,
            "reward": float(self._last_score_delta),
            "max_tile": max_tile(self._board),
            "status": status,
            "done": status != "ongoing",
            "terminated": status == "game_over",
            "truncated": status == "capped",
            "moves": self._moves,
            "max_moves": self.max_moves,
            "pre_spawn_board": (
                _copy_board(self._last_pre_spawn_board)
                if self._last_pre_spawn_board is not None else None
            ),
            "spawned_tile": copy.deepcopy(self._last_spawned_tile),
            "prompt": prompt_messages[1]["content"],
            "messages": prompt_messages,
        }

    def snapshot(self) -> dict[str, Any]:
        """Capture a JSON-safe snapshot sufficient to resume exact gameplay.

        Returns:
            Snapshot containing board, score, move count, max-move cap, episode
            identity, root seed, and the complete spawn RNG state.
        """
        self._require_initialized()
        return {
            "schema_version": SNAPSHOT_SCHEMA_VERSION,
            "episode_id": self._episode_id,
            "seed": self._seed,
            "board": _copy_board(self._board),
            "score": self._score,
            "moves": self._moves,
            "max_moves": self.max_moves,
            "spawn_rng_state": _rng_state_to_json(self._rng.getstate()),
        }

    def restore(self, snapshot: dict[str, Any]) -> dict[str, Any]:
        """Restore an exact spawn-RNG state and all game counters.

        Args:
            snapshot: JSON-decoded value returned by :meth:`snapshot`.

        Returns:
            Current JSON-compatible observation.

        Raises:
            ValueError: If the snapshot schema or state is invalid.
        """
        if not isinstance(snapshot, dict) or snapshot.get("schema_version") != SNAPSHOT_SCHEMA_VERSION:
            raise ValueError("Unsupported or malformed game snapshot")
        board = snapshot.get("board")
        score = snapshot.get("score")
        moves = snapshot.get("moves")
        max_moves = snapshot.get("max_moves")
        seed = snapshot.get("seed")
        if type(score) is not int or score < 0 or type(moves) is not int or moves < 0:
            raise ValueError("Snapshot score and moves must be nonnegative integers")
        if type(max_moves) is not int or max_moves < 1 or moves > max_moves:
            raise ValueError("Snapshot max_moves must be positive and at least moves")
        if seed is not None and (type(seed) is not int or seed < 0):
            raise ValueError("Snapshot seed must be a nonnegative integer or null")
        _validate_board(board)
        try:
            rng_state = _rng_state_from_json(snapshot["spawn_rng_state"])
            rng = Random()
            rng.setstate(rng_state)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Snapshot has an invalid spawn RNG state") from error
        episode_id = snapshot.get("episode_id")
        if episode_id is not None and not isinstance(episode_id, str):
            raise ValueError("Snapshot episode_id must be a string or null")

        self._board = _copy_board(cast(Board, board))
        self._score = score
        self._moves = moves
        self.max_moves = max_moves
        self._seed = seed
        self._episode_id = episode_id
        self._rng = rng
        self._last_score_delta = 0
        self._last_pre_spawn_board = None
        self._last_spawned_tile = None
        self._initialized = True
        return self.observation()

    def branch(self, seed: int, *, max_moves: int | None = None) -> "Game2048":
        """Create an independent counterfactual from this board and counters.

        The returned game owns a fresh ``Random(seed)`` stream, independent of
        this instance and any other branch.

        Args:
            seed: New branch spawn RNG seed.
            max_moves: Optional cap override; defaults to this episode's cap.

        Returns:
            Independent game initialized with this board, score, and move count.
        """
        self._require_initialized()
        child = Game2048(max_moves=self.max_moves if max_moves is None else max_moves)
        child.reset(
            seed=seed, board=self._board, score=self._score, moves=self._moves,
            episode_id=f"{self._episode_id or '2048'}-branch-{seed}",
        )
        return child

    def close(self) -> None:
        """Release no-op local resources; provided for collector compatibility."""

    @property
    def state(self) -> dict[str, Any]:
        """Return the complete serializable snapshot for collector tooling."""
        return self.snapshot()

    @property
    def system_prompt(self) -> str:
        """Return the versioned shared game instruction used by SFT and eval."""
        return SYSTEM_PROMPT

    def _status(self) -> str:
        if not legal_moves(self._board):
            return "game_over"
        if self._moves >= self.max_moves:
            return "capped"
        return "ongoing"

    def _require_initialized(self) -> None:
        if not self._initialized:
            raise RuntimeError("Call reset() before using the game")


def _parse_action(action: str | dict[str, Any]) -> Direction:
    """Validate the exact action contract without executing or repairing it."""
    if isinstance(action, dict):
        if set(action) != {"direction"}:
            raise ValueError("JSON action must contain exactly one field: direction")
        action = action["direction"]
    if not isinstance(action, str) or action not in _DIRECTIONS:
        raise ValueError("Action direction must be up, down, left, or right")
    return cast(Direction, action)


def _validate_board(board: Any) -> None:
    """Validate the 4×4 board format accepted for reset and restoration."""
    if (not isinstance(board, list) or len(board) != 4
            or any(not isinstance(row, list) or len(row) != 4 for row in board)
            or any(type(value) is not int or value < 0 or (value and value & (value - 1))
                   for row in board for value in row)):
        raise ValueError("board must contain four rows of four zero/power-of-two integers")


def _copy_board(board: Board) -> Board:
    """Copy board rows to keep caller-owned lists isolated."""
    return [row[:] for row in board]


def _rng_state_to_json(state: object) -> list[Any]:
    """Convert Python's Random state tuple to nested JSON arrays."""
    version, internal, gauss = cast(tuple[int, tuple[int, ...], float | None], state)
    return [version, list(internal), gauss]


def _rng_state_from_json(state: Any) -> tuple[int, tuple[int, ...], float | None]:
    """Validate and convert a JSON-array Random state to its tuple form."""
    if (not isinstance(state, list) or len(state) != 3 or type(state[0]) is not int
            or not isinstance(state[1], list) or not all(type(x) is int for x in state[1])
            or (state[2] is not None and not isinstance(state[2], (int, float)))):
        raise ValueError("invalid random state")
    return (state[0], tuple(state[1]), float(state[2]) if state[2] is not None else None)
