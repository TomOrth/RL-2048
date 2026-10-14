"""Official OpenEnv action, observation, and state contracts for 2048."""

from __future__ import annotations

from typing import Any, Literal

from openenv.core.env_server import Action, Observation, State
from pydantic import Field

DirectionValue = Literal["up", "down", "left", "right"]
GameStatus = Literal["ongoing", "game_over", "capped"]


class GameAction(Action):
    """One strict legal direction action accepted by the game environment."""

    direction: DirectionValue = Field(description="Legal slide direction")


class GameObservation(Observation):
    """Public 2048 transition state returned after reset and every move."""

    episode_id: str | None = None
    board: list[list[int]]
    legal_moves: list[DirectionValue]
    score: int
    score_delta: int = 0
    max_tile: int
    status: GameStatus
    terminated: bool = False
    truncated: bool = False
    moves: int = 0
    max_moves: int
    pre_spawn_board: list[list[int]] | None = None
    spawned_tile: dict[str, int] | None = None
    prompt: str
    messages: list[dict[str, str]]


class GameState(State):
    """Serializable server state, including the full reset/branch snapshot."""

    board: list[list[int]]
    score: int
    moves: int
    max_tile: int
    max_moves: int
    status: GameStatus
    snapshot: dict[str, Any]
