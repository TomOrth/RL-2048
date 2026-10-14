"""Official OpenEnv adapter around the lightweight authoritative game core."""

from __future__ import annotations

from typing import Any, cast

from openenv.core.env_server import Environment

from experiments.openenv.game import DEFAULT_MAX_MOVES, Game2048
from experiments.openenv.models import GameAction, GameObservation, GameState


class TwentyFortyEightEnvironment(Environment[GameAction, GameObservation, GameState]):
    """One isolated 2048 episode implementing OpenEnv's Environment contract."""

    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(self, max_moves: int = DEFAULT_MAX_MOVES) -> None:
        """Construct an independent episode manager for one OpenEnv session.

        Args:
            max_moves: Per-episode cap; reaching it is a truncation.
        """
        super().__init__()
        self._game = Game2048(max_moves=max_moves)

    def reset(
        self,
        seed: int | None = None,
        episode_id: str | None = None,
        **kwargs: Any,
    ) -> GameObservation:
        """Reset from a seed, supplied board, or exact JSON-safe snapshot.

        OpenEnv passes reset extension fields through ``kwargs``. Supported
        fields are ``board``, ``score``, ``moves``, ``snapshot``, and
        ``max_moves``; unknown reset fields fail explicitly.
        """
        supported = {"board", "score", "moves", "snapshot", "max_moves"}
        unknown = kwargs.keys() - supported
        if unknown:
            raise ValueError(f"Unsupported reset fields: {', '.join(sorted(unknown))}")
        observation = self._game.reset(seed, episode_id=episode_id, **kwargs)
        return cast(GameObservation, GameObservation.model_validate(observation))

    def step(
        self,
        action: GameAction,
        timeout_s: float | None = None,
        **kwargs: Any,
    ) -> GameObservation:
        """Apply one validated direction using the game-owned spawn RNG."""
        del timeout_s
        if kwargs:
            raise ValueError(f"Unsupported step fields: {', '.join(sorted(kwargs))}")
        observation = self._game.step({"direction": action.direction})
        return cast(GameObservation, GameObservation.model_validate(observation))

    @property
    def state(self) -> GameState:
        """Return official OpenEnv state including an exact-restoration snapshot."""
        snapshot = self._game.snapshot()
        observation = self._game.observation()
        return GameState(
            episode_id=observation["episode_id"],
            step_count=observation["moves"],
            board=observation["board"],
            score=observation["score"],
            moves=observation["moves"],
            max_tile=observation["max_tile"],
            max_moves=observation["max_moves"],
            status=observation["status"],
            snapshot=snapshot,
        )

    @property
    def game(self) -> Game2048:
        """Expose the isolated core to in-process rollout integrations."""
        return self._game
