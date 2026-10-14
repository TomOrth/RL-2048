"""Official OpenEnv client for local or remote 2048 environment servers."""

from __future__ import annotations

from typing import Any, cast

from openenv.core.client_types import StepResult
from openenv.core.env_client import EnvClient

from experiments.openenv.models import GameAction, GameObservation, GameState


class TwentyFortyEightEnv(EnvClient[GameAction, GameObservation, GameState]):
    """Typed client that carries strict 2048 direction actions over OpenEnv."""

    def _step_payload(self, action: GameAction) -> dict[str, Any]:
        """Convert a validated direction action into the OpenEnv JSON body."""
        return {"direction": action.direction}

    def _parse_result(self, payload: dict[str, Any]) -> StepResult[GameObservation]:
        """Parse an OpenEnv reset/step response into official typed results."""
        raw_observation = payload.get("observation", payload)
        if not isinstance(raw_observation, dict):
            raise ValueError("OpenEnv response is missing an observation object")
        reward = payload.get("reward", raw_observation.get("reward"))
        done = payload.get("done", raw_observation.get("done", False))
        observation = GameObservation.model_validate({
            **raw_observation,
            "reward": reward,
            "done": done,
        })
        return StepResult(observation=observation, reward=reward, done=done)

    def _parse_state(self, payload: dict[str, Any]) -> GameState:
        """Parse an OpenEnv state response, including its RNG snapshot."""
        raw_state = payload.get("state", payload)
        if not isinstance(raw_state, dict):
            raise ValueError("OpenEnv response is missing a state object")
        return cast(GameState, GameState.model_validate(raw_state))
