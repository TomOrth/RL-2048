"""Integration tests against the published OpenEnv SDK contracts."""

from __future__ import annotations

import pytest

pytest.importorskip("openenv")

from fastapi.testclient import TestClient
from pydantic import ValidationError
from openenv.core.env_server import Action, Environment, Observation, State

from experiments.openenv.client import TwentyFortyEightEnv
from experiments.openenv.environment import TwentyFortyEightEnvironment
from experiments.openenv.models import GameAction, GameObservation, GameState
from experiments.openenv.server import app


def test_models_and_environment_are_official_openenv_subclasses():
    assert issubclass(GameAction, Action)
    assert issubclass(GameObservation, Observation)
    assert issubclass(GameState, State)
    assert issubclass(TwentyFortyEightEnvironment, Environment)
    assert TwentyFortyEightEnvironment.SUPPORTS_CONCURRENT_SESSIONS is True
    assert isinstance(TwentyFortyEightEnv(base_url="http://127.0.0.1:1"), TwentyFortyEightEnv)


def test_official_client_hooks_parse_server_messages():
    client = TwentyFortyEightEnv(base_url="http://127.0.0.1:1")
    observation = TwentyFortyEightEnvironment().reset(seed=7)
    result = client._parse_result({
        "observation": observation.model_dump(mode="json"),
        "reward": observation.reward,
        "done": observation.done,
    })
    assert result.observation.board == observation.board
    assert result.reward == 0
    assert result.done is False
    state = TwentyFortyEightEnvironment()
    state.reset(seed=8)
    assert client._parse_state(state.state.model_dump(mode="json")).snapshot == state.state.snapshot
    assert client._step_payload(GameAction(direction="left")) == {"direction": "left"}


def test_action_model_rejects_unknown_code_fields_and_non_direction_values():
    with pytest.raises(ValidationError):
        GameAction.model_validate({"direction": "left", "code": "print('no')"})
    with pytest.raises(ValidationError):
        GameAction.model_validate({"direction": "__import__('os').system('id')"})


def test_inprocess_openenv_reset_step_state_and_score_reward():
    env = TwentyFortyEightEnvironment(max_moves=10)
    reset = env.reset(seed=27)
    assert reset.status == "ongoing"
    assert reset.reward == 0
    action = GameAction(direction=reset.legal_moves[0])
    result = env.step(action)
    assert result.score_delta == result.reward
    assert result.moves == 1
    state = env.state
    assert state.step_count == 1
    assert state.snapshot["spawn_rng_state"]


def test_concurrent_websocket_sessions_and_snapshot_restore_use_actual_server():
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as first, client.websocket_connect("/ws") as second:
            first.send_json({"type": "reset", "data": {"seed": 123}})
            first_initial = first.receive_json()["data"]["observation"]
            second.send_json({"type": "reset", "data": {"seed": 123}})
            second_initial = second.receive_json()["data"]["observation"]
            assert first_initial["board"] == second_initial["board"]

            first.send_json({"type": "step", "data": {"direction": first_initial["legal_moves"][0]}})
            first_after = first.receive_json()["data"]["observation"]
            assert first_after["moves"] == 1
            second.send_json({"type": "state"})
            second_state = second.receive_json()["data"]
            assert second_state["moves"] == 0
            assert second_state["board"] == second_initial["board"]

            first.send_json({"type": "state"})
            snapshot = first.receive_json()["data"]["snapshot"]
            next_direction = first_after["legal_moves"][0]
            first.send_json({"type": "step", "data": {"direction": next_direction}})
            expected = first.receive_json()["data"]["observation"]
            first.send_json({"type": "reset", "data": {"snapshot": snapshot}})
            restored = first.receive_json()["data"]["observation"]
            assert restored["board"] == first_after["board"]
            first.send_json({"type": "step", "data": {"direction": next_direction}})
            repeated = first.receive_json()["data"]["observation"]
            assert repeated["board"] == expected["board"]
            assert repeated["score"] == expected["score"]
            assert repeated["spawned_tile"] == expected["spawned_tile"]


def test_official_environment_can_continue_after_2048():
    env = TwentyFortyEightEnvironment()
    obs = env.reset(seed=5, board=[[2048, 2, 0, 0], [0] * 4, [0] * 4, [0] * 4])
    assert obs.max_tile == 2048
    result = env.step(GameAction(direction="right"))
    assert result.status == "ongoing"
    assert result.done is False
