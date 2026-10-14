"""Concurrent OpenEnv ASGI server for isolated 2048 episodes."""

from __future__ import annotations

import argparse

from openenv.core.env_server import create_app

from experiments.openenv.environment import TwentyFortyEightEnvironment
from experiments.openenv.models import GameAction, GameObservation, GameState

app = create_app(
    TwentyFortyEightEnvironment,
    GameAction,
    GameObservation,
    env_name="2048",
    max_concurrent_envs=64,
    state_cls=GameState,
)


def main() -> None:
    """Run the official OpenEnv FastAPI app with uvicorn."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--max-concurrent-envs", type=int, default=64)
    args = parser.parse_args()
    # The published create_app fixes its capacity at construction. A custom cap
    # is applied by a fresh app instance so server instances remain isolated.
    server_app = app
    if args.max_concurrent_envs != 64:
        server_app = create_app(
            TwentyFortyEightEnvironment,
            GameAction,
            GameObservation,
            env_name="2048",
            max_concurrent_envs=args.max_concurrent_envs,
            state_cls=GameState,
        )
    import uvicorn

    uvicorn.run(server_app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
