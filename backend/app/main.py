"""FastAPI application for local 2048 games."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, cast

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response

from .contracts import (
    ControlRequest,
    CreateGameRequest,
    CreateGameResponse,
    GameState,
    MoveRequest,
    MoveResult,
)
from .sessions import GameError, GameHistory, SessionStore
from .llm.router import create_llm_router


def create_app(store: SessionStore | None = None) -> FastAPI:
    """Create the FastAPI application and its per-process game services.

    Args:
        store: Optional session store, useful for embedding and tests.

    Returns:
        Configured FastAPI application.
    """
    # Uvicorn configures its own loggers, not the application's root logger.
    # Leave an explicitly configured logging setup intact when embedded.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    game_store = store or SessionStore()
    llm_router, manager = create_llm_router(game_store)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        """Shut down outstanding model jobs when the application closes.

        Yields:
            Control to the application while it is serving requests.
        """
        yield
        await manager.shutdown()

    app = FastAPI(title="2048 Game API", lifespan=lifespan)
    app.state.store = game_store
    app.state.llm_manager = manager
    app.include_router(llm_router)

    @app.exception_handler(GameError)
    async def game_error_handler(_request: Request, exc: GameError) -> JSONResponse:
        """Translate domain errors into the public error response shape.

        Args:
            _request: Request that raised the error.
            exc: Domain error with an HTTP status and stable code.

        Returns:
            JSON error response.
        """
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.code, "message": exc.message}},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
        """Return concise validation errors without echoing submitted secrets.

        Args:
            _request: Request that failed validation.
            exc: FastAPI validation details.

        Returns:
            JSON error response with safe validation messages.
        """
        # Pydantic's default error body can echo submitted settings, including keys.
        messages = [f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}" for error in exc.errors()]

        return JSONResponse(
            status_code=422,
            content={"error": {"code": "invalid_request", "message": "; ".join(messages)}},
        )

    @app.get("/api/health")
    async def health() -> dict[str, str]:
        """Report that the API process is responding.

        Returns:
            A small status object.
        """
        return {"status": "ok"}

    @app.post("/api/games")
    async def create_game(request: CreateGameRequest | None = None) -> CreateGameResponse:
        """Create a game with the requested seed and controller.

        Args:
            request: Optional creation settings; defaults to a human game.

        Returns:
            Initial game state and the selected seed.
        """
        request = request or CreateGameRequest()

        return cast(SessionStore, app.state.store).create(seed=request.seed, mode=request.mode)

    @app.get("/api/games/{game_id}")
    async def get_game(game_id: str) -> GameState:
        """Return the current game snapshot.

        Args:
            game_id: Game identifier.

        Returns:
            Current game state.
        """
        return cast(SessionStore, app.state.store).state(game_id)

    @app.post("/api/games/{game_id}/moves")
    async def move(game_id: str, request: MoveRequest) -> MoveResult:
        """Apply a move if its source and expected revision are current.

        Args:
            game_id: Game identifier.
            request: Direction, source, and expected revision.

        Returns:
            Move outcome and updated state.
        """
        return cast(SessionStore, app.state.store).move(game_id, request)

    @app.put("/api/games/{game_id}/control")
    async def update_control(game_id: str, request: ControlRequest) -> GameState:
        """Change controller state and invalidate any stale model job.

        Args:
            game_id: Game identifier.
            request: Desired mode, pause state, and expected revision.

        Returns:
            Updated game state.
        """
        store_from_state = cast(SessionStore, app.state.store)
        before = store_from_state.state(game_id)
        state = store_from_state.control(game_id, request)

        if state.revision != before.revision:
            await manager.on_control_change(game_id)
        return state

    @app.get("/api/games/{game_id}/history")
    async def get_history(game_id: str) -> GameHistory:
        """Return the game's versioned move history.

        Args:
            game_id: Game identifier.

        Returns:
            Initial board, move records, and final state.
        """
        return cast(SessionStore, app.state.store).history(game_id)

    # Serve built frontend files when available. This fallback is deliberately
    # registered after API routes and keeps unknown /api paths as JSON 404s.
    dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
    if dist.is_dir():
        resolved_dist = dist.resolve()

        @app.get("/{path:path}", include_in_schema=False)
        async def frontend(path: str) -> Response:
            """Serve a built asset or the frontend entry point.

            Args:
                path: Requested path below the built frontend directory.

            Returns:
                Requested file, app entry point, or a JSON 404 response.
            """
            if path == "api" or path.startswith("api/"):
                return JSONResponse(status_code=404, content={"detail": "Not Found"})
            candidate = (resolved_dist / path).resolve()
            if candidate != resolved_dist and resolved_dist not in candidate.parents:
                return JSONResponse(status_code=404, content={"detail": "Not Found"})
            if candidate.is_file():
                return FileResponse(candidate)
            index = resolved_dist / "index.html"
            if index.is_file():
                return FileResponse(index)
            return JSONResponse(status_code=404, content={"detail": "Not Found"})

    return app


app = create_app()
