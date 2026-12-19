"""Expose model control through FastAPI."""

from __future__ import annotations

from typing import Callable

import httpx
from fastapi import APIRouter

from ..contracts import (
    LLMCheckResponse,
    LLMSettingsRequest,
    LLMSettingsResponse,
    LLMStatus,
    MoveResult,
)
from ..sessions import SessionStore
from .manager import LLMManager


def create_llm_router(
    store: SessionStore,
    client_factory: Callable[..., httpx.AsyncClient] = httpx.AsyncClient,
) -> tuple[APIRouter, LLMManager]:
    """Create model endpoints and their manager.

    Args:
        store: Session store shared with the game API.
        client_factory: Async HTTP client constructor.

    Returns:
        Router and manager to attach to the application.
    """
    router = APIRouter()
    manager = LLMManager(store, client_factory)

    @router.get("/api/games/{game_id}/llm/settings", response_model=LLMSettingsResponse)
    async def get_settings(game_id: str) -> LLMSettingsResponse:
        """Return public model settings for a game.

        Args:
            game_id: Game identifier.

        Returns:
            Public settings without the API key.
        """
        return manager.get_settings(game_id)

    @router.put("/api/games/{game_id}/llm/settings", response_model=LLMSettingsResponse)
    async def put_settings(
        game_id: str, request: LLMSettingsRequest
    ) -> LLMSettingsResponse:
        """Save model settings and invalidate jobs using the prior settings.

        Args:
            game_id: Game identifier.
            request: Replacement model settings.

        Returns:
            Public settings without the API key.
        """
        await manager._invalidate(game_id)
        return manager.put_settings(game_id, request)

    @router.get("/api/games/{game_id}/llm/status", response_model=LLMStatus)
    async def get_status(game_id: str) -> LLMStatus:
        """Return current model job status.

        Args:
            game_id: Game identifier.

        Returns:
            Current model status.
        """
        return manager.status(game_id)

    @router.post("/api/games/{game_id}/llm/check", response_model=LLMCheckResponse)
    async def check(game_id: str) -> LLMCheckResponse:
        """Check the configured model without applying a move.

        Args:
            game_id: Game identifier.

        Returns:
            Model response and latency.
        """
        return await manager.check(game_id)

    @router.post("/api/games/{game_id}/llm/step", response_model=MoveResult)
    async def step(game_id: str) -> MoveResult:
        """Apply one model-selected move.

        Args:
            game_id: Game identifier.

        Returns:
            Move result and updated state.
        """
        return await manager.step(game_id)

    @router.post("/api/games/{game_id}/llm/run", response_model=LLMStatus)
    async def run(game_id: str) -> LLMStatus:
        """Start a background model run.

        Args:
            game_id: Game identifier.

        Returns:
            Current model status.
        """
        return await manager.start_run(game_id)

    @router.post("/api/games/{game_id}/llm/pause", response_model=LLMStatus)
    async def pause(game_id: str) -> LLMStatus:
        """Pause built-in control and cancel its active model job.

        Args:
            game_id: Game identifier.

        Returns:
            Updated model status.
        """
        return await manager.pause(game_id)

    return router, manager
