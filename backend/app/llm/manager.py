"""Own per-game settings, cancellation and stale response checks."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Callable

import httpx

from ..contracts import (
    ControlRequest,
    Direction,
    GameState,
    LLMCheckResponse,
    LLMSettingsRequest,
    LLMSettingsResponse,
    LLMStatus,
    MoveRequest,
    MoveResult,
)
from ..engine import legal_moves
from ..sessions import GameError, SessionStore
from .client import LLMFailure, ModelSettings, complete, resolve_completion_url

logger = logging.getLogger(__package__)


class LLMStaleResponse(Exception):
    """Signal inference completed after its observed game state changed."""


class LLMManager:
    """Manage model settings, requests, and automated runs per game."""

    def __init__(
        self,
        store: SessionStore,
        client_factory: Callable[..., httpx.AsyncClient] = httpx.AsyncClient,
    ) -> None:
        """Create a manager bound to a session store.

        Args:
            store: Source of authoritative game state and mutations.
            client_factory: Async HTTP client constructor, replaceable in tests.
        """
        self.store = store
        self.client_factory = client_factory
        self.settings: dict[str, ModelSettings] = {}
        self.statuses: dict[str, LLMStatus] = {}
        self._generations: dict[str, int] = {}
        self._jobs: dict[str, asyncio.Task[Any]] = {}
        self._run_tasks: dict[str, asyncio.Task[Any]] = {}
        self._retired_tasks: set[asyncio.Task[Any]] = set()
        self._job_lock = asyncio.Lock()
        self._closing = False

    def status(self, game_id: str) -> LLMStatus:
        """Return the stored status plus current task activity.

        Args:
            game_id: Game whose model status is requested.

        Returns:
            Current status snapshot.

        Raises:
            GameError: If the game does not exist.
        """
        self.store.state(game_id)  # preserve the API's game-not-found behavior
        current = self.statuses.get(game_id, LLMStatus())
        return current.model_copy(
            update={
                "configured": game_id in self.settings,
                "running": bool(
                    (task := self._run_tasks.get(game_id)) and not task.done()
                ),
                "busy": bool((task := self._jobs.get(game_id)) and not task.done()),
            }
        )

    async def on_control_change(self, game_id: str) -> None:
        """Invalidate inference that may have observed an older controller.

        Args:
            game_id: Game whose control changed.
        """
        await self._invalidate(game_id)

    async def shutdown(self) -> None:
        """Cancel and await active and recently retired model jobs.

        Returns:
            None.
        """
        self._closing = True
        tasks = list(set(self._jobs.values()) | self._retired_tasks)
        self._jobs.clear()
        self._run_tasks.clear()
        self._retired_tasks.clear()
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _invalidate(self, game_id: str) -> None:
        """Advance a game's generation and cancel its active request if needed.

        Args:
            game_id: Game whose pending response should become stale.
        """
        self._generations[game_id] = self._generations.get(game_id, 0) + 1
        task = self._jobs.pop(game_id, None)
        run_task = self._run_tasks.get(game_id)
        if run_task is task:
            self._run_tasks.pop(game_id, None)
        if task and task is not asyncio.current_task() and not task.done():
            task.cancel()
            self._retired_tasks.add(task)
            task.add_done_callback(self._retired_tasks.discard)

    def put_settings(
        self, game_id: str, request: LLMSettingsRequest
    ) -> LLMSettingsResponse:
        """Validate and save model settings while preserving an omitted key.

        Args:
            game_id: Game to configure.
            request: Settings submitted by the client.

        Returns:
            Public settings without the API key.

        Raises:
            GameError: If the game, model name, or URL is invalid.
        """
        self.store.state(game_id)

        url = request.url.strip()
        model = request.model.strip()
        if not model:
            raise GameError(422, "invalid_llm_settings", "Model name must not be empty")
        try:
            resolved = resolve_completion_url(url)
        except ValueError as exc:
            raise GameError(422, "invalid_llm_url", str(exc)) from exc

        previous = self.settings.get(game_id)
        api_key = (
            request.api_key
            if request.api_key is not None
            else (previous.api_key if previous else None)
        )
        settings = ModelSettings(
            url=url,
            resolved_url=resolved,
            model=model,
            api_key=api_key or None,
            max_tokens=request.max_tokens,
            token_limit_field=request.token_limit_field,
            timeout_seconds=request.timeout_seconds,
            delay_seconds=request.delay_seconds,
        )

        self.settings[game_id] = settings
        self.statuses[game_id] = self.statuses.get(game_id, LLMStatus()).model_copy(
            update={"error": None}
        )
        return settings.public()

    def get_settings(self, game_id: str) -> LLMSettingsResponse:
        """Return public settings for a configured game.

        Args:
            game_id: Game to inspect.

        Returns:
            Public model settings.

        Raises:
            GameError: If the game is missing or has no model configured.
        """
        self.store.state(game_id)

        settings = self.settings.get(game_id)
        if not settings:
            raise GameError(
                404, "llm_not_configured", "No model is configured for this game"
            )
        return settings.public()

    async def check(self, game_id: str) -> LLMCheckResponse:
        """Test inference and validate the returned action without moving tiles.

        Args:
            game_id: Game whose board supplies the test prompt.

        Returns:
            Model text and request latency.

        Raises:
            GameError: If the game or settings are missing, the request fails,
                or the returned action is invalid.
        """
        state = self.store.state(game_id)
        settings = self._require_settings(game_id)

        board = state.board
        legal = state.legal_moves
        if not legal:
            board = [[0] * 4 for _ in range(4)]
            board[1][1] = 2
            legal = legal_moves(board)

        await self._claim(game_id)
        started = time.perf_counter()
        logger.info("LLM check started game=%s", game_id)
        try:
            _, content = await complete(self.client_factory, settings, board, legal)
            logger.info(
                "LLM check succeeded game=%s latency_ms=%.0f",
                game_id,
                (time.perf_counter() - started) * 1000,
            )
            return LLMCheckResponse(
                ok=True,
                content=content,
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        except asyncio.CancelledError as exc:
            if self._closing:
                raise
            raise _api_error(
                "Model check was discarded because settings or control changed",
                409,
                "llm_response_discarded",
            ) from exc
        except LLMFailure as exc:
            logger.warning("LLM check failed game=%s: %s", game_id, exc.message)
            self._set_error(game_id, exc.message)
            raise _api_error(exc.message, 502) from exc
        finally:
            await self._release(game_id)

    async def step(self, game_id: str) -> MoveResult:
        """Ask the model for and apply one built-in-controller move.

        Args:
            game_id: Game to advance.

        Returns:
            Result of the applied move.

        Raises:
            GameError: If the model, controller, or game state prevents a move.
        """
        settings = self._require_settings(game_id)
        state = self.store.state(game_id)
        _require_builtin(state)

        await self._claim(game_id)
        was_paused = state.control.paused
        try:
            if was_paused:
                state = self.store.control(
                    game_id,
                    ControlRequest(
                        mode="builtin", paused=False, expected_revision=state.revision
                    ),
                )

            generation = self._generations.get(game_id, 0)
            started = time.perf_counter()
            action, content = await complete(
                self.client_factory, settings, state.board, state.legal_moves
            )
            self._assert_current(game_id, generation, state.revision)

            result = self.store.move(
                game_id,
                MoveRequest(
                    direction=action, expected_revision=state.revision, source="builtin"
                ),
            )
            self._set_success(
                game_id, content, action, (time.perf_counter() - started) * 1000
            )

            if was_paused:
                result.state = self.store.control(
                    game_id,
                    ControlRequest(
                        mode="builtin",
                        paused=True,
                        expected_revision=result.state.revision,
                    ),
                )
            return result
        except asyncio.CancelledError as exc:
            if self._closing:
                raise
            raise _api_error(
                "Model response was discarded because settings or control changed",
                409,
                "llm_response_discarded",
            ) from exc
        except LLMStaleResponse as exc:
            raise _api_error(str(exc), 409, "llm_response_discarded") from exc
        except GameError as exc:
            if exc.code in {
                "stale_revision",
                "wrong_controller",
                "paused",
                "game_over",
            }:
                raise _api_error(
                    "Model response was discarded because the game changed",
                    409,
                    "llm_response_discarded",
                ) from exc
            self._set_error(game_id, "Model request failed")
            raise
        except Exception as exc:
            message = (
                exc.message if isinstance(exc, LLMFailure) else _safe_game_error(exc)
            )
            self._pause_after_failure(game_id, message)
            if isinstance(exc, LLMFailure):
                raise _api_error(message, 502) from exc
            raise
        finally:
            await self._release(game_id)

    async def start_run(self, game_id: str) -> LLMStatus:
        """Start background play for an ongoing built-in-controlled game.

        Args:
            game_id: Game to advance in the background.

        Returns:
            Current model status.

        Raises:
            GameError: If settings or built-in control are unavailable.
        """
        settings = self._require_settings(game_id)
        state = self.store.state(game_id)
        _require_builtin(state)

        if state.status != "ongoing":
            return self.status(game_id)

        if state.control.paused:
            state = self.store.control(
                game_id,
                ControlRequest(
                    mode="builtin", paused=False, expected_revision=state.revision
                ),
            )

        await self._claim(game_id)
        self.statuses[game_id] = self.statuses.get(game_id, LLMStatus()).model_copy(
            update={"error": None}
        )
        generation = self._generations.get(game_id, 0)
        task = asyncio.create_task(
            self._run_loop(game_id, settings, generation), name=f"llm-run-{game_id}"
        )
        self._jobs[game_id] = task
        self._run_tasks[game_id] = task
        return self.status(game_id)

    async def pause(self, game_id: str) -> LLMStatus:
        """Cancel a running job and pause built-in control.

        Args:
            game_id: Game whose automated run should stop.

        Returns:
            Updated model status.

        Raises:
            GameError: If the game is not controlled by the built-in model.
        """
        state = self.store.state(game_id)
        if state.control.mode != "builtin":
            raise _api_error(
                "Game is not controlled by the built-in model",
                409,
                "wrong_control_source",
            )

        await self._invalidate(game_id)
        state = self.store.state(game_id)
        if state.control.mode == "builtin" and not state.control.paused:
            self.store.control(
                game_id,
                ControlRequest(
                    mode="builtin", paused=True, expected_revision=state.revision
                ),
            )

        status = self.statuses.get(game_id, LLMStatus()).model_copy(
            update={"error": None}
        )
        self.statuses[game_id] = status
        return self.status(game_id)

    async def _run_loop(
        self, game_id: str, settings: ModelSettings, generation: int
    ) -> None:
        """Apply model moves until paused, invalidated, or an error occurs.

        Args:
            game_id: Game to advance.
            settings: Settings captured when the run started.
            generation: Invalidation generation captured at start.
        """
        try:
            while not self._closing:
                state = self.store.state(game_id)
                if (
                    state.control.mode != "builtin"
                    or state.control.paused
                    or state.status != "ongoing"
                ):
                    return

                started = time.perf_counter()
                try:
                    action, content = await complete(
                        self.client_factory, settings, state.board, state.legal_moves
                    )
                    self._assert_current(game_id, generation, state.revision)

                    self.store.move(
                        game_id,
                        MoveRequest(
                            direction=action,
                            expected_revision=state.revision,
                            source="builtin",
                        ),
                    )
                    self._set_success(
                        game_id, content, action, (time.perf_counter() - started) * 1000
                    )
                except asyncio.CancelledError:
                    raise
                except LLMStaleResponse:
                    return
                except GameError as exc:
                    if exc.code in {
                        "stale_revision",
                        "wrong_controller",
                        "paused",
                        "game_over",
                    }:
                        return
                    message = _safe_game_error(exc)
                    self._pause_after_failure(game_id, message)
                    return
                except Exception as exc:
                    message = (
                        exc.message
                        if isinstance(exc, LLMFailure)
                        else _safe_game_error(exc)
                    )
                    self._pause_after_failure(game_id, message)
                    return
                if settings.delay_seconds:
                    await asyncio.sleep(settings.delay_seconds)
        finally:
            if self._jobs.get(game_id) is asyncio.current_task():
                self._jobs.pop(game_id, None)
            if self._run_tasks.get(game_id) is asyncio.current_task():
                self._run_tasks.pop(game_id, None)

    async def _claim(self, game_id: str) -> None:
        """Reserve a game for one in-flight model operation.

        Args:
            game_id: Game to reserve.

        Raises:
            GameError: If another model operation is still active.
        """
        async with self._job_lock:
            task = self._jobs.get(game_id)
            if task is not None and not task.done():
                raise _api_error(
                    "A model request is already active for this game", 409, "llm_busy"
                )
            self._jobs[game_id] = asyncio.current_task()  # type: ignore[assignment]

    async def _release(self, game_id: str) -> None:
        """Release the current task's model-operation reservation.

        Args:
            game_id: Game whose reservation should be released.
        """
        async with self._job_lock:
            if self._jobs.get(game_id) is asyncio.current_task():
                self._jobs.pop(game_id, None)

    def _assert_current(self, game_id: str, generation: int, revision: int) -> None:
        """Reject inference results produced from an obsolete game snapshot.

        Args:
            game_id: Game checked after inference.
            generation: Configuration/control generation observed before inference.
            revision: Game revision observed before inference.

        Raises:
            LLMStaleResponse: If settings, control, or game state changed.
        """
        if self._generations.get(game_id, 0) != generation:
            raise LLMStaleResponse(
                "Model response was discarded because settings or control changed"
            )
        state = self.store.state(game_id)
        if (
            state.revision != revision
            or state.control.mode != "builtin"
            or state.control.paused
            or state.status != "ongoing"
        ):
            raise LLMStaleResponse(
                "Model response was discarded because the game changed"
            )

    def _require_settings(self, game_id: str) -> ModelSettings:
        """Return configured settings or raise the public missing-settings error.

        Args:
            game_id: Game whose settings are required.

        Returns:
            Validated private settings.

        Raises:
            GameError: If the game has no configured model.
        """
        self.store.state(game_id)
        settings = self.settings.get(game_id)
        if not settings:
            raise _api_error(
                "No model is configured for this game", 404, "llm_not_configured"
            )
        return settings

    def _set_error(self, game_id: str, message: str) -> None:
        """Record a safe model error for status polling.

        Args:
            game_id: Game associated with the error.
            message: Safe error text.
        """
        self.statuses[game_id] = self.statuses.get(game_id, LLMStatus()).model_copy(
            update={"error": message}
        )

    def _set_success(
        self, game_id: str, content: str, action: Direction, latency: float
    ) -> None:
        """Record the latest successful response and action.

        Args:
            game_id: Game associated with the response.
            content: Normalized model response.
            action: Legal direction selected by the model.
            latency: Request duration in milliseconds.
        """
        self.statuses[game_id] = self.statuses.get(game_id, LLMStatus()).model_copy(
            update={
                "error": None,
                "last_response": content,
                "last_action": action,
                "last_latency_ms": latency,
            }
        )

    def _pause_after_failure(self, game_id: str, message: str) -> None:
        """Record a failed run and best-effort pause built-in control.

        Args:
            game_id: Game whose run failed.
            message: Safe error text to record.
        """
        self._set_error(game_id, message)
        try:
            state = self.store.state(game_id)
            if state.control.mode == "builtin" and not state.control.paused:
                self.store.control(
                    game_id,
                    ControlRequest(
                        mode="builtin", paused=True, expected_revision=state.revision
                    ),
                )
        except Exception as exc:
            # Pausing is best-effort; report failure without exposing exception details.
            logger.warning(
                "Could not pause game after model failure type=%s", type(exc).__name__
            )


def _api_error(message: str, status_code: int, code: str = "llm_error") -> GameError:
    """Build the domain exception used for model API failures."""
    return GameError(status_code, code, message)


def _require_builtin(state: GameState) -> None:
    """Require an ongoing game controlled by the built-in model."""
    if state.control.mode != "builtin":
        raise _api_error(
            "Game is not controlled by the built-in model", 409, "wrong_control_source"
        )
    if state.status != "ongoing":
        raise _api_error("Game is over", 409, "game_over")


def _safe_game_error(exc: Exception) -> str:
    """Translate internal game errors to non-sensitive model status text."""
    code = getattr(exc, "code", None)
    if code == "stale_revision":
        return "Model response was discarded because the game changed"
    if code in ("wrong_control_source", "paused", "game_over"):
        return "Model response was discarded because model control is no longer active"
    return "Model request failed"
