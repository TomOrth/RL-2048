"""Build and validate OpenAI-compatible move requests."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Literal
from urllib.parse import urlsplit, urlunsplit

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from ..contracts import (
    Direction,
    LLMSettingsResponse,
)
from ..prompts import messages

logger = logging.getLogger(__package__)


# Keep documentation outside this model: Pydantic adds class docstrings to the
# schema sent to the inference server, so a docstring would change the wire contract.
class _MoveResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    direction: Direction


def _response_format(legal: list[Direction]) -> dict[str, Any]:
    """Build an independent strict JSON Schema constrained to this board.

    Args:
        legal: Directions accepted on the current board.

    Returns:
        OpenAI-compatible strict JSON Schema response format.
    """
    schema = _MoveResponse.model_json_schema()
    schema["properties"]["direction"]["enum"] = list(legal)
    return {
        "type": "json_schema",
        "json_schema": {"name": "2048_move", "strict": True, "schema": schema},
    }


class LLMFailure(Exception):
    """Safe, user-facing inference failure."""

    def __init__(self, message: str):
        """Create a safe message suitable for status and API responses.

        Args:
            message: Client-safe explanation of the inference failure.
        """
        self.message = message
        super().__init__(message)


@dataclass(frozen=True)
class ModelSettings:
    """Validated model configuration retained privately for one game.

    Attributes:
        url: User-entered base or completions URL.
        resolved_url: Validated URL sent to the model server.
        model: Requested model name.
        api_key: Optional credential, never included in public responses.
        max_tokens: Configured output token limit.
        token_limit_field: OpenAI-compatible request field for that limit.
        timeout_seconds: HTTP request timeout.
        delay_seconds: Delay between automated moves.
    """

    url: str
    resolved_url: str
    model: str
    api_key: str | None
    max_tokens: int
    token_limit_field: Literal["max_completion_tokens", "max_tokens"]
    timeout_seconds: float
    delay_seconds: float

    def public(self) -> LLMSettingsResponse:
        """Return settings safe to expose through the API.

        Returns:
            Public settings with only a boolean indication of key presence.
        """
        return LLMSettingsResponse(
            url=self.url,
            resolved_url=self.resolved_url,
            model=self.model,
            api_key_configured=bool(self.api_key),
            max_tokens=self.max_tokens,
            token_limit_field=self.token_limit_field,
            timeout_seconds=self.timeout_seconds,
            delay_seconds=self.delay_seconds,
        )


async def complete(
    client_factory: Callable[..., httpx.AsyncClient],
    settings: ModelSettings,
    board: list[list[int]],
    legal: list[Direction],
) -> tuple[Direction, str]:
    """Request one move and validate its strict JSON response.

    Args:
        client_factory: Constructor for the HTTP client.
        settings: Validated model configuration.
        board: Board sent to the model.
        legal: Directions accepted for that board.

    Returns:
        Chosen legal direction and normalized JSON content.

    Raises:
        LLMFailure: If transport or response validation fails.
    """
    if not legal:
        raise LLMFailure("The game has no legal moves")

    headers = {"Content-Type": "application/json"}
    if settings.api_key:
        headers["Authorization"] = f"Bearer {settings.api_key}"
    payload: dict[str, Any] = {
        "model": settings.model,
        "messages": messages(board, legal),
        "stream": False,
        settings.token_limit_field: settings.max_tokens,
        "response_format": _response_format(legal),
    }

    logger.info(
        "LLM request endpoint=%s model=%s %s=%s timeout_seconds=%s",
        settings.resolved_url,
        settings.model,
        settings.token_limit_field,
        settings.max_tokens,
        settings.timeout_seconds,
    )
    try:
        async with client_factory(timeout=settings.timeout_seconds) as client:
            response = await client.post(
                settings.resolved_url, headers=headers, json=payload
            )
    except httpx.TimeoutException as exc:
        logger.warning("LLM transport timed out type=%s", type(exc).__name__)
        raise LLMFailure("Model request timed out") from exc
    except httpx.HTTPError as exc:
        # Do not surface exception strings, which may include request headers or credentials.
        logger.warning("LLM transport failed type=%s", type(exc).__name__)
        raise LLMFailure("Could not connect to the model server") from exc
    logger.info(
        "LLM HTTP response status=%s content_type=%s",
        response.status_code,
        response.headers.get("content-type", "unknown"),
    )
    if response.status_code >= 400:
        raise LLMFailure(_http_failure(response.status_code))

    return _parse_response(response, legal, settings.max_tokens)


def _parse_response(
    response: httpx.Response, legal: list[Direction], max_tokens: int
) -> tuple[Direction, str]:
    """Validate one completion against the directions available on this turn."""
    try:
        body = response.json()
    except (ValueError, TypeError) as exc:
        raise LLMFailure("Model server returned malformed JSON") from exc
    if (
        not isinstance(body, dict)
        or not isinstance(body.get("choices"), list)
        or not body["choices"]
    ):
        raise LLMFailure("Model server returned no completion choice")

    usage = body.get("usage")
    if isinstance(usage, dict):
        details = usage.get("completion_tokens_details")
        reasoning_tokens = (
            details.get("reasoning_tokens") if isinstance(details, dict) else None
        )
        completion_tokens = usage.get("completion_tokens")
        logger.info(
            "LLM token usage completion_tokens=%s reasoning_tokens=%s",
            completion_tokens if type(completion_tokens) is int else "unknown",
            reasoning_tokens if type(reasoning_tokens) is int else "unknown",
        )

    choice = body["choices"][0]
    if not isinstance(choice, dict):
        raise LLMFailure("Model server returned an unexpected completion shape")
    reason = choice.get("finish_reason")
    logger.info("LLM completion finish_reason=%s", reason)
    if reason == "length":
        raise LLMFailure(
            f"Model response was truncated by the token limit ({max_tokens}). "
            "Increase Token limit, save settings, and try again."
        )
    if reason == "content_filter":
        raise LLMFailure("The model response was blocked by a content filter")

    message = choice.get("message")
    if not isinstance(message, dict):
        raise LLMFailure("Model server returned an unexpected completion shape")
    if message.get("refusal"):
        raise LLMFailure("The model refused to choose a move")
    if message.get("tool_calls") or reason == "tool_calls":
        raise LLMFailure("The model returned a tool call instead of a move")

    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise LLMFailure("Model returned an empty or non-text response")
    try:
        move = _MoveResponse.model_validate_json(content, strict=True)
    except ValidationError as exc:
        logger.info("LLM response validation failed type=%s", type(exc).__name__)
        raise LLMFailure(
            "Model response must be a JSON object with one legal direction field"
        ) from exc

    action_text = move.direction
    if action_text not in legal:
        raise LLMFailure(f"Model chose illegal move: {action_text}")

    logger.info("LLM selected action=%s", action_text)
    return action_text, move.model_dump_json()


def resolve_completion_url(url: str) -> str:
    """Normalize a model base URL to a Chat Completions endpoint.

    Args:
        url: Absolute HTTP or HTTPS URL, with or without the endpoint path.

    Returns:
        URL ending in ``/chat/completions``.

    Raises:
        ValueError: If the URL is malformed or contains credentials, query, or
            fragment data.
    """
    try:
        parts = urlsplit(url)
        _ = parts.port  # Force validation of malformed ports before making a request.
    except ValueError as exc:
        raise ValueError("Model URL is invalid") from exc
    if parts.scheme not in ("http", "https") or not parts.netloc or not parts.hostname:
        raise ValueError("Model URL must be an absolute HTTP or HTTPS URL")
    if parts.username is not None or parts.password is not None:
        raise ValueError("Model URL must not contain credentials")
    if parts.query or parts.fragment:
        raise ValueError("Model URL must not contain a query string or fragment")
    path = parts.path.rstrip("/")
    if path.endswith("/chat/completions"):
        resolved_path = path
    else:
        resolved_path = f"{path}/chat/completions" if path else "/v1/chat/completions"
    return urlunsplit((parts.scheme, parts.netloc, resolved_path, "", ""))


def _http_failure(status: int) -> str:
    """Map an upstream status code to a safe user-facing message."""
    if status in (401, 403):
        return f"Model server rejected authentication (HTTP {status})"
    if status == 404:
        return "Model endpoint or configured model was not found (HTTP 404)"
    if status == 429:
        return "Model server rate limit reached (HTTP 429)"
    if status in (400, 422):
        return (
            f"Model server rejected the request (HTTP {status}); it may not support the requested JSON Schema "
            "or another request parameter"
        )
    if status >= 500:
        return f"Model server failed (HTTP {status})"
    return f"Model server rejected the request (HTTP {status})"
