"""Shared types for the experiment data and evaluation interfaces."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, NotRequired, Protocol, TypedDict, runtime_checkable

Direction = Literal["up", "down", "left", "right"]
Board = list[list[int]]
DatasetSplit = Literal["train", "valid", "test"]


class Message(TypedDict):
    """One chat-template message."""

    role: Literal["system", "user", "assistant"]
    content: str


class DecisionRecord(TypedDict):
    """Canonical expert decision and its game provenance."""

    game_id: int
    move_number: int
    board: Board
    direction: Direction
    legal_moves: list[Direction]
    stage: int
    source_file: NotRequired[str]


class GitState(TypedDict):
    """Source revision and dirty-worktree status captured in a report."""

    commit: str
    dirty: bool


class TrainingRow(TypedDict):
    """Tokenization input containing one chat-formatted decision."""

    messages: list[dict[str, str]]


class GameResult(TypedDict):
    """Outcome and timing data for one evaluated game."""

    seed: int
    score: int
    max_tile: int
    moves: int
    status: Literal["failed", "game_over", "capped"]
    error: str | None
    mean_latency_seconds: float


class Policy(Protocol):
    """Policy interface shared by random, greedy, and model evaluators."""

    def choose(self, board: Board, legal: list[Direction]) -> Direction:
        """Choose one of the supplied legal directions."""


class RawGenerationPolicy(Policy, Protocol):
    """Policy that can also produce a raw assistant completion."""

    def generate_action(self, board: Board, legal: list[Direction]) -> str:
        """Generate an action completion for the supplied state."""


@runtime_checkable
class BatchPolicy(Policy, Protocol):
    """Policy that scores independent states in one model batch."""

    def choose_batch(self, boards: list[Board], legal: list[list[Direction]]) -> list[Direction]:
        """Return one action per state, preserving input order."""


@runtime_checkable
class BatchRawGenerationPolicy(BatchPolicy, RawGenerationPolicy, Protocol):
    """Batched policy with optional unconstrained generation diagnostics."""

    def generate_actions(self, boards: list[Board], legal: list[list[Direction]]) -> list[str]:
        """Return one raw completion per state, preserving input order."""


class ChatTokenizer(Protocol):
    """Subset of the tokenizer API used to encode assistant decisions."""

    eos_token_id: int | None

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        return_dict: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> Sequence[int]:
        """Apply the pinned chat template and optionally tokenize it."""

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool) -> str:
        """Decode a token sequence."""


class MetricsPlot(Protocol):
    """Optional live-plot callback accepted by the training metrics sink."""

    def update(self, event: str, info: dict[str, Any]) -> None:
        """Refresh figures after receiving a training metric event."""
