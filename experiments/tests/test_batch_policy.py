"""Tests for MLX policy batching that do not require loading MLX or a model."""

from __future__ import annotations

import math
import sys
import types
from copy import deepcopy
from types import SimpleNamespace
from typing import Any

import pytest

from experiments.evaluation.mlx_policy import MLXPolicy
from experiments.types import Board, Direction


class FakeArray:
    """Small nested-list tensor for exercising the scoring operations."""

    def __init__(self, data: Any):
        self.data = data

    def __getitem__(self, key: Any) -> FakeArray:
        if key == (..., None):
            return FakeArray([[[value] for value in row] for row in self.data])
        if key == (None, slice(None), None):
            return FakeArray([[[value] for value in self.data]])
        if key == (None, slice(None)):
            return FakeArray([self.data])
        if key == (slice(None), None):
            return FakeArray([[value] for value in self.data])
        if key == (slice(None), -1, slice(None)):
            return FakeArray([row[-1] for row in self.data])
        return FakeArray(self.data[key])

    def __sub__(self, other: FakeArray) -> FakeArray:
        return FakeArray(_zip_map(self.data, other.data, lambda left, right: left - right))

    def __mul__(self, other: FakeArray) -> FakeArray:
        return FakeArray(_zip_map(self.data, other.data, lambda left, right: left * right))

    def __lt__(self, other: FakeArray) -> FakeArray:
        if len(self.data) == 1 and len(other.data) > 1:
            left_rows = self.data * len(other.data)
        else:
            left_rows = self.data
        return FakeArray([
            [left < right[0] for left in left_row]
            for left_row, right in zip(left_rows, other.data)
        ])

    def astype(self, _dtype: Any) -> FakeArray:
        return self

    def squeeze(self, axis: int) -> FakeArray:
        assert axis == -1
        return FakeArray([[values[0] for values in row] for row in self.data])

    def sum(self, axis: int | tuple[int, ...] | None = None) -> FakeArray | FakeScalar:
        if axis is None:
            return FakeScalar(sum(_flatten(self.data)))
        assert axis in (1, (1, 2))
        if axis == 1:
            return FakeArray([sum(row) for row in self.data])
        return FakeArray([
            sum(value[0] for row in candidate for value in row)
            for candidate in self.data
        ])

    def tolist(self) -> Any:
        return self.data


class FakeScalar(float):
    """Scalar tensor result supporting the MLX ``item`` method."""

    def item(self) -> float:
        return float(self)


def _zip_map(left: Any, right: Any, operation: Any) -> Any:
    if isinstance(left, list):
        if isinstance(right, list) and len(right) == 1 and len(left) > 1:
            right = right * len(left)
        return [_zip_map(a, b, operation) for a, b in zip(left, right)]
    return operation(left, right)


def _flatten(value: Any) -> list[float]:
    if not isinstance(value, list):
        return [value]
    return [item for child in value for item in _flatten(child)]


class FakeMx:
    """Subset of MLX array helpers called by ``MLXPolicy`` scoring."""

    float32 = "float32"

    @staticmethod
    def array(value: Any) -> FakeArray:
        return FakeArray(value)

    @staticmethod
    def eval(_value: Any) -> None:
        return None

    @staticmethod
    def arange(length: int) -> FakeArray:
        return FakeArray(list(range(length)))

    @staticmethod
    def logsumexp(values: FakeArray, *, axis: int, keepdims: bool) -> FakeArray:
        assert axis == -1 and keepdims
        result = []
        for batch in values.data:
            batch_result = []
            for row in batch:
                maximum = max(row)
                batch_result.append([maximum + math.log(sum(math.exp(v - maximum) for v in row))])
            result.append(batch_result)
        return FakeArray(result)

    @staticmethod
    def take_along_axis(values: FakeArray, targets: FakeArray, *, axis: int) -> FakeArray:
        assert axis == -1
        return FakeArray([
            [[row[target[0]]] for row, target in zip(batch, target_batch)]
            for batch, target_batch in zip(values.data, targets.data)
        ])


class FakeCache:
    """Mutable single-state or merged cache with the MLX-LM merge protocol."""

    def __init__(self, history: list[int] | None = None, rows: list[list[int]] | None = None):
        self.history = list(history or [])
        self.rows = rows
        self.right_padding: list[int] = []

    @property
    def state(self) -> list[list[int]]:
        return self.rows if self.rows is not None else [self.history]

    @classmethod
    def merge(cls, caches: list[FakeCache]) -> FakeCache:
        return cls(rows=[cache.history.copy() for cache in caches])

    def prepare(self, *, lengths: list[int], right_padding: list[int]) -> None:
        assert all(length >= 0 for length in lengths)
        self.right_padding = right_padding

    def finalize(self) -> None:
        assert self.rows is not None
        self.rows = [
            row[:-padding] if padding else row
            for row, padding in zip(self.rows, self.right_padding)
        ]
        self.right_padding = []

    def extract(self, index: int) -> FakeCache:
        assert self.rows is not None
        return FakeCache(history=self.rows[index])


class FakeModel:
    """Produce deterministic logits while recording real batch dimensions."""

    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def __call__(self, tokens: FakeArray, *, cache: list[FakeCache]) -> FakeArray:
        rows = tokens.data
        self.batch_sizes.append(len(rows))
        layer_cache = cache[0]
        contexts = layer_cache.rows if layer_cache.rows is not None else [layer_cache.history]
        logits = []
        for context, sequence in zip(contexts, rows):
            context_logits = []
            prefix = context.copy()
            for token in sequence:
                seed = sum(prefix) % 29
                context_logits.append([
                    ((vocabulary_id * (seed + 1) + token * 3) % 101) / 10
                    for vocabulary_id in range(256)
                ])
                prefix.append(token)
            logits.append(context_logits)
        if layer_cache.rows is None:
            layer_cache.history.extend(rows[0])
        else:
            layer_cache.rows = [context + sequence for context, sequence in zip(contexts, rows)]
        return FakeArray(logits)


class FakeTokenizer:
    """Minimal chat template with a fixed system prefix and EOS token."""

    eos_token_id = 2

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        return_dict: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> list[int]:
        assert tokenize and not return_dict and not enable_thinking
        tokens = [1, 2]
        for message in conversation[1:]:
            if message["role"] == "user":
                tokens.extend([3, *(ord(char) for char in message["content"]), 4])
            else:
                tokens.extend([5, *(ord(char) for char in message["content"]), self.eos_token_id])
        if add_generation_prompt:
            tokens.append(5)
        return tokens

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = False) -> str:
        return "".join(chr(token_id) for token_id in token_ids)


def _policy() -> MLXPolicy:
    policy = MLXPolicy.__new__(MLXPolicy)
    policy.mx = FakeMx()
    policy.model = FakeModel()
    policy.tokenizer = FakeTokenizer()
    policy.system_tokens = [1, 2]
    policy.system_cache = [FakeCache(history=policy.system_tokens)]
    return policy


def test_scores_batch_matches_reference_and_batches_state_and_candidate_forwards() -> None:
    policy = _policy()
    boards: list[Board] = [
        [[2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
        [[0, 0, 4, 0], [2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
    ]
    legal: list[list[Direction]] = [["right", "down"], ["up", "left", "down"]]

    batched = policy.scores_batch(boards, legal)
    batch_sizes = policy.model.batch_sizes.copy()
    sequential = [policy.scores(board, directions) for board, directions in zip(boards, legal)]

    assert batched == pytest.approx(sequential)
    assert batch_sizes[0] == len(boards)
    assert batch_sizes[1] == sum(map(len, legal))
    assert policy.system_cache[0].history == [1, 2]


def test_choose_batch_keeps_the_first_legal_action_when_scores_tie(monkeypatch: pytest.MonkeyPatch) -> None:
    policy = _policy()
    rows = [{"left": 0.0, "up": 0.0}, {"down": -1.0, "right": -1.0}]
    monkeypatch.setattr(policy, "scores_batch", lambda _boards, _legal: rows)

    choices = policy.choose_batch(
        [[[0] * 4 for _ in range(4)], [[0] * 4 for _ in range(4)]],
        [["left", "up"], ["down", "right"]],
    )

    assert choices == ["left", "down"]


def test_generate_actions_uses_batch_decode_and_keeps_input_order(monkeypatch: pytest.MonkeyPatch) -> None:
    policy = _policy()
    calls: dict[str, Any] = {}

    def fake_batch_generate(
        model: Any,
        tokenizer: Any,
        prompts: list[list[int]],
        **kwargs: Any,
    ) -> Any:
        calls.update(model=model, tokenizer=tokenizer, prompts=prompts, **kwargs)
        return SimpleNamespace(texts=["second", "first"])

    mlx_lm = types.ModuleType("mlx_lm")
    setattr(mlx_lm, "batch_generate", fake_batch_generate)
    sample_utils = types.ModuleType("mlx_lm.sample_utils")
    setattr(sample_utils, "make_sampler", lambda **kwargs: kwargs)
    monkeypatch.setitem(sys.modules, "mlx_lm", mlx_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", sample_utils)

    boards: list[Board] = [[[0] * 4 for _ in range(4)], [[0] * 4 for _ in range(4)]]
    legal: list[list[Direction]] = [["up", "left"], ["down", "right"]]
    generated = policy.generate_actions(boards, legal)

    assert generated == ["second", "first"]
    assert calls["max_tokens"] == 64
    assert calls["sampler"] == {"temp": 0.0}
    assert calls["verbose"] is False
    assert len(calls["prompts"]) == len(boards)
    assert len(calls["prompt_caches"]) == len(boards)
    assert calls["prompt_caches"][0] is not calls["prompt_caches"][1]
