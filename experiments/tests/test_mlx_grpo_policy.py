"""Lightweight tests for MLX legal-action candidate preparation."""

from __future__ import annotations

import os
from typing import Any

import pytest

from experiments.grpo.mlx_policy import tokenize_candidates
from experiments.types import Board, Direction


class TinyTokenizer:
    """Small deterministic chat tokenizer for testing action boundaries."""

    eos_token_id = 0
    _tokens: dict[str, int] = {
        "up": 11,
        "down": 12,
        "left": 13,
        "right": 14,
    }

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        return_dict: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> list[int]:
        del tokenize, return_dict, enable_thinking
        prompt = [1, 2, 3, 4]
        if len(conversation) == 2 or add_generation_prompt:
            return prompt
        content = conversation[-1]["content"]
        direction = content.split('"')[3]
        return [*prompt, self._tokens[direction], self.eos_token_id]

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool) -> str:
        del skip_special_tokens
        inverse = {value: key for key, value in self._tokens.items()}
        direction = inverse[token_ids[0]]
        return f'{{"direction":"{direction}"}}'


BOARD: Board = [
    [2, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
]


def _mlx_or_skip() -> Any:
    """Import MLX in a test, skipping when a Metal device is unavailable."""
    if os.environ.get("RUN_MLX_RUNTIME_TESTS") != "1":
        pytest.skip("Set RUN_MLX_RUNTIME_TESTS=1 on a Metal host to run MLX tests")
    try:
        import mlx.core as mx
    except ImportError as error:
        pytest.skip(f"MLX runtime is unavailable: {error}")
    return mx


def test_tokenize_candidates_aligns_prompt_and_keeps_json_eos() -> None:
    legal: list[Direction] = ["left", "up", "right"]

    records = tokenize_candidates(TinyTokenizer(), BOARD, legal)

    assert [record.direction for record in records] == legal
    assert [record.prompt for record in records] == [[1, 2, 3, 4]] * 3
    assert [record.completion[-1] for record in records] == [0, 0, 0]
    assert [len(record.completion) for record in records] == [2, 2, 2]


def test_tokenize_candidates_rejects_empty_legal_set_and_length_overflow() -> None:
    with pytest.raises(ValueError, match="At least one legal action"):
        tokenize_candidates(TinyTokenizer(), BOARD, [])

    with pytest.raises(ValueError, match="exceeds max_length"):
        tokenize_candidates(TinyTokenizer(), BOARD, ["up"], max_length=5)


def test_candidate_scores_match_full_forward_and_keep_gradients() -> None:
    """Check selected-head scoring against the ordinary full model forward."""
    mx = _mlx_or_skip()

    from experiments.grpo.mlx_policy import candidate_scores

    class TinyBackbone:
        def __call__(self, input_ids: Any) -> Any:
            ids = input_ids
            return mx.eye(16)[ids]

    class TinyHead:
        def __init__(self) -> None:
            self.weight = mx.arange(16 * 16, dtype=mx.float32).reshape(16, 16) / 100

        def __call__(self, hidden: Any) -> Any:
            return hidden @ self.weight

    class TinyModel:
        def __init__(self) -> None:
            self.model = TinyBackbone()
            self.lm_head = TinyHead()
            self.args = type("Args", (), {"tie_word_embeddings": False})()

        def __call__(self, input_ids: Any) -> Any:
            return self.lm_head(self.model(input_ids))

    model = TinyModel()
    tokenizer = TinyTokenizer()
    legal: list[Direction] = ["up", "down"]
    actual = candidate_scores(model, tokenizer, BOARD, legal)

    expected = []
    for record in tokenize_candidates(tokenizer, BOARD, legal):
        input_ids = mx.array([record.prompt + record.completion[:-1]])
        logits = model(input_ids).astype(mx.float32)
        start = len(record.prompt) - 1
        logits = logits[:, start : start + len(record.completion), :]
        log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        targets = mx.array(record.completion)[None, :, None]
        expected.append(mx.take_along_axis(log_probs, targets, axis=-1).sum())
    expected_scores = mx.stack(expected)
    mx.eval(actual, expected_scores)
    assert actual.tolist() == pytest.approx(expected_scores.tolist(), abs=1e-6)

    def loss(weights: Any) -> Any:
        model.lm_head.weight = weights
        return mx.sum(candidate_scores(model, tokenizer, BOARD, legal))

    gradients = mx.grad(loss)(model.lm_head.weight)
    mx.eval(gradients)
    assert gradients.shape == model.lm_head.weight.shape
    assert float(mx.sum(mx.abs(gradients)).item()) > 0


@pytest.mark.parametrize("tie_embeddings", [True, False])
def test_candidate_scores_match_tiny_real_qwen3_forward(tie_embeddings: bool) -> None:
    """Verify target-position projection against MLX-LM's Qwen3 forward pass."""
    mx = _mlx_or_skip()
    qwen3 = pytest.importorskip("mlx_lm.models.qwen3")

    from experiments.grpo.mlx_policy import candidate_scores

    args = qwen3.ModelArgs(
        model_type="qwen3",
        hidden_size=8,
        num_hidden_layers=1,
        intermediate_size=16,
        num_attention_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=16,
        num_key_value_heads=1,
        max_position_embeddings=32,
        head_dim=4,
        tie_word_embeddings=tie_embeddings,
        rope_theta=10000.0,
    )
    model = qwen3.Model(args)
    tokenizer = TinyTokenizer()
    legal: list[Direction] = ["up", "right"]
    actual = candidate_scores(model, tokenizer, BOARD, legal)

    expected = []
    for record in tokenize_candidates(tokenizer, BOARD, legal):
        input_ids = mx.array([record.prompt + record.completion[:-1]])
        logits = model(input_ids).astype(mx.float32)
        start = len(record.prompt) - 1
        logits = logits[:, start : start + len(record.completion), :]
        log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        targets = mx.array(record.completion)[None, :, None]
        expected.append(mx.take_along_axis(log_probs, targets, axis=-1).sum())
    expected_scores = mx.stack(expected)
    mx.eval(actual, expected_scores)
    assert actual.tolist() == pytest.approx(expected_scores.tolist(), abs=1e-6)
