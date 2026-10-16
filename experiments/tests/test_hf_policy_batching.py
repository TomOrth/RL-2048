"""Opt-in real Transformers cache, padding, and batching checks on MPS."""

from __future__ import annotations

import os
from typing import Any

import pytest

from experiments.common import ROOT
from experiments.grpo.policy import HFContinuationPolicy
from experiments.types import Board, Direction
from app.engine import legal_moves


class ByteChatTokenizer:
    """A prefix-preserving byte tokenizer with variable-length JSON targets."""

    eos_token_id = 1
    pad_token_id = 0

    def apply_chat_template(self, conversation: list[dict[str, str]], **kwargs: Any) -> list[int]:
        tokens: list[int] = []
        for item in conversation:
            text = item["role"] + "\n" + item["content"]
            tokens.extend(value + 3 for value in text.encode())
            if item["role"] == "assistant":
                tokens.append(self.eos_token_id)
            else:
                tokens.append(ord("\n") + 3)
        if kwargs.get("add_generation_prompt"):
            tokens.extend(value + 3 for value in b"assistant\n")
        return tokens

    def decode(self, tokens: list[int], **kwargs: Any) -> str:
        return bytes(value - 3 for value in tokens if value >= 3).decode()


def _tiny_policy(with_adapter: bool = False) -> HFContinuationPolicy:
    """Attach a real tiny Qwen3 model without downloading checkpoint artifacts."""
    if os.environ.get("RUN_TRL_MPS_RUNTIME_TESTS") != "1":
        pytest.skip("Set RUN_TRL_MPS_RUNTIME_TESTS=1 on a Metal host")
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.skip("PyTorch MPS is unavailable")
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(42)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=259, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        max_position_embeddings=4096, eos_token_id=1, pad_token_id=0,
        tie_word_embeddings=True,
    )).to("mps").eval()
    if with_adapter:
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(model, LoraConfig(r=2, lora_alpha=2, target_modules=["q_proj", "v_proj"]))
        with torch.no_grad():
            for name, value in model.named_parameters():
                if "lora_B" in name:
                    value.fill_(0.01)
        model.eval()
    policy = HFContinuationPolicy.__new__(HFContinuationPolicy)
    policy.torch = torch
    policy.model = model
    policy.tokenizer = ByteChatTokenizer()
    policy.device = torch.device("mps")
    policy.max_candidate_batch_size = 8
    policy._initialize_scoring()
    return policy


BOARDS: list[Board] = [
    [[2, 2, 4, 8], [0] * 4, [0] * 4, [0] * 4],
    [[2, 4, 8, 16], [4, 8, 16, 32], [8, 16, 32, 64], [0] * 4],
    [[0] * 4, [0] * 4, [0] * 4, [1024, 0, 0, 0]],
]


@pytest.mark.parametrize("with_adapter", [False, True])
def test_cached_batches_match_full_forward_with_padding_duplicates_and_chunks(with_adapter: bool) -> None:
    """Preserve JSON/EOS scores across unequal prefixes, legal sets, and target lengths."""
    policy = _tiny_policy(with_adapter)
    legal = [legal_moves(board) for board in BOARDS]
    assert len(set(map(len, legal))) >= 2
    expected = [policy.scores_reference(board, moves) for board, moves in zip(BOARDS, legal, strict=True)]
    batch = policy.scores_batch([*BOARDS, BOARDS[0]], [*legal, legal[0]])
    for scores, reference in zip(batch, [*expected, expected[0]], strict=True):
        assert scores == pytest.approx(reference, abs=1e-4, rel=0)
    assert policy.choose_batch(BOARDS, legal) == [
        max(moves, key=lambda move: scores[move]) for moves, scores in zip(legal, expected, strict=True)
    ]
    assert policy._system_cache.get_seq_length() == len(policy.system_tokens)
    batch[0][legal[0][0]] = 123.0
    assert policy.scores(BOARDS[0], legal[0]) == pytest.approx(expected[0], abs=1e-4, rel=0)
    # Force cache forks in another order; the shared system cache must stay immutable.
    policy._score_cache.clear()
    reverse = policy.scores_batch(list(reversed(BOARDS)), list(reversed(legal)))
    for scores, reference in zip(reverse, reversed(expected), strict=True):
        assert scores == pytest.approx(reference, abs=1e-4, rel=0)
    assert policy._system_cache.get_seq_length() == len(policy.system_tokens)


def test_prompt_cache_uses_one_state_prefill_and_one_candidate_forward() -> None:
    """Three boards need two bounded chunks plus a single system prefill."""
    policy = _tiny_policy()
    calls: list[tuple[int, int]] = []

    def record(_model: Any, args: Any, kwargs: Any) -> None:
        calls.append(tuple(kwargs["input_ids"].shape))

    hook = policy.model.register_forward_pre_hook(record, with_kwargs=True)
    legal = [legal_moves(board) for board in BOARDS]
    try:
        policy.scores_batch(BOARDS, legal)
        # Two boards per chunk: system, board tails, candidates, board tails, candidates.
        assert len(calls) == 5
        assert calls[0] == (1, len(policy.system_tokens))
        assert calls[1][0] == 2
        assert calls[2][0] == len(legal[0]) + len(legal[1])
        assert calls[3][0] == 1
        assert calls[4][0] == len(legal[2])
        before = len(calls)
        policy.scores_batch(BOARDS, legal)
        assert len(calls) == before
    finally:
        hook.remove()


def test_hf_batch_input_contract_is_checked_without_model_loading() -> None:
    """Reject malformed batch shapes before inference and allow empty batches."""
    policy = HFContinuationPolicy.__new__(HFContinuationPolicy)
    assert policy.scores_batch([], []) == []
    with pytest.raises(ValueError, match="same length"):
        policy.scores_batch(BOARDS, [])
    with pytest.raises(ValueError, match="legal action"):
        policy.scores_batch([BOARDS[0]], [[]])
