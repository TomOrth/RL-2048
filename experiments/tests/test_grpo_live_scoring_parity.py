"""Compare batched live probabilities against the existing serial action scorer."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from experiments.common import ROOT
from experiments.grpo.live_policy import LivePolicy
from experiments.grpo.policy import HFContinuationPolicy
from experiments.grpo.tokenization import load_tokenizer
from app.engine import legal_moves


def test_actual_tokenizer_and_tiny_qwen_match_serial_json_eos_scores():
    path = ROOT / "artifacts/models/qwen3-1.7b-sft-2048"
    if not (path / "tokenizer.json").is_file():
        pytest.skip("The local SFT tokenizer artifact is absent")
    tokenizer = load_tokenizer(path)
    torch.manual_seed(113)
    model = transformers.Qwen3ForCausalLM(transformers.Qwen3Config(
        vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        max_position_embeddings=2048, tie_word_embeddings=False,
    ))
    live = LivePolicy(model, tokenizer, max_candidate_batch_size=3)
    reference = HFContinuationPolicy.__new__(HFContinuationPolicy)
    reference.torch, reference.model = torch, model
    reference.tokenizer, reference.device = tokenizer, torch.device("cpu")
    reference.max_candidate_batch_size = 4
    reference._initialize_scoring()
    boards = [
        [[2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 2]],
        [[512, 256, 2048, 1024], [32768, 16, 2, 2],
         [4096, 16384, 128, 8192], [64, 4, 32, 8]],
    ]
    actions = [legal_moves(board) for board in boards]
    actual = live.logprobs_batch(boards, actions)
    for board, legal, observed in zip(boards, actions, actual, strict=True):
        scores = reference.scores_reference(board, legal)
        expected = torch.tensor([scores[action] for action in legal]).log_softmax(0)
        torch.testing.assert_close(torch.tensor(observed), expected, atol=2e-5, rtol=2e-5)
        assert legal[max(range(len(legal)), key=lambda index: observed[index])] == max(legal, key=scores.__getitem__)
