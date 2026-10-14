"""Verify likelihood audit joins across equal completions and padded prompts."""

import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace

from experiments.grpo.train import install_behavior_likelihood_recorder


class Rows:
    """Minimal tensor boundary for testing audit serialization without Torch."""

    def __init__(self, values):
        self.values = values

    def detach(self):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.values

    def size(self, dim):
        assert dim == 1
        return len(self.values[0])


def test_behavior_audit_preserves_board_identity_and_masks(monkeypatch, tmp_path):
    output = {
        "prompt_ids": Rows([[0, 10, 11], [20, 21, 22], [0, 0, 30]]),
        "prompt_mask": Rows([[0, 1, 1], [1, 1, 1], [0, 0, 1]]),
        "completion_ids": Rows([[4, 5], [4, 5], [6, 0]]),
        "completion_mask": Rows([[1, 1], [1, 1], [1, 0]]),
    }
    inputs = [{"board_hash": board, "sample_id": str(index)}
              for index, board in enumerate(["board-a", "board-b", "board-c"])]

    def concatenate(tensors, dim):
        assert dim == 1
        return Rows([left + right for left, right in zip(
            tensors[0].values, tensors[1].values, strict=True)])

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cat=concatenate, no_grad=nullcontext))
    calls = []

    def score(model, ids, mask, logits_to_keep, batch_size):
        calls.append((model, ids.values, mask.values, logits_to_keep, batch_size))
        return Rows([[-0.1, -0.2], [-0.3, -0.4], [-0.5, -99]]), None

    trainer = SimpleNamespace(
        _generate_and_score_completions=lambda rows: output,
        _get_per_token_logps_and_entropies=score,
        model=object(), args=SimpleNamespace(per_device_train_batch_size=8),
        accelerator=SimpleNamespace(num_processes=1), temperature=1.0, top_p=1.0, top_k=0,
    )
    path = tmp_path / "likelihoods.jsonl"
    install_behavior_likelihood_recorder(trainer, [], path)
    assert trainer._generate_and_score_completions(inputs) is output
    audit = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["board_hash"] for row in audit] == ["board-a", "board-b", "board-c"]
    assert [row["prompt_token_ids"] for row in audit] == [[10, 11], [20, 21, 22], [30]]
    assert audit[0]["completion_token_ids"] == audit[1]["completion_token_ids"] == [4, 5]
    assert audit[0]["behavior_token_logprobs"] != audit[1]["behavior_token_logprobs"]
    assert audit[2]["completion_token_ids"] == [6]
    assert audit[2]["behavior_sequence_logprob"] == -0.5
    assert len(calls) == 1
