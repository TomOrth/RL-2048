"""Opt-in upstream TRL GRPO and PEFT roundtrip checks on Apple Metal."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from experiments.common import ROOT
from experiments.grpo.train import build_training_objects, install_behavior_likelihood_recorder, verify_saved_adapter


def test_upstream_trl_mps_updates_and_reloads_adapter(tmp_path: Path) -> None:
    """Run the actual trainer with a tiny local Qwen model and a token reward."""
    if os.environ.get("RUN_TRL_MPS_RUNTIME_TESTS") != "1":
        pytest.skip("Set RUN_TRL_MPS_RUNTIME_TESTS=1 on a Metal host")
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.skip("PyTorch MPS is unavailable")
    from peft import PeftModel
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(2048)
    vocabulary = {token: index for index, token in enumerate([
        "<pad>", "<bos>", "<eos>", "<unk>", "system", "user", "assistant", "hi",
        "up", "down", "left", "right", "a", "b", "c", "d",
    ])}
    backend = Tokenizer(WordLevel(vocabulary, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, bos_token="<bos>", eos_token="<eos>",
        pad_token="<pad>", unk_token="<unk>",
        model_input_names=["input_ids", "attention_mask"],
    )
    tokenizer.chat_template = (
        "{% for message in messages %}{{ message['role'] + ' ' + message['content'] + ' ' }}"
        "{% endfor %}{% if add_generation_prompt %}assistant {% endif %}"
    )
    tokenizer.model_input_names = ["input_ids", "attention_mask"]
    source = tmp_path / "source"
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=len(vocabulary), hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        head_dim=8, max_position_embeddings=128, bos_token_id=1, eos_token_id=2,
        pad_token_id=0, tie_word_embeddings=True,
    ))
    model.save_pretrained(source)
    tokenizer.save_pretrained(source)
    config = json.loads((ROOT / "experiments/configs/grpo-trl-mps-corner.json").read_text())
    config.update(model_path=str(source), num_generations=4, gradient_accumulation_steps=4,
                  max_steps=2, max_prompt_length=64, max_completion_length=4,
                  logging_steps=1, save_steps=100, lora_rank=2, lora_alpha=2)
    prompts = [{"prompt": [{"role": "user", "content": "hi"}], "board_hash": str(index)}
               for index in range(4)]

    def token_reward(completions: Any, completion_ids: Any, **kwargs: Any) -> list[float]:
        del completions, kwargs
        return [float(ids[0]) for ids in completion_ids]

    trainer, _ = build_training_objects(config, prompts, [token_reward], tmp_path / "run")
    assert type(trainer).__module__ == "trl.trainer.grpo_trainer"
    assert trainer.accelerator.device.type == "mps"
    before = {name: value.detach().cpu().clone() for name, value in trainer.model.named_parameters()
              if value.requires_grad}
    assert before and all("lora_" in name for name in before)
    audit_path = tmp_path / "behavior.jsonl"
    install_behavior_likelihood_recorder(trainer, prompts, audit_path)
    trainer.train()
    assert trainer.state.global_step == 2
    assert any(not torch.equal(value.detach().cpu(), before[name])
               for name, value in trainer.model.named_parameters() if name in before)
    assert len(audit_path.read_text().splitlines()) == 4
    adapter = tmp_path / "adapter"
    trainer.save_model(str(adapter))
    assert verify_saved_adapter(trainer.model, adapter)["exact_tensor_match"] is True
    trainer.model.eval()
    ids = torch.tensor([[7, 8, 9]], device="mps")
    with torch.no_grad():
        expected = trainer.model(input_ids=ids).logits.cpu()
    restored = PeftModel.from_pretrained(
        AutoModelForCausalLM.from_pretrained(source, torch_dtype=torch.float32,
                                           attn_implementation="sdpa"), adapter
    ).to("mps").eval()
    with torch.no_grad():
        actual = restored(input_ids=ids).logits.cpu()
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
