"""Reject incorrect model/adapter lineage before a GRPO merge is attempted."""

import hashlib
import json

import pytest

from experiments.common import file_hash
from experiments.grpo.export import validate_export_inputs
from app.prompts import SYSTEM_PROMPT


def _inputs(tmp_path):
    model = tmp_path / "model"
    adapter = tmp_path / "adapter"
    model.mkdir()
    adapter.mkdir()
    (model / "config.json").write_text(json.dumps({"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]}))
    (model / "model.safetensors").write_bytes(b"sft-model-identity")
    (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"weight": "model.safetensors"}}))
    (model / "tokenizer.json").write_text("{}")
    (model / "chat_template.jinja").write_text("template")
    for name in ("adapter_model.safetensors", "adapter_config.json", "README.md"):
        (adapter / name).write_text(name)
    commit = {"checkpoint": "checkpoints/update-000064", "updates": 64,
              "adapter_sha256": {p.name: file_hash(p) for p in adapter.iterdir()}}
    evaluation = {"model_source": {"weight_sha256": {"model.safetensors": file_hash(model / "model.safetensors")},
                                  "config_sha256": file_hash(model / "config.json"),
                                  "tokenizer_sha256": file_hash(model / "tokenizer.json")},
                  "adapter_sha256": file_hash(adapter / "adapter_model.safetensors"),
                  "adapter_config_sha256": file_hash(adapter / "adapter_config.json"),
                  "evaluation_dtype": "float32", "summary": {"mean_score": 2748.96},
                  "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()}
    return model, adapter, evaluation, commit


def test_export_accepts_only_the_exact_evaluated_base_and_committed_adapter(tmp_path):
    args = _inputs(tmp_path)
    proof = validate_export_inputs(*args)
    assert proof["completed_updates"] == 64
    (args[0] / "model.safetensors").write_bytes(b"raw-qwen-or-wrong-sft")
    with pytest.raises(ValueError, match="Base weights"):
        validate_export_inputs(*args)


def test_export_rejects_another_adapter_even_if_base_is_correct(tmp_path):
    args = _inputs(tmp_path)
    (args[1] / "adapter_model.safetensors").write_bytes(b"other-adapter")
    with pytest.raises(ValueError, match="committed checkpoint"):
        validate_export_inputs(*args)


def test_export_rejects_a_checkpoint_that_was_not_evaluated(tmp_path):
    model, adapter, evaluation, commit = _inputs(tmp_path)
    evaluation["adapter_sha256"] = "another-evaluated-adapter"
    with pytest.raises(ValueError, match="evaluated candidate"):
        validate_export_inputs(model, adapter, evaluation, commit)
