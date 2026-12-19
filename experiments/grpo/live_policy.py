"""Exact legal-action scoring for live trajectory updates."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from experiments.common import ROOT
from experiments.grpo.config import resolve_path
from experiments.grpo.tokenization import load_tokenizer
from experiments.sft.tokenization import encode_example
from app.prompts import SYSTEM_PROMPT, messages
from experiments.types import Board, Direction


class LivePolicy:
    """A trainable causal LM exposed as a categorical legal-action policy.

    Candidate sequences are the exact compact JSON action followed by EOS. No
    model-dependent scores are cached, so every update sees current weights.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        device: str = "cpu",
        temperature: float = 1.0,
        max_candidate_batch_size: int = 32,
        max_seq_length: int = 1056,
    ) -> None:
        import torch

        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if type(max_candidate_batch_size) is not int or max_candidate_batch_size < 1:
            raise ValueError("max_candidate_batch_size must be a positive integer")
        self.torch = torch
        self.model = model
        self.policy_hash: str = ""
        self.trainable_parameter_dtype: str = "unknown"
        self.trainable_parameter_dtype_counts: dict[str, int] = {}
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.temperature = float(temperature)
        self.max_candidate_batch_size = max_candidate_batch_size
        self.max_seq_length = max_seq_length
        self.model.to(self.device)
        # Keep train mode so gradient checkpointing hooks remain active. Disable
        # dropout explicitly so collection and recomputation use one policy.
        self.model.train()
        for module in self.model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
        self.tokenizer.padding_side = "right"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.eos_token_id = self.tokenizer.eos_token_id
        if self.eos_token_id is None:
            raise ValueError("Tokenizer must define EOS")
        self.scored_candidate_tokens = 0
        self.scored_candidates = 0
        self.scored_prompt_tokens = 0
        self.last_scored_tokens = 0

    def _encode_candidates(
        self, board: Board, actions: list[Direction],
    ) -> list[tuple[list[int], list[int]]]:
        if not actions:
            raise ValueError("At least one legal action is required")
        prompt_messages = messages(board, actions)
        prompt = list(self.tokenizer.apply_chat_template(
            prompt_messages, tokenize=True, return_dict=False,
            add_generation_prompt=True, enable_thinking=False,
        ))
        system = list(self.tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}], tokenize=True,
            return_dict=False, add_generation_prompt=False, enable_thinking=False,
        ))
        if prompt[:len(system)] != system:
            raise ValueError("Candidate prompt differs from the non-thinking system prefix")
        result = []
        for action in actions:
            encoded, offset = encode_example(self.tokenizer, [
                *prompt_messages,
                {"role": "assistant", "content": json.dumps({"direction": action}, separators=(",", ":"))},
            ])
            if encoded[:offset] != prompt:
                raise ValueError("Candidate prompt prefix mismatch")
            completion = encoded[offset:]
            if not completion or completion[-1] != self.eos_token_id:
                raise ValueError("Candidate completion must end in EOS")
            if len(prompt) + len(completion) > self.max_seq_length:
                raise ValueError("Candidate exceeds configured max_seq_length")
            result.append((prompt, completion))
        return result

    def candidate_logprobs_batch(
        self, boards: list[Board], legal_actions: list[list[Direction]],
    ) -> list[Any]:
        """Return differentiable normalized log-probability tensors per state."""
        torch = self.torch
        if len(boards) != len(legal_actions):
            raise ValueError("Board and legal-action batches must have equal lengths")
        if not boards:
            self.last_scored_tokens = 0
            return []
        encoded = [self._encode_candidates(board, actions) for board, actions in zip(boards, legal_actions, strict=True)]
        flat = [(state, prompt, completion) for state, candidates in enumerate(encoded)
                for prompt, completion in candidates]
        raw_scores: list[Any] = [None] * len(flat)
        for start in range(0, len(flat), self.max_candidate_batch_size):
            batch = flat[start:start + self.max_candidate_batch_size]
            inputs, masks, targets = [], [], []
            for _, prompt, completion in batch:
                model_input = prompt + completion[:-1]
                inputs.append(model_input)
                masks.append([1] * len(model_input))
                targets.append(completion)
            width = max(map(len, inputs))
            target_width = max(map(len, targets))
            pad = self.tokenizer.pad_token_id
            padded = [[pad] * (width - len(row)) + row for row in inputs]
            attention_rows = [[0] * (width - len(row)) + mask for row, mask in zip(inputs, masks, strict=True)]
            attention = torch.tensor(attention_rows, dtype=torch.long, device=self.device)
            position_ids = attention.cumsum(-1) - 1
            position_ids.masked_fill_(attention == 0, 0)
            logits = self.model(
                input_ids=torch.tensor(padded, dtype=torch.long, device=self.device),
                attention_mask=attention,
                position_ids=position_ids,
                logits_to_keep=target_width,
                use_cache=False,
            ).logits
            for row_index, (_, _, completion) in enumerate(batch):
                target = torch.tensor(completion, dtype=torch.long, device=self.device)
                # Right-aligned prompts put each candidate's target suffix at
                # the end of the sequence. Keep the LM head's large vocabulary
                # tensor in its native dtype and cast only this row's suffix.
                suffix_logits = logits[row_index, -len(completion):, :].float()
                token_logps = suffix_logits.log_softmax(-1).gather(-1, target[:, None]).squeeze(-1)
                raw_scores[start + row_index] = token_logps.sum()
        result = []
        offset = 0
        for candidates in encoded:
            scores = torch.stack(raw_scores[offset:offset + len(candidates)]) / self.temperature
            result.append(scores.log_softmax(dim=0))
            offset += len(candidates)
        self.scored_candidates += len(flat)
        completion_tokens = sum(len(completion) for _, _, completion in flat)
        prompt_tokens = sum(len(prompt) for _, prompt, _ in flat)
        self.scored_candidate_tokens += completion_tokens
        self.scored_prompt_tokens += prompt_tokens
        # Collector budgets all tokens evaluated for each candidate, including
        # the repeated board prompt. `scored_candidate_tokens` stays a separate
        # completion-only counter for optimizer diagnostics.
        self.last_scored_tokens = completion_tokens + prompt_tokens
        return result

    def logprobs_batch(
        self, boards: list[Board], legal_actions: list[list[Direction]],
    ) -> list[list[float]]:
        """Return normalized categorical action log probabilities as Python floats."""
        with self.torch.no_grad():
            values = self.candidate_logprobs_batch(boards, legal_actions)
            return [row.detach().float().cpu().tolist() for row in values]


def fresh_lora_settings() -> dict[str, Any]:
    """Return zero-delta RL adapter settings, preserving the fused SFT policy."""
    return {"r": 16, "lora_alpha": 16, "target_modules": ["q_proj", "v_proj"],
            "lora_dropout": 0.0, "bias": "none", "init_lora_weights": True}


def load_live_policy(config: dict[str, Any]) -> LivePolicy:
    """Load CUDA/BF16 Unsloth, MPS/FP32, or CPU/FP32 diagnostics."""
    import torch
    backend = config.get("backend", "unsloth")
    device = config.get("device", "cuda")
    dtype_name = config.get("dtype", "bfloat16" if backend == "unsloth" else "float32")
    model_path = resolve_path(config.get("model_path", ROOT / "artifacts/models/qwen3-1.7b-sft-2048"))
    adapter_value = config.get("incoming_adapter_path", config.get("adapter_path"))
    adapter_path = resolve_path(adapter_value) if adapter_value is not None else None
    if adapter_path is None:
        torch.manual_seed(int(config.get("run_seed", 8192)))
    max_seq_length = int(config.get("max_seq_length", 1056))
    from experiments.grpo.train import _unsloth_adapter_compat_dir, _unsloth_tokenizer_compat_dir

    if backend == "unsloth":
        if device != "cuda" or dtype_name != "bfloat16":
            raise RuntimeError("Unsloth live training requires device='cuda' and dtype='bfloat16'")
        # Import Unsloth before any Transformers import so its patches initialize
        # before the model/tokenizer stack.
        from unsloth import FastLanguageModel
        from experiments.grpo.train import _require_pinned_unsloth_stack

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Live training requires a BF16-capable CUDA device")
        _require_pinned_unsloth_stack()
        with _unsloth_tokenizer_compat_dir(model_path) as tokenizer_dir:
            if adapter_path is not None:
                with _unsloth_adapter_compat_dir(adapter_path, model_path) as adapter_dir:
                    model, _ = FastLanguageModel.from_pretrained(
                        model_name=str(adapter_dir), tokenizer_name=str(tokenizer_dir),
                        max_seq_length=max_seq_length, load_in_4bit=False,
                        dtype=torch.bfloat16, fast_inference=False,
                        local_files_only=True, trust_remote_code=False,
                    )
            else:
                model, _ = FastLanguageModel.from_pretrained(
                    model_name=str(model_path), tokenizer_name=str(tokenizer_dir),
                    max_seq_length=max_seq_length, load_in_4bit=False,
                    dtype=torch.bfloat16, fast_inference=False,
                    local_files_only=True, trust_remote_code=False,
                )
        if adapter_path is None:
            model = FastLanguageModel.get_peft_model(
                model, **fresh_lora_settings(), use_gradient_checkpointing="unsloth",
                random_state=int(config.get("run_seed", 8192)),
            )
        FastLanguageModel.for_training(model)
        tokenizer = load_tokenizer(model_path)
    elif backend == "trl":
        if device not in ("cpu", "mps") or dtype_name != "float32":
            raise RuntimeError("The TRL live backend requires device='cpu' or 'mps' and dtype='float32'")
        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS live training requires an available Apple Silicon Metal device")
        from peft import PeftModel, LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM

        if adapter_path is not None:
            model, tokenizer = _load_hf_model_with_adapter(
                AutoModelForCausalLM, PeftModel, model_path, adapter_path, torch.float32,
                _unsloth_adapter_compat_dir,
            )
        else:
            tokenizer = load_tokenizer(model_path)
            model = AutoModelForCausalLM.from_pretrained(
                model_path, local_files_only=True, torch_dtype=torch.float32,
                attn_implementation="sdpa", trust_remote_code=False, device_map=None,
            )
            model = get_peft_model(model, LoraConfig(**fresh_lora_settings(), task_type="CAUSAL_LM"))
    else:
        raise ValueError("Live policy backend must be 'unsloth' or 'trl'")

    # The custom optimizer path does not use Unsloth's GRPOTrainer wrapper.
    # Ensure the loaded or freshly initialized adapter is the only trainable set.
    dtype_info = _prepare_trainable_lora_parameters(model, torch)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    policy = LivePolicy(
        model, tokenizer, device=device, temperature=float(config.get("action_temperature", 1.0)),
        max_candidate_batch_size=int(config.get("max_candidate_batch_size", 32)),
        max_seq_length=max_seq_length,
    )
    policy.trainable_parameter_dtype = dtype_info["dtype"]
    policy.trainable_parameter_dtype_counts = dtype_info["counts"]
    return policy


def _prepare_trainable_lora_parameters(model: Any, torch: Any) -> dict[str, Any]:
    """Freeze the base and retain trainable LoRA storage in FP32."""
    model.train()
    trainable = []
    counts: dict[str, int] = {}
    for name, parameter in model.named_parameters():
        is_lora = "lora_" in name.lower()
        parameter.requires_grad_(is_lora)
        if is_lora:
            if parameter.dtype != torch.float32:
                parameter.data = parameter.data.to(dtype=torch.float32)
            if parameter.dtype != torch.float32:
                raise RuntimeError(f"Trainable LoRA parameter was not promoted to FP32: {name}")
            trainable.append(parameter)
            key = str(parameter.dtype)
            counts[key] = counts.get(key, 0) + parameter.numel()
    if not trainable:
        raise RuntimeError("Incoming adapter loaded without trainable LoRA parameters")
    if any(parameter.dtype != torch.float32 for parameter in trainable):
        raise RuntimeError("Every trainable LoRA parameter must use FP32 storage")
    return {"dtype": "float32", "counts": counts, "parameter_count": sum(p.numel() for p in trainable)}


def _load_hf_model_with_adapter(
    auto_model: Any,
    peft_model: Any,
    model_path: Path,
    adapter_path: Path,
    dtype: Any,
    adapter_compat: Any,
) -> tuple[Any, Any]:
    """Load a Transformers base and attach the exact incoming adapter."""
    from experiments.grpo.tokenization import load_tokenizer

    tokenizer = load_tokenizer(model_path)
    model = auto_model.from_pretrained(
        model_path, local_files_only=True, torch_dtype=dtype,
        attn_implementation="sdpa", trust_remote_code=False, device_map=None,
    )
    with adapter_compat(adapter_path, model_path) as compatible_adapter:
        model = peft_model.from_pretrained(model, compatible_adapter, is_trainable=True)
    return model, tokenizer
