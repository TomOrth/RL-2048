"""Transformers policy adapters for local Qwen3 GRPO artifacts."""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path
from typing import Any, cast

from experiments.common import ROOT, file_hash
from experiments.grpo.config import hash_weights, validate_model_artifact
from app.prompts import SYSTEM_PROMPT, messages
from experiments.sft.tokenization import encode_example
from experiments.types import Board, Direction


class HFContinuationPolicy:
    """Frozen Qwen3 candidate scorer compatible with reward rollouts.

    The scorer ranks the same complete non-thinking assistant JSON plus EOS
    candidates used by the existing MLX evaluator. It never samples during a
    continuation rollout.
    """

    def __init__(
        self,
        model_path: Path | str = ROOT / "artifacts/models/qwen3-1.7b-sft-2048",
        adapter_path: Path | str | None = None,
        *,
        dtype: str = "float32",
        device: str = "cuda",
        model_id: str = "Qwen/Qwen3-1.7B",
        model_revision: str = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    ) -> None:
        """Load the local frozen model and optional GRPO adapter.

        Args:
            model_path: Local fused SFT checkpoint in Transformers format.
            adapter_path: Optional PEFT adapter layered over the fused SFT model.
            dtype: Torch floating-point dtype name for model loading.
            device: Torch device used for inference, normally ``cuda``.
            model_id: Source model identifier recorded in checkpoint provenance.
            model_revision: Pinned source revision recorded in checkpoint provenance.

        Raises:
            ImportError: If PyTorch or Transformers is unavailable.
            ValueError: If the tokenizer does not preserve exact action candidates.
        """
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model_path = Path(model_path)
        self.adapter_path = Path(adapter_path) if adapter_path else None
        self.model_id = model_id
        self.model_revision = model_revision
        self.device = torch.device(device)
        torch_dtype = getattr(torch, dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, local_files_only=True, use_fast=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path, local_files_only=True, torch_dtype=torch_dtype,
            attn_implementation="sdpa",
        )
        if self.adapter_path is not None:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(
                self.model, self.adapter_path, is_trainable=False,
            )
        self.model.to(self.device)
        self.model.eval()
        self.eos_token_id = self.tokenizer.eos_token_id
        self.system_tokens = list(self.tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}], tokenize=True,
            return_dict=False, add_generation_prompt=False, enable_thinking=False,
        ))
        self._score_cache: OrderedDict[tuple[tuple[int, ...], tuple[Direction, ...]], dict[Direction, float]] = OrderedDict()
        self._artifact = validate_model_artifact(self.model_path)
        self._artifact["weight_sha256"] = hash_weights(self.model_path, self._artifact)
        self._adapter_files: dict[str, str] = {}
        if self.adapter_path is not None:
            if not self.adapter_path.is_dir():
                raise FileNotFoundError(f"Adapter directory not found: {self.adapter_path}")
            self._adapter_files = {
                path.relative_to(self.adapter_path).as_posix(): file_hash(path)
                for path in sorted(self.adapter_path.rglob("*"))
                if path.is_file()
            }
            if not self._adapter_files:
                raise ValueError(f"Adapter directory contains no files: {self.adapter_path}")

    def scores(self, board: Board, legal: list[Direction]) -> dict[Direction, float]:
        """Score complete legal JSON actions by conditional log likelihood.

        Args:
            board: Current 4-by-4 game board.
            legal: Directions accepted by the authoritative game engine.

        Returns:
            A direction-to-summed-log-probability mapping, including EOS.

        Raises:
            ValueError: If legal moves are empty or tokenizer prefixes disagree.
        """
        if not legal:
            raise ValueError("At least one legal action is required")
        board_key = tuple(value for row in board for value in row)
        legal_key = tuple(legal)
        cache_key = (board_key, legal_key)
        if cache_key in self._score_cache:
            self._score_cache.move_to_end(cache_key)
            return dict(self._score_cache[cache_key])

        prompt_messages = messages(board, legal)
        prompt = list(self.tokenizer.apply_chat_template(
            prompt_messages, tokenize=True, return_dict=False,
            add_generation_prompt=True, enable_thinking=False,
        ))
        if prompt[:len(self.system_tokens)] != self.system_tokens:
            raise ValueError("Candidate prompt does not match the non-thinking SFT system prefix")

        score_map: dict[Direction, float] = {}
        for direction in legal:
            encoded, offset = encode_example(self.tokenizer, [
                *prompt_messages,
                {"role": "assistant", "content": json.dumps({"direction": direction}, separators=(",", ":"))},
            ])
            if encoded[:offset] != prompt:
                raise ValueError("Candidate prompt prefix mismatch")
            completion = encoded[offset:]
            if self.eos_token_id is None or self.eos_token_id not in completion:
                raise ValueError("Candidate completion has no EOS token")

            model_input = prompt + completion[:-1]
            ids = self.torch.tensor([model_input], dtype=self.torch.long, device=self.device)
            with self.torch.inference_mode():
                logits = self.model(input_ids=ids, use_cache=False).logits
                logits = logits[0, len(prompt) - 1:, :].float()
                targets = self.torch.tensor(completion, dtype=self.torch.long, device=self.device)
                log_probs = logits.log_softmax(dim=-1)
                score_map[direction] = float(log_probs.gather(-1, targets[:, None]).sum().item())

        self._score_cache[cache_key] = score_map
        if len(self._score_cache) > 8192:
            self._score_cache.popitem(last=False)
        return dict(score_map)

    def choose(self, board: Board, legal: list[Direction], seed: int = 0) -> Direction:
        """Choose the highest-scoring legal completion deterministically.

        Args:
            board: Current game board.
            legal: Directions accepted by the authoritative game engine.
            seed: Ignored; retained for the continuation-policy interface.

        Returns:
            The highest-log-likelihood legal direction in input order on ties.
        """
        del seed
        scores = self.scores(board, legal)
        return max(legal, key=lambda direction: scores[direction])

    def generate_action(self, board: Board, legal: list[Direction], max_new_tokens: int = 64) -> str:
        """Greedily generate unconstrained text using the non-thinking prompt.

        Args:
            board: Current game board.
            legal: Directions accepted by the authoritative game engine.
            max_new_tokens: Maximum generated tokens.

        Returns:
            Raw completion text with special tokens removed.
        """
        prompt = list(self.tokenizer.apply_chat_template(
            messages(board, legal), tokenize=True, return_dict=False,
            add_generation_prompt=True, enable_thinking=False,
        ))
        ids = self.torch.tensor([prompt], dtype=self.torch.long, device=self.device)
        with self.torch.inference_mode():
            generated = self.model.generate(
                input_ids=ids, do_sample=False, max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        return cast(str, self.tokenizer.decode(generated[0, len(prompt):], skip_special_tokens=True))

    def metadata(self) -> dict[str, Any]:
        """Return model identifiers and inference settings for reward provenance.

        Returns:
            JSON-serializable identity and decoder information.
        """
        return {
            "model_path": str(self.model_path),
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "adapter_path": str(self.adapter_path) if self.adapter_path else None,
            "adapter_file_sha256": self._adapter_files,
            "device": str(self.device),
            "dtype": str(next(self.model.parameters()).dtype),
            "checkpoint": self._artifact,
            "candidate_decoder": "greedy_argmax_sum_logprob_full_json_eos_v1",
            "thinking": False,
        }
