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
        max_candidate_batch_size: int = 32,
    ) -> None:
        """Load the local frozen model and optional GRPO adapter.

        Args:
            model_path: Local fused SFT checkpoint in Transformers format.
            adapter_path: Optional PEFT adapter layered over the fused SFT model.
            dtype: Torch floating-point dtype name for model loading.
            device: Torch device used for inference, either ``cuda`` or ``mps``.
            model_id: Source model identifier recorded in checkpoint provenance.
            model_revision: Pinned source revision recorded in checkpoint provenance.
            max_candidate_batch_size: Maximum complete legal candidates per forward.

        Raises:
            ImportError: If PyTorch or Transformers is unavailable.
            ValueError: If the tokenizer does not preserve exact action candidates.
        """
        import torch
        from transformers import AutoModelForCausalLM
        from experiments.grpo.tokenization import load_tokenizer

        self.torch = torch
        self.model_path = Path(model_path)
        self.adapter_path = Path(adapter_path) if adapter_path else None
        self.model_id = model_id
        self.model_revision = model_revision
        self.device = torch.device(device)
        torch_dtype = getattr(torch, dtype)
        self.tokenizer = load_tokenizer(self.model_path)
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
        self.max_candidate_batch_size = max_candidate_batch_size
        self._initialize_scoring()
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

    def _initialize_scoring(self) -> None:
        """Initialize immutable-prefix and bounded board-result caches."""
        if type(self.max_candidate_batch_size) is not int or self.max_candidate_batch_size < 4:
            raise ValueError("max_candidate_batch_size must be an integer of at least four")
        self.eos_token_id = self.tokenizer.eos_token_id
        self.system_tokens = list(self.tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}], tokenize=True,
            return_dict=False, add_generation_prompt=False, enable_thinking=False,
        ))
        self._score_cache: OrderedDict[tuple[tuple[int, ...], tuple[Direction, ...]], dict[Direction, float]] = OrderedDict()
        self._system_cache: Any = None

    def _candidate_sequences(
        self, board: Board, legal: list[Direction],
    ) -> tuple[list[int], list[tuple[Direction, list[int]]]]:
        """Encode exact non-thinking prefixes and complete JSON-plus-EOS targets."""
        if not legal:
            raise ValueError("At least one legal action is required")
        prompt_messages = messages(board, legal)
        prompt = list(self.tokenizer.apply_chat_template(
            prompt_messages, tokenize=True, return_dict=False,
            add_generation_prompt=True, enable_thinking=False,
        ))
        if prompt[:len(self.system_tokens)] != self.system_tokens:
            raise ValueError("Candidate prompt does not match the non-thinking SFT system prefix")
        candidates = []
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
            candidates.append((direction, completion))
        return prompt, candidates

    def scores_reference(self, board: Board, legal: list[Direction]) -> dict[Direction, float]:
        """Score full sequences serially, without caches, as a verification oracle.

        Args:
            board: Current 4-by-4 game board.
            legal: Directions accepted by the authoritative game engine.

        Returns:
            A direction-to-summed-log-probability mapping, including EOS.

        Raises:
            ValueError: If legal moves are empty or tokenizer prefixes disagree.
        """
        prompt, candidates = self._candidate_sequences(board, legal)
        score_map: dict[Direction, float] = {}
        for direction, completion in candidates:
            model_input = prompt + completion[:-1]
            ids = self.torch.tensor([model_input], dtype=self.torch.long, device=self.device)
            with self.torch.inference_mode():
                logits = self.model(input_ids=ids, use_cache=False, logits_to_keep=len(completion)).logits
                logits = logits[0].float()
                targets = self.torch.tensor(completion, dtype=self.torch.long, device=self.device)
                log_probs = logits.log_softmax(dim=-1)
                score_map[direction] = float(log_probs.gather(-1, targets[:, None]).sum().item())

        return score_map

    def _fork_cache(self, cache: Any, indices: Any) -> Any:
        """Select independent cache rows without mutating any shared prefix."""
        from transformers import DynamicCache

        return DynamicCache(
            ((layer.keys.index_select(0, indices), layer.values.index_select(0, indices))
             for layer in cache.layers), config=self.model.config,
        )

    def _scores_group(
        self, boards: list[Board], legal: list[list[Direction]],
    ) -> list[dict[Direction, float]]:
        """Prefill board tails once, then branch caches across all legal candidates."""
        from transformers import DynamicCache

        torch = self.torch
        encoded = [self._candidate_sequences(board, moves) for board, moves in zip(boards, legal, strict=True)]
        system_length = len(self.system_tokens)
        tails = [prompt[system_length:-1] for prompt, _ in encoded]
        if any(not tail for tail in tails):
            raise ValueError("Candidate prompt is missing its board-specific prefix")
        pad = self.tokenizer.pad_token_id
        pad = self.eos_token_id if pad is None else pad
        tail_width = max(map(len, tails))
        padded = [[pad] * (tail_width - len(tail)) + tail for tail in tails]
        masks = [[1] * system_length + [0] * (tail_width - len(tail)) + [1] * len(tail) for tail in tails]
        with torch.inference_mode():
            if self._system_cache is None:
                prefix = self.model(
                    input_ids=torch.tensor([self.system_tokens], device=self.device),
                    past_key_values=DynamicCache(config=self.model.config),
                    use_cache=True, logits_to_keep=1,
                )
                self._system_cache = prefix.past_key_values
            cache = self._fork_cache(
                self._system_cache, torch.zeros(len(boards), dtype=torch.long, device=self.device)
            )
            attention = torch.tensor(masks, device=self.device)
            positions = attention.cumsum(-1) - 1
            positions.masked_fill_(attention == 0, 0)
            output = self.model(
                input_ids=torch.tensor(padded, device=self.device), attention_mask=attention,
                position_ids=positions[:, -tail_width:], past_key_values=cache,
                use_cache=True, logits_to_keep=1,
            )
            states = output.past_key_values
            candidates = [(index, direction, completion, [prompt[-1], *completion[:-1]])
                          for index, (prompt, actions) in enumerate(encoded)
                          for direction, completion in actions]
            width = max(len(item[2]) for item in candidates)
            owners = torch.tensor([item[0] for item in candidates], device=self.device)
            branch = self._fork_cache(states, owners)
            candidate_masks = torch.tensor(
                [[1] * len(item[2]) + [0] * (width - len(item[2])) for item in candidates],
                device=self.device,
            )
            full_mask = torch.cat([attention.index_select(0, owners), candidate_masks], dim=-1)
            positions = full_mask.cumsum(-1) - 1
            positions.masked_fill_(full_mask == 0, 0)
            candidate_ids = torch.tensor(
                [item[3] + [pad] * (width - len(item[3])) for item in candidates], device=self.device,
            )
            logits = self.model(
                input_ids=candidate_ids, attention_mask=full_mask, position_ids=positions[:, -width:],
                past_key_values=branch, use_cache=True, logits_to_keep=width,
            ).logits.float()
            targets = torch.tensor(
                [item[2] + [pad] * (width - len(item[2])) for item in candidates], device=self.device,
            )
            logps = logits.log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            values = (logps * candidate_masks).sum(-1).cpu().tolist()
        result: list[dict[Direction, float]] = [{} for _ in boards]
        for (index, direction, _, _), value in zip(candidates, values, strict=True):
            result[index][direction] = value
        return result

    def scores_batch(
        self, boards: list[Board], legal: list[list[Direction]],
    ) -> list[dict[Direction, float]]:
        """Score independent boards with bounded candidate batches and prefix reuse.

        Args:
            boards: Ordered game boards; repeated boards are scored only once.
            legal: Legal direction lists corresponding to those boards.

        Returns:
            Complete JSON/EOS score maps in input order, including duplicates.

        Raises:
            ValueError: If board and legal-list counts differ or no move is legal.
        """
        if len(boards) != len(legal):
            raise ValueError("Board and legal-move batches must have the same length")
        if not boards:
            return []
        keys = [(tuple(value for row in board for value in row), tuple(moves))
                for board, moves in zip(boards, legal, strict=True)]
        resolved = {}
        pending = {}
        for key, board, moves in zip(keys, boards, legal, strict=True):
            if not moves:
                raise ValueError("At least one legal action is required")
            if key in self._score_cache:
                self._score_cache.move_to_end(key)
                resolved[key] = self._score_cache[key]
            else:
                pending[key] = (board, moves)
        items = list(pending.items())
        # Every state has at most four candidates, bounding replicated KV memory.
        states_per_group = self.max_candidate_batch_size // 4
        for start in range(0, len(items), states_per_group):
            group = items[start:start + states_per_group]
            values = self._scores_group([item[1][0] for item in group], [item[1][1] for item in group])
            for (key, _), scores in zip(group, values, strict=True):
                resolved[key] = scores
                self._score_cache[key] = scores
                if len(self._score_cache) > 8192:
                    self._score_cache.popitem(last=False)
        return [dict(resolved[key]) for key in keys]

    def scores(self, board: Board, legal: list[Direction]) -> dict[Direction, float]:
        """Score one board, sharing its prompt across legal candidates."""
        return self.scores_batch([board], [legal])[0]

    def choose_batch(self, boards: list[Board], legal: list[list[Direction]]) -> list[Direction]:
        """Return the highest-likelihood legal action for each ordered board."""
        scores = self.scores_batch(boards, legal)
        return [max(moves, key=lambda direction: values[direction])
                for moves, values in zip(legal, scores, strict=True)]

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
            "inference": {"implementation": "system_board_prefix_cache_batched_candidates_v1",
                          "max_candidate_batch_size": self.max_candidate_batch_size},
        }
