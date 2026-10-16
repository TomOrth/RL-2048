"""Legal-action baselines and a shared-prompt MLX policy."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from random import Random
from typing import Any, Literal, cast

from experiments.common import ROOT
from app.engine import slide
from app.prompts import SYSTEM_PROMPT, messages
from experiments.sft.tokenization import encode_example
from experiments.types import Board, Direction, Policy


class RandomPolicy:
    """Choose legal moves using a private, reproducible random stream."""

    def __init__(self, seed: int):
        """Initialize this policy's independent move selector.

        Args:
            seed: Seed that does not affect the game engine's spawn RNG.
        """
        self.rng = Random(seed)

    def choose(self, board: Board, legal: list[Direction]) -> Direction:
        """Select one legal direction uniformly."""
        return self.rng.choice(legal)


class GreedyPolicy:
    """Choose the legal move with the largest immediate merge reward."""

    def choose(self, board: Board, legal: list[Direction]) -> Direction:
        """Return the legal direction with the greatest one-step score."""
        return max(legal, key=lambda direction: slide(board, direction)[1])


class MLXPolicy:
    """Rank legal JSON actions by summed completion log probability including EOS."""

    def __init__(self, model_path: Path, adapter_path: Path | None = None) -> None:
        """Load an MLX checkpoint and cache its fixed system prefix.

        Args:
            model_path: Local base-model directory.
            adapter_path: Optional local LoRA adapter directory.

        Raises:
            ImportError: If MLX dependencies are unavailable in this environment.
        """
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.models.cache import make_prompt_cache

        self.mx = mx
        self.model, self.tokenizer = load(
            str(model_path), adapter_path=str(adapter_path) if adapter_path else None
        )

        # BF16 prefill/chunked attention can shift action scores at rounding boundaries.
        # Use the same FP32 evaluation precision for base and adapted checkpoints.
        self.model.set_dtype(mx.float32)
        self.model.eval()

        self.system_tokens = list(self.tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}], tokenize=True,
            return_dict=False, add_generation_prompt=False, enable_thinking=False))

        self.system_cache = make_prompt_cache(self.model)
        logits = self.model(mx.array([self.system_tokens]), cache=self.system_cache)
        mx.eval(logits[:, -1, :])

    def scores(self, board: Board, legal: list[Direction]) -> dict[Direction, float]:
        """Score each legal completion without including prompt tokens.

        Args:
            board: Current 2048 board.
            legal: Directions allowed by the shared game engine.

        Returns:
            Summed conditional log probability for each legal JSON completion.
        """
        mx = self.mx
        sequences = []
        prompt = None

        for direction in legal:
            chat = messages(board, legal)
            chat.append({
                "role": "assistant",
                "content": json.dumps({"direction": direction}, separators=(",", ":")),
            })
            full, offset = encode_example(self.tokenizer, chat)

            if prompt is None:
                prompt = full[:offset]
            if full[:offset] != prompt or prompt[:len(self.system_tokens)] != self.system_tokens:
                raise ValueError("Candidate prompt prefix mismatch")
            sequences.append((direction, full[offset:]))

        if prompt is None:
            raise ValueError("At least one legal action is required")

        cache = copy.deepcopy(self.system_cache)
        tail = prompt[len(self.system_tokens):-1]
        if tail:
            logits = self.model(mx.array([tail]), cache=cache)
            mx.eval(logits[:, -1, :])

        result = {}
        for direction, completion in sequences:
            candidate_cache = copy.deepcopy(cache)
            inputs = [prompt[-1]] + completion[:-1]

            logits = self.model(mx.array([inputs]), cache=candidate_cache).astype(mx.float32)
            log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            targets = mx.array(completion)[None, :, None]
            score = mx.take_along_axis(log_probs, targets, axis=-1).sum()
            result[direction] = score.item()

        return result

    def choose(self, board: Board, legal: list[Direction]) -> Direction:
        """Return the legal action with the highest completion score."""
        scores = self.scores(board, legal)
        return max(legal, key=lambda direction: scores[direction])

    def scores_batch(
        self,
        boards: list[Board],
        legal: list[list[Direction]],
    ) -> list[dict[Direction, float]]:
        """Score legal JSON completions for multiple independent boards.

        Each state's user-prefix cache is built once, then copied for its legal
        candidates. Candidate caches are merged with MLX-LM's pinned
        ``BatchKVCache`` interface, and right padding is excluded from score sums.

        Args:
            boards: Boards to evaluate, in the order returned by the caller.
            legal: Legal directions for each corresponding board.

        Returns:
            One insertion-ordered direction-to-score mapping per input board.

        Raises:
            ValueError: If the input lengths differ, a state has no legal moves,
                or a candidate does not share the expected prompt prefix.
        """
        if len(boards) != len(legal):
            raise ValueError("Boards and legal-move lists must have the same length")
        if not boards:
            return []

        mx = self.mx
        state_prompts: list[list[int]] = []
        state_sequences: list[list[tuple[Direction, list[int]]]] = []
        state_tails: list[list[int]] = []
        for state_index, (board, directions) in enumerate(zip(boards, legal)):
            if not directions:
                raise ValueError("Each board must have at least one legal action")

            sequences: list[tuple[Direction, list[int]]] = []
            prompt: list[int] | None = None
            for direction in directions:
                chat = messages(board, directions)
                chat.append({
                    "role": "assistant",
                    "content": json.dumps({"direction": direction}, separators=(",", ":")),
                })
                full, offset = encode_example(self.tokenizer, chat)
                candidate_prompt = full[:offset]
                if prompt is None:
                    prompt = candidate_prompt
                elif candidate_prompt != prompt:
                    raise ValueError("Candidate prompt prefix mismatch")
                sequences.append((direction, full[offset:]))

            if prompt is None or prompt[:len(self.system_tokens)] != self.system_tokens:
                raise ValueError("Candidate prompt prefix mismatch")
            tail = prompt[len(self.system_tokens):-1]
            if not tail:
                raise ValueError("Candidate prompt is missing its user prefix")
            state_prompts.append(prompt)
            state_sequences.append(sequences)
            state_tails.append(tail)

        # Process all board-specific tails together, then extract independent
        # per-board KV caches before expanding those caches across candidates.
        state_caches = [copy.deepcopy(self.system_cache) for _ in boards]
        batch_state_cache = _merge_prompt_caches(state_caches)
        tail_lengths = [len(tail) for tail in state_tails]
        max_tail_length = max(tail_lengths)
        tail_padding = [max_tail_length - length for length in tail_lengths]
        padded_tails = [tail + [0] * padding for tail, padding in zip(state_tails, tail_padding)]
        if any(tail_padding):
            for layer_cache in batch_state_cache:
                layer_cache.prepare(lengths=tail_lengths, right_padding=tail_padding)
        self.model(mx.array(padded_tails), cache=batch_state_cache)
        mx.eval([layer_cache.state for layer_cache in batch_state_cache])
        if any(tail_padding):
            for layer_cache in batch_state_cache:
                layer_cache.finalize()
            mx.eval([layer_cache.state for layer_cache in batch_state_cache])
        state_caches = [
            [layer_cache.extract(state_index) for layer_cache in batch_state_cache]
            for state_index in range(len(boards))
        ]

        candidates: list[tuple[int, Direction, list[int], list[int], list[Any]]] = []
        for state_index, sequences in enumerate(state_sequences):
            prompt = state_prompts[state_index]
            for direction, completion in sequences:
                model_input = [prompt[-1], *completion[:-1]]
                candidates.append((
                    state_index,
                    direction,
                    completion,
                    model_input,
                    copy.deepcopy(state_caches[state_index]),
                ))

        candidate_caches = [candidate[4] for candidate in candidates]
        batch_cache = []
        for layer_index, layer_cache in enumerate(candidate_caches[0]):
            if not hasattr(layer_cache, "merge"):
                raise ValueError(
                    f"{type(layer_cache).__name__} does not support batched cache history"
                )
            batch_cache.append(
                layer_cache.merge([cache[layer_index] for cache in candidate_caches])
            )

        max_length = max(len(candidate[3]) for candidate in candidates)
        model_inputs = [
            candidate[3] + [0] * (max_length - len(candidate[3]))
            for candidate in candidates
        ]
        completions = [
            candidate[2] + [0] * (max_length - len(candidate[2]))
            for candidate in candidates
        ]
        lengths = [len(candidate[2]) for candidate in candidates]

        logits = self.model(mx.array(model_inputs), cache=batch_cache).astype(mx.float32)
        log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        targets = mx.array(completions)[..., None]
        token_scores = mx.take_along_axis(log_probs, targets, axis=-1).squeeze(-1)
        mask = mx.arange(max_length)[None, :] < mx.array(lengths)[:, None]
        scores = (token_scores * mask).sum(axis=1)
        mx.eval(scores)

        results: list[dict[Direction, float]] = [dict() for _ in boards]
        for candidate, score in zip(candidates, scores.tolist()):
            state_index, direction = candidate[0], candidate[1]
            results[state_index][direction] = float(score)

        return results

    def choose_batch(
        self,
        boards: list[Board],
        legal: list[list[Direction]],
    ) -> list[Direction]:
        """Choose one highest-scoring legal action for each board in order.

        Args:
            boards: Boards to evaluate.
            legal: Legal directions for each corresponding board.

        Returns:
            Chosen directions in input order; ties follow each legal-move order.
        """
        scores = self.scores_batch(boards, legal)
        selected: list[Direction] = []
        for directions, row in zip(legal, scores):
            selected.append(max(directions, key=row.__getitem__))
        return selected

    def generate_action(self, board: Board, legal: list[Direction]) -> str:
        """Generate one greedy raw action completion for diagnostic evaluation.

        Args:
            board: Current board to encode.
            legal: Legal directions included in the user prompt.

        Returns:
            Generated assistant text before action validation.
        """
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        prompt = self.tokenizer.apply_chat_template(messages(board, legal), tokenize=True,
                    return_dict=False, add_generation_prompt=True, enable_thinking=False)

        return cast(str, generate(
            self.model, self.tokenizer, prompt=prompt, max_tokens=64,
            sampler=make_sampler(temp=0.0), verbose=False,
        ))

    def generate_actions(
        self,
        boards: list[Board],
        legal: list[list[Direction]],
    ) -> list[str]:
        """Generate greedy raw completions for multiple boards in one batch.

        The 0.32.0 ``batch_generate`` API decodes the generated token IDs with
        the tokenizer's default ``decode`` settings, omitting stop-token IDs.

        Args:
            boards: Boards to prompt, in the order returned by the caller.
            legal: Legal directions for each corresponding board.

        Returns:
            Raw generated texts in the same order as the input boards.

        Raises:
            ValueError: If input lengths differ or a prompt lacks the cached
                non-thinking system prefix.
        """
        if len(boards) != len(legal):
            raise ValueError("Boards and legal-move lists must have the same length")
        if not boards:
            return []
        if any(not directions for directions in legal):
            raise ValueError("Each board must have at least one legal action")

        from mlx_lm import batch_generate
        from mlx_lm.sample_utils import make_sampler

        prompts = []
        caches = []
        for board, directions in zip(boards, legal):
            prompt = list(self.tokenizer.apply_chat_template(
                messages(board, directions),
                tokenize=True,
                return_dict=False,
                add_generation_prompt=True,
                enable_thinking=False,
            ))
            if prompt[:len(self.system_tokens)] != self.system_tokens:
                raise ValueError("Generation prompt differs from cached system prefix")
            prompts.append(prompt[len(self.system_tokens):])
            caches.append(copy.deepcopy(self.system_cache))

        response = batch_generate(
            self.model,
            self.tokenizer,
            prompts,
            prompt_caches=caches,
            max_tokens=64,
            sampler=make_sampler(temp=0.0),
            verbose=False,
        )
        if len(response.texts) != len(boards):
            raise ValueError("Batch generator returned an unexpected number of responses")
        return cast(list[str], response.texts)


def make_policy(
    name: Literal["random", "greedy", "mlx", "hf"],
    selector_seed: int,
    model_path: Path | None,
    adapter_path: Path | None,
    device: str = "cuda",
) -> Policy:
    """Construct a policy, importing model libraries only for the selected backend.

    Args:
        name: Policy implementation to construct.
        selector_seed: Isolated RNG seed for the random policy.
        model_path: Optional local model path for model evaluation.
        adapter_path: Optional local adapter path for model evaluation.
        device: Torch accelerator for the HF policy.

    Returns:
        A policy implementing the shared legal-action interface.
    """
    if name == "random":
        return RandomPolicy(selector_seed)

    if name == "greedy":
        return GreedyPolicy()

    if name == "hf":
        from experiments.grpo.policy import HFContinuationPolicy

        return HFContinuationPolicy(
            model_path or ROOT / "artifacts/models/qwen3-1.7b-sft-2048",
            adapter_path=adapter_path,
            device=device,
        )

    return MLXPolicy(model_path or ROOT / "artifacts/models/qwen3-1.7b", adapter_path)


def _merge_prompt_caches(caches: list[list[Any]]) -> list[Any]:
    """Merge compatible per-prompt layer caches using the installed MLX API.

    Args:
        caches: Independent model cache lists with matching layer structure.

    Returns:
        Layer cache objects whose first dimension covers all input prompts.

    Raises:
        ValueError: If a cache layer does not implement the MLX-LM merge API.
    """
    if not caches:
        return []

    merged = []
    for layer_index, first_layer in enumerate(caches[0]):
        if not hasattr(first_layer, "merge"):
            raise ValueError(
                f"{type(first_layer).__name__} does not support batched cache history"
            )
        merged.append(first_layer.merge([cache[layer_index] for cache in caches]))
    return merged
