"""MLX likelihood policy and differentiable legal-action scoring for Qwen3."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from experiments.common import file_hash
from app.prompts import messages
from experiments.sft.tokenization import encode_example
from experiments.types import Board, Direction


@dataclass(frozen=True)
class CandidateTokens:
    """Prompt and complete response tokens for one legal JSON action."""

    direction: Direction
    prompt: list[int]
    completion: list[int]


def tokenize_candidates(
    tokenizer: Any,
    board: Board,
    legal: list[Direction],
    *,
    max_length: int | None = None,
) -> list[CandidateTokens]:
    """Build aligned prompt and JSON-plus-EOS token sequences.

    Args:
        tokenizer: MLX-LM tokenizer wrapper for the loaded model.
        board: Current 2048 board.
        legal: Legal directions in their desired output order.
        max_length: Optional maximum full-sequence length.

    Returns:
        One token record per legal action, in the supplied order.

    Raises:
        ValueError: If there are no legal actions, prompt prefixes differ, or a
            candidate exceeds the configured sequence length.
    """
    if not legal:
        raise ValueError("At least one legal action is required")

    records: list[CandidateTokens] = []
    expected_prompt: list[int] | None = None
    for direction in legal:
        chat = messages(board, legal)
        chat.append(
            {
                "role": "assistant",
                "content": json.dumps({"direction": direction}, separators=(",", ":")),
            }
        )
        full, offset = encode_example(tokenizer, chat)
        prompt = full[:offset]
        if expected_prompt is None:
            expected_prompt = prompt
        elif prompt != expected_prompt:
            raise ValueError("Candidate prompt prefix mismatch")
        completion = full[offset:]
        if max_length is not None and len(full) > max_length:
            raise ValueError(
                f"Candidate sequence length {len(full)} exceeds max_length={max_length}"
            )
        records.append(CandidateTokens(direction, prompt, completion))
    return records


def _completion_logits(
    model: Any, input_ids: Any, target_count: int, prompt_length: int
) -> Any:
    """Run the transformer and project only response prediction positions."""
    import mlx.core as mx

    hidden = model.model(input_ids)
    start = prompt_length - 1
    selected = hidden[:, start : start + target_count, :]
    if bool(getattr(model.args, "tie_word_embeddings", False)):
        logits = model.model.embed_tokens.as_linear(selected)
    else:
        logits = model.lm_head(selected)
    return logits.astype(mx.float32)


def candidate_scores(
    model: Any,
    tokenizer: Any,
    board: Board,
    legal: list[Direction],
    *,
    max_length: int | None = None,
) -> Any:
    """Return differentiable complete-action log likelihoods in legal order.

    Scores include every assistant JSON token and its EOS token. Prompt tokens
    are excluded. The function intentionally performs no ``mx.eval`` or Python
    conversion, so callers can differentiate through the returned vector.

    Args:
        model: Loaded MLX-LM causal language model.
        tokenizer: Tokenizer paired with ``model``.
        board: Current 2048 board.
        legal: Legal directions, in output order.
        max_length: Optional maximum full-sequence length.

    Returns:
        A one-dimensional MLX array with one summed log likelihood per action.
    """
    import mlx.core as mx

    records = tokenize_candidates(tokenizer, board, legal, max_length=max_length)
    scores = []
    for record in records:
        # The final completion token is a target only; all earlier tokens form
        # context for the causal prediction at the preceding position.
        input_tokens = record.prompt + record.completion[:-1]
        input_ids = mx.array([input_tokens])
        logits = _completion_logits(
            model,
            input_ids,
            len(record.completion),
            len(record.prompt),
        )
        log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        targets = mx.array(record.completion)[None, :, None]
        scores.append(mx.take_along_axis(log_probs, targets, axis=-1).sum())
    return mx.stack(scores)


def candidate_logprobs(
    model: Any,
    tokenizer: Any,
    board: Board,
    legal: list[Direction],
    *,
    action_temperature: float,
    max_length: int | None = None,
) -> Any:
    """Return the legal-action categorical log probabilities.

    Args:
        model: Loaded MLX-LM causal language model.
        tokenizer: Tokenizer paired with ``model``.
        board: Current 2048 board.
        legal: Legal directions, in output order.
        action_temperature: Positive temperature applied to summed action
            likelihoods before normalization.
        max_length: Optional maximum full-sequence length.

    Returns:
        Normalized log probabilities as a one-dimensional MLX array.
    """
    import mlx.core as mx

    if not math.isfinite(action_temperature) or action_temperature <= 0:
        raise ValueError("action_temperature must be finite and positive")
    scaled = candidate_scores(model, tokenizer, board, legal, max_length=max_length)
    scaled = scaled / action_temperature
    return scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)


def load_policy_model(
    model_path: Path | str,
    adapter_path: Path | str | None = None,
    *,
    trainable: bool = False,
    dtype: str = "float32",
) -> tuple[Any, Any]:
    """Load an MLX-LM model, optionally warm-starting from a LoRA adapter.

    When ``trainable`` is true, the base model is frozen and only existing
    ``lora_a``/``lora_b`` parameters remain trainable. This deliberately keeps
    the SFT adapter topology and values as the GRPO starting point.

    Args:
        model_path: Local MLX-LM model directory.
        adapter_path: Optional standard MLX-LM adapter directory.
        trainable: Whether to leave adapter parameters trainable.
        dtype: MLX dtype name, normally ``float32`` for SFT parity.

    Returns:
        The loaded model and paired tokenizer.

    Raises:
        ImportError: If MLX or MLX-LM is unavailable.
        ValueError: If the requested dtype is unsupported or trainable adapter
            parameters are not present.
    """
    if trainable and adapter_path is None:
        raise ValueError("trainable=True requires an existing LoRA adapter")

    model_path = Path(model_path)
    adapter_path = Path(adapter_path) if adapter_path is not None else None

    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm import load

    dtype_value = getattr(mx, dtype, None)
    if dtype not in {"float32", "float16", "bfloat16"} or dtype_value is None:
        raise ValueError(f"Unsupported MLX dtype: {dtype}")
    model, tokenizer = load(
        str(model_path), adapter_path=str(adapter_path) if adapter_path else None
    )
    model.set_dtype(dtype_value)
    model.eval()

    if trainable:
        model.freeze()

        def unfreeze_lora(_path: str, module: Any) -> None:
            if "lora_a" in module and "lora_b" in module:
                module.unfreeze(keys=["lora_a", "lora_b"], recurse=False)

        model.apply_to_modules(unfreeze_lora)
        trainables = dict(tree_flatten(model.trainable_parameters()))
        if not trainables or any(
            name.rsplit(".", 1)[-1] not in {"lora_a", "lora_b"} for name in trainables
        ):
            raise ValueError("Expected only loaded LoRA parameters to be trainable")
    return model, tokenizer


def adapter_parameters(model: Any) -> dict[str, Any]:
    """Return a flattened mapping of LoRA parameter names to MLX arrays.

    Args:
        model: MLX-LM model with LoRA modules.

    Returns:
        Flattened model parameter mapping containing only LoRA A/B matrices.
    """
    from mlx.utils import tree_flatten

    parameters = dict(tree_flatten(model.parameters()))
    adapters = {
        name: value
        for name, value in parameters.items()
        if name.rsplit(".", 1)[-1] in {"lora_a", "lora_b"}
    }
    if not adapters:
        raise ValueError("The model does not contain LoRA parameters")
    return adapters


def save_adapters(model: Any, output_dir: Path, *, config_source: Path) -> None:
    """Save LoRA parameters in standard MLX-LM adapter format.

    Args:
        model: Warm-started and updated MLX-LM model.
        output_dir: Destination directory for adapter files.
        config_source: Adapter directory whose topology/configuration was used
            to load the model.
    """
    import mlx.core as mx
    from mlx.utils import tree_flatten

    source_config_path = config_source / "adapter_config.json"
    config = json.loads(source_config_path.read_text())
    config["adapter_path"] = str(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    weights = dict(tree_flatten(adapter_parameters(model)))
    mx.save_safetensors(str(output_dir / "adapters.safetensors"), weights)
    (output_dir / "adapter_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n"
    )


def _model_hashes(model_path: Path, adapter_path: Path | None) -> dict[str, str]:
    """Hash local model and adapter files for stable policy provenance."""
    index_path = model_path / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text())
        shards = sorted(set(index["weight_map"].values()))
    else:
        shards = sorted(path.name for path in model_path.glob("*.safetensors"))
    hashes = {f"model/{name}": file_hash(model_path / name) for name in shards}
    if adapter_path is not None:
        path = adapter_path / "adapters.safetensors"
        if path.is_file():
            hashes[f"adapter/{path.name}"] = file_hash(path)
        config_path = adapter_path / "adapter_config.json"
        if config_path.is_file():
            hashes["adapter/adapter_config.json"] = file_hash(config_path)
    return hashes


class MLXContinuationPolicy:
    """Deterministic SFT continuation scorer used by collection and evaluation."""

    def __init__(
        self,
        model_path: Path | str,
        adapter_path: Path | str | None = None,
        *,
        dtype: str = "float32",
    ) -> None:
        """Load an immutable SFT policy and record its checkpoint provenance.

        Args:
            model_path: Local MLX-LM base model directory.
            adapter_path: Optional warm-start adapter directory.
            dtype: Inference precision. FP32 matches the existing SFT evaluator.
        """
        self.model_path = Path(model_path)
        self.adapter_path = Path(adapter_path) if adapter_path is not None else None
        self.dtype = dtype
        if dtype != "float32":
            raise ValueError("MLXContinuationPolicy uses float32 to match evaluation")
        # Reuse the evaluator's cached system prompt and candidate prefix path:
        # collection can make thousands of choices, so a full 600-token prompt
        # prefill for every candidate would be needlessly expensive.
        from experiments.evaluation.mlx_policy import MLXPolicy

        self._policy = MLXPolicy(self.model_path, self.adapter_path)
        self.model = self._policy.model
        self.tokenizer = self._policy.tokenizer
        self._hashes = _model_hashes(self.model_path, self.adapter_path)

    def scores(self, board: Board, legal: list[Direction]) -> dict[Direction, float]:
        """Return exact complete-candidate SFT likelihood scores."""
        return self._policy.scores(board, legal)

    def choose(
        self,
        board: Board,
        legal: list[Direction],
        seed: int = 0,
    ) -> Direction:
        """Choose the highest-likelihood legal JSON action deterministically.

        ``seed`` is accepted to satisfy the shared continuation-policy protocol;
        greedy selection does not consume randomness.
        """
        del seed
        if not legal:
            raise ValueError("At least one legal action is required")
        scores = self.scores(board, legal)
        return max(legal, key=lambda direction: scores[direction])

    def metadata(self) -> dict[str, Any]:
        """Return stable model, adapter, decoder, and precision provenance."""
        digest = hashlib.sha256(
            json.dumps(self._hashes, sort_keys=True).encode("utf-8")
        ).hexdigest()
        return {
            "backend": "mlx",
            "model_path": str(self.model_path),
            "adapter_path": str(self.adapter_path) if self.adapter_path else None,
            "dtype": self.dtype,
            "candidate_scoring": "complete-json-eos-summed-log-likelihood-v1",
            "selection": "greedy-highest-likelihood",
            "file_sha256": self._hashes,
            "checkpoint_sha256": digest,
        }
