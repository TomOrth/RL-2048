"""Exact non-thinking prompt prefixes and assistant-only loss boundaries."""

from __future__ import annotations

import json

from experiments.types import ChatTokenizer, TrainingRow


def encode_example(tokenizer: ChatTokenizer, chat: list[dict[str, str]]) -> tuple[list[int], int]:
    """Encode one decision and return its tokens and assistant-prefix boundary.

    Args:
        tokenizer: Tokenizer with the pinned non-thinking chat template.
        chat: System, user, and assistant messages for one action.

    Returns:
        Full token IDs through EOS and the first assistant-completion index.

    Raises:
        ValueError: If the conversation, label, prefix, or completion is invalid.
    """
    if len(chat) != 3 or [m["role"] for m in chat] != ["system", "user", "assistant"]:
        raise ValueError("Expected a single system/user/assistant decision")

    response = json.loads(chat[-1]["content"])
    if set(response) != {"direction"} or response["direction"] not in (
        "up", "down", "left", "right"
    ):
        raise ValueError("Assistant must contain exactly one valid direction")

    prompt = list(
        tokenizer.apply_chat_template(
            chat[:-1], tokenize=True, return_dict=False,
            add_generation_prompt=True, enable_thinking=False,
        )
    )
    full = list(
        tokenizer.apply_chat_template(
            chat, tokenize=True, return_dict=False,
            add_generation_prompt=False, enable_thinking=False,
        )
    )

    if full[: len(prompt)] != prompt:
        raise ValueError("Training prefix differs from non-thinking inference prefix")

    suffix = full[len(prompt) :]
    if tokenizer.eos_token_id not in suffix:
        raise ValueError("Assistant completion has no EOS token")
    suffix = suffix[: suffix.index(tokenizer.eos_token_id) + 1]

    decoded = tokenizer.decode(suffix[:-1], skip_special_tokens=False)
    if decoded != chat[-1]["content"]:
        raise ValueError(f"Unmasked completion is not exactly the action JSON: {decoded!r}")

    return prompt + suffix, len(prompt)


class DecisionDataset:
    """Lazy tokenization adapter for MLX-LM's dataset interface."""

    def __init__(self, data: list[TrainingRow], tokenizer: ChatTokenizer) -> None:
        """Store records and tokenizer without eagerly encoding the dataset.

        Args:
            data: Prepared conversation rows.
            tokenizer: Tokenizer used by ``process``.
        """
        self.data = data
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        """Return the number of prepared rows."""
        return len(self.data)

    def __getitem__(self, index: int) -> TrainingRow:
        """Return one unprocessed conversation row."""
        return self.data[index]

    def process(self, example: TrainingRow) -> tuple[list[int], int]:
        """Return MLX-LM's expected token and boundary fields.

        Args:
            example: One prepared conversation row.

        Returns:
            Token IDs and assistant-completion offset.
        """
        return encode_example(self.tokenizer, example["messages"])
