"""Load local SFT tokenizers across Transformers export versions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_tokenizer(model_path: Path) -> Any:
    """Load an exported tokenizer without modifying its checkpoint files.

    Transformers 5 exports the unnamed special-token list as
    ``extra_special_tokens``. Transformers 4 expects a named-token dictionary
    under that key and the unnamed list under ``additional_special_tokens``.
    The token strings and IDs already exist in tokenizer.json and remain intact.

    Args:
        model_path: Local model directory containing the saved tokenizer.

    Returns:
        A fast Transformers tokenizer with the original chat template.

    Raises:
        ValueError: If the exported special-token list contains non-string values.
    """
    from transformers import AutoTokenizer

    saved = json.loads((model_path / "tokenizer_config.json").read_text())
    extra = saved.get("extra_special_tokens")
    kwargs: dict[str, Any] = {}
    if isinstance(extra, list):
        if any(not isinstance(token, str) for token in extra):
            raise ValueError("Expected string values in exported extra_special_tokens")
        kwargs.update(extra_special_tokens={}, additional_special_tokens=extra)
    return AutoTokenizer.from_pretrained(
        model_path, local_files_only=True, use_fast=True, **kwargs
    )
