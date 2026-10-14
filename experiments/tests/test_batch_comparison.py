"""Batch configuration must stay visible when comparing experiment reports."""

from copy import deepcopy
from typing import Any

import pytest

from experiments.evaluation.compare import compare


def test_game_comparison_treats_legacy_batch_size_as_one():
    base: dict[str, Any] = {
        "inference_policy": "same",
        "seed_file_sha256": "same",
        "max_moves": 10000,
        "games": [{"seed": 1, "score": 100, "status": "game_over"}],
    }
    candidate = deepcopy(base)
    candidate["batch_size"] = 1
    assert compare(base, candidate, resamples=100)["mean_score_difference"] == 0

    candidate["batch_size"] = 8
    with pytest.raises(ValueError, match="batch_size"):
        compare(base, candidate, resamples=100)

    base["batch_size"] = 8
    assert compare(base, candidate, resamples=100)["games"] == 1
