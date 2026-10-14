from __future__ import annotations

import pytest

from experiments.evaluation.verify import compare_batch_scores
from experiments.types import Direction


def test_batch_comparison_accepts_tolerated_score_deltas_with_same_choices():
    sequential: list[dict[Direction, float]] = [
        {"left": -1.0, "right": -2.0},
        {"up": -0.5, "down": -0.8},
    ]
    batched: list[dict[Direction, float]] = [
        {"left": -1.00001, "right": -2.0},
        {"up": -0.5, "down": -0.80001},
    ]

    result = compare_batch_scores(
        sequential,
        batched,
        [["left", "right"], ["up", "down"]],
        score_atol=1e-4,
    )

    assert result["passed"] is True
    assert result["score_match_rate"] == 1
    assert result["choice_match_rate"] == 1
    assert result["max_score_absolute_error"] == pytest.approx(1e-5)


def test_batch_comparison_fails_when_exact_choice_changes_within_score_tolerance():
    result = compare_batch_scores(
        [{"left": -1.0, "right": -1.00001}],
        [{"left": -1.00001, "right": -1.0}],
        [["left", "right"]],
        score_atol=1e-3,
    )

    assert result["score_match_rate"] == 1
    assert result["choice_match_rate"] == 0
    assert result["passed"] is False


def test_batch_comparison_fails_when_score_difference_exceeds_tolerance():
    result = compare_batch_scores(
        [{"left": -1.0}],
        [{"left": -1.01}],
        [["left"]],
        score_atol=1e-4,
    )

    assert result["score_match_rate"] == 0
    assert result["passed"] is False


def test_batch_comparison_requires_exact_raw_generation_match():
    result = compare_batch_scores(
        [{"left": -1.0}],
        [{"left": -1.0}],
        [["left"]],
        score_atol=1e-4,
        sequential_raw=['{"direction":"left"}'],
        batched_raw=['{"direction": "left"}'],
    )

    assert result["raw_generation_exact_rate"] == 0
    assert result["passed"] is False


def test_batch_comparison_rejects_unpaired_or_incomplete_results():
    with pytest.raises(ValueError, match="both sequential and batched raw"):
        compare_batch_scores(
            [{"left": -1.0}],
            [{"left": -1.0}],
            [["left"]],
            score_atol=1e-4,
            sequential_raw=["left"],
        )

    with pytest.raises(ValueError, match="result counts"):
        compare_batch_scores([], [{"left": -1.0}], [["left"]], score_atol=1e-4)
