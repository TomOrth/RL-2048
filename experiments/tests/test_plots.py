"""Plot comparisons must keep the same evaluation samples and settings."""

from copy import deepcopy
import json
from pathlib import Path
from typing import Any

import pytest

from experiments.sft import evaluation_plots, plots, training_plots


def evaluation():
    return {
        "inference_policy": "legal-json-candidates",
        "evaluation_dtype": "float32",
        "model_source": {"id": "Qwen/Qwen3-1.7B", "revision": "same"},
        "system_prompt_sha256": "same-prompt",
        "max_moves": 10000,
        "board_agreement": {
            "source_sha256": "same-boards", "rows": 1, "accuracy": 1.0,
            "decisions": [{"game_id": 5, "move_number": 12, "target": "left", "prediction": "left"}],
        },
        "games": [{"seed": 100000, "status": "game_over", "score": 360}],
    }


@pytest.mark.parametrize("field,value", [
    ("evaluation_dtype", "bfloat16"),
    ("inference_policy", "raw-generation"),
    ("model_source", {"revision": "other"}),
    ("system_prompt_sha256", "other"),
    ("max_moves", 100),
    ("batch_size", 8),
])
def test_plot_comparison_rejects_different_settings(field, value):
    base = evaluation()
    candidate = deepcopy(base)
    candidate[field] = value
    with pytest.raises(ValueError, match=field):
        evaluation_plots.validate_evaluations(base, candidate)


@pytest.mark.parametrize("mutation", ["source", "decision", "seed", "duplicate", "capped"])
def test_plot_comparison_rejects_unpaired_or_incomplete_samples(mutation):
    base = evaluation()
    candidate = deepcopy(base)
    if mutation == "source":
        candidate["board_agreement"]["source_sha256"] = "other"
    elif mutation == "decision":
        candidate["board_agreement"]["decisions"][0]["move_number"] += 1
    elif mutation == "seed":
        candidate["games"][0]["seed"] += 1
    elif mutation == "duplicate":
        candidate["games"].append(deepcopy(candidate["games"][0]))
    else:
        candidate["games"][0]["status"] = "capped"
    with pytest.raises(ValueError):
        evaluation_plots.validate_evaluations(base, candidate)


def test_plot_comparison_allows_real_score_and_prediction_changes():
    base = evaluation()
    candidate = deepcopy(base)
    candidate["games"][0]["score"] = 3308
    candidate["board_agreement"]["decisions"][0]["prediction"] = "up"
    candidate["board_agreement"]["accuracy"] = 0.0
    a, b = evaluation_plots.validate_evaluations(base, candidate)
    assert a[100000]["score"] == 360
    assert b[100000]["score"] == 3308


def test_live_plots_throttle_training_and_always_export_validation_and_final(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(plots, "render_training", lambda run, output, **kw: calls.append(kw["svg"]))
    live = plots.LivePlots(tmp_path, every=100)
    for event, iteration in [("valid", 0), ("train", 10), ("valid", 49),
                             ("train", 50), ("valid", 99), ("train", 100), ("train", 110)]:
        live.update(event, {"iteration": iteration})
    assert calls == [False, False, False, False]
    live.finish()
    assert calls[-1] is True


def test_plot_iteration_positions_preserve_completed_minibatches():
    rows = [{"event": "valid", "iteration": 99}, {"event": "train", "iteration": 100},
            {"event": "valid", "iteration": 0}, {"event": "valid", "iteration": 49}]
    train, valid = training_plots.split_metrics(rows)
    assert [r["iteration"] for r in valid] == [0, 49, 99]
    assert train[0]["iteration"] == 100


def test_raw_agreement_includes_invalid_outputs_in_the_denominator():
    agreement = {
        "rows": 3,
        "decisions": [
            {"target": "left", "prediction": "left", "raw_action": "left", "raw_valid": True},
            {"target": "right", "prediction": "left", "raw_action": None, "raw_valid": False},
            {"target": "up", "prediction": "up", "raw_action": "left", "raw_valid": True},
        ],
    }
    assert evaluation_plots.agreement_counts(agreement) == (2, 3)
    assert evaluation_plots.agreement_counts(agreement, raw=True) == (1, 3)
    agreement["rows"] = 4
    with pytest.raises(ValueError, match="row count"):
        evaluation_plots.agreement_counts(agreement)


def test_portable_plot_export_preserves_batch_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "metrics.jsonl").write_text('{"event":"train","iteration":1,"train_loss":1}\n')
    (run / "run.json").write_text("{}")
    report = evaluation()
    report["batch_size"] = 8
    base, candidate = tmp_path / "base.json", tmp_path / "sft.json"
    for path in (base, candidate):
        path.write_text(json.dumps(report))
    captured: dict[str, Any] = {}
    monkeypatch.setattr(plots, "context", lambda _run: {})
    monkeypatch.setattr(plots, "render_payload", lambda payload, _output: captured.update(payload))

    plots.export(run, tmp_path / "figures", base, candidate)
    assert captured["base"]["batch_size"] == captured["sft"]["batch_size"] == 8
    captured["sft"]["batch_size"] = 1
    with pytest.raises(ValueError, match="batch_size"):
        evaluation_plots.validate_evaluations(captured["base"], captured["sft"])
