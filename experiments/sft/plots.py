"""Headless live training plots and reproducible PNG/SVG publication exports."""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Any

from experiments.common import configure_logging, file_hash, write_json

from .evaluation_plots import render_overview, validate_evaluations
from .training_plots import (
    context,
    load_metrics,
    render_training,
)

logger = logging.getLogger(__name__)


class LivePlots:
    """Refresh PNGs at validation events and throttled training reports."""

    def __init__(self, run_dir: Path, every: int = 100) -> None:
        """Create a throttled live plot updater.

        Args:
            run_dir: Training run directory.
            every: Minimum iteration interval between training-event refreshes.

        Raises:
            ValueError: If the training refresh interval is less than one.
        """
        if every < 1:
            raise ValueError("Plot interval must be positive")

        self.run_dir = run_dir
        self.every = every
        self.last_train_plot = 0

    def update(self, event: str, info: dict[str, Any]) -> None:
        """Refresh plots at validation events and selected training reports."""
        iteration = info["iteration"]
        if event == "valid" or iteration - self.last_train_plot >= self.every:
            render_training(self.run_dir, self.run_dir / "plots", svg=False)
            if event == "train":
                self.last_train_plot = iteration

    def finish(self) -> None:
        """Write final PNG and SVG figures after training completes."""
        render_training(self.run_dir, self.run_dir / "plots", svg=True)


def export(
    run_dir: Path,
    output: Path,
    base_path: Path | None = None,
    candidate_path: Path | None = None,
) -> None:
    """Build a portable plotting payload and export figures from a run.

    Args:
        run_dir: Completed or in-progress SFT run directory.
        output: Destination for figures and portable source data.
        base_path: Optional base-model evaluation JSON report.
        candidate_path: Optional fine-tuned evaluation JSON report.

    Raises:
        ValueError: If only one evaluation report is provided or samples mismatch.
    """
    if bool(base_path) != bool(candidate_path):
        raise ValueError("Provide both base and candidate evaluation reports")

    rows = load_metrics(run_dir / "metrics.jsonl")
    info = context(run_dir)
    payload: dict[str, Any] = {
        "schema_version": 1,
        "run": info,
        "metrics": rows,
        "source_hashes": {
            "metrics": file_hash(run_dir / "metrics.jsonl"),
            "run": file_hash(run_dir / "run.json"),
        },
    }
    if base_path:
        assert candidate_path is not None
        base, candidate = (
            json.loads(base_path.read_text()),
            json.loads(candidate_path.read_text()),
        )
        validate_evaluations(base, candidate)
        for label, report, path in (
            ("base", base, base_path),
            ("sft", candidate, candidate_path),
        ):
            payload[label] = {
                key: report[key]
                for key in (
                    "board_agreement",
                    "games",
                    "inference_policy",
                    "evaluation_dtype",
                    "model_source",
                    "system_prompt_sha256",
                    "max_moves",
                )
            }
            payload[label]["batch_size"] = report.get("batch_size", 1)
            payload["source_hashes"][label] = file_hash(path)

    render_payload(payload, output)


def render_payload(payload: dict[str, Any], output: Path) -> None:
    """Render portable plot input without requiring the source run or model.

    Args:
        payload: Versioned plot input JSON object.
        output: Destination for regenerated figures and CSV.

    Raises:
        ValueError: If the schema or paired evaluation payload is invalid.
    """
    if payload["schema_version"] != 1:
        raise ValueError("Unsupported plot input schema")

    rows, info = payload["metrics"], payload["run"]
    if ("base" in payload) != ("sft" in payload):
        raise ValueError("Plot input requires both base and SFT evaluations")
    if "base" in payload:
        validate_evaluations(payload["base"], payload["sft"])

    render_training(None, output, rows=rows, info=info)
    if "base" in payload:
        render_overview(None, rows, payload["base"], payload["sft"], output, info=info)

    write_json(output / "plot-input.json", payload)
    fields = [
        "event",
        "iteration",
        "train_loss",
        "val_loss",
        "tokens_per_second",
        "iterations_per_second",
        "trained_tokens",
        "peak_memory",
    ]
    with (output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Parse plot-export options and generate the requested figures."""
    configure_logging()

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-dir", type=Path)
    source.add_argument(
        "--input", type=Path, help="Regenerate figures from portable plot-input.json"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--candidate", type=Path)
    args = parser.parse_args()

    if args.input:
        if args.base or args.candidate:
            parser.error(
                "--input already includes evaluation data; omit --base and --candidate"
            )
        output = args.output or args.input.parent
        render_payload(json.loads(args.input.read_text()), output)
    else:
        output = args.output or args.run_dir / "plots"
        export(args.run_dir, output, args.base, args.candidate)

    logger.info("Exported plots and source data to %s", output)


if __name__ == "__main__":
    main()
