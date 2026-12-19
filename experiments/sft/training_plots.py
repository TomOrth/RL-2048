"""Render training metrics and provide shared chart styles."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from experiments.common import ROOT


BLUE = "#2364aa"
ORANGE = "#c85a24"
INK = "#172f42"
MUTED = "#556674"
BG = "#fcfcfa"
GAMES_PER_PAGE = 10


def pyplot() -> Any:
    """Load the noninteractive Matplotlib interface on first plot use.

    Returns:
        The configured ``matplotlib.pyplot`` module.
    """
    # Keep font-cache writes inside an allowed location; no window or GPU required.
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "artifacts/matplotlib-cache"))

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.edgecolor": "#cbd4da",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": BG,
            "axes.facecolor": BG,
            "svg.fonttype": "none",
            "svg.hashsalt": "2048-sft-plots-v1",
        }
    )

    return plt


def load_metrics(path: Path) -> list[dict[str, Any]]:
    """Load training metric events from JSONL.

    Args:
        path: Metrics JSONL file.

    Returns:
        Parsed event records in file order.

    Raises:
        ValueError: If the file contains no metric rows.
    """
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("No metric records yet")

    return rows


def split_metrics(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Separate training and validation events in iteration order.

    Args:
        rows: Mixed metric events.

    Returns:
        Training events and validation events, each ordered by iteration.
    """
    # Validation callback iteration is the number of completed minibatches;
    # training reports give the end of each logging window. Preserve those values.
    train = sorted(
        (r for r in rows if r["event"] == "train"), key=lambda r: r["iteration"]
    )
    valid = sorted(
        (r for r in rows if r["event"] == "valid"), key=lambda r: r["iteration"]
    )

    return train, valid


def style_axis(ax: Any) -> None:
    """Apply the shared grid and tick styling to a Matplotlib axes."""
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dde3e7", linewidth=0.8)
    ax.tick_params(length=0)


def title(fig: Any, heading: str, subtitle: str) -> None:
    """Place the standard heading and subtitle on a Matplotlib figure."""
    fig.text(0.075, 0.945, heading, fontsize=25, weight="bold", va="top")
    fig.text(0.075, 0.893, subtitle, fontsize=12, color=MUTED, va="top")


def footer(fig: Any, text: str) -> None:
    """Place an explanatory note at the bottom of a figure."""
    fig.text(0.075, 0.035, text, fontsize=11, color=MUTED, va="bottom", linespacing=1.6)


def save(fig: Any, output: Path, stem: str, *, svg: bool) -> None:
    """Atomically export a figure as PNG and optionally editable SVG.

    Args:
        fig: Matplotlib figure to export.
        output: Destination directory.
        stem: Filename stem without extension.
        svg: Whether to also write the SVG version.
    """
    output.mkdir(parents=True, exist_ok=True)

    for suffix in ("png", "svg") if svg else ("png",):
        temporary = output / f".{stem}.tmp.{suffix}"
        fig.savefig(
            temporary,
            format=suffix,
            dpi=100,
            facecolor=BG,
            metadata={"Date": None} if suffix == "svg" else None,
        )
        temporary.replace(output / f"{stem}.{suffix}")


def loss_axis(ax: Any, rows: list[dict[str, Any]]) -> None:
    """Draw training and validation loss series on the supplied axes."""
    train, valid = split_metrics(rows)
    if train:
        ax.plot(
            [r["iteration"] for r in train],
            [r["train_loss"] for r in train],
            color=BLUE,
            marker="o",
            markersize=6,
            linewidth=2.5,
            label="Training: examples used to teach the model",
        )
    if valid:
        ax.plot(
            [r["iteration"] for r in valid],
            [r["val_loss"] for r in valid],
            color=ORANGE,
            marker="D",
            markersize=7,
            linewidth=2.5,
            linestyle="--",
            label="Validation: separate examples used to check progress",
        )

    ax.set_xlabel("Training steps (completed batches)")
    ax.set_ylabel("Prediction error (loss)")
    ax.set_ylim(bottom=0)
    ax.set_xlim(left=0)
    style_axis(ax)
    ax.legend(frameon=False, fontsize=12, handlelength=3, labelspacing=0.8)


def context(run_dir: Path) -> dict[str, Any]:
    """Collect model, dataset, and training metadata for figure labels.

    Args:
        run_dir: Run directory containing ``run.json``.

    Returns:
        Stable context fields used by training and comparison figures.
    """
    run = json.loads((run_dir / "run.json").read_text())
    config = run["config"]
    data_summary = run.get("training_data_summary")
    if data_summary is None:
        manifest = ROOT / config["data"] / "manifest.json"
        data_summary = (
            json.loads(manifest.read_text())["outputs"]["train"]
            if manifest.exists()
            else {}
        )

    return {
        "model_id": config["model_id"],
        "model_revision": config["model_revision"],
        "config": {
            k: config[k]
            for k in (
                "batch_size",
                "iters",
                "learning_rate",
                "lora_parameters",
                "num_layers",
                "seed",
            )
        },
        "loss_version": run.get("loss_version"),
        "status": run["status"],
        "training_rows": data_summary.get("rows", run["preflight"]["train"]["rows"]),
        "training_games": data_summary.get("games"),
        "elapsed_seconds": run.get("elapsed_seconds"),
        "peak_memory_bytes": run.get("peak_memory_bytes"),
        "report_label": config.get(
            "report_label",
            "Local smoke test"
            if run_dir.name.startswith("sft-smoke")
            else "Local SFT run",
        ),
        "dataset_credit": "yethdev/2048-gameplay-dataset (Yeth)",
    }


def render_training(
    run_dir: Path | None,
    output: Path,
    *,
    svg: bool = True,
    rows: list[dict[str, Any]] | None = None,
    info: dict[str, Any] | None = None,
) -> None:
    """Render loss and resource charts from a run or supplied plot payload.

    Args:
        run_dir: Optional source run directory; required when rows or info are absent.
        output: Figure output directory.
        svg: Whether to emit editable SVG copies.
        rows: Optional already-loaded metric events.
        info: Optional already-collected run context.
    """
    plt = pyplot()
    if rows is None:
        assert run_dir is not None
        rows = load_metrics(run_dir / "metrics.jsonl")
    if info is None:
        assert run_dir is not None
        info = context(run_dir)

    scope = f"{info['training_rows']:,} training decisions"
    if info["training_games"] is not None:
        scope += f" from {info['training_games']:,} games"
    subtitle = f"{info['model_id']}  |  LoRA rank {info['config']['lora_parameters']['rank']}  |  {scope}"
    credit = (
        "Lower loss is better. Training is averaged over reporting windows; validation checks sampled, separate games.\n"
        f"Loss covers answer JSON + EOS, including response format. Dataset: {info['dataset_credit']}"
    )

    fig, ax = plt.subplots(figsize=(16, 10))
    fig.subplots_adjust(left=0.09, right=0.94, bottom=0.19, top=0.81)
    title(fig, "Training vs. validation: learning progress", subtitle)
    loss_axis(ax, rows)
    footer(fig, credit)
    save(fig, output, "training-loss", svg=svg)
    plt.close(fig)

    train, _ = split_metrics(rows)
    if train:
        fig, axes = plt.subplots(1, 2, figsize=(16, 10))
        fig.subplots_adjust(left=0.09, right=0.94, bottom=0.22, top=0.79, wspace=0.3)
        title(fig, "Local training resource usage", subtitle)

        x = [r["iteration"] for r in train]
        axes[0].plot(
            x, [r["peak_memory"] for r in train], color=BLUE, marker="o", linewidth=2.3
        )
        axes[0].set_title(
            "Memory needed for training", loc="left", weight="bold", pad=16
        )
        axes[0].set_ylabel("Peak MLX memory (GB)")

        axes[1].plot(
            x,
            [r["tokens_per_second"] for r in train],
            color=ORANGE,
            marker="o",
            linewidth=2.3,
        )
        axes[1].set_title("Training speed", loc="left", weight="bold", pad=16)
        axes[1].set_ylabel("Answer tokens processed per second")

        for ax, field in zip(axes, ("peak_memory", "tokens_per_second")):
            ax.set_xlabel("Training steps (completed batches)")
            ax.set_ylim(0, max(r[field] for r in train) * 1.12 or 1)
            style_axis(ax)

        footer(
            fig,
            f"Memory is allocator peak, not total system RAM. Throughput excludes prompt tokens; includes JSON + EOS targets.\nDataset: {info['dataset_credit']}",
        )
        save(fig, output, "training-resources", svg=svg)
        plt.close(fig)
