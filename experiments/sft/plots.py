"""Headless live training plots and reproducible PNG/SVG publication exports."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import statistics
from pathlib import Path
from typing import Any

from experiments.common import ROOT, configure_logging, file_hash, write_json

logger = logging.getLogger(__name__)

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

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                         "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.edgecolor": "#cbd4da", "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": BG,
                         "axes.facecolor": BG, "svg.fonttype": "none",
                         "svg.hashsalt": "2048-sft-plots-v1"})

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
    train = sorted((r for r in rows if r["event"] == "train"), key=lambda r: r["iteration"])
    valid = sorted((r for r in rows if r["event"] == "valid"), key=lambda r: r["iteration"])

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

    for suffix in (("png", "svg") if svg else ("png",)):
        temporary = output / f".{stem}.tmp.{suffix}"
        fig.savefig(temporary, format=suffix, dpi=100, facecolor=BG,
                    metadata={"Date": None} if suffix == "svg" else None)
        temporary.replace(output / f"{stem}.{suffix}")


def loss_axis(ax: Any, rows: list[dict[str, Any]]) -> None:
    """Draw training and validation loss series on the supplied axes."""
    train, valid = split_metrics(rows)
    if train:
        ax.plot([r["iteration"] for r in train], [r["train_loss"] for r in train],
                color=BLUE, marker="o", markersize=6, linewidth=2.5,
                label="Training: examples used to teach the model")
    if valid:
        ax.plot([r["iteration"] for r in valid], [r["val_loss"] for r in valid],
                color=ORANGE, marker="D", markersize=7, linewidth=2.5, linestyle="--",
                label="Validation: separate examples used to check progress")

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
        data_summary = json.loads(manifest.read_text())["outputs"]["train"] if manifest.exists() else {}

    return {"model_id": config["model_id"], "model_revision": config["model_revision"],
            "config": {k: config[k] for k in ("batch_size", "iters", "learning_rate", "lora_parameters", "num_layers", "seed")},
            "loss_version": run.get("loss_version"), "status": run["status"],
            "training_rows": data_summary.get("rows", run["preflight"]["train"]["rows"]),
            "training_games": data_summary.get("games"),
            "elapsed_seconds": run.get("elapsed_seconds"), "peak_memory_bytes": run.get("peak_memory_bytes"),
            "report_label": config.get("report_label", "Local smoke test" if run_dir.name.startswith("sft-smoke") else "Local SFT run"),
            "dataset_credit": "yethdev/2048-gameplay-dataset (Yeth)"}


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
    credit = ("Lower loss is better. Training is averaged over reporting windows; validation checks sampled, separate games.\n"
              f"Loss covers answer JSON + EOS, including response format. Dataset: {info['dataset_credit']}")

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
        axes[0].plot(x, [r["peak_memory"] for r in train], color=BLUE, marker="o", linewidth=2.3)
        axes[0].set_title("Memory needed for training", loc="left", weight="bold", pad=16)
        axes[0].set_ylabel("Peak MLX memory (GB)")

        axes[1].plot(x, [r["tokens_per_second"] for r in train], color=ORANGE, marker="o", linewidth=2.3)
        axes[1].set_title("Training speed", loc="left", weight="bold", pad=16)
        axes[1].set_ylabel("Answer tokens processed per second")

        for ax, field in zip(axes, ("peak_memory", "tokens_per_second")):
            ax.set_xlabel("Training steps (completed batches)")
            ax.set_ylim(0, max(r[field] for r in train) * 1.12 or 1)
            style_axis(ax)

        footer(fig, f"Memory is allocator peak, not total system RAM. Throughput excludes prompt tokens; includes JSON + EOS targets.\nDataset: {info['dataset_credit']}")
        save(fig, output, "training-resources", svg=svg)
        plt.close(fig)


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


def validate_evaluations(
    base: dict[str, Any], candidate: dict[str, Any]
) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
    """Require evaluation reports to contain the same comparable samples.

    Args:
        base: Base-model evaluation report.
        candidate: Fine-tuned-model evaluation report.

    Returns:
        Game results indexed by seed for both reports.

    Raises:
        ValueError: If settings, board identities, or complete game seeds differ.
    """
    for field in ("inference_policy", "evaluation_dtype", "model_source", "system_prompt_sha256", "max_moves"):
        if base.get(field) != candidate.get(field):
            raise ValueError(f"Evaluation settings differ: {field}")
    if base.get("batch_size", 1) != candidate.get("batch_size", 1):
        raise ValueError("Evaluation settings differ: batch_size")

    a, b = base["board_agreement"], candidate["board_agreement"]
    if a["source_sha256"] != b["source_sha256"] or a["rows"] != b["rows"]:
        raise ValueError("Board evaluation samples differ")
    if [(d["game_id"], d["move_number"], d["target"]) for d in a["decisions"]] != [(d["game_id"], d["move_number"], d["target"]) for d in b["decisions"]]:
        raise ValueError("Board decision identities differ")

    games_a = {g["seed"]: g for g in base["games"]}
    games_b = {g["seed"]: g for g in candidate["games"]}
    if not games_a or games_a.keys() != games_b.keys():
        raise ValueError("Gameplay seed sets differ or are empty")
    if len(games_a) != len(base["games"]) or len(games_b) != len(candidate["games"]):
        raise ValueError("Duplicate gameplay seeds")
    if any(g["status"] != "game_over" for g in list(games_a.values()) + list(games_b.values())):
        raise ValueError("Shareable comparison requires complete games")

    return games_a, games_b


def gameplay_axis(
    ax: Any,
    games_a: dict[int, dict[str, Any]],
    games_b: dict[int, dict[str, Any]],
    *,
    horizontal: bool = False,
    game_offset: int = 0,
) -> None:
    """Draw paired game scores while keeping model colors fixed.

    Args:
        ax: Matplotlib axes for the comparison.
        games_a: Base-model games indexed by seed.
        games_b: Candidate-model games indexed by seed.
        horizontal: Use horizontal bars for the per-game detail figure.
        game_offset: Number of games shown on earlier detail pages.
    """
    seeds = sorted(games_a)
    before = [games_a[s]["score"] for s in seeds]
    after = [games_b[s]["score"] for s in seeds]
    positions = list(range(len(seeds)))
    labels = [f"Game {i + 1 + game_offset}\n(seed {seed})" for i, seed in enumerate(seeds)]

    if horizontal:
        a = ax.barh([p - 0.19 for p in positions], before, height=0.34, color=BLUE,
                    label="Before training (base model)")
        b = ax.barh([p + 0.19 for p in positions], after, height=0.34, color=ORANGE,
                    label="After fine-tuning (SFT)")
        ax.set_yticks(positions, labels, fontsize=11)
        ax.invert_yaxis()
        ax.set_xlabel("Final game score — higher is better")
        ax.set_xlim(0, max(before + after) * 1.2 or 1)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dde3e7", linewidth=0.8)
        ax.tick_params(length=0)
        ax.legend(frameon=False, fontsize=12, loc="lower left", bbox_to_anchor=(0, 1.03), ncol=2)
    else:
        a = ax.bar([p - 0.19 for p in positions], before, width=0.34, color=BLUE,
                   label="Before training (base model)")
        b = ax.bar([p + 0.19 for p in positions], after, width=0.34, color=ORANGE,
                   label="After fine-tuning (SFT)")
        ax.set_xticks(positions, labels, fontsize=11)
        ax.set_ylabel("Final game score")
        ax.set_ylim(0, max(before + after) * 1.25 or 1)
        ax.legend(frameon=False, fontsize=10, loc="upper right")
        style_axis(ax)

    for bars, values in ((a, before), (b, after)):
        ax.bar_label(bars, labels=[f"{v:,}" for v in values], padding=5, fontsize=11, weight="bold")


def render_gameplay(
    games_a: dict[int, dict[str, Any]],
    games_b: dict[int, dict[str, Any]],
    info: dict[str, Any],
    output: Path,
) -> None:
    """Export a fixed-size summary and readable pages of matched game scores.

    Args:
        games_a: Base-model results indexed by seed.
        games_b: Fine-tuned results for the same seeds.
        info: Model and dataset context for figure labels.
        output: Destination for the summary and optional detail pages.
    """
    plt = pyplot()
    seeds = sorted(games_a)
    before = [games_a[seed]["score"] for seed in seeds]
    after = [games_b[seed]["score"] for seed in seeds]
    subtitle = f"{info['model_id']}  |  {len(seeds)} matched games  |  {info.get('report_label', 'Local SFT')}"
    note = ("Each pair uses the same starting board and tile-spawn seed. Higher scores are better.\n"
            f"Development evaluation. Dataset: {info['dataset_credit']}")

    if len(seeds) <= GAMES_PER_PAGE:
        fig, ax = plt.subplots(figsize=(16, 10))
        fig.subplots_adjust(left=0.17, right=0.93, bottom=0.19, top=0.76)
        title(fig, "Same games, before and after fine-tuning", subtitle)
        gameplay_axis(ax, games_a, games_b, horizontal=True)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(16, 10))
        fig.subplots_adjust(left=0.09, right=0.94, bottom=0.21, top=0.76, wspace=0.35)
        title(fig, "Game scores before and after fine-tuning", subtitle)
        improved = sum(b > a for a, b in zip(before, after))
        tied = sum(b == a for a, b in zip(before, after))
        fig.text(0.075, 0.835,
                 f"SFT scored higher in {improved}/{len(seeds)} games  ·  "
                 f"Lower in {len(seeds) - improved - tied}  ·  Unchanged in {tied}",
                 fontsize=14, weight="bold")

        paired, summary = axes
        limit = max(before + after) * 1.08 or 1
        paired.scatter(before, after, s=48, color=ORANGE, alpha=0.75,
                       edgecolors=BG, linewidths=0.6, label="One point = one matched game")
        paired.plot([0, limit], [0, limit], color=MUTED, linestyle="--", linewidth=1.5,
                    label="Equal scores before and after")
        paired.set(xlim=(0, limit), ylim=(0, limit),
                   xlabel="Before training: final game score",
                   ylabel="After fine-tuning: final game score")
        paired.set_aspect("equal", adjustable="box")
        paired.set_title("All games, paired by seed", loc="left", fontsize=16, weight="bold", pad=18)
        paired.text(0, -0.15, "Above the dashed line: SFT scored higher", transform=paired.transAxes,
                    fontsize=11, color=MUTED)
        paired.legend(loc="lower right", frameon=False, fontsize=10)
        style_axis(paired)

        centers = [0, 1]
        for offset, values, color, label in (
            (-0.18, before, BLUE, "Before training (base model)"),
            (0.18, after, ORANGE, "After fine-tuning (SFT)"),
        ):
            stats = [statistics.mean(values), statistics.median(values)]
            bars = summary.bar([x + offset for x in centers], stats, width=0.32,
                               color=color, label=label)
            summary.bar_label(bars, labels=[f"{value:,.0f}" for value in stats],
                              padding=6, fontsize=13, weight="bold")
        summary.set_xticks(centers, ["Average score", "Median score"], fontsize=12)
        summary.set_ylabel("Final game score")
        summary.set_ylim(0, max(statistics.mean(after), statistics.mean(before),
                                statistics.median(after), statistics.median(before)) * 1.35 or 1)
        summary.set_title("Typical game performance", loc="left", fontsize=16, weight="bold", pad=18)
        summary.legend(frameon=False, fontsize=11, loc="upper left")
        style_axis(summary)

    footer(fig, note)
    save(fig, output, "gameplay-comparison", svg=True)
    plt.close(fig)

    if len(seeds) > GAMES_PER_PAGE:
        # Keep every seed available without shrinking a 100-game chart for sharing.
        score_limit = max(before + after) * 1.2 or 1
        for start in range(0, len(seeds), GAMES_PER_PAGE):
            page_seeds = seeds[start:start + GAMES_PER_PAGE]
            first = {seed: games_a[seed] for seed in page_seeds}
            second = {seed: games_b[seed] for seed in page_seeds}
            fig, ax = plt.subplots(figsize=(16, 10))
            fig.subplots_adjust(left=0.17, right=0.93, bottom=0.19, top=0.76)
            title(fig, f"Game details: {start + 1}–{start + len(page_seeds)} of {len(seeds)}", subtitle)
            gameplay_axis(ax, first, second, horizontal=True, game_offset=start)
            ax.set_xlim(0, score_limit)
            footer(fig, note)
            save(fig, output / "gameplay-details", f"page-{start // GAMES_PER_PAGE + 1:02d}", svg=True)
            plt.close(fig)


def agreement_counts(agreement: dict[str, Any], *, raw: bool = False) -> tuple[int, int]:
    """Count expert matches over all sampled boards, including invalid raw outputs.

    Args:
        agreement: Board evaluation with decisions and its recorded row count.
        raw: Compare raw generated actions instead of candidate-scored actions.

    Returns:
        Number of expert matches and total sampled boards.

    Raises:
        ValueError: If decisions are empty, the row count differs, or raw data is missing.
    """
    decisions = agreement["decisions"]
    total = len(decisions)
    if not total or total != agreement["rows"]:
        raise ValueError("Expert agreement requires nonempty decisions matching the row count")
    if raw and any("raw_action" not in decision or "raw_valid" not in decision for decision in decisions):
        raise ValueError("Raw expert agreement requires raw action and validity for every board")
    correct = sum(
        (decision["raw_valid"] and decision["raw_action"] == decision["target"])
        if raw else decision["prediction"] == decision["target"]
        for decision in decisions
    )
    return correct, total


def agreement_axis(ax: Any, agreements: list[dict[str, Any]], *, raw: bool = False) -> None:
    """Draw expert agreement with exact counts and a fixed percentage scale.

    Args:
        ax: Matplotlib axes for the comparison.
        agreements: Base and fine-tuned board evaluations in that order.
        raw: Display generated-action agreement instead of candidate scoring.
    """
    counts = [agreement_counts(agreement, raw=raw) for agreement in agreements]
    values = [100 * correct / total for correct, total in counts]
    ax.bar([0, 1], values, color=[BLUE, ORANGE], width=0.52)
    for x, (value, (correct, total)) in enumerate(zip(values, counts)):
        inside = value > 85
        ax.text(x, value - 4 if inside else value + 3,
                f"{value:.1f}%\n{correct}/{total} boards", ha="center",
                va="top" if inside else "bottom", fontsize=14, weight="bold",
                color="white" if inside else INK)
    ax.set_xticks([0, 1], ["Before training\n(base model)", "After fine-tuning\n(SFT)"], fontsize=12)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Actions matching the expert (%)")
    ax.set_title("Raw JSON generation" if raw else "Legal-action scoring",
                 loc="left", fontsize=16, weight="bold", pad=48)
    ax.text(0, 1.04, f"Change: {values[1] - values[0]:+.1f} percentage points",
            transform=ax.transAxes, fontsize=12, color=MUTED)
    style_axis(ax)


def render_expert_agreement(
    base: dict[str, Any], candidate: dict[str, Any], info: dict[str, Any], output: Path,
) -> None:
    """Export expert imitation metrics independently from the training overview.

    Args:
        base: Base-model evaluation report.
        candidate: Fine-tuned evaluation report with the same board sample.
        info: Model and dataset context.
        output: Destination for PNG and SVG figures.

    Raises:
        ValueError: If raw generation is present for only one model or decoding differs.
    """
    plt = pyplot()
    agreements = [base["board_agreement"], candidate["board_agreement"]]
    has_raw = [any("raw_action" in decision for decision in a["decisions"]) for a in agreements]
    if has_raw[0] != has_raw[1]:
        raise ValueError("Raw generation must be available for both models or neither")
    if all(has_raw) and agreements[0].get("raw_decode") != agreements[1].get("raw_decode"):
        raise ValueError("Raw generation decoding settings differ")
    fig = plt.figure(figsize=(16, 10))
    title(fig, "Does the model choose the expert's move?",
          f"{info['model_id']}  |  {agreements[0]['rows']} identical validation boards  |  Higher agreement is better")
    if all(has_raw):
        axes = fig.subplots(1, 2)
        fig.subplots_adjust(left=0.09, right=0.94, bottom=0.27, top=0.72, wspace=0.32)
        agreement_axis(axes[0], agreements)
        agreement_axis(axes[1], agreements, raw=True)
        for ax, label in zip(axes, (
            "Ranks complete legal JSON answers, including EOS.",
            "Generates an action; invalid outputs count as incorrect.",
        )):
            ax.text(0, -0.21, label, transform=ax.transAxes, fontsize=10, color=MUTED)
        valid = [sum(decision["raw_valid"] for decision in a["decisions"]) for a in agreements]
        fig.text(0.075, 0.12,
                 f"Valid raw JSON actions: base {valid[0]}/{agreements[0]['rows']}  ·  "
                 f"SFT {valid[1]}/{agreements[1]['rows']}", fontsize=12, color=MUTED)
    else:
        ax = fig.add_subplot(111)
        fig.subplots_adjust(left=0.2, right=0.84, bottom=0.22, top=0.72)
        agreement_axis(ax, agreements)
    games = len({decision["game_id"] for decision in agreements[0]["decisions"]})
    footer(fig, f"Validation sample: {agreements[0]['rows']} boards from {games} source games. Agreement measures imitation, not game success.\n"
           f"Dataset: {info['dataset_credit']}")
    save(fig, output, "expert-agreement", svg=True)
    plt.close(fig)


def render_overview(
    run_dir: Path | None,
    rows: list[dict[str, Any]],
    base: dict[str, Any],
    candidate: dict[str, Any],
    output: Path,
    *,
    info: dict[str, Any] | None = None,
) -> None:
    """Export the loss, game score, expert agreement, and paired-game figures."""
    games_a, games_b = validate_evaluations(base, candidate)
    plt = pyplot()
    if info is None:
        assert run_dir is not None
        info = context(run_dir)

    fig = plt.figure(figsize=(16, 10))
    title(fig, "Fine-tuning Qwen3 on a Mac",
          f"{info['model_id']}  |  BF16 LoRA training / FP32 evaluation  |  {info.get('report_label', 'Local SFT')}")
    grid = fig.add_gridspec(2, 2, left=0.09, right=0.94, bottom=0.21, top=0.81, hspace=0.68, wspace=0.32,
                           height_ratios=[1.1, 1])

    loss = fig.add_subplot(grid[0, :])
    loss_axis(loss, rows)
    loss.set_title("Learning progress · lower loss is better", loc="left", fontsize=14, weight="bold", pad=14)

    scores = fig.add_subplot(grid[1, 0])
    if len(games_a) <= 4:
        gameplay_axis(scores, games_a, games_b)
        scores.set_title("Game scores · higher is better", loc="left", fontsize=14, weight="bold", pad=34)
        scores.text(0, 1.04, "Each pair uses the same starting board and random seed.",
                    transform=scores.transAxes, fontsize=10, color=MUTED)
    else:
        means = [sum(g["score"] for g in games.values()) / len(games) for games in (games_a, games_b)]
        bars = scores.bar([0, 1], means, color=[BLUE, ORANGE], width=0.52)
        scores.bar_label(bars, labels=[f"{m:,.0f}" for m in means], padding=5, fontsize=11, weight="bold")
        scores.set_xticks([0, 1], ["Before training", "After fine-tuning"], fontsize=11)
        scores.set_ylabel("Average final game score")
        scores.set_ylim(0, max(means) * 1.25 or 1)
        scores.set_title(f"Average score · {len(games_a)} matched games", loc="left", fontsize=14, weight="bold", pad=34)
        scores.text(0, 1.04, "Individual game pairs: gameplay-comparison.png", transform=scores.transAxes,
                    fontsize=10, color=MUTED)
        style_axis(scores)

    accuracy = fig.add_subplot(grid[1, 1])
    agreements = [base["board_agreement"], candidate["board_agreement"]]
    values = [a["accuracy"] * 100 for a in agreements]
    accuracy.bar([0, 1], values, color=[BLUE, ORANGE], width=0.52)
    for x, (value, agreement) in enumerate(zip(values, agreements)):
        correct = sum(d["prediction"] == d["target"] for d in agreement["decisions"])
        accuracy.text(x, value + 4, f"{value:.1f}%\n{correct}/{agreement['rows']}", ha="center", fontsize=11, weight="bold")

    accuracy.set_xticks([0, 1], ["Before training\n(base model)", "After fine-tuning\n(SFT)"], fontsize=11)
    accuracy.set_ylim(0, 100)
    accuracy.set_ylabel("Moves matching the expert (%)")
    accuracy.set_title("Agreement with expert moves", loc="left", fontsize=14, weight="bold", pad=34)
    accuracy.text(0, 1.04, "Same validation boards for both models.", transform=accuracy.transAxes,
                  fontsize=10, color=MUTED)
    style_axis(accuracy)

    n_games = len({d["game_id"] for d in base["board_agreement"]["decisions"]})
    footer(fig, f"Training: {info['training_rows']} decisions from {info['training_games']} games. Validation: {agreements[0]['rows']} boards from {n_games} game(s). Gameplay: {len(games_a)} matched games.\nDevelopment results; broader generalization is not established. Dataset: {info['dataset_credit']}")
    save(fig, output, "smoke-overview", svg=True)
    plt.close(fig)
    render_gameplay(games_a, games_b, info, output)
    render_expert_agreement(base, candidate, info, output)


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
        base, candidate = json.loads(base_path.read_text()), json.loads(candidate_path.read_text())
        validate_evaluations(base, candidate)
        for label, report, path in (("base", base, base_path), ("sft", candidate, candidate_path)):
            payload[label] = {
                key: report[key] for key in (
                    "board_agreement", "games", "inference_policy", "evaluation_dtype",
                    "model_source", "system_prompt_sha256", "max_moves",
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
    fields = ["event", "iteration", "train_loss", "val_loss", "tokens_per_second", "iterations_per_second", "trained_tokens", "peak_memory"]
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
    source.add_argument("--input", type=Path, help="Regenerate figures from portable plot-input.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--candidate", type=Path)
    args = parser.parse_args()

    if args.input:
        if args.base or args.candidate:
            parser.error("--input already includes evaluation data; omit --base and --candidate")
        output = args.output or args.input.parent
        render_payload(json.loads(args.input.read_text()), output)
    else:
        output = args.output or args.run_dir / "plots"
        export(args.run_dir, output, args.base, args.candidate)

    logger.info("Exported plots and source data to %s", output)


if __name__ == "__main__":
    main()
