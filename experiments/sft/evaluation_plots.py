"""Validate paired evaluations and plot gameplay and move agreement."""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any

from .training_plots import (
    BG,
    BLUE,
    GAMES_PER_PAGE,
    INK,
    MUTED,
    ORANGE,
    context,
    footer,
    loss_axis,
    pyplot,
    save,
    style_axis,
    title,
)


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
    for field in (
        "inference_policy",
        "evaluation_dtype",
        "model_source",
        "system_prompt_sha256",
        "max_moves",
    ):
        if base.get(field) != candidate.get(field):
            raise ValueError(f"Evaluation settings differ: {field}")
    if base.get("batch_size", 1) != candidate.get("batch_size", 1):
        raise ValueError("Evaluation settings differ: batch_size")

    a, b = base["board_agreement"], candidate["board_agreement"]
    if a["source_sha256"] != b["source_sha256"] or a["rows"] != b["rows"]:
        raise ValueError("Board evaluation samples differ")
    if [(d["game_id"], d["move_number"], d["target"]) for d in a["decisions"]] != [
        (d["game_id"], d["move_number"], d["target"]) for d in b["decisions"]
    ]:
        raise ValueError("Board decision identities differ")

    games_a = {g["seed"]: g for g in base["games"]}
    games_b = {g["seed"]: g for g in candidate["games"]}
    if not games_a or games_a.keys() != games_b.keys():
        raise ValueError("Gameplay seed sets differ or are empty")
    if len(games_a) != len(base["games"]) or len(games_b) != len(candidate["games"]):
        raise ValueError("Duplicate gameplay seeds")
    if any(
        g["status"] != "game_over"
        for g in list(games_a.values()) + list(games_b.values())
    ):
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
    labels = [
        f"Game {i + 1 + game_offset}\n(seed {seed})" for i, seed in enumerate(seeds)
    ]

    if horizontal:
        a = ax.barh(
            [p - 0.19 for p in positions],
            before,
            height=0.34,
            color=BLUE,
            label="Before training (base model)",
        )
        b = ax.barh(
            [p + 0.19 for p in positions],
            after,
            height=0.34,
            color=ORANGE,
            label="After fine-tuning (SFT)",
        )
        ax.set_yticks(positions, labels, fontsize=11)
        ax.invert_yaxis()
        ax.set_xlabel("Final game score — higher is better")
        ax.set_xlim(0, max(before + after) * 1.2 or 1)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dde3e7", linewidth=0.8)
        ax.tick_params(length=0)
        ax.legend(
            frameon=False,
            fontsize=12,
            loc="lower left",
            bbox_to_anchor=(0, 1.03),
            ncol=2,
        )
    else:
        a = ax.bar(
            [p - 0.19 for p in positions],
            before,
            width=0.34,
            color=BLUE,
            label="Before training (base model)",
        )
        b = ax.bar(
            [p + 0.19 for p in positions],
            after,
            width=0.34,
            color=ORANGE,
            label="After fine-tuning (SFT)",
        )
        ax.set_xticks(positions, labels, fontsize=11)
        ax.set_ylabel("Final game score")
        ax.set_ylim(0, max(before + after) * 1.25 or 1)
        ax.legend(frameon=False, fontsize=10, loc="upper right")
        style_axis(ax)

    for bars, values in ((a, before), (b, after)):
        ax.bar_label(
            bars,
            labels=[f"{v:,}" for v in values],
            padding=5,
            fontsize=11,
            weight="bold",
        )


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
    note = (
        "Each pair uses the same starting board and tile-spawn seed. Higher scores are better.\n"
        f"Development evaluation. Dataset: {info['dataset_credit']}"
    )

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
        fig.text(
            0.075,
            0.835,
            f"SFT scored higher in {improved}/{len(seeds)} games  ·  "
            f"Lower in {len(seeds) - improved - tied}  ·  Unchanged in {tied}",
            fontsize=14,
            weight="bold",
        )

        paired, summary = axes
        limit = max(before + after) * 1.08 or 1
        paired.scatter(
            before,
            after,
            s=48,
            color=ORANGE,
            alpha=0.75,
            edgecolors=BG,
            linewidths=0.6,
            label="One point = one matched game",
        )
        paired.plot(
            [0, limit],
            [0, limit],
            color=MUTED,
            linestyle="--",
            linewidth=1.5,
            label="Equal scores before and after",
        )
        paired.set(
            xlim=(0, limit),
            ylim=(0, limit),
            xlabel="Before training: final game score",
            ylabel="After fine-tuning: final game score",
        )
        paired.set_aspect("equal", adjustable="box")
        paired.set_title(
            "All games, paired by seed", loc="left", fontsize=16, weight="bold", pad=18
        )
        paired.text(
            0,
            -0.15,
            "Above the dashed line: SFT scored higher",
            transform=paired.transAxes,
            fontsize=11,
            color=MUTED,
        )
        paired.legend(loc="lower right", frameon=False, fontsize=10)
        style_axis(paired)

        centers = [0, 1]
        for offset, values, color, label in (
            (-0.18, before, BLUE, "Before training (base model)"),
            (0.18, after, ORANGE, "After fine-tuning (SFT)"),
        ):
            stats = [statistics.mean(values), statistics.median(values)]
            bars = summary.bar(
                [x + offset for x in centers],
                stats,
                width=0.32,
                color=color,
                label=label,
            )
            summary.bar_label(
                bars,
                labels=[f"{value:,.0f}" for value in stats],
                padding=6,
                fontsize=13,
                weight="bold",
            )
        summary.set_xticks(centers, ["Average score", "Median score"], fontsize=12)
        summary.set_ylabel("Final game score")
        summary.set_ylim(
            0,
            max(
                statistics.mean(after),
                statistics.mean(before),
                statistics.median(after),
                statistics.median(before),
            )
            * 1.35
            or 1,
        )
        summary.set_title(
            "Typical game performance", loc="left", fontsize=16, weight="bold", pad=18
        )
        summary.legend(frameon=False, fontsize=11, loc="upper left")
        style_axis(summary)

    footer(fig, note)
    save(fig, output, "gameplay-comparison", svg=True)
    plt.close(fig)

    if len(seeds) > GAMES_PER_PAGE:
        # Keep every seed available without shrinking a 100-game chart for sharing.
        score_limit = max(before + after) * 1.2 or 1
        for start in range(0, len(seeds), GAMES_PER_PAGE):
            page_seeds = seeds[start : start + GAMES_PER_PAGE]
            first = {seed: games_a[seed] for seed in page_seeds}
            second = {seed: games_b[seed] for seed in page_seeds}
            fig, ax = plt.subplots(figsize=(16, 10))
            fig.subplots_adjust(left=0.17, right=0.93, bottom=0.19, top=0.76)
            title(
                fig,
                f"Game details: {start + 1}–{start + len(page_seeds)} of {len(seeds)}",
                subtitle,
            )
            gameplay_axis(ax, first, second, horizontal=True, game_offset=start)
            ax.set_xlim(0, score_limit)
            footer(fig, note)
            save(
                fig,
                output / "gameplay-details",
                f"page-{start // GAMES_PER_PAGE + 1:02d}",
                svg=True,
            )
            plt.close(fig)


def agreement_counts(
    agreement: dict[str, Any], *, raw: bool = False
) -> tuple[int, int]:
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
        raise ValueError(
            "Expert agreement requires nonempty decisions matching the row count"
        )
    if raw and any(
        "raw_action" not in decision or "raw_valid" not in decision
        for decision in decisions
    ):
        raise ValueError(
            "Raw expert agreement requires raw action and validity for every board"
        )
    correct = sum(
        (decision["raw_valid"] and decision["raw_action"] == decision["target"])
        if raw
        else decision["prediction"] == decision["target"]
        for decision in decisions
    )
    return correct, total


def agreement_axis(
    ax: Any, agreements: list[dict[str, Any]], *, raw: bool = False
) -> None:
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
        ax.text(
            x,
            value - 4 if inside else value + 3,
            f"{value:.1f}%\n{correct}/{total} boards",
            ha="center",
            va="top" if inside else "bottom",
            fontsize=14,
            weight="bold",
            color="white" if inside else INK,
        )
    ax.set_xticks(
        [0, 1],
        ["Before training\n(base model)", "After fine-tuning\n(SFT)"],
        fontsize=12,
    )
    ax.set_ylim(0, 100)
    ax.set_ylabel("Actions matching the expert (%)")
    ax.set_title(
        "Raw JSON generation" if raw else "Legal-action scoring",
        loc="left",
        fontsize=16,
        weight="bold",
        pad=48,
    )
    ax.text(
        0,
        1.04,
        f"Change: {values[1] - values[0]:+.1f} percentage points",
        transform=ax.transAxes,
        fontsize=12,
        color=MUTED,
    )
    style_axis(ax)


def render_expert_agreement(
    base: dict[str, Any],
    candidate: dict[str, Any],
    info: dict[str, Any],
    output: Path,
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
    has_raw = [
        any("raw_action" in decision for decision in a["decisions"]) for a in agreements
    ]
    if has_raw[0] != has_raw[1]:
        raise ValueError("Raw generation must be available for both models or neither")
    if all(has_raw) and agreements[0].get("raw_decode") != agreements[1].get(
        "raw_decode"
    ):
        raise ValueError("Raw generation decoding settings differ")
    fig = plt.figure(figsize=(16, 10))
    title(
        fig,
        "Does the model choose the expert's move?",
        f"{info['model_id']}  |  {agreements[0]['rows']} identical validation boards  |  Higher agreement is better",
    )
    if all(has_raw):
        axes = fig.subplots(1, 2)
        fig.subplots_adjust(left=0.09, right=0.94, bottom=0.27, top=0.72, wspace=0.32)
        agreement_axis(axes[0], agreements)
        agreement_axis(axes[1], agreements, raw=True)
        for ax, label in zip(
            axes,
            (
                "Ranks complete legal JSON answers, including EOS.",
                "Generates an action; invalid outputs count as incorrect.",
            ),
        ):
            ax.text(0, -0.21, label, transform=ax.transAxes, fontsize=10, color=MUTED)
        valid = [
            sum(decision["raw_valid"] for decision in a["decisions"])
            for a in agreements
        ]
        fig.text(
            0.075,
            0.12,
            f"Valid raw JSON actions: base {valid[0]}/{agreements[0]['rows']}  ·  "
            f"SFT {valid[1]}/{agreements[1]['rows']}",
            fontsize=12,
            color=MUTED,
        )
    else:
        ax = fig.add_subplot(111)
        fig.subplots_adjust(left=0.2, right=0.84, bottom=0.22, top=0.72)
        agreement_axis(ax, agreements)
    games = len({decision["game_id"] for decision in agreements[0]["decisions"]})
    footer(
        fig,
        f"Validation sample: {agreements[0]['rows']} boards from {games} source games. Agreement measures imitation, not game success.\n"
        f"Dataset: {info['dataset_credit']}",
    )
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
    title(
        fig,
        "Fine-tuning Qwen3 on a Mac",
        f"{info['model_id']}  |  BF16 LoRA training / FP32 evaluation  |  {info.get('report_label', 'Local SFT')}",
    )
    grid = fig.add_gridspec(
        2,
        2,
        left=0.09,
        right=0.94,
        bottom=0.21,
        top=0.81,
        hspace=0.68,
        wspace=0.32,
        height_ratios=[1.1, 1],
    )

    loss = fig.add_subplot(grid[0, :])
    loss_axis(loss, rows)
    loss.set_title(
        "Learning progress · lower loss is better",
        loc="left",
        fontsize=14,
        weight="bold",
        pad=14,
    )

    scores = fig.add_subplot(grid[1, 0])
    if len(games_a) <= 4:
        gameplay_axis(scores, games_a, games_b)
        scores.set_title(
            "Game scores · higher is better",
            loc="left",
            fontsize=14,
            weight="bold",
            pad=34,
        )
        scores.text(
            0,
            1.04,
            "Each pair uses the same starting board and random seed.",
            transform=scores.transAxes,
            fontsize=10,
            color=MUTED,
        )
    else:
        means = [
            sum(g["score"] for g in games.values()) / len(games)
            for games in (games_a, games_b)
        ]
        bars = scores.bar([0, 1], means, color=[BLUE, ORANGE], width=0.52)
        scores.bar_label(
            bars,
            labels=[f"{m:,.0f}" for m in means],
            padding=5,
            fontsize=11,
            weight="bold",
        )
        scores.set_xticks([0, 1], ["Before training", "After fine-tuning"], fontsize=11)
        scores.set_ylabel("Average final game score")
        scores.set_ylim(0, max(means) * 1.25 or 1)
        scores.set_title(
            f"Average score · {len(games_a)} matched games",
            loc="left",
            fontsize=14,
            weight="bold",
            pad=34,
        )
        scores.text(
            0,
            1.04,
            "Individual game pairs: gameplay-comparison.png",
            transform=scores.transAxes,
            fontsize=10,
            color=MUTED,
        )
        style_axis(scores)

    accuracy = fig.add_subplot(grid[1, 1])
    agreements = [base["board_agreement"], candidate["board_agreement"]]
    values = [a["accuracy"] * 100 for a in agreements]
    accuracy.bar([0, 1], values, color=[BLUE, ORANGE], width=0.52)
    for x, (value, agreement) in enumerate(zip(values, agreements)):
        correct = sum(d["prediction"] == d["target"] for d in agreement["decisions"])
        accuracy.text(
            x,
            value + 4,
            f"{value:.1f}%\n{correct}/{agreement['rows']}",
            ha="center",
            fontsize=11,
            weight="bold",
        )

    accuracy.set_xticks(
        [0, 1],
        ["Before training\n(base model)", "After fine-tuning\n(SFT)"],
        fontsize=11,
    )
    accuracy.set_ylim(0, 100)
    accuracy.set_ylabel("Moves matching the expert (%)")
    accuracy.set_title(
        "Agreement with expert moves", loc="left", fontsize=14, weight="bold", pad=34
    )
    accuracy.text(
        0,
        1.04,
        "Same validation boards for both models.",
        transform=accuracy.transAxes,
        fontsize=10,
        color=MUTED,
    )
    style_axis(accuracy)

    n_games = len({d["game_id"] for d in base["board_agreement"]["decisions"]})
    footer(
        fig,
        f"Training: {info['training_rows']} decisions from {info['training_games']} games. Validation: {agreements[0]['rows']} boards from {n_games} game(s). Gameplay: {len(games_a)} matched games.\nDevelopment results; broader generalization is not established. Dataset: {info['dataset_credit']}",
    )
    save(fig, output, "smoke-overview", svg=True)
    plt.close(fig)
    render_gameplay(games_a, games_b, info, output)
    render_expert_agreement(base, candidate, info, output)
