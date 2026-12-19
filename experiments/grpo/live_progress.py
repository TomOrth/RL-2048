"""Launch or monitor live GRPO with a read-only tqdm display."""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    """Read an atomic status file, tolerating files not yet published."""
    try:
        data = json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def snapshot(run_dir: Path, total_groups: int) -> dict[str, Any]:
    """Read committed progress and the current group's small member checkpoints."""
    runner = _read_json(run_dir / "runner.json")
    budget = _read_json(run_dir / "budget.json")
    commit = _read_json(run_dir / "commit.json")
    cursor = commit.get("cursor", {})
    groups = int(cursor.get("groups_processed", 0))
    current = run_dir / "groups" / f"group-{groups:06d}"
    members = [_read_json(path) for path in sorted((current / "checkpoints").glob("member-*.json"))]
    finished = sum(member.get("status") == "game_over" for member in members)
    decisions = sum(int(member.get("transition_count", 0)) for member in members)
    tile = max((int(member.get("observation", {}).get("max_tile", 0)) for member in members), default=0)
    status = runner.get("status", "starting")
    phase = "Loading"
    if members:
        phase = "Collecting"
    if (current / "group-ready.json").exists():
        phase = "Updating / saving"
    evaluation = run_dir / "evaluations" / f"group-{groups:06d}"
    evaluated = any(item.get("group") == groups for item in runner.get("evaluations", []))
    if evaluation.exists() and not evaluated:
        phase = "Evaluating"
    # The budget flag can be cleared just before the final runner write.
    if not budget.get("active", False) and status in ("failed", "paused", "paused_budget", "completed"):
        phase = {"failed": "Stopped / interrupted", "paused": "Paused", "paused_budget": "Budget paused",
                 "completed": "Completed"}[status]
    return {"groups": groups, "total_groups": total_groups, "phase": phase,
            "updates": int(cursor.get("updates", 0)),
            "trajectories": int(cursor.get("completed_trajectories", 0)),
            "attempts": int(budget.get("attempts", 0)), "moves": int(budget.get("moves", 0)),
            "elapsed_seconds": float(budget.get("elapsed_seconds", 0)),
            "group_finished": finished, "group_members": len(members), "group_decisions": decisions,
            "max_tile": tile}


def monitor(run_dir: Path, total_groups: int, interval: float, stop: threading.Event) -> None:
    """Refresh progress without touching training files, model state or RNG."""
    from tqdm import tqdm

    initial = snapshot(run_dir, total_groups)
    with tqdm(total=total_groups, initial=initial["groups"], desc="GRPO", unit="group", dynamic_ncols=True,
              file=sys.stderr) as overall, tqdm(initial=initial["moves"], desc=initial["phase"], unit="move",
                                               bar_format="{desc}: {n_fmt} moves{postfix}",
                                               dynamic_ncols=True, file=sys.stderr) as activity:
        previous_phase = ""
        phase_started = time.monotonic()
        while True:
            progress = snapshot(run_dir, total_groups)
            phase = str(progress["phase"])
            phase_key = f"{phase}:{progress['groups']}"
            if phase_key != previous_phase:
                previous_phase = phase_key
                phase_started = time.monotonic()
            overall.update(progress["groups"] - overall.n)
            overall.set_postfix(games=f"{progress['trajectories']}/{total_groups * 8}", steps=progress["updates"],
                                refresh=False)
            activity.update(progress["moves"] - activity.n)
            activity.set_description_str(phase, refresh=False)
            activity.set_postfix_str(f"games {progress['group_finished']}/{progress['group_members']}, "
                                     f"tile {progress['max_tile']}, phase {int(time.monotonic() - phase_started)}s",
                                     refresh=False)
            overall.refresh()
            activity.refresh()
            if stop.wait(interval):
                # Render the final committed state after the training call exits.
                final = snapshot(run_dir, total_groups)
                overall.n = final["groups"]
                overall.set_postfix(games=f"{final['trajectories']}/{total_groups * 8}", steps=final["updates"])
                activity.n = final["moves"]
                activity.set_description_str(str(final["phase"]))
                return


def main(argv: list[str] | None = None) -> int:
    """Launch the unchanged live runner or attach a display to an existing run."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="Launch training with this config")
    source.add_argument("--run-dir", type=Path, help="Monitor an existing run without starting training")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--total-groups", type=int, default=64, help="Display target when using --run-dir")
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--once", action="store_true", help="Print one JSON snapshot with --run-dir")
    args = parser.parse_args(argv)
    if not math.isfinite(args.interval) or args.interval <= 0 or args.total_groups < 1:
        parser.error("--interval and --total-groups must be positive")
    if args.run_dir and (args.resume or args.preflight_only or args.smoke):
        parser.error("Training flags require --config")
    if args.once and not args.run_dir:
        parser.error("--once requires --run-dir")
    stop = threading.Event()
    if args.run_dir:
        if args.once:
            print(json.dumps(snapshot(args.run_dir, args.total_groups), indent=2))
            return 0
        try:
            monitor(args.run_dir, args.total_groups, args.interval, stop)
        except KeyboardInterrupt:
            return 0
        return 0

    from experiments.grpo import live

    config = live.load_live_config(args.config)
    training_args = ["--config", str(args.config)]
    for flag in ("resume", "preflight_only", "smoke"):
        if getattr(args, flag):
            training_args.append("--" + flag.replace("_", "-"))
    if args.preflight_only:
        return live.main(training_args)
    watcher = threading.Thread(target=monitor, args=(Path(config["output_dir"]), config["max_updates"],
                                                    args.interval, stop), daemon=True)
    watcher.start()
    try:
        return live.main(training_args)
    finally:
        stop.set()
        watcher.join()


if __name__ == "__main__":
    raise SystemExit(main())
