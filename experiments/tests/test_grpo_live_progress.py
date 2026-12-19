"""Progress reporting must remain read-only and follow committed updates."""

from __future__ import annotations

import json

from experiments.grpo import live_progress


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def test_progress_uses_committed_groups_and_live_moves(tmp_path):
    _write(tmp_path / "runner.json", {"groups_processed": 2, "updates": 2, "status": "running"})
    _write(tmp_path / "commit.json", {"cursor": {"groups_processed": 1, "updates": 1, "completed_trajectories": 8}})
    _write(tmp_path / "budget.json", {"active": True, "moves": 100, "attempts": 16, "elapsed_seconds": 90})
    group = tmp_path / "groups/group-000001"
    _write(group / "checkpoints/member-00.json", {"status": "game_over", "transition_count": 25,
                                                 "observation": {"max_tile": 512}})
    _write(group / "checkpoints/member-01.json", {"status": "ongoing", "transition_count": 20,
                                                 "observation": {"max_tile": 256}})
    progress = live_progress.snapshot(tmp_path, 64)
    assert progress["groups"] == 1  # A runner write alone cannot credit an update.
    assert progress["updates"] == 1
    assert progress["trajectories"] == 8
    assert progress["moves"] == 100
    assert progress["phase"] == "Collecting"
    assert progress["group_finished"] == 1
    assert progress["group_members"] == 2
    assert progress["group_decisions"] == 45
    assert progress["max_tile"] == 512
    _write(group / "group-ready.json", {})
    assert live_progress.snapshot(tmp_path, 64)["phase"] == "Updating / saving"


def test_evaluation_and_interruption_are_not_reported_as_collection(tmp_path):
    _write(tmp_path / "commit.json", {"cursor": {"groups_processed": 8}})
    _write(tmp_path / "runner.json", {"status": "running"})
    _write(tmp_path / "budget.json", {"active": True})
    (tmp_path / "evaluations/group-000008").mkdir(parents=True)
    assert live_progress.snapshot(tmp_path, 64)["phase"] == "Evaluating"
    _write(tmp_path / "runner.json", {"status": "failed"})
    _write(tmp_path / "budget.json", {"active": False})
    assert live_progress.snapshot(tmp_path, 64)["phase"] == "Stopped / interrupted"


def test_snapshot_is_read_only_and_tolerates_partial_startup(tmp_path):
    _write(tmp_path / "runner.json", {"status": "starting"})
    (tmp_path / "budget.json").write_text("{")
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    assert live_progress.snapshot(tmp_path, 64)["phase"] == "Loading"
    assert before == {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}


def test_launcher_forwards_resume_and_always_stops_viewer(tmp_path, monkeypatch):
    from experiments.grpo import live
    calls = []
    monkeypatch.setattr(live, "load_live_config", lambda _: {"output_dir": str(tmp_path), "max_updates": 64})

    def training_main(argv):
        calls.append(argv)
        return 75

    def viewer(run_dir, total, interval, stop):
        assert run_dir == tmp_path and total == 64
        assert stop.wait(2), "Launcher left the viewer running after training returned"

    monkeypatch.setattr(live, "main", training_main)
    monkeypatch.setattr(live_progress, "monitor", viewer)
    assert live_progress.main(["--config", "config.json", "--resume"]) == 75
    assert calls == [["--config", "config.json", "--resume"]]
