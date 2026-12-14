"""Check timing attribution on rejected candidates, waits and interrupted runs."""

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

from real_nero_grasp.probabilistic_nbv import task_gain, timing, view_optimizer
from real_nero_grasp.probabilistic_nbv.genx_potential import GraspPotentialSnapshot
from real_nero_grasp.probabilistic_nbv.view_optimizer import SafetyCheck, ValidatedTrajectory
from test_probabilistic_nbv_optimizer_and_stop import CURRENT, _views
from test_probabilistic_nbv_selector import _audit, _run, _setup, full_pool
from test_probabilistic_nbv_task_gain import _grasp_region, _symmetric_scene


class Clock:
    now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    value = Clock()
    monkeypatch.setattr(timing, "perf_counter", value)
    monkeypatch.setattr(view_optimizer, "perf_counter", value)
    monkeypatch.setattr(task_gain, "perf_counter", value)
    return value


def test_failed_checks_keep_their_time_and_skipped_checks_are_not_fabricated(clock):
    scores, candidates = _views([(140, .1), (120, .2), (100, .1), (95, .2), (70, .7)])

    def ik(candidate, current):
        clock.advance(1)
        if candidate.candidate_id == 0:
            raise ValueError("no joint solution")
        return candidate.joints_rad

    def terminal(candidate, goal):
        clock.advance(2)
        return SafetyCheck(candidate.candidate_id != 1, "endpoint blocked")

    def plan(candidate, start, goal):
        clock.advance(3)
        if candidate.candidate_id < 4:
            raise ValueError("path blocked")
        return ValidatedTrajectory(object())

    selected = view_optimizer.select_safe_next_view(
        scores, candidates, CURRENT, ik_check_fn=ik,
        terminal_collision_fn=terminal, trajectory_plan_fn=plan,
    )
    assert selected.selected is candidates[4]
    assert [row.status for row in selected.checks] == [
        "ik_failed", "terminal_collision", "trajectory_failed", "trajectory_failed", "selected"]
    assert selected.timing == dict(total_seconds=22, ik_validation_seconds=5,
        terminal_collision_seconds=8, trajectory_planning_seconds=9, overhead_seconds=0)
    assert selected.checks[0].terminal_collision_seconds is None
    assert selected.checks[1].trajectory_planning_seconds is None
    assert selected.checks[2].trajectory_planning_seconds == 3


@pytest.mark.parametrize("ready", [False, True])
def test_genx_mapping_and_per_view_scoring_are_separate_including_geometry_fallback(clock, monkeypatch, ready):
    voxel, region, cameras, intrinsics = _symmetric_scene()
    snapshot = GraspPotentialSnapshot(voxel.version, ready, "test", 1, 1, (object(),) if ready else (), 1)

    def infer(*args, **kwargs):
        clock.advance(.7)
        return snapshot

    def mapping(*args, **kwargs):
        clock.advance(.4)
        return _grasp_region(voxel, ((90, 93), (78, 82), (20, 24)))

    original = task_gain._VisibilityContext.compute

    def visibility(context, *args, **kwargs):
        clock.advance(.2)
        return original(context, *args, **kwargs)

    monkeypatch.setattr(task_gain, "map_grasp_regions", mapping)
    monkeypatch.setattr(task_gain._VisibilityContext, "compute", visibility)
    report = task_gain.evaluate_task_gain(
        cameras, voxel, region, intrinsics, genx_adapter=SimpleNamespace(get_or_compute=infer),
        observation_T_base_cam=np.eye(4), scene_key="saved observation", resolution_wh=(24, 13),
    )
    parts = report.timing["seconds_by_step"]
    assert parts["genx_potential"] == pytest.approx(.7)
    assert parts.get("grasp_region_mapping", 0) == pytest.approx(.4 if ready else 0)
    assert parts["candidate_scoring"] == pytest.approx(.4)
    assert report.timing["total_seconds"] == pytest.approx(1.5 if ready else 1.1)
    details = report.timing["candidate_scoring"]
    assert details["seconds_by_step"]["visibility_raycast"] == pytest.approx(.4)
    assert {row["candidate_id"] for row in details["steps"] if "candidate_id" in row} == {1, 2}
    assert report.grasp_status == ("ready" if ready else "snapshot_not_ready")
    json.dumps(report.timing, allow_nan=False)


@pytest.mark.parametrize("failure", [None, "capture", "interrupt"])
def test_workflow_saves_waits_separately_and_flushes_timing_after_failure_or_interrupt(
        tmp_path, monkeypatch, full_pool, clock, failure):
    case = _setup(tmp_path, monkeypatch, full_pool, failure=failure)

    def confirm(label):
        clock.advance(7)
        if failure == "interrupt":
            raise KeyboardInterrupt
        return True

    case.hooks.confirm_motion.side_effect = confirm
    case.hooks.preview_fused_cloud.side_effect = lambda *a: clock.advance(11)
    if failure == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            _run(case)
    else:
        _run(case)
    audit = _audit(case)
    totals = audit["timing"]["seconds_by_step"]
    assert totals["operator_confirmation_wait"] == (14 if failure is None else 7)
    assert totals.get("fused_preview_wait", 0) == (11 if failure is None else 0)
    assert totals["view_scoring"] == totals["feasibility_checks"] == 0
    assert audit["timing"]["measured_seconds"] == audit["timing"]["total_seconds"]
    if failure is None:
        assert audit["decision"] == "proceed_to_grasp" and len(case.starts) == 2
    elif failure == "capture":
        assert audit["stop_reason"].startswith("capture: RuntimeError") and len(case.starts) == 1
    else:
        assert not case.starts
    path, = tmp_path.glob("probabilistic_nbv_*/timing_steps.csv")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {row["scope"] for row in rows} >= {"workflow", "scoring", "scoring.candidates", "feasibility.candidates"}
    assert sum(float(row["seconds"]) for row in rows if row["scope"] == "workflow") == audit["timing"]["total_seconds"]


def test_rejected_call_timer_records_elapsed_and_original_exception(clock):
    recorder = timing.StepTimings()
    with pytest.raises(ValueError, match="original error"):
        with recorder.measure("path_self_collision", candidate_id=23):
            clock.advance(.5)
            raise ValueError("original error")
    report = recorder.finish()
    assert report["seconds_by_step"] == {"path_self_collision": .5}
    assert report["steps"][0]["error_type"] == "ValueError"
    clock.advance(5)
    assert recorder.finish() == report
