import json
from copy import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from real_nero_grasp import grasp_workflow, planning_timing
from real_nero_grasp.experiment_log import finalize_experiment_log, initialize_experiment_log
from real_nero_grasp.motion_planning import _plan_tcp_stage_sequence_beam
from real_nero_grasp.planning_timing import GraspPlanningTiming, measure, planning_candidate
from real_nero_grasp.reverse_pregrasp import search_reverse_pregrasp
from real_nero_grasp.types import PlanNotExecutable


def test_timing_is_saved_for_failed_workflow_and_clear_planning(tmp_path, monkeypatch):
    args = SimpleNamespace(save_dir=str(tmp_path))
    initialize_experiment_log(args)
    clock = iter((0., 2., 4., 5., 6., 9., 10., 12.))
    monkeypatch.setattr(planning_timing, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    scene = SimpleNamespace(meta={}, set_camera=Mock(), flush=Mock(), abort=Mock())

    def plan(arm, args, T_base_camera, plan_label="target", planning_only=False):
        local = copy(args)
        if planning_only:
            return "preview"
        with measure(local, "pose_refinement", rows=[{"idx": 1}, {"idx": 2}]) as timing:
            pass
        timing.refinement_result([{"samples": 12, "geometry_seconds": 1.5}])
        with planning_candidate(local, {"idx": 1}, preflight=True):
            with measure(local, "pregrasp_ik"):
                pass
            with pytest.raises(PlanNotExecutable), measure(local, "pregrasp_path"):
                raise PlanNotExecutable("blocked transit")
            with measure(local, "pregrasp_waypoint_ik"):
                pass
        raise PlanNotExecutable("all routes rejected")

    monkeypatch.setattr(grasp_workflow, "_plan_and_maybe_execute_grasp_impl", plan)
    clear_args = copy(args)
    assert grasp_workflow.plan_and_maybe_execute_grasp(
        None, clear_args, None, "clear1", planning_only=True
    ) == "preview"
    args._genx_training_run = SimpleNamespace(begin=Mock(return_value=scene))
    with pytest.raises(PlanNotExecutable, match="all routes rejected"):
        grasp_workflow.plan_and_maybe_execute_grasp(None, args, None)

    finalize_experiment_log(args, terminal_status="planning_failed")
    result = json.loads((Path(args.save_dir) / "experiment_result.json").read_text())
    clear, target = result["grasp_planning_timing"]
    assert clear["plan_label"] == "clear1" and clear["planning_only"]
    assert clear["candidate_count"] == 0
    assert target["plan_label"] == "target" and not target["planning_only"]
    assert target["candidate_count"] == 2 and target["preflight_candidate_count"] == 1
    assert target["pose_refinement"] == dict(seconds=2., calls=1, completed_calls=1,
        candidate_count=2, samples=12, worker_geometry_seconds=1.5)
    assert target["pregrasp_ik"] == dict(seconds=1., calls=1, completed_calls=1, candidate_count=1)
    assert target["pregrasp_path"] == dict(seconds=5., calls=2, completed_calls=1,
        candidate_count=1, collision_check_seconds=3., collision_check_calls=1,
        waypoint_ik_seconds=2., waypoint_ik_calls=1)
    assert scene.meta["grasp_planning_timing"] == target
    scene.flush.assert_called_once()
    assert args._grasp_planning_timing is None


def test_beam_timing_excludes_reused_solutions_and_downstream_ik(monkeypatch):
    from real_nero_grasp import collision, ik_solver

    args = SimpleNamespace(min_flange_z=None, grasp_stage_beam_width=2)
    args._grasp_planning_timing = GraspPlanningTiming("target", False)
    arm = SimpleNamespace(get_tcp2flange_pose=np.copy)
    ctx = SimpleNamespace(phase="free_open", min_tcp_z=None, runtime_min_tcp_z_slack=None)
    pregrasp = dict(label="target_candidate8_to_pregrasp", context=ctx, tcp_pose=np.ones(6))
    grasp = dict(label="target_candidate8_grasp", context=ctx, tcp_pose=np.zeros(6))
    solve = Mock(side_effect=[[np.ones(7), np.full(7, 2.)], [np.zeros(7)]])
    validate = Mock(side_effect=[PlanNotExecutable("blocked"), {"margin": .01}, {"margin": .01}])
    monkeypatch.setattr(ik_solver, "_solve_ik_solutions_for_flange_pose", solve)
    monkeypatch.setattr(collision, "assert_table_guard_target_tcp", Mock())
    monkeypatch.setattr(collision, "validate_motion_joint_path", validate)
    monkeypatch.setattr("real_nero_grasp.motion_planning._check_motion_joint_margin", Mock())
    cache = {}
    for _ in range(2):
        with planning_candidate(args, {"idx": 8}, preflight=True):
            _plan_tcp_stage_sequence_beam(
                arm, (pregrasp, grasp), np.zeros(7), args, "target_candidate8",
                stage_option_cache=cache,
            )
    metrics = args._grasp_planning_timing.summary()
    assert solve.call_count == 2
    assert validate.call_count == 3
    assert metrics["pregrasp_ik"]["calls"] == 1
    assert metrics["pregrasp_path"]["calls"] == 2
    assert metrics["pregrasp_path"]["completed_calls"] == 1
    assert metrics["candidate_count"] == 1


def test_reverse_search_times_transit_and_async_sweep_separately_from_approach(monkeypatch):
    from real_nero_grasp import collision, ik_solver, reverse_pregrasp

    args = SimpleNamespace(table_z=0., trajectory_executor="move_j")
    args._grasp_planning_timing = GraspPlanningTiming("clear1", False)
    arm = SimpleNamespace(get_tcp2flange_pose=np.copy)
    pre_tcp = np.array([-.03, 0., .3, 0., 0., 0.])
    grasp_tcp = np.array([0., 0., .3, 0., 0., 0.])
    free = SimpleNamespace(phase="free_open")
    approach = SimpleNamespace(phase="target_approach")
    monkeypatch.setattr(reverse_pregrasp, "_retreat_poses", lambda *_: [(pre_tcp, .03, "straight", 0)])
    monkeypatch.setattr(reverse_pregrasp, "open_gripper_vertices_tcp", lambda _: np.zeros((1, 3)))
    monkeypatch.setattr(reverse_pregrasp, "grasp_mesh_table_margin", lambda _: .001)
    monkeypatch.setattr(reverse_pregrasp, "_check_motion_joint_margin", Mock())
    monkeypatch.setattr(collision, "assert_table_guard_target_tcp", Mock())
    solve = Mock(side_effect=lambda _, pose, *a, **kw: [np.r_[pose, 0.]])
    monkeypatch.setattr(ik_solver, "_solve_ik_solutions_for_flange_pose", solve)
    linear = Mock(return_value={"margin": .01})

    def asynchronous(start, end, context, *a, path_model):
        assert path_model == "nero_async"
        if context is free:
            raise PlanNotExecutable("asynchronous transit blocked")
        return {"margin": .01}

    monkeypatch.setattr(collision, "validate_motion_joint_path", asynchronous)
    with planning_candidate(args, {"idx": 3}, preflight=True):
        with pytest.raises(PlanNotExecutable, match="asynchronous transit blocked"):
            next(search_reverse_pregrasp(
                arm, np.zeros(7), grasp_tcp, args, "clear1",
                free_context=free, approach_context=approach, validate_path=linear,
                micro_lift=Mock(),
            ))
    metrics = args._grasp_planning_timing.summary()
    assert solve.call_count == 2 and linear.call_count == 4
    assert metrics["pregrasp_ik"]["calls"] == 1
    assert metrics["pregrasp_path"]["collision_check_calls"] == 2
    assert metrics["pregrasp_path"]["completed_calls"] == 1
