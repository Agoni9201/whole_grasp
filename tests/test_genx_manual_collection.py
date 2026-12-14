"""Test candidate ordering and data labels with fake arm and planner feedback."""

import json
import os
from dataclasses import fields
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from real_nero_grasp import manual_genx_collection as manual
from real_nero_grasp.cli import parse_args
from real_nero_grasp.genx_training_log import Scene
from real_nero_grasp.graspgenx_integration import grasp_mesh_table_margin
from real_nero_grasp.types import GraspNotDetected, MotionPreflightRejected, PlanNotExecutable
from tools.verify_genx_training_data import verify_scene


def launcher_arguments(tmp_path, monkeypatch, *extra, script="collect_genx_manual.sh"):
    conda = tmp_path / "conda"
    (conda / "bin").mkdir(parents=True)
    captured = tmp_path / "args.txt"
    fake = conda / "bin/python"
    fake.write_text('#!/bin/sh\nprintf \'%s\\n\' "$@" > "$CAPTURE_MANUAL_ARGS"\n')
    fake.chmod(0o755)
    project = Path(__file__).resolve().parents[1]
    env = {**os.environ, "CONDA_PREFIX": str(conda), "CAPTURE_MANUAL_ARGS": str(captured),
           "TABLE_Z": "-0.008", "MPLCONFIGDIR": str(tmp_path / "mpl"),
           "YOLO_CONFIG_DIR": str(tmp_path / "yolo")}
    env.pop("MOTION_PATH_CLEARANCE", None)
    env.pop("MOTION_RUNTIME_STOP_CLEARANCE", None)
    subprocess.run(["bash", str(project / "scripts" / script), *extra],
                   cwd=tmp_path, env=env, check=True)
    monkeypatch.chdir(project)
    monkeypatch.setattr(sys, "argv", captured.read_text().splitlines())
    return parse_args()


def test_scripts_entry_forwards_guarded_compact_mode(tmp_path, monkeypatch):
    args = launcher_arguments(tmp_path, monkeypatch, "--target-class", "tomato", "--execute")
    assert args.execute and args.target_class == "tomato"
    assert args.graspgenx_manual_collect and args.genx_training_log_mode == "compact"
    assert args.graspgenx_contact_advance == 0 and not args.nero_grasp_refine
    assert args.motion_runtime_collision_guard and args.motion_runtime_torque_guard
    assert args.grasp_motion_path_guard and args.table_guard_enable
    assert args.graspgenx_table_margin == grasp_mesh_table_margin(args) == .003
    assert args.motion_path_min_clearance == args.motion_runtime_stop_clearance == .005
    assert args.trajectory_executor == "move_j" and args.grasp_required_view_count == 3


def test_safe_launcher_enables_teaching_and_both_recordings(tmp_path, monkeypatch):
    args = launcher_arguments(tmp_path, monkeypatch, "--profile", "orbbec-multi", "--phase", "grasp",
        "--execute", "--target-class", "radish", "--trajectory-executor", "move_j",
        "--nero-grasp-refine", "--graspgenx-contact-advance", "auto", "--teach-grasp", script="run_grasp_safe.sh")
    assert args.phase == "grasp" and not args.enable_servo_delivery
    assert args.graspgenx_teach_before_close and args.record_pointcloud_stages
    assert not args.graspgenx_manual_collect and args.nero_grasp_refine
    assert args.graspgenx_contact_advance == "auto"
    assert args.target_class == "radish" and args.genx_training_log_mode == "compact"
    assert args.fusion_handover is None and args.grasp_required_view_count == 2
    assert args.trajectory_executor == "move_j" and args.post_grasp_hold_joints_deg is not None


@pytest.mark.parametrize("worker_status", [0, 1])
def test_residual_preflight_uses_genx_worker(tmp_path, monkeypatch, worker_status):
    from cameras.preflight import grasp_preflight

    args = launcher_arguments(tmp_path, monkeypatch, "--profile", "orbbec-multi", "--phase", "grasp",
        "--execute", "--genx-residual-collect", script="run_grasp_safe.sh")
    env = {"PYTHONNOUSERSITE": "1"}
    command = [args.graspgenx_python, "tools/run_graspgenx_worker.py", "--check"]
    worker = mock.Mock(return_value=(command, env))
    monkeypatch.setattr("real_nero_grasp.graspgenx_integration.graspgenx_worker_launch", worker)
    run = mock.Mock(return_value=SimpleNamespace(returncode=worker_status, stderr="GenX CUDA unavailable\n"))
    monkeypatch.setattr(subprocess, "run", run)
    preload = mock.Mock()
    monkeypatch.setattr("real_nero_grasp.genx_preload.start_graspgenx_preload", preload)
    helpers = mock.Mock(side_effect=AssertionError("GenX preflight must not import GraspNet"))
    monkeypatch.setattr("real_nero_grasp.visualization.get_graspnet_helpers", helpers)
    ik = mock.Mock()
    monkeypatch.setattr("real_nero_grasp.ik_solver._get_ik_solver", ik)
    if worker_status:
        with pytest.raises(RuntimeError, match="GenX CUDA unavailable"):
            grasp_preflight(args)
        ik.assert_not_called()
        preload.assert_not_called()
    else:
        grasp_preflight(args)
        ik.assert_called_once_with(args)
        preload.assert_called_once_with(args)
    worker.assert_called_once_with(args, "--check")
    run.assert_called_once_with(command, env=env, capture_output=True, text=True, check=False)
    helpers.assert_not_called()


@pytest.mark.parametrize("axis, delta", [
    ("approach", [.002, 0., 0.]), ("height", [0., 0., .002]),
    ("width", [0., .004, 0.]), ("cross", [0., 0., .004]),
])
def test_translation_jog_step_depends_on_the_selected_axis(axis, delta):
    args = SimpleNamespace(tool_approach_axis="x", tcp_gripper_width_axis="y")
    pose = manual.jog_pose(np.zeros(6), axis, -1, args)
    np.testing.assert_allclose(pose[:3], -np.array(delta))
    np.testing.assert_allclose(pose[3:], 0.)


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_all_local_rotation_jogs_are_five_degrees(axis):
    pose = np.array([.1, .2, .3, .3, .4, -.1])
    start = manual._make_T_from_pose(pose)
    goal = manual._make_T_from_pose(manual.jog_pose(pose, axis, 1, None))
    rotation = Rotation.from_matrix(start[:3, :3].T @ goal[:3, :3])
    np.testing.assert_allclose(rotation.as_rotvec(degrees=True), 5. * manual._axis_vector(axis), atol=1e-12)
    np.testing.assert_allclose(goal[:3, 3], pose[:3])


def test_object_length_jog_preserves_height_and_orientation():
    pose = np.array([.1, .2, .3, .3, .4, -.1])
    axis = np.array([.6, .8, 0.])
    for direction in (-1, 1):
        moved = manual.jog_pose(pose, "object_length", direction, None, object_axis_base=axis)
        np.testing.assert_allclose(np.asarray(moved) - pose, np.r_[direction * .004 * axis, [0., 0., 0.]],
                                   atol=1e-12)


def test_main_residual_preflight_checks_open_route_and_retreat():
    from real_nero_grasp.grasp_planner import plan_up_and_over_grasp_sequence
    from real_nero_grasp.genx_training_log import validation

    q_start, q_pre, q_grasp = (np.full(7, v) for v in (0., .1, .2))
    pre, grasp = (np.array([0., 0., z, 0., 0., 0.]) for z in (.35, .25))
    arm = SimpleNamespace(get_joint_angles=lambda: q_start)
    args = SimpleNamespace(genx_residual_collect=True, motion_mode="ik_joint", grasp_stage_beam_width=2)
    scene = object()
    checks = []

    def beam(_arm, specs, current, _args, _label, **kwargs):
        np.testing.assert_array_equal(current, q_start)
        checks.extend(spec["context"] for spec in specs)
        return [(tuple(SimpleNamespace(joints=q, **spec) for q, spec in zip((q_pre, q_grasp), specs)), 0.)]

    def return_stage(_arm, tcp, start, context, _args, label, *, fixed_joints):
        checks.append(context)
        return SimpleNamespace(joints=fixed_joints, tcp_pose=tcp, label=label)

    load_payload = mock.Mock(side_effect=AssertionError("residual review has no payload"))
    plan = plan_up_and_over_grasp_sequence(arm, pre, grasp, None, None, None, None, np.eye(4), args, "test",
        prepare_motion_safety_scene_hook=lambda *a, **kw: scene, motion_context_hook=lambda scene, phase: phase,
        assert_pickup_payload_table_start_hook=load_payload, plan_tcp_stage_sequence_beam_hook=beam,
        plan_tcp_motion_stage_hook=return_stage, modeled_tcp_pose_for_joints_hook=lambda *a: np.zeros(6))
    assert len(plan.before_close) == len(plan.empty_recovery) == 2
    assert plan.after_close == plan.after_release == ()
    np.testing.assert_array_equal(plan.empty_recovery[-1].joints, q_start)
    assert checks == ["free_open", "target_approach", "target_approach", "free_open"]
    record = validation({"_training_open_route_only": True, "workflow_preflight_ok": True,
                         "_workflow_motion_plan": plan})
    assert record["open_path"] == "pass" and record["full_path"] == "not_checked"


def test_main_residual_window_saves_and_switches_without_close(monkeypatch):
    import tkinter
    from tkinter import messagebox

    buttons, key_bindings = {}, {}
    window = mock.Mock()
    monkeypatch.setattr(tkinter, "Tk", lambda: window)
    monkeypatch.setattr(tkinter, "StringVar", mock.Mock())
    monkeypatch.setattr(tkinter, "Label", mock.Mock())
    monkeypatch.setattr(tkinter, "Frame", mock.Mock())
    monkeypatch.setattr(messagebox, "askyesno", lambda *a, **kw: True)
    window.bind.side_effect = lambda key, callback: key_bindings.update({key: callback})

    def button(_panel, *, text, command):
        buttons[text] = command
        return mock.Mock()

    monkeypatch.setattr(tkinter, "Button", button)
    actions = iter(("沿物体向前 4 mm", "保存姿态（S）", "下一条"))
    window.mainloop.side_effect = lambda: buttons[next(actions)]()
    session = SimpleNamespace(args=SimpleNamespace(genx_residual_collect=True), trial=None,
        object_axis_base=np.array([1., 0., 0.]), row={"generator_index": 0, "generator_score": .9},
        summary={"visual_samples": 0}, jog=mock.Mock(), save_visual=mock.Mock(), close_trial=mock.Mock())
    next_grasp = mock.Mock()
    assert manual._teaching_window(session, next_grasp=next_grasp) == "next"
    assert "<KeyPress-y>" not in key_bindings
    assert all("闭爪" not in label and "试夹" not in label for label in buttons)
    session.jog.assert_called_once_with("object_length", 1)
    session.save_visual.assert_called_once()
    session.close_trial.assert_not_called()
    next_grasp.assert_called_once()


@pytest.mark.parametrize("action,residual", [("confirm", False), ("end", False), ("next", False),
                                            ("end", True), ("next", True)])
def test_review_occurs_after_formal_approach_and_before_close(tmp_path, monkeypatch, action, residual):
    from real_nero_grasp import grasp_candidates as candidates, grasp_workflow as workflow
    from real_nero_grasp.graspgenx_integration import canonical_to_tcp

    args = launcher_arguments(tmp_path, monkeypatch, "--profile", "orbbec-multi", "--phase", "grasp",
        "--execute", "--genx-residual-collect" if residual else "--teach-grasp", script="run_grasp_safe.sh")
    if residual:
        assert args.genx_training_log_mode == "compact" and args.record_pointcloud_stages
        assert args.graspgenx_contact_advance == 0 and not args.nero_grasp_refine
        assert not args.graspgenx_manual_collect and args.post_grasp_hold_joints_deg is None
    args.post_grasp_hold_joints_deg = None
    args.grasp_execution_waypoint_deg = args.carrying_execution_waypoint_deg = 0.
    args._genx_training_run = mock.Mock()
    args._genx_training_run.begin.return_value.meta = {}
    goal = np.array([0., 0., .25, 0., 0., 0.])
    transform = manual._make_T_from_pose(goal)
    grasp = SimpleNamespace(width=.100, rotation_matrix=np.eye(3), translation=goal[:3].copy(),
                            nero_tcp_pose_camera=transform)
    original = transform @ np.linalg.inv(canonical_to_tcp(args))
    rows = [dict(idx=index, grasp=grasp, generator="graspgenx", generator_index=index,
                 generator_score=1. - .1 * index, genx_pose_camera=original)
            for index in range(2)]
    target = SimpleNamespace(points=np.column_stack([
        np.full(200, -.020), np.zeros(200), np.linspace(.22, .28, 200)]))
    arm = mock.Mock(get_tcp_pose=lambda: np.zeros(6))
    events = []
    arm.close_gripper_slow.side_effect = lambda *a, **kw: events.append("close")

    def preflight(rows, *_args, **_kwargs):
        pre, contact, lift = manual.grasp_to_tcp_poses(grasp, np.eye(4), args)
        entry = SimpleNamespace(joints=np.zeros(7), tcp_pose=pre, label="pregrasp")
        approach = SimpleNamespace(joints=np.zeros(7), tcp_pose=contact, label="approach")
        carry = SimpleNamespace(joints=np.ones(7), tcp_pose=lift, label="lift")
        plan = manual.GraspMotionPlan(np.zeros(7), (entry, approach), () if residual else (carry,), (), (entry,), None)
        if residual:
            assert all(row["_training_open_route_only"] and row["table_guard_ok"] for row in rows)
        return [dict(row, _workflow_motion_plan=plan, workflow_preflight_ok=True,
                     _workflow_pre_tcp=pre, _workflow_grasp_tcp=contact, _workflow_lift_tcp=lift)
                for row in rows]

    def execute(_arm, stages, *_args):
        events.extend(stage.label for stage in stages)
        return stages[-1].tcp_pose, stages[-1].joints

    def review(_arm, _args, row, plan, *_, has_next):
        events.append(f"review {row['idx']}")
        if action == "next" and has_next:
            return "next"
        if action == "end":
            return None
        return row, plan

    dependencies = {item.name: mock.Mock(name=item.name) for item in fields(workflow.GraspWorkflowHooks)}
    registered = mock.Mock(return_value=(target, target, np.eye(4), None, None, None))
    dependencies.update(axis_vector=manual._axis_vector, grasp_to_tcp_poses=manual.grasp_to_tcp_poses,
        annotate_grasp_candidate_physical_aperture=candidates.annotate_grasp_candidate_physical_aperture,
        annotate_grasp_candidate_reachability=candidates.annotate_grasp_candidate_reachability,
        annotate_grasp_candidate_workflow_preflight=preflight,
        grasp_candidate_width_shift=candidates.grasp_candidate_width_shift,
        choose_default_grasp_candidate=candidates.choose_default_grasp_candidate,
        grasp_camera_summary=candidates.grasp_camera_summary, execution_gripper_open_width=lambda *_: .1,
        execute_prevalidated_stages=execute,
        prepare_table_referenced_scene=registered)
    generated = mock.Mock(return_value=([grasp], rows))
    monkeypatch.setattr(manual, "review_grasp_before_close", review)
    monkeypatch.setattr(workflow, "_prepare_graspnet_target_cloud", lambda cloud, *a, **kw: cloud)
    monkeypatch.setattr("real_nero_grasp.pointcloud_fusion.save_cloud", lambda *a: None)
    monkeypatch.setattr("real_nero_grasp.graspgenx_integration.generate_graspgenx_candidates", generated)
    result = workflow.plan_and_maybe_execute_grasp(arm, args, target, target, np.eye(4), None,
        None, str(tmp_path), {"label": "radish"}, hooks=workflow.GraspWorkflowHooks(**dependencies))

    generated.assert_called_once()
    assert result.status.value == ("manual_collected" if residual else "declined" if action == "end" else "success")
    assert events[:3] == ["pregrasp", "approach", "review 0"]
    if action == "next":
        assert events[3:6] == ["pregrasp", "approach", "review 1"]
    if residual:
        registered.assert_called_once()
        assert "close" not in events and "lift" not in events
    else:
        assert events[-2:] == (["approach", "review 0"] if action == "end" else ["close", "lift"])


def test_adjusted_grasp_plans_from_settled_joints_and_revalidates_recovery(monkeypatch):
    from real_nero_grasp import grasp_planner as planner
    from real_nero_grasp.types import PlannedJointStage

    current = np.full(7, .01)
    goal = np.array([0., 0., .25, 0., 0., 0.])
    lift = goal + [0., 0., .08, 0., 0., 0.]
    reverse = PlannedJointStage(label="undo_jog", tcp_pose=goal, flange_pose=goal,
                                joints=np.zeros(7), phase="target_approach")
    scene = SimpleNamespace(target_base=np.zeros((10, 3)))
    settled = manual.GraspMotionPlan(current, (), (), (), (reverse,), scene)
    checked = []

    def beam(_arm, specs, start, *_args, **_kwargs):
        np.testing.assert_array_equal(start, current)
        assert [spec["label"] for spec in specs] == ["taught_grasp", "taught_lift"]
        np.testing.assert_array_equal(specs[0]["fixed_joints"], current)
        stages = [PlannedJointStage(label=spec["label"], tcp_pose=spec["tcp_pose"],
                                    flange_pose=spec["tcp_pose"], phase=spec["context"], joints=q)
                  for spec, q in zip(specs, (current, current + .1))]
        return [(stages, 0.)]

    def path(start, end, context, _args, label):
        checked.append((start.tolist(), end.tolist(), context, label))

    arm = SimpleNamespace(get_joint_angles=lambda: current, get_tcp_pose=lambda: goal)
    args = SimpleNamespace(motion_mode="ik_joint", skip_initial_move=False)
    prepared = mock.Mock(side_effect=AssertionError("must reuse the frozen scene"))
    plan = planner.plan_up_and_over_grasp_sequence(arm, goal, goal, lift, None, None, None,
        np.eye(4), args, "taught", settled_grasp_plan=settled,
        prepare_motion_safety_scene_hook=prepared, assert_pickup_payload_table_start_hook=lambda *_: None,
        motion_context_hook=lambda _, phase, **kwargs: phase,
        target_points_in_tcp_hook=lambda points, *_: points, build_initial_support_release_hook=lambda *_: None,
        plan_tcp_stage_sequence_beam_hook=beam, validate_motion_joint_path_hook=path)

    assert [stage.label for stage in plan.before_close] == ["taught_grasp"]
    assert [stage.label for stage in plan.after_close] == ["taught_lift"]
    assert checked == [(current.tolist(), np.zeros(7).tolist(), "target_approach", "undo_jog")]


@pytest.mark.parametrize("raw_collection", [True, False])
def test_teaching_records_pose_and_respects_closure_mode(tmp_path, monkeypatch, raw_collection):
    args = launcher_arguments(tmp_path, monkeypatch) if raw_collection else launcher_arguments(
        tmp_path, monkeypatch, "--profile", "orbbec-multi", "--phase", "grasp", "--teach-grasp",
        script="run_grasp_safe.sh")
    assert not args.execute
    pose = np.array([0., 0., .25, 0., 0., 0.])
    moves, gripper_actions = [], []

    def close(*_, **kwargs):
        gripper_actions.append("close")
        return SimpleNamespace(contact_detected=True, stop_reason="force", contact_width=.06, contact_force=.4)

    arm = SimpleNamespace(get_joint_angles=lambda: np.zeros(7), get_tcp_pose=lambda: pose.copy(),
                          get_flange_pose=lambda: pose.copy(), close_gripper_slow=close,
                          open_gripper=lambda *_: gripper_actions.append("open"))
    scene = Scene(tmp_path / "scene_0001", args, arm, "target")
    camera = np.eye(4)
    scene.set_camera(camera)
    scene.planning_started()
    scene.meta["q_generation_start"] = scene.read_q("synthetic_generation")
    candidates = []
    for index, score in enumerate((.52, .95, .66)):
        position = np.eye(4)
        position[:3, 3] = [index * .01, 0., .25]
        candidates.append(dict(index=index, pose_camera=position.tolist(), score=score,
                               table_safe=True, minimum_table_clearance_m=.01))
    points_path = tmp_path / "model_input.npy"
    np.save(points_path, np.zeros((100, 3), np.float32), allow_pickle=False)
    scene.generated(dict(candidates=candidates, training_metadata=dict(
        model_input_origin_camera_m=[.1, .2, .3], same_input_all_passes=True,
        release="synthetic", checkpoints={}, grasp_repr="r3_6d", kappa=10.,
        effective_schedulers={}, inference_steps=1)), points_path)
    scene.environment(SimpleNamespace(
        environment_base=np.zeros((28000, 3), np.float32), map_id="synthetic", generation=0))
    rows = []
    for candidate in candidates:
        asset = np.asarray(candidate["pose_camera"])
        tcp = asset @ scene.asset_tcp
        rows.append(dict(grasp=tcp, genx_pose_camera=asset,
                         generator_index=candidate["index"], generator_score=candidate["score"]))

    def tcp_poses(grasp, *_):
        goal = manual._as_pose_list(grasp)
        return goal + np.array([0., 0., .1, 0., 0., 0.]), goal, None

    monkeypatch.setattr(manual, "grasp_to_tcp_poses", tcp_poses)
    monkeypatch.setattr(manual, "selected_mesh_table_clearance", lambda *_: .01)
    args.grasp_execution_waypoint_deg = 0.

    def plan_stage(arm, tcp, q, context, args, label, fixed_joints):
        if label == "manual_raw_grasp" and np.allclose(tcp[:3], rows[1]["grasp"][:3, 3]):
            raise PlanNotExecutable("synthetic rejected IK")
        return SimpleNamespace(joints=q, flange_pose=tcp, phase=context, label=label)

    def execute(_, stages, start, plan, args):
        moves.extend(stage.label for stage in stages)
        pose[:] = stages[-1].flange_pose
        return pose.copy(), stages[-1].joints.copy()

    def check_arrival(_, flange_pose, args):
        np.testing.assert_allclose(np.asarray(flange_pose, dtype=float).reshape(6), pose)

    runtime = SimpleNamespace(_motion_context=lambda _, phase: phase,
        _plan_tcp_motion_stage=plan_stage, _modeled_tcp_pose_for_joints=lambda *_: pose.copy(),
        wait_until_gripper_open=lambda *_: True, execute_prevalidated_stages=execute,
        wait_until_grasp_close_pose_ready=check_arrival, validate_motion_joint_path=lambda *_: None)
    session = manual.ManualCollection(arm, args, rows, camera, object(), scene, runtime)
    candidate = session.next_plan()
    assert candidate[0]["generator_index"] == 2
    assert scene.by_generator[1]["manual_open_route"]["status"] == "fail"
    assert moves == []
    session.arrive(candidate)
    session.jog("height", 1)
    session.save_visual()
    assert moves == ["manual_pregrasp", "manual_raw_grasp", "manual_jog"]
    if raw_collection:
        with pytest.raises(GraspNotDetected, match="keeps the gripper open"):
            session.close_trial()
        assert gripper_actions == []
    else:
        session.close_trial()
        with pytest.raises(GraspNotDetected, match="open the gripper"):
            session.retreat()
        session.reopen()
        session.confirm_scene(True)
        assert gripper_actions == ["close", "open"]
    session.retreat()
    assert moves[-2:] == ["manual_withdraw_direct", "manual_return_to_observation"]
    assert session.next_plan()[0]["generator_index"] == 0
    assert session.next_plan() is None

    raw, refined = (json.loads((scene.path / name).read_text()) for name in ("raw_grasps.json", "refined_grasps.json"))
    original = next(row for row in raw if row["generator_index"] == 2)
    np.testing.assert_allclose(original["pose_base_asset"], candidates[2]["pose_camera"])
    assert original["variants"] == [row["variant_id"] for row in refined]
    assert len(refined) == (1 if raw_collection else 2)
    assert refined[0]["operator_visual_usable"] is True
    if not raw_collection:
        trial = refined[1]
        assert trial["operator_visual_usable"] is None
        assert trial["close_observed"]["contact_detected"] and trial["closure_only"]
    for sample in refined:
        assert sample["candidate_id"] == original["candidate_id"]
        assert sample["physical_grasp_success"] is None and sample["full_path"] == "not_checked"
        np.testing.assert_allclose(sample["pose_base_asset"][2][3], .252)
    checked = verify_scene(scene.path)
    assert checked["training_complete"] and checked["raw_candidates"] == 3
    assert checked["refined_planning_pass"] == checked["physical_success"] == 0


def test_return_resumes_at_blocked_waypoint_without_replaying_completed_motion():
    from unittest.mock import Mock

    session = manual.ManualCollection.__new__(manual.ManualCollection)
    session.arm = SimpleNamespace(get_flange_pose=lambda: np.zeros(6))
    session.args, session.scene = object(), object()
    session.approach = object()
    session.recording = SimpleNamespace(flush=Mock())
    session.raw = {"manual_open_route": {"arrival": "reached"}}
    session.runtime = SimpleNamespace(wait_until_grasp_close_pose_ready=Mock())
    session.require_open = Mock()
    session.joints = Mock(side_effect=[np.full(7, value) for value in range(6)])
    session.reverse_stage = Mock(side_effect=PlanNotExecutable("direct path obstructed"))
    session.return_stages = tuple(SimpleNamespace(label=label, joints=np.zeros(7)) for label in (
        "manual_undo_jog", "manual_withdraw", "manual_return_to_observation"))
    session.execute = Mock(side_effect=[None, MotionPreflightRejected("4.8mm < 5.0mm"), None, None])

    assert "4.8mm" in session.retreat()
    assert session.raw["manual_open_route"]["latest_retreat"]["status"] == "blocked"
    session.runtime.wait_until_grasp_close_pose_ready.assert_called_once()
    assert session.retreat() is None
    assert session.return_stages == ()
    assert session.raw["manual_open_route"]["latest_retreat"]["status"] == "reached_observation"
    plans = [call.args[0] for call in session.execute.call_args_list]
    assert [plan.before_close[0].label for plan in plans] == [
        "manual_undo_jog", "manual_withdraw", "manual_withdraw", "manual_return_to_observation"]
    np.testing.assert_array_equal([plan.start_joints[0] for plan in plans], [1, 2, 3, 4])
