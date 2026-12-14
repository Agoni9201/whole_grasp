from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from real_nero_grasp import collision, grasp_planner, ik_solver
from real_nero_grasp.cli import parse_args
from real_nero_grasp.gripper_geometry import gripper_body_cad, open_finger_cad, _SOLID_VOXEL_M
from real_nero_grasp.motion_planning import _motion_context
from real_nero_grasp.reverse_pregrasp import (
    DEFAULT_DISTANCES, DEFAULT_Z_BLENDS, _retreat_poses, reverse_pregrasp_parameters,
    search_reverse_pregrasp,
)
from real_nero_grasp.types import (
    InitialSupportRelease, MotionSafetyScene, PlannedJointStage, PlanNotExecutable, UnsafeMotionTarget,
)


def _args(**values):
    return SimpleNamespace(**{
        "motion_mode": "ik_joint", "grasp_stage_beam_search": True,
        "skip_initial_move": True, "skip_empty_grasp_return": True,
        "grasp_reverse_pregrasp_search": True, "trajectory_executor": "mit",
        "mit_joint_limit_buffer_deg": 0., "mit_tracking_error_deg": 0.,
        "mit_joint_limit_planning_slack_deg": 0.,
        "reverse_pregrasp_distances": "0.030", "reverse_pregrasp_z_blends": "0.0,0.4",
        "reverse_pregrasp_y_offsets": "-0.5,0.5", "min_flange_z": None,
        "tcp_offset": [0.165, 0., -0.025, 0., 0., 0.], "gripper_open_width": 0.1,
        "tool_approach_axis": "x", "tcp_gripper_width_axis": "z",
        "grasp_generator": "graspgenx", "table_z": 0., "motion_path_min_clearance": .001,
        **values,
    })


def test_cli_reverse_pregrasp_is_opt_in(monkeypatch):
    calibration = Path(__file__).resolve().parents[1] / "config/2026-11-26_11-11-14_calibration.json"
    argv = ["grasp", "--calib-json", str(calibration)]
    monkeypatch.setattr(sys, "argv", argv)
    defaults = parse_args()
    assert defaults.grasp_reverse_pregrasp_search is False
    assert defaults.reverse_pregrasp_max_attempts == 12
    assert defaults.reverse_pregrasp_distances == DEFAULT_DISTANCES == "0.045,0.030"
    assert defaults.reverse_pregrasp_z_blends == DEFAULT_Z_BLENDS == "0.0,0.4,1.0,-0.4"
    monkeypatch.setattr(sys, "argv", [*argv, "--grasp-reverse-pregrasp-search",
                                     "--reverse-pregrasp-max-attempts", "5",
                                     "--reverse-pregrasp-z-blends=-0.4,0.7",
                                     "--reverse-pregrasp-y-offsets=-0.3,0.3"])
    assert reverse_pregrasp_parameters(parse_args())[1] == (-.4, .7)
    assert parse_args().grasp_reverse_pregrasp_search is True
    assert parse_args().reverse_pregrasp_max_attempts == 5
    monkeypatch.setattr(sys, "argv", [*argv, "--no-grasp-reverse-pregrasp-search",
                                     "--pregrasp-offset", "0.05"])
    original = parse_args()
    assert original.grasp_reverse_pregrasp_search is False
    assert original.pregrasp_offset == .05
    assert original.adaptive_pregrasp_offsets


def test_grasp_first_rescues_failed_legacy_pregrasp_and_reuses_lift(monkeypatch):
    args = _args(grasp_reverse_pregrasp_search=False)
    grasp = np.array([0., 0., .30, 0., 0., 0.])
    pre = grasp - np.array([.05, 0., 0., 0., 0., 0.])
    lift = grasp + np.array([0., 0., .05, 0., 0., 0.])
    q_start = np.zeros(7)
    scene = MotionSafetyScene(*([np.empty((0, 3))] * 3))
    arm = Mock()
    arm.get_joint_angles.return_value = q_start
    arm.get_tcp_pose.return_value = grasp
    arm.get_tcp2flange_pose.side_effect = np.copy
    calls = []

    def fake_ik(_arm, pose, _args, _label, **kwargs):
        calls.append((pose.copy(), kwargs["current_joints_override"].copy()))
        if pose[0] < -1e-5 and np.allclose(pose[1:3], grasp[1:3]):
            raise PlanNotExecutable("straight retreat IK failed")
        return [np.r_[pose, 0.]]

    def downstream(_arm, specs, seed, _args, _label, **_kwargs):
        if specs[0]["context"].phase == "free_open":
            fake_ik(arm, specs[0]["tcp_pose"], args, "legacy", current_joints_override=seed)
            pytest.fail("legacy straight retreat should fail")
        np.testing.assert_allclose(seed, np.r_[grasp, 0.])
        assert [spec["context"].phase for spec in specs] == ["support_release", "carrying"]
        stages = tuple(PlannedJointStage(
            spec["label"], spec["tcp_pose"], spec["tcp_pose"],
            np.r_[spec["tcp_pose"], 0.], spec["context"].phase,
        ) for spec in specs)
        return ((stages, 0.0),)

    support = InitialSupportRelease(
        strict_environment_base=scene.environment_base,
        support_points_base=scene.environment_base,
        start_tcp_pose=grasp,
    )
    micro = Mock(return_value={"micro_lift_ik_ok": True})
    monkeypatch.setattr(ik_solver, "_solve_ik_solutions_for_flange_pose", fake_ik)
    monkeypatch.setattr(grasp_planner, "_micro_lift_feasibility", micro)
    validations = []

    def validate(start, goal, context, _args, _label):
        validations.append((start.copy(), goal.copy(), context.phase))
        return {"margin": .002}

    def plan():
        return grasp_planner.plan_up_and_over_grasp_sequence(
            arm, pre, grasp, lift, None, None, None, np.eye(4), args, "test",
            prepare_motion_safety_scene_hook=lambda *a, **kw: scene,
            assert_pickup_payload_table_start_hook=lambda *a: None,
            build_initial_support_release_hook=lambda *a: support,
            plan_tcp_stage_sequence_beam_hook=downstream,
            validate_motion_joint_path_hook=validate,
        )

    with pytest.raises(PlanNotExecutable, match="straight retreat IK failed"):
        plan()
    np.testing.assert_array_equal(calls.pop()[0], pre)
    micro.assert_not_called()
    args.grasp_reverse_pregrasp_search = True
    plan_result = plan()
    np.testing.assert_array_equal(calls[0][0], grasp)
    for _, seed in calls[1:]:
        np.testing.assert_array_equal(seed, np.r_[grasp, 0.])
    micro.assert_called_once()
    assert plan_result.reverse_pregrasp_direction in {"up_0.4", "side_-0.5", "side_+0.5"}
    new_pre, new_grasp = plan_result.before_close
    assert np.linalg.norm(new_pre.tcp_pose[:3] - grasp[:3]) == pytest.approx(.03)
    np.testing.assert_array_equal(new_pre.tcp_pose[3:], grasp[3:])
    assert plan_result.safety_scene.strict_open_gripper and not scene.strict_open_gripper
    assert any(phase == "free_open" and np.array_equal(start, q_start)
               and np.array_equal(goal, new_pre.joints) for start, goal, phase in validations)
    assert any(phase == "target_approach" and np.array_equal(start, new_pre.joints)
               and np.array_equal(goal, new_grasp.joints) for start, goal, phase in validations)


@pytest.mark.parametrize("obstacle_source", ["selected_target", "environment"])
def test_mid_approach_collision_switches_retreat_direction(monkeypatch, obstacle_source):
    args = _args(reverse_pregrasp_z_blends="0.0")
    grasp = np.array([0., 0., .30, 0., 0., 0.])
    scene = MotionSafetyScene(*([np.empty((0, 3))] * 3), strict_open_gripper=True)
    arm = SimpleNamespace(get_tcp2flange_pose=np.copy)
    monkeypatch.setattr(ik_solver, "_solve_ik_solutions_for_flange_pose",
                        lambda _arm, pose, *_a, **_kw: [np.r_[pose, 0.]])
    rejected = []

    def validate(start, end, context, _args, label):
        midpoint = (start + end) / 2
        if (context.phase == "target_approach" and midpoint[1] < 0.0
                and not np.array_equal(start, end)):
            rejected.append(label)
            raise UnsafeMotionTarget(f"gripper_finger_-1 hit {obstacle_source} at midpoint")
        if context.phase == "free_open" and end[1] == 0.0:
            raise UnsafeMotionTarget("straight retreat transit blocked")
        return {"margin": .001}

    pair = next(search_reverse_pregrasp(
        arm, np.r_[[-.05, -.02, .32], np.zeros(4)], grasp, args, "test",
        free_context=_motion_context(scene, "free_open"),
        approach_context=_motion_context(scene, "target_approach"),
        validate_path=validate, micro_lift=lambda _q: None,
    ))
    assert rejected
    assert pair.direction_tag == "side_+0.5"


def test_no_grasp_ik_short_circuits_retreat(monkeypatch):
    solve = Mock(side_effect=PlanNotExecutable("grasp IK failed"))
    monkeypatch.setattr(ik_solver, "_solve_ik_solutions_for_flange_pose", solve)
    validate, micro = Mock(), Mock()
    with pytest.raises(PlanNotExecutable, match="grasp IK failed"):
        next(search_reverse_pregrasp(
            SimpleNamespace(get_tcp2flange_pose=np.copy), np.zeros(7),
            np.array([0., 0., .3, 0., 0., 0.]), _args(), "test",
            free_context=None, approach_context=None, validate_path=validate, micro_lift=micro,
        ))
    solve.assert_called_once()
    validate.assert_not_called()
    micro.assert_not_called()


@pytest.mark.parametrize("phase", ["free_open", "target_approach"])
@pytest.mark.parametrize("source", ["selected_target", "environment"])
@pytest.mark.parametrize("primitive", ["gripper_finger_-1", "gripper_finger_+1", "gripper_body"])
def test_strict_open_path_rejects_real_cad_contact(phase, source, primitive):
    args = _args(graspgenx_finger_path_margin=-.010,
                 motion_target_approach_finger_environment_guard=False)
    cad = (gripper_body_cad(args).parts[-1] if primitive == "gripper_body"
           else open_finger_cad(args)[primitive])
    cells = np.argwhere(cad.solid)
    local = cad.origin + (cells[len(cells) // 2] + .5) * _SOLID_VOXEL_M
    pose = np.eye(4)
    pose[2, 3] = .40
    world_mesh = pose @ cad.T_tcp_mesh
    point = world_mesh[:3, :3] @ local + world_mesh[:3, 3]
    empty = np.empty((0, 3))
    environment = point[None, :] if source == "environment" else empty
    target = point[None, :] if source == "selected_target" else empty
    # Keep target points separate here to exercise the explicit target guard.
    scene = MotionSafetyScene(environment, environment, target, strict_open_gripper=True,
                              finger_approach_environment_base=empty)
    context = _motion_context(scene, phase)
    metrics = collision._motion_configuration_metrics(
        np.zeros(7), context, args, tcp_transform_from_joints_hook=lambda *_a: pose,
        motion_robot_capsules_hook=lambda *_a, **_kw: [(point, point, .007, primitive)],
    )
    assert metrics["margin"] < 0.0
    assert metrics["nearest_clearance"] < 0.0
    assert metrics["primitive"] == primitive
    assert metrics["source"] == source
    assert metrics["gripper_geometry"] == ("body_cad" if primitive == "gripper_body" else "finger_cad")


def test_strict_guard_checks_between_clear_endpoints():
    args = _args(motion_path_sample_joint_deg=1.)
    primitive = "gripper_finger_+1"
    finger = open_finger_cad(args)[primitive]
    cells = np.argwhere(finger.solid)
    local = finger.origin + (cells[len(cells) // 2] + .5) * _SOLID_VOXEL_M
    point = finger.T_tcp_mesh[:3, :3] @ local + finger.T_tcp_mesh[:3, 3] + [0., 0., .4]
    target = point[None, :]
    scene = MotionSafetyScene(target, np.empty((0, 3)), target, strict_open_gripper=True)
    context = _motion_context(scene, "target_approach")

    def configuration(q, *values, **kwargs):
        pose = np.eye(4)
        pose[:3, 3] = [0., q[0], .40]
        return collision._motion_configuration_metrics(
            q, *values, **kwargs, tcp_transform_from_joints_hook=lambda *_a: pose,
            motion_robot_capsules_hook=lambda *_a, **_kw: [(point, point, .007, primitive)],
        )

    q_start, q_end = np.zeros(7), np.zeros(7)
    q_start[0], q_end[0] = -.12, .12
    assert configuration(q_start, context, args)["margin"] >= 0.0
    assert configuration(q_end, context, args)["margin"] >= 0.0
    with pytest.raises(UnsafeMotionTarget, match=r"gripper_finger_\+1.*selected_target at sample"):
        collision.validate_motion_joint_path(
            q_start, q_end, context, args, "test",
            motion_joint_path_metrics_hook=lambda *a, **kw: collision._motion_joint_path_metrics(
                *a, **kw, motion_configuration_metrics_hook=configuration,
            ),
        )


def test_retreat_tiers_distance_order_and_signed_limits():
    args = _args(reverse_pregrasp_distances=".05,.03", reverse_pregrasp_z_blends="-.4,.7,.4,-1")
    poses = list(_retreat_poses(np.zeros(6), args))
    expected = [(d, tag) for tier in [
        ["back"], ["up_0.7", "up_0.4", "down_0.4", "down_1"],
        ["side_-0.5", "side_+0.5"],
    ] for d in (.05, .03) for tag in tier]
    assert [(d, tag) for _, d, tag, _ in poses] == expected
    for invalid in ("-1.01", "1.01", "nan"):
        with pytest.raises(ValueError, match="reverse_pregrasp_z_blends"):
            reverse_pregrasp_parameters(_args(reverse_pregrasp_z_blends=invalid))


def test_stream_stops_at_back_and_resumes_nearest_grasp_first(monkeypatch):
    args = _args(reverse_pregrasp_z_blends=DEFAULT_Z_BLENDS, trajectory_executor="move_j")
    near, far = np.full(7, .1), np.full(7, .3)
    solve = Mock(side_effect=[[far, near], [near / 2], [near / 3]])
    monkeypatch.setattr(ik_solver, "_solve_ik_solutions_for_flange_pose", solve)
    linear = Mock(return_value={"margin": .002})
    asynchronous = Mock(return_value={"margin": .001})
    monkeypatch.setattr(collision, "validate_motion_joint_path", asynchronous)
    pairs = search_reverse_pregrasp(
        SimpleNamespace(get_tcp2flange_pose=np.copy), np.zeros(7),
        np.array([0., 0., .30, 0., 0., 0.]), args, "test",
        free_context="free", approach_context="approach", validate_path=linear, micro_lift=Mock(),
    )
    first = next(pairs)
    assert first.direction_tag == "back"
    assert solve.call_count == 2
    assert solve.call_args.kwargs["current_joints_override"] is near
    assert solve.call_args.kwargs["seed_limit"] == solve.call_args.kwargs["top_k"] == 1
    assert [c.args[4] for c in linear.call_args_list] == [
        "test_reverse_grasp_endpoint", "test_reverse_grasp_endpoint",
        "test_reverse_pregrasp_back_30mm_endpoint", "test_reverse_grasp",
        "test_reverse_pregrasp_back_30mm",
    ]
    assert [c.args[2] for c in asynchronous.call_args_list] == ["free", "approach"]
    assert all(c.kwargs["path_model"] == "nero_async" for c in asynchronous.call_args_list)
    assert first.pregrasp.path_clearance_margin == first.grasp.path_clearance_margin == .001
    second = next(pairs)
    assert second.grasp.joints is near and second.direction_tag == "up_0.4"
    assert solve.call_count == 3


@pytest.mark.parametrize("near_table", [False, True])
def test_downward_retreat_or_real_cad_rejection_before_ik(monkeypatch, near_table):
    from real_nero_grasp.graspgenx_integration import open_gripper_vertices_tcp

    args = _args(reverse_pregrasp_z_blends="0,.4,-.4", graspgenx_table_margin=.005)
    bottom = open_gripper_vertices_tcp(args)[:, 2].min()
    grasp = np.array([0., 0., .006 - bottom if near_table else .30, 0., 0., 0.])
    labels = []

    def solve(arm, pose, args, label, **kwargs):
        labels.append(label)
        if "_pregrasp_" in label and pose[2] >= grasp[2]:
            raise PlanNotExecutable("back and upper routes blocked")
        return [np.r_[pose, 0.]]

    monkeypatch.setattr(ik_solver, "_solve_ik_solutions_for_flange_pose", solve)
    pairs = search_reverse_pregrasp(
        SimpleNamespace(get_tcp2flange_pose=np.copy), np.zeros(7), grasp, args, "test",
        free_context="free", approach_context="approach",
        validate_path=Mock(return_value={"margin": .002}), micro_lift=Mock(),
    )
    if near_table:
        with pytest.raises(PlanNotExecutable):
            next(pairs)
        assert any("_up_0.4_" in label for label in labels)
        assert not any("_down_" in label for label in labels)
    else:
        pair = next(pairs)
        assert pair.direction_tag == "down_0.4"
        np.testing.assert_allclose(pair.pregrasp.tcp_pose[:3] - grasp[:3],
                                   .03 * np.array([-.6, 0., -.4]) / np.hypot(.6, .4))
        assert len(labels) == 4


def test_default_grid_twelve_retreats():
    poses = list(_retreat_poses(np.zeros(6), SimpleNamespace()))
    expected = [(d, tag) for tier in [
        ["back"], ["up_0.4", "up_1.0", "down_0.4"], ["side_-0.5", "side_+0.5"],
    ] for d in (.045, .030) for tag in tier]
    assert [(d, tag) for _, d, tag, _ in poses] == expected
    assert len({tuple(p[:3]) for p, *_ in poses}) == 12


@pytest.mark.parametrize("budget", [2, 7])
def test_attempt_budget_counts_failed_ik_across_branches(monkeypatch, budget):
    near, far = np.full(7, .1), np.full(7, .3)
    args = _args(reverse_pregrasp_max_attempts=budget)
    solve = Mock(side_effect=[[far, near]] + [PlanNotExecutable("failed IK")] * budget)
    monkeypatch.setattr(ik_solver, "_solve_ik_solutions_for_flange_pose", solve)
    pairs = search_reverse_pregrasp(
        SimpleNamespace(get_tcp2flange_pose=np.copy), np.zeros(7),
        np.array([0., 0., .30, 0., 0., 0.]), args, "test",
        free_context="free", approach_context="approach", validate_path=Mock(), micro_lift=Mock(),
    )
    with pytest.raises(PlanNotExecutable, match=f"budget exhausted: {budget}/{budget}"):
        next(pairs)
    seeds = [call.kwargs["current_joints_override"] for call in solve.call_args_list[1:]]
    assert len(seeds) == budget
    assert all(seed is (near if i < 4 else far) for i, seed in enumerate(seeds))


@pytest.mark.parametrize("reject_at", [1, 2, 3, 4, None])
def test_move_j_checks_in_order_and_never_yields_rejected_pair(monkeypatch, reject_at):
    args = _args(trajectory_executor="move_j", reverse_pregrasp_max_attempts=1)
    solve = Mock(side_effect=[[np.full(7, .2)], [np.full(7, .1)]])
    monkeypatch.setattr(ik_solver, "_solve_ik_solutions_for_flange_pose", solve)
    events = []

    def check(start, end, context, args, label, *, path_model="linear"):
        if not np.array_equal(start, end):
            events.append((context, path_model))
            if len(events) == reject_at:
                raise UnsafeMotionTarget("blocked sweep")
        return {"margin": .002}

    monkeypatch.setattr(collision, "validate_motion_joint_path", check)
    pairs = search_reverse_pregrasp(
        SimpleNamespace(get_tcp2flange_pose=np.copy), np.zeros(7),
        np.array([0., 0., .30, 0., 0., 0.]), args, "test",
        free_context="free", approach_context="approach", validate_path=check, micro_lift=Mock(),
    )
    if reject_at:
        with pytest.raises(PlanNotExecutable, match="blocked sweep"):
            next(pairs)
    else:
        assert next(pairs).direction_tag == "back"
        assert list(pairs) == []
    assert events == [("approach", "linear"), ("free", "linear"),
                      ("free", "nero_async"), ("approach", "nero_async")][:reject_at]
    assert solve.call_count == 2
