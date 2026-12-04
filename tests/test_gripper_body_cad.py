"""Offline palm clearance checks, including the post-close lift preflight."""

from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from real_nero_grasp import collision
from real_nero_grasp.execution import execute_prevalidated_stage
from real_nero_grasp.gripper_geometry import _BodyCAD, _SolidCAD, gripper_body_cad
from real_nero_grasp.types import InitialSupportRelease, MotionCollisionContext, MotionPreflightRejected, MotionSafetyScene
from real_nero_grasp.visualization import get_o3d


@pytest.fixture(scope="module")
def box_body():
    o3d = get_o3d()
    mesh = o3d.geometry.TriangleMesh.create_box(.020, .020, .020)
    return _BodyCAD((_SolidCAD(o3d, mesh, np.eye(4)),))


def args():
    return SimpleNamespace(
        tcp_offset=[.165, 0., -.025, 0., 0., 0.],
        motion_path_min_clearance=.001, motion_runtime_stop_clearance=.001,
        motion_payload_robot_clearance=.005, motion_attached_object_clearance=.001,
        motion_path_sample_joint_deg=2., table_guard_enable=False,
    )


def context(payload, phase="carrying", release=None):
    environment = np.array([[10., 10., 10.]], np.float32)
    scene = MotionSafetyScene(full_scene_base=environment, environment_base=environment,
                              target_base=np.empty((0, 3)), map_id="body_cad_test")
    return MotionCollisionContext(scene=scene, phase=phase,
                                  attached_target_tcp=np.asarray(payload),
                                  initial_support_release=release)


def metrics(body, payload, runtime=False, primitive="gripper_body", transform=None, release=None):
    transform = np.eye(4) if transform is None else transform
    ctx = context(payload, "support_release" if release is not None else "carrying", release)
    # Deliberately overlap a coarse palm capsule with the payload. Only the
    # body/payload pair should use the actual CAD; other primitives stay guarded.
    shape = (np.zeros(3), np.zeros(3), .050, primitive)
    with mock.patch.object(collision, "gripper_body_cad", return_value=body):
        return collision._motion_configuration_metrics(
            np.zeros(7), ctx, args(), runtime=runtime,
            motion_robot_capsules_hook=lambda *_a, **_kw: [shape],
            tcp_transform_from_joints_hook=lambda *_: transform,
        )


def test_signed_surface_distance_rejects_interior_points(box_body):
    # Interior penetration must win even when another point is close outside.
    index, clearance = box_body.nearest_tcp([[.021, .01, .01], [.01, .01, .01]])
    assert index == 1
    assert clearance == pytest.approx(-.010, abs=1e-6)


@pytest.mark.parametrize("runtime", [False, True])
@pytest.mark.parametrize("gap,accepted", [(.004, False), (.006, True), (.020, True), (-.003, False)])
def test_body_keeps_five_mm_surface_margin_in_planning_and_runtime(box_body, runtime, gap, accepted):
    result = metrics(box_body, [[.020 + gap, .010, .010]], runtime)
    assert result["source"] == "attached_target_vs_robot"
    assert result["primitive"] == "gripper_body"
    assert result["gripper_geometry"] == "body_cad"
    assert "capsule_radius" not in result
    assert result["cad_padding_m"] == 0.
    assert result["required_clearance"] == .005
    assert result["nearest_clearance"] == pytest.approx(gap, abs=1e-6)
    assert (result["margin"] >= 0) == accepted


def test_body_distance_uses_attached_tcp_frame_after_rotation_and_translation(box_body):
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler("xyz", [.3, -.8, 1.2]).as_matrix()
    transform[:3, 3] = [-.4, .2, .3]
    payload = np.array([[.024, .010, .010]])
    result = metrics(box_body, payload, transform=transform)
    assert result["nearest_clearance"] == pytest.approx(.004, abs=1e-6)
    np.testing.assert_allclose(result["nearest_point_base"],
                               transform[:3, :3] @ payload[0] + transform[:3, 3], atol=1e-7)


def test_cached_body_distance_changes_when_post_close_anchor_changes(box_body):
    payload = np.array([[.040, .010, .010]], np.float32)
    assert metrics(box_body, payload)["margin"] > 0
    payload[0, 0] = .024
    assert metrics(box_body, payload)["margin"] < 0


def test_post_close_support_release_preflight_and_runtime_agree(box_body):
    release = InitialSupportRelease(
        strict_environment_base=np.array([[10., 10., 10.]]),
        support_points_base=np.empty((0, 3)), start_tcp_pose=np.zeros(6),
    )
    for gap in (.004, .020):
        payload = [[.020 + gap, .010, .010]]
        ctx = replace(context(payload, "support_release", release),
                      require_support_release_latch_at_endpoint=False)
        with mock.patch.object(collision, "gripper_body_cad", return_value=box_body), \
             mock.patch.object(collision, "_motion_robot_capsules",
                               return_value=[(np.zeros(3), np.zeros(3), .050, "gripper_body")]), \
             mock.patch.object(collision, "_tcp_transform_from_joints", return_value=np.eye(4)):
            path = collision._motion_joint_path_metrics(np.zeros(7), np.zeros(7), ctx, args())
            if gap < .005:
                with pytest.raises(collision.UnsafeMotionTarget, match="required >= 5.0mm"):
                    collision.validate_motion_joint_path(np.zeros(7), np.zeros(7), ctx, args(),
                                                         "support_release_live_preflight")
            else:
                collision.validate_motion_joint_path(np.zeros(7), np.zeros(7), ctx, args(),
                                                     "support_release_live_preflight")
        live = metrics(box_body, payload, runtime=True, release=release)
        assert path["margin"] == pytest.approx(live["margin"], abs=1e-7)
        assert (path["margin"] >= 0) == (gap >= .005)


@pytest.mark.parametrize("gap", [.004, .020])
def test_lift_command_waits_for_post_close_cad_preflight(box_body, gap):
    release = InitialSupportRelease(
        strict_environment_base=np.array([[10., 10., 10.]]),
        support_points_base=np.empty((0, 3)), start_tcp_pose=np.zeros(6),
    )
    ctx = replace(context([[.020 + gap, .010, .010]], "support_release", release),
                  require_support_release_latch_at_endpoint=False)
    arm = mock.Mock()
    arm.get_joint_angles.return_value = np.zeros(7)
    stage = SimpleNamespace(label="support_release", phase="support_release", joints=np.zeros(7))
    execute = mock.Mock(return_value=np.zeros(6))
    with mock.patch.object(collision, "gripper_body_cad", return_value=box_body), \
         mock.patch.object(collision, "_motion_robot_capsules",
                           return_value=[(np.zeros(3), np.zeros(3), .050, "gripper_body")]), \
         mock.patch.object(collision, "_tcp_transform_from_joints", return_value=np.eye(4)):
        def run():
            return execute_prevalidated_stage(
                arm, stage, np.zeros(7), object(), args(),
                collision_context_for_planned_stage_hook=lambda *_: ctx,
                validate_motion_joint_path_hook=collision.validate_motion_joint_path,
                execute_joint_stage_hook=execute, safe_stop_hook=mock.Mock())
        if gap < .005:
            with pytest.raises(MotionPreflightRejected, match="required >= 5.0mm"):
                run()
            execute.assert_not_called()
        else:
            run()
            execute.assert_called_once()
    arm.move_j.assert_not_called()


def test_payload_camera_collision_and_contact_finger_exemption_remain(box_body):
    payload = [[0., 0., 0.]]
    camera = metrics(box_body, payload, primitive="camera_mount")
    assert camera["margin"] < 0
    assert camera["source"] == "attached_target_vs_robot"
    for primitive in ("gripper_closed_finger_+1", "gripper_closed_finger_-1", "gripper_tool"):
        assert metrics(box_body, payload, primitive=primitive)["margin"] > 0


def test_body_cad_is_not_used_for_environment_obstacles(box_body):
    environment = np.array([[0., 0., 0.]], np.float32)
    scene = MotionSafetyScene(full_scene_base=environment, environment_base=environment,
                              target_base=np.empty((0, 3)), map_id="environment_test")
    ctx = MotionCollisionContext(scene=scene, phase="carrying")
    shape = (np.zeros(3), np.zeros(3), .050, "gripper_body")
    with mock.patch.object(collision, "gripper_body_cad", side_effect=AssertionError("unexpected CAD query")):
        result = collision._motion_configuration_metrics(
            np.zeros(7), ctx, args(), motion_robot_capsules_hook=lambda *_a, **_kw: [shape])
    assert result["source"] == "environment"
    assert result["margin"] < 0


def test_missing_body_cad_aborts_instead_of_accepting_capsule_clearance():
    shape = (np.ones(3), np.ones(3), .010, "gripper_body")
    with mock.patch.object(collision, "gripper_body_cad", side_effect=ValueError("Missing body CAD")), \
         pytest.raises(ValueError, match="Missing body CAD"):
        collision._motion_configuration_metrics(
            np.zeros(7), context([[0., 0., 0.]]), args(),
            motion_robot_capsules_hook=lambda *_a, **_kw: [shape],
            tcp_transform_from_joints_hook=lambda *_: np.eye(4))


def test_repository_palm_cad_reproduces_twenty_mm_bottle_gap():
    # A point beside the palm's front face from the bottle failure replay, in
    # link7 coordinates. Independent CAD triangle projection gives 19.398 mm;
    # the old 35 mm-radius capsule reports under 5 mm at this same point.
    point_flange = np.array([[.121699029, -.002523158, -.025533451]])
    cfg = args()
    body = gripper_body_cad(cfg)
    point_tcp = point_flange - np.array(cfg.tcp_offset[:3])
    result = metrics(body, point_tcp)
    assert result["nearest_clearance"] == pytest.approx(.019398249, abs=2e-6)
    assert result["margin"] > .014
    tcp = np.array(cfg.tcp_offset[:3])
    end = tcp - tcp / np.linalg.norm(tcp) * (.045 + .035)
    old_clearance = collision._point_segment_distances(point_flange, np.zeros(3), end)[0] - .035
    assert old_clearance < .005
