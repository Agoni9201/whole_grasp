"""Operator authority covers only finger/environment points during manual jog."""
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from real_nero_grasp.collision import _motion_configuration_metrics
from real_nero_grasp.motion_planning import _motion_context
from real_nero_grasp.types import MotionSafetyScene
from real_nero_grasp.gripper_geometry import _FingerCAD
from real_nero_grasp.visualization import get_o3d


@pytest.mark.parametrize("runtime", [False, True])
@pytest.mark.parametrize("obstruction", ["finger", "body", "arm", "camera", "table"])
@pytest.mark.parametrize("policy_source", ["current_jog", "recorded_reverse"])
def test_supervised_point_accepts_finger_model_contact_but_preserves_other_guards(runtime, obstruction, policy_source):
    o3d = get_o3d()
    cad = _FingerCAD(o3d, o3d.geometry.TriangleMesh.create_box(.02, .02, .02), np.eye(4))
    args = SimpleNamespace(grasp_generator="graspgenx", _manual_supervised_jog=True,
                           motion_path_min_clearance=.001, motion_runtime_stop_clearance=.001,
                           graspgenx_finger_path_margin=.001, graspgenx_finger_clearance_samples=1,
                           table_guard_enable=False)
    point = np.array([.019, .01, .01])
    scene = MotionSafetyScene(full_scene_base=point[None], environment_base=point[None],
                              target_base=np.zeros((0, 3)))
    names = dict(body="gripper_body", arm="urdf_link5_part1", camera="camera_body")
    primitive = names.get(obstruction, "gripper_body")
    origin = point if obstruction in names else np.array([1., 1., 1.])
    shapes = [(point, point, .007, "gripper_finger_+1"), (origin, origin, .01, primitive)]
    recorded = policy_source == "recorded_reverse"
    if recorded:
        del args._manual_supervised_jog
    with ExitStack() as stack:
        stack.enter_context(mock.patch("real_nero_grasp.collision.open_finger_cad",
                                       return_value={"gripper_finger_+1": cad}))
        if obstruction == "table":
            args.grasp_table_reference_z = 0.
            stack.enter_context(mock.patch("real_nero_grasp.graspgenx_integration.open_gripper_vertices_tcp",
                                           return_value=np.array([[0., 0., -.0005]])))
            stack.enter_context(mock.patch("real_nero_grasp.graspgenx_integration.grasp_mesh_table_margin", return_value=0.))
        def metrics():
            return _motion_configuration_metrics(
                np.zeros(7), _motion_context(scene, "target_approach", supervised_finger_environment=recorded), args, runtime=runtime,
                motion_robot_capsules_hook=lambda *_a, **_kw: shapes,
                tcp_transform_from_joints_hook=lambda *_: np.eye(4))
        supervised = metrics()
        assert supervised["supervised_finger_environment_advisory"]["nearest_clearance"] < 0.
        assert (supervised["margin"] >= 0.) == (obstruction == "finger")
        if obstruction != "finger":
            assert supervised["primitive"] == ("gripper_cad_mesh" if obstruction == "table" else primitive)
        vars(args).pop("_manual_supervised_jog", None)
        recorded = False
        automatic = metrics()
        assert automatic["margin"] < 0.
        assert "supervised_finger_environment_advisory" not in automatic


@pytest.mark.parametrize("phase", ["free_open", "pickup_lift", "carrying"])
def test_marker_does_not_override_other_motion_phases(phase):
    point = np.zeros(3)
    scene = MotionSafetyScene(point[None], point[None], np.zeros((0, 3)))
    metrics = _motion_configuration_metrics(
        np.zeros(7), _motion_context(scene, phase, supervised_finger_environment=True), SimpleNamespace(_manual_supervised_jog=True),
        motion_robot_capsules_hook=lambda *_a, **_kw: [(point, point, .01, "gripper_finger_+1")])
    assert metrics["margin"] < 0.
    assert "supervised_finger_environment_advisory" not in metrics
