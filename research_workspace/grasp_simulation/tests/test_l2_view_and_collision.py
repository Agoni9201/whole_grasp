import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from sim_backend import UnreachablePose
from manipulator_grasp.utils.continuous_motion import ContinuousJointCurve
from sim_framework import _grasp_probe, active_bridge
from sim_framework.active_bridge import ActivePerceptionBridge
from sim_framework.contracts import FrameworkConfig, GraspCandidate, ObservationArchive, ObservationFrame
from sim_pipeline.common import ASSET_TCP


PLANE = np.array([0., 0., 1., 0.])


def test_l2_probe_import_does_not_load_torch():
    subprocess.run([sys.executable, "-c",
                    'import sys; from sim_framework import _grasp_probe; assert "torch" not in sys.modules'],
                   check=True)


def _frame(name, *patches):
    depth = np.full((61, 61), np.nan)
    ids = np.full(depth.shape, -1)
    depth[28:33, 28:33], ids[28:33, 28:33] = .32, 1
    for rows, cols, instance in patches:
        depth[rows, cols], ids[rows, cols] = .30, instance
    camera = np.diag([1., -1., -1., 1.])
    camera[2, 3] = .4
    intrinsics = np.array([[60., 0., 30.], [0., 60., 30.], [0., 0., 1.]])
    return ObservationFrame(np.zeros((*depth.shape, 3), np.uint8), depth, intrinsics, camera, ids, name, 0.)


def _probe(monkeypatch, points, frames, *, ignore=()):
    tcp = np.eye(4)
    tcp[:3, :3] = [[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]]
    tcp[2, 3] = .075
    asset = tcp @ np.linalg.inv(ASSET_TCP)
    vertices = (np.asarray(points) - asset[:3, 3]) @ asset[:3, :3]
    monkeypatch.setattr(_grasp_probe, "gripper_vertices", lambda _: vertices)
    observation = ObservationArchive(frames).build_instance_observation_from_archive(1)
    candidate = GraspCandidate("sample", asset, tcp, 1., "test", len(frames))
    probe = _grasp_probe.GraspProbe(observation, PLANE, FrameworkConfig(), ignore_blocker_ids=ignore)
    return probe, probe.evaluate(candidate)


def test_one_depth_speck_does_not_block_even_when_its_column_hits_multiple_samples(monkeypatch):
    noise = _frame("initial", (30, 20, 7))
    points = [[-.05, 0., z] for z in (.060, .070, .080)]
    probe, row = _probe(monkeypatch, points, [noise])

    assert row.penetrating_sample_count == 3
    assert row.outcome != "occupied_blocked"
    assert probe.blocking_ratio([row]) == {}


def test_l2_requires_both_penetration_depth_and_sample_count(monkeypatch):
    obstacles = _frame("initial", (slice(28, 33), slice(20, 25), 7))
    points = [[-.05, y, .075] for y in (-.005, .005)] + [[-.052, 0., .075]]
    probe, row = _probe(monkeypatch, points, [obstacles])

    assert row.penetrating_sample_count == 2
    assert row.outcome != "occupied_blocked"
    assert probe.blocking_ratio([row]) == {}


def test_l2_weights_multiview_blockers_by_depth_and_filters_ignored_ids(monkeypatch):
    frames = [_frame("initial", (slice(28, 33), slice(20, 25), 7)),
              _frame("side", (slice(28, 33), slice(36, 41), 8))]
    points = [[x, y, .075] for x in (-.05, .04) for y in (-.005, 0., .005)]
    probe, row = _probe(monkeypatch, points, frames)

    assert row.outcome == "occupied_blocked"
    assert row.penetrating_sample_count == 6
    assert row.blockers == pytest.approx({7: .015, 8: .035}, abs=1e-7)
    ratio = probe.blocking_ratio([row])
    assert list(ratio) == ["8", "7"]
    assert ratio == pytest.approx({"8": .70, "7": .30}, abs=1e-6)

    probe, row = _probe(monkeypatch, points, frames, ignore={8})
    assert row.outcome == "occupied_blocked"
    assert row.blockers == pytest.approx({7: .015})
    assert probe.blocking_ratio([row]) == {"7": 1.}


def test_l2_keeps_preflight_only_ids_after_depth_weighted_blockers(monkeypatch):
    bridge = ActivePerceptionBridge.__new__(ActivePerceptionBridge)
    model = SimpleNamespace(body=lambda _: SimpleNamespace(name="target"))
    bridge.env = SimpleNamespace(table_plane_base=PLANE, model=model)
    bridge.arm = SimpleNamespace(get_joint_angles=lambda: np.zeros(7))
    bridge.executor = SimpleNamespace(execute_pick=lambda *args, **kwargs: SimpleNamespace(
        preflight_passed=False, failure_reason="test collision"))
    bridge.config, bridge.target_instance_id = FrameworkConfig(), 1
    bridge.last_trace, bridge.debug_log = {"probe_rounds": []}, None
    monkeypatch.setattr(bridge, "_endpoint_ik", lambda *_: np.zeros(7))
    monkeypatch.setattr(active_bridge, "collision_blockers", lambda *_: [9, 7])
    candidate = GraspCandidate("candidate", np.eye(4), np.eye(4), 1., "test", 1)
    probe = SimpleNamespace(
        evaluate=lambda c: SimpleNamespace(candidate=c, outcome="supported", report=dict),
        blocking_ratio=lambda _: {"8": .7, "7": .3},
    )
    monkeypatch.setattr(active_bridge, "GraspProbe", lambda *_args, **_kwargs: probe)

    result = bridge._probe([candidate], None, {"probe": 0.}, instance_id=1, clear_slot_index=0)
    assert result.preflight_blocked
    assert list(result.blocking_ratio.items()) == [("8", .7), ("7", .3), ("9", 0.)]


def test_nbv_scores_top_five_safe_views_with_joint_curve_duration(monkeypatch):
    bridge = ActivePerceptionBridge.__new__(ActivePerceptionBridge)
    frame = _frame("initial")
    bridge.archive = ObservationArchive([frame])
    start, lower, upper = np.zeros(7), np.full(7, -3.), np.full(7, 3.)
    bridge.env = SimpleNamespace(table_plane_base=PLANE, T_base_link7=np.eye(4).copy,
                                 T_base_camera_optical=frame.T_base_camera.copy,
                                 lower=lower, upper=upper, q_indices=np.arange(7),
                                 model=SimpleNamespace(geom_bodyid=np.array([0, 1])),
                                 data=SimpleNamespace(qpos=start.copy()))
    bridge._view_data = SimpleNamespace(qpos=start.copy(), contact=[])
    bridge._robot = {0}
    bridge.arm = SimpleNamespace(get_joint_angles=start.copy, get_flange_pose=np.eye(4).copy)
    monkeypatch.setattr(active_bridge, "_active_spherical_azimuths", lambda _: np.deg2rad(np.arange(0, 360, 45)))
    monkeypatch.setattr(active_bridge, "_look_at_camera_pose", lambda position, _: position)

    def azimuth(position):
        x, y = position[:2]
        return round(np.rad2deg(np.arctan2(y, x))) % 360

    def visible(position, *_):
        tilt = np.rad2deg(np.arctan2(np.linalg.norm(position[:2]), position[2] - .075))
        gains = {180: 1., 90: .95, 270: .9, 0: .85, 45: .8, 135: .75, 225: .7, 315: .65}
        return gains[azimuth(position)] if np.isclose(tilt, 30.) else 0.

    monkeypatch.setattr(active_bridge.evidence, "visible_validation_gain", visible)
    monkeypatch.setattr(active_bridge, "_look_at_camera_pose_flange_roll_candidates",
                        lambda position, *args, **kwargs: [{"flange_pose": position}])
    ik_checked = []
    wrist = {270: 2.7, 0: .05, 45: .7, 135: .8, 225: .9, 315: .001}

    def solve(position, *_args, **_kwargs):
        angle = azimuth(position)
        ik_checked.append(angle)
        if angle == 180:
            raise UnreachablePose("test endpoint")
        goal = start.copy()
        if angle == 90:
            goal[0] = .4
        else:
            goal[-1] = wrist[angle]
        return goal

    def collision(_, data):
        contact = SimpleNamespace(dist=-.005, geom=[0, 1])
        data.contact = [contact] if data.qpos[0] > .2 else []

    bridge.ik = SimpleNamespace(solve=solve)
    monkeypatch.setattr(active_bridge.mj, "mj_kinematics", lambda *_: None)
    monkeypatch.setattr(active_bridge.mj, "mj_comPos", lambda *_: None)
    monkeypatch.setattr(active_bridge.mj, "mj_collision", collision)
    empty = np.empty((0, 3))
    observation = (np.array([[-.01, 0., .075], [.01, 0., .075]]), empty, [])
    result = SimpleNamespace(rows=[])
    _, ranked = bridge._view_ranking(observation, result, "adaptive")
    assert [row["azimuth_deg"] for row in ranked[:8]] == [180., 90., 270., 0., 45., 135., 225., 315.]
    _, fixed = bridge._view_ranking(observation, result, "fixed_3view")
    assert [row["fixed_cost"] for row in fixed] == sorted(row["fixed_cost"] for row in fixed)

    _, joints, trace = bridge._select_view(observation, result, "adaptive")
    assert ik_checked == [180, 90, 270, 0, 45, 135, 225]
    np.testing.assert_array_equal(joints, [0., 0., 0., 0., 0., 0., .05])
    duration = ContinuousJointCurve([start, joints], lower, upper, .3, .65, 1.4).duration
    assert trace["expected_entropy_drop_bits"] == ranked[3]["expected_entropy_drop_bits"]
    assert trace["motion_duration_s"] == pytest.approx(duration)
    assert trace["voi_bits_per_s"] == pytest.approx(ranked[3]["expected_entropy_drop_bits"] / (duration + .5))
    assert "est_time_s" not in trace

    ik_checked.clear()
    _, joints, trace = bridge._select_view(observation, result, "fixed_3view")
    assert ik_checked == [45]
    assert joints[-1] == .7 and trace["azimuth_deg"] == 45.
