"""Unit tests for the 3-layer closed-loop upgrades (fixed view pool + 0.90 funnel, probe early stop, archive ignore)."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from sim_framework import active_bridge, state_machine
from sim_framework.active_bridge import ActivePerceptionBridge
from sim_framework.contracts import (
    FrameworkConfig,
    GraspCandidate,
    ObservationArchive,
    ObservationFrame,
    PerceptionGraspFeedback,
    VLMDecision,
)
from sim_framework.executor import ExecutionResult
from sim_framework.state_machine import ThreeLayerController


PLANE = np.array([0., 0., 1., 0.])


def _make_frame(label, *, target_depth=.30, obs_depth=.28, target_offset_col=0, target_visible=True, obs_visible=True):
    depth = np.full((61, 61), .40, dtype=np.float64)
    ids = np.full((61, 61), 3, dtype=np.int64)  # table = 3
    if target_visible:
        c0 = 28 + target_offset_col
        depth[28:33, c0:c0 + 5] = target_depth
        ids[28:33, c0:c0 + 5] = 1
    if obs_visible:
        depth[10:15, 10:15] = obs_depth
        ids[10:15, 10:15] = 2
    camera = np.diag([1., -1., -1., 1.])
    camera[2, 3] = .40
    K = np.array([[60., 0., 30.], [0., 60., 30.], [0., 0., 1.]])
    return ObservationFrame(np.zeros((61, 61, 3), dtype=np.uint8), depth, K, camera, ids, label, 0.)


def test_framework_config_defaults_and_validation():
    cfg = FrameworkConfig()
    assert cfg.return_to_start_after_view is False
    assert cfg.max_admitted_candidates == 1
    assert cfg.max_trajectory_preflights == 6
    assert cfg.max_side_views_obstacle == 1

    with pytest.raises(ValueError):
        FrameworkConfig(max_admitted_candidates=0)
    with pytest.raises(ValueError):
        FrameworkConfig(max_trajectory_preflights=0)
    with pytest.raises(ValueError):
        FrameworkConfig(return_to_start_after_view="no")  # type: ignore[arg-type]


def test_select_view_funnel_near_optimal_band_weighted_order_and_band_slide(monkeypatch):
    bridge = ActivePerceptionBridge.__new__(ActivePerceptionBridge)
    q_start = np.zeros(7)
    bridge.arm = SimpleNamespace(get_joint_angles=lambda: q_start.copy())
    bridge.ik = SimpleNamespace(solve=Mock(side_effect=AssertionError("online IK must not be called for fixed pool")))

    # Candidates:
    # A (gain 1.00): endpoint unsafe -> must NOT set reference_gain
    # B (gain 0.95): endpoint safe, high weighted disp (joint 0 = 1.0 -> proxy 1.5) -> sets reference_gain = 0.95 (thresh = 0.855)
    # C (gain 0.90): endpoint safe, low weighted disp (joint 6 = 0.5 -> proxy 0.30) -> path fails!
    # D (gain 0.86): endpoint safe, medium weighted disp (joint 5 = 0.5 -> proxy 0.40) -> path fails!
    # E (gain 0.80): next band (< 0.855), endpoint safe, joint 6 = 0.8 -> path succeeds (dur 1.4s)
    # F (gain 0.74): same band as E (>= 0.72), endpoint safe, joint 6 = 0.6 -> path succeeds (dur 0.9s) -> wins!
    # G (gain 0.73): same band as E, endpoint safe, larger disp -> must NOT have _safe_view_path called (max 2 per band)
    def make_opt(name, gain, q):
        return dict(
            name=name,
            position=np.array([.1, .1, .35]),
            T_base_cam=np.eye(4),
            joints_rad=np.asarray(q, dtype=float),
            azimuth_deg=0.,
            tilt_deg=30.,
            expected_entropy_drop_bits=gain,
            fixed_cost=0.,
        )

    qA = [2.0, 0., 0., 0., 0., 0., 0.]
    qB = [1.0, 0., 0., 0., 0., 0., 0.]
    qC = [0., 0., 0., 0., 0., 0., .5]
    qD = [0., 0., 0., 0., 0., .5, 0.]
    qE = [0., 0., 0., 0., 0., 0., .8]
    qF = [0., 0., 0., 0., 0., 0., .6]
    qG = [0., 1.0, 0., 0., 0., 0., 0.]
    options = [
        make_opt("A", 1.00, qA),
        make_opt("B", 0.95, qB),
        make_opt("C", 0.90, qC),
        make_opt("D", 0.86, qD),
        make_opt("E", 0.80, qE),
        make_opt("F", 0.74, qF),
        make_opt("G", 0.73, qG),
    ]

    monkeypatch.setattr(bridge, "_view_ranking", lambda *_: (np.zeros(3), options))
    monkeypatch.setattr(bridge, "_view_endpoint_safe", lambda q: not np.allclose(q, qA))

    path_calls = []

    def fake_path(start, goal):
        path_calls.append(goal.copy())
        if np.allclose(goal, qC) or np.allclose(goal, qD):
            return False, 0.5
        if np.allclose(goal, qE):
            return True, 1.4
        if np.allclose(goal, qF):
            return True, 0.9
        raise AssertionError("More than 2 path checks in a single band")

    monkeypatch.setattr(bridge, "_safe_view_path", fake_path)

    _, selected_q, trace = bridge._select_view(None, None, "adaptive")

    # Band 1 checked C then D (both failed; B was 3rd so skipped!).
    # Band 2 checked F then E (both succeeded; G was 3rd so skipped!), and F won with 0.9s < 1.4s.
    assert len(path_calls) == 4
    np.testing.assert_allclose(path_calls[0], qC)
    np.testing.assert_allclose(path_calls[1], qD)
    np.testing.assert_allclose(path_calls[2], qF)
    np.testing.assert_allclose(path_calls[3], qE)
    np.testing.assert_allclose(selected_q, qF)
    assert trace["lazy_ik_calls"] == 0
    assert trace["funnel_rounds"] == 2
    assert trace["path_checked"] == 4
    assert trace["reference_gain"] == pytest.approx(0.80)
    assert trace["motion_duration_s"] == pytest.approx(0.9)
    assert trace["candidate_source"] == "fixed_pool"


@pytest.mark.parametrize("return_to_start", [False, True])
def test_side_view_return_to_start_flag_and_current_joint_handoff(monkeypatch, return_to_start):
    frame0 = _make_frame("initial")
    bridge = ActivePerceptionBridge.__new__(ActivePerceptionBridge)
    bridge.archive = ObservationArchive([frame0], instance_body_ids=[1, 2], environment_body_ids=[1, 2, 3])
    bridge.config = FrameworkConfig(return_to_start_after_view=return_to_start)
    bridge.env = SimpleNamespace(table_plane_base=PLANE)
    bridge.target_instance_id = 1
    bridge.debug_log = None
    bridge.generator = None

    q_start = np.zeros(7)
    q_view = np.array([0., .2, 0., -.2, 0., .1, .3])
    current_q = [q_start.copy()]
    moves = []

    def move_joints(q, **_kwargs):
        moves.append(np.array(q, dtype=float, copy=True))
        current_q[0] = np.array(q, dtype=float, copy=True)

    bridge.arm = SimpleNamespace(get_joint_angles=lambda: current_q[0].copy(), move_joints=move_joints)
    monkeypatch.setattr(bridge, "_capture_view_anchor", lambda: None)
    monkeypatch.setattr(bridge, "_select_view", lambda *_: (q_start.copy(), q_view.copy(), {
        "azimuth_deg": 45., "tilt_deg": 30., "position": [0., 0., .35],
        "expected_entropy_drop_bits": .5, "motion_duration_s": .8, "voi_bits_per_s": .5 / 1.3,
    }))
    monkeypatch.setattr(bridge, "_capture", lambda label: bridge.archive.add_frame(_make_frame(label)))

    seen_joints_in_gen = []

    def fake_generate(target_pts, env_pts, plane, T_cam, joints, **_kwargs):
        seen_joints_in_gen.append(np.array(joints, dtype=float, copy=True))
        return [GraspCandidate(f"c{len(seen_joints_in_gen)}", np.eye(4), np.eye(4), 1., "test", 1)]

    backend = SimpleNamespace(generate=fake_generate)
    probe_calls = [0]

    def fake_probe(memory, *_args, **_kwargs):
        probe_calls[0] += 1
        if probe_calls[0] == 1:
            return SimpleNamespace(rows=[], candidate=None, all_blocked=False, all_falsified=False,
                                   preflight_blocked=False, has_unknown=True, blocking_ratio={}, trajectory_failures=[])
        return SimpleNamespace(rows=[], candidate=memory[0], all_blocked=False, all_falsified=False,
                               preflight_blocked=False, has_unknown=False, blocking_ratio={}, trajectory_failures=[])

    monkeypatch.setattr(bridge, "_probe", fake_probe)
    monkeypatch.setattr(bridge, "_source_novelty", lambda *_: 0.5)

    fb, cand = bridge.acquire_and_select(1, max_side_views=1, generator=backend, nbv_mode="adaptive")

    assert fb.status == "GRASPABLE" and cand is not None and fb.used_side_views == 1
    if return_to_start:
        assert len(moves) == 2
        np.testing.assert_allclose(moves[0], q_view)
        np.testing.assert_allclose(moves[1], q_start)
        np.testing.assert_allclose(seen_joints_in_gen[-1], q_start)
    else:
        assert len(moves) == 1
        np.testing.assert_allclose(moves[0], q_view)
        np.testing.assert_allclose(seen_joints_in_gen[-1], q_view)


def test_probe_early_stop_on_max_admitted_and_max_preflights(monkeypatch):
    def make_bridge(max_admitted, max_preflights, preflight_fn):
        bridge = ActivePerceptionBridge.__new__(ActivePerceptionBridge)
        bridge.env = SimpleNamespace(table_plane_base=PLANE, model=SimpleNamespace(body=lambda _: SimpleNamespace(name="target")))
        bridge.arm = SimpleNamespace(get_joint_angles=lambda: np.zeros(7))
        bridge.executor = SimpleNamespace(execute_pick=preflight_fn)
        bridge.config = FrameworkConfig(max_admitted_candidates=max_admitted, max_trajectory_preflights=max_preflights)
        bridge.target_instance_id = 1
        bridge.last_trace = {"probe_rounds": []}
        bridge.debug_log = None
        return bridge

    candidates = [GraspCandidate(f"c{i}", np.eye(4), np.eye(4), 1. - i * .01, "test", 1) for i in range(10)]
    probe_stub = SimpleNamespace(
        evaluate=lambda c: SimpleNamespace(candidate=c, outcome="supported", report=dict),
        blocking_ratio=lambda _: {"7": .6, "8": .4},
    )
    monkeypatch.setattr(active_bridge, "GraspProbe", lambda *_a, **_kw: probe_stub)
    monkeypatch.setattr(active_bridge, "collision_blockers", lambda *_: [9])

    # Case 1: max_admitted_candidates=1 stops immediately after first passing preflight
    calls_1 = []
    bridge1 = make_bridge(1, 6, lambda _b, c, **_kw: (calls_1.append(c.candidate_id), SimpleNamespace(preflight_passed=True, failure_reason=None))[1])
    monkeypatch.setattr(bridge1, "_endpoint_ik", lambda *_: np.zeros(7))
    res1 = bridge1._probe(candidates, None, {"probe": 0.}, instance_id=1, clear_slot_index=0)
    assert calls_1 == ["c0"]
    assert [c.candidate_id for c in bridge1.last_admitted_candidates] == ["c0"]
    assert res1.candidate.candidate_id == "c0"

    # Case 2: max_trajectory_preflights=6 stops after 6 heavy preflights; IK failures don't consume preflight budget
    calls_2 = []
    bridge2 = make_bridge(1, 6, lambda _b, c, **_kw: (calls_2.append(c.candidate_id), SimpleNamespace(preflight_passed=False, failure_reason="collision:nero/obs"))[1])
    ik_calls = [0]

    def ik_skip_first(*_):
        ik_calls[0] += 1
        return None if ik_calls[0] == 1 else np.zeros(7)

    monkeypatch.setattr(bridge2, "_endpoint_ik", ik_skip_first)
    res2 = bridge2._probe(candidates, None, {"probe": 0.}, instance_id=1, clear_slot_index=0)
    assert len(calls_2) == 6
    assert calls_2 == ["c1", "c2", "c3", "c4", "c5", "c6"]
    assert res2.endpoint_ik_checked == 7
    assert len(res2.trajectory_failures) == 6
    assert list(res2.blocking_ratio.items()) == [("7", .6), ("8", .4), ("9", 0.)]


def test_observation_archive_ignores_cleared_body_ids_and_clears_on_reset():
    frame = _make_frame("initial")
    original_depth_copy = frame.depth_m.copy()
    archive = ObservationArchive([frame], instance_body_ids=[1, 2], environment_body_ids=[1, 2, 3])

    obs_before = archive.build_instance_observation_from_archive(1)
    assert np.any(obs_before.views[0].non_target_instance_ids == 2)
    assert np.all(np.isfinite(obs_before.views[0].depth[10:15, 10:15]))
    env_count_before = len(obs_before.environment_points_base)

    archive.ignore_body_ids([2])
    assert archive.ignored_body_ids == frozenset({2})

    obs_after = archive.build_instance_observation_from_archive(1)
    assert not np.any(obs_after.views[0].non_target_instance_ids == 2)
    assert np.all(obs_after.views[0].non_target_instance_ids[10:15, 10:15] == -1)
    assert np.all(np.isnan(obs_after.views[0].depth[10:15, 10:15]))
    assert len(obs_after.environment_points_base) < env_count_before
    # Frozen original frame depth must remain untouched.
    np.testing.assert_array_equal(frame.depth_m, original_depth_copy)

    archive.clear()
    assert archive.ignored_body_ids == frozenset()
    assert archive.frames == ()


@pytest.mark.parametrize(
    ("target_offset_col", "target_visible", "expect_reused"),
    [
        (0, True, True),     # 0 mm shift -> reuse archive + ignore obs_id
        (5, True, False),    # > 15 mm shift (5 px * 0.30 / 60 = 25 mm) -> clear archive
        (0, False, False),   # target invisible -> clear archive
    ],
)
def test_state_machine_post_clear_verification_reuse_vs_reset(monkeypatch, target_offset_col, target_visible, expect_reused):
    target = SimpleNamespace(id=1, name="target")
    obstacle = SimpleNamespace(id=2, name="obstacle")
    table = SimpleNamespace(id=3, name="table")
    bodies = {"target": target, "obstacle": obstacle, obstacle.id: obstacle, "table": table}
    env = SimpleNamespace(model=SimpleNamespace(body=bodies.__getitem__), object_names=["target", "obstacle"])
    monkeypatch.setattr(state_machine, "UnifiedExecutor", Mock())
    monkeypatch.setattr(state_machine, "ActivePerceptionBridge", Mock())

    arbiter = Mock()
    arbiter.decide.side_effect = [
        VLMDecision("CLEAR_OBSTACLE", [obstacle.id], "clear blocker", 0.0, "rule"),
        VLMDecision("ABORT", [], "stop after verify", 0.0, "rule"),
    ]
    controller = ThreeLayerController(env, FrameworkConfig(fast_gate=False, vlm_mode="rule"), arbiter=arbiter)
    controller.bridge.acquire_and_select.return_value = (
        PerceptionGraspFeedback(obstacle.id, "GRASPABLE", True),
        object(),
    )
    monkeypatch.setattr(
        controller,
        "_execute_candidates",
        lambda *_a, **_kw: (ExecutionResult("obstacle", "clear_obstacle", "c0", success=True, preflight_passed=True, execution_started=True), []),
    )

    frames_to_capture = [
        _make_frame("center_r0", target_offset_col=0, target_visible=True, obs_visible=True),
        _make_frame("verify_r0", target_offset_col=target_offset_col, target_visible=target_visible, obs_visible=False),
    ]
    idx = [0]

    def fake_capture(label, _times):
        f = frames_to_capture[idx[0]]
        idx[0] += 1
        frame = ObservationFrame(f.rgb, f.depth_m, f.K, f.T_base_camera, f.seg_body_ids, label, float(idx[0]))
        controller.archive.add_frame(frame)
        return frame

    monkeypatch.setattr(controller, "_capture_initial_frame", fake_capture)

    res = controller.run_episode()

    assert res.total_clear_rounds == 1
    verify_log = res.decision_log[0]["clear_verification"]
    assert verify_log["archive_reused"] is expect_reused
    # Feedback must be reset to None after clear verification so next step goes L1-first.
    assert arbiter.decide.call_args_list[1].kwargs["feedback"] is None
    if expect_reused:
        assert [f.view_label for f in controller.archive.frames] == ["center_r0", "verify_r0"]
        assert controller.archive.ignored_body_ids == frozenset({obstacle.id})
    else:
        assert [f.view_label for f in controller.archive.frames] == ["verify_r0"]
        assert controller.archive.ignored_body_ids == frozenset()


def test_real_executor_and_controller_preserve_archive_frames_after_clear(request):
    from pathlib import Path
    from sim_framework.layout_loader import load_layout

    env = load_layout(Path(__file__).resolve().parents[1] / "layouts/apple_clutter.yaml", scene_seed=0)
    request.addfinalizer(env.close)
    env.advance(1.2)
    obs_id = int(env.model.body("obs_tissue").id)
    arbiter = Mock()
    arbiter.decide.side_effect = [
        VLMDecision("CLEAR_OBSTACLE", [obs_id], "clear tissue", 0.0, "rule"),
        VLMDecision("ABORT", [], "stop after verify", 0.0, "rule"),
    ]
    cfg = FrameworkConfig(fast_gate=False, vlm_mode="rule", nbv_mode="adaptive", generator="heuristic")
    controller = ThreeLayerController(env, cfg, arbiter=arbiter)
    assert controller.executor.archive is None

    res = controller.run_episode("apple_clutter", scene_seed=0)

    assert res.total_clear_rounds == 1
    clear_logs = [entry["clear_verification"] for entry in res.decision_log if "clear_verification" in entry]
    assert len(clear_logs) == 1
    verify = clear_logs[0]
    assert verify["archive_reused"] is True
    assert verify["archive_frame_count"] >= 2
    assert verify["ignored_body_ids"] == [obs_id]
    assert len(controller.archive.frames) == verify["archive_frame_count"]
    assert controller.archive.frames[0].view_label == "center_r0"
    assert controller.archive.frames[-1].view_label == verify["view_label"]
    assert controller.archive.ignored_body_ids == frozenset({obs_id})


def test_fuse_contact_evidence_majority_voting_and_probe_integration(monkeypatch):
    from real_nero_grasp import perception_evidence as evidence
    from sim_framework import _grasp_probe
    from sim_pipeline.common import ASSET_TCP

    U, S, C, I = evidence.UNKNOWN, evidence.SUPPORTED, evidence.CONFLICT, evidence.INCONSISTENT
    raw = np.array([U, S, S, C, C, I, I, I, I, I, I, I], dtype=np.uint8)
    support = np.array([0, 0, 1, 0, 0, 0, 0, 1, 1, 2, 2, 2], dtype=np.int32)
    conflict = np.array([0, 0, 0, 1, 3, 1, 2, 1, 2, 1, 2, 3], dtype=np.int32)
    expected = np.array([U, S, S, C, C, S, C, S, C, S, S, C], dtype=np.uint8)

    actual = _grasp_probe._fuse_contact_evidence(raw, support, conflict)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == np.uint8
    assert not np.any(actual == I)

    # End-to-end GraspProbe.evaluate: single-view conflict does NOT veto supported contacts,
    # while majority conflict DOES trigger contact_conflict.
    frame = _make_frame("initial", obs_visible=False)
    observation = ObservationArchive([frame], instance_body_ids=[1], environment_body_ids=[1, 3]).build_instance_observation_from_archive(1)
    tcp = np.eye(4)
    tcp[:3, :3] = [[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]]
    tcp[2, 3] = .10
    asset = tcp @ np.linalg.inv(ASSET_TCP)
    candidate = GraspCandidate("c_vote", asset, tcp, 1., "test", 1)
    monkeypatch.setattr(_grasp_probe, "gripper_vertices", lambda _: np.zeros((1, 3)))
    monkeypatch.setattr(_grasp_probe, "swept_table_clearance", lambda *_: .05)
    monkeypatch.setattr(_grasp_probe.evidence, "classify_space", lambda pts, *_, **__: np.full(len(pts), evidence.SPACE_FREE, dtype=np.uint8))

    probe = _grasp_probe.GraspProbe(observation, PLANE, FrameworkConfig())

    # 1) 2 supporting views vs 1 conflicting view -> SUPPORTED
    monkeypatch.setattr(
        _grasp_probe.evidence,
        "classify_prediction",
        lambda pts, *_, **__: (
            np.full(len(pts), I, dtype=np.uint8),
            np.full(len(pts), 2, dtype=np.int32),
            np.full(len(pts), 1, dtype=np.int32),
        ),
    )
    row_supported = probe.evaluate(candidate)
    assert row_supported.outcome == "supported"
    assert row_supported.supported_fraction == (1.0, 1.0)

    # 2) 1 supporting view vs 2 conflicting views -> contact_conflict
    monkeypatch.setattr(
        _grasp_probe.evidence,
        "classify_prediction",
        lambda pts, *_, **__: (
            np.full(len(pts), I, dtype=np.uint8),
            np.full(len(pts), 1, dtype=np.int32),
            np.full(len(pts), 2, dtype=np.int32),
        ),
    )
    row_conflict = probe.evaluate(candidate)
    assert row_conflict.outcome == "contact_conflict"


def test_observation_archive_max_frames_fifo_trimming():
    assert FrameworkConfig().max_archive_frames == 4
    for bad in (0, -1, True):
        with pytest.raises(ValueError):
            FrameworkConfig(max_archive_frames=bad)
        with pytest.raises(ValueError):
            ObservationArchive(max_frames=bad)

    archive = ObservationArchive(max_frames=4)
    for i in range(6):
        archive.add_frame(_make_frame(f"f{i}"))
    assert [f.view_label for f in archive.frames] == ["f2", "f3", "f4", "f5"]

    # Unlimited default keeps all frames.
    unlimited = ObservationArchive()
    for i in range(6):
        unlimited.add_frame(_make_frame(f"u{i}"))
    assert len(unlimited.frames) == 6


def test_view_pool_disk_json_cache_roundtrip_and_corruption_recovery(tmp_path, monkeypatch):
    import json

    q_obs = np.zeros(7)
    T_cam = np.diag([1., -1., -1., 1.])
    T_cam[:3, 3] = [0., 0., .40]
    T_link7 = np.eye(4)
    flange_pose = np.zeros(6)

    def make_mock_bridge(ik_solve, *, cache_dir=None):
        bridge = ActivePerceptionBridge.__new__(ActivePerceptionBridge)
        bridge.env = SimpleNamespace(
            table_plane_base=PLANE,
            T_world_base=np.eye(4),
            lower=np.full(7, -3.),
            upper=np.full(7, 3.),
            q_indices=np.arange(7),
            T_base_camera_optical=lambda q=None: T_cam.copy(),
            T_base_link7=lambda q=None: T_link7.copy(),
            model=SimpleNamespace(nmocap=0),
            data=SimpleNamespace(qpos=np.zeros(7)),
        )
        bridge.arm = SimpleNamespace(get_joint_angles=lambda: q_obs.copy(), get_flange_pose=lambda: flange_pose.copy())
        bridge.ik = SimpleNamespace(solve=ik_solve)
        bridge._view_anchor = (q_obs.copy(), T_cam.copy(), T_link7.copy(), flange_pose.copy())
        bridge._view_pool_key = None
        bridge._view_pool = ()
        if cache_dir is not None:
            bridge._view_pool_cache_dir = cache_dir
        monkeypatch.setattr(bridge, "_view_endpoint_safe", lambda *_, **__: True)
        return bridge

    # Mock env without explicit cache_dir must NOT write into repo default cache dir.
    unconfigured = make_mock_bridge(lambda *_, **__: np.zeros(7))
    assert unconfigured._resolve_view_pool_cache_dir() is None

    monkeypatch.setattr(active_bridge, "_active_spherical_azimuths", lambda _: np.deg2rad([0., 90.]))
    monkeypatch.setattr(active_bridge, "_VIEW_POOL_TILTS_DEG", (30.,))
    monkeypatch.setattr(
        active_bridge,
        "_look_at_camera_pose_flange_roll_candidates",
        lambda *_a, **_kw: [{"flange_pose": np.zeros(6), "T_base_camera": T_cam.copy()}],
    )

    ik_calls = [0]

    def build_ik(*_a, **_kw):
        ik_calls[0] += 1
        q = np.zeros(7)
        q[-1] = 0.1 * ik_calls[0]
        return q

    active_bridge._VIEW_POOL_CACHE.clear()
    bridge1 = make_mock_bridge(build_ik, cache_dir=tmp_path)
    pool1 = bridge1._get_view_pool()
    assert len(pool1) == 2 and ik_calls[0] == 2
    cache_files = list(tmp_path.glob("pool_*.json"))
    assert len(cache_files) == 1

    # Clear memory cache -> must load from disk JSON with 0 IK calls and identical geometry.
    active_bridge._VIEW_POOL_CACHE.clear()
    bridge2 = make_mock_bridge(Mock(side_effect=AssertionError("disk cache hit must not invoke IK")), cache_dir=tmp_path)
    pool2 = bridge2._get_view_pool()
    assert len(pool2) == len(pool1)
    for c1, c2 in zip(pool1, pool2):
        np.testing.assert_allclose(c2.joints_rad, c1.joints_rad)
        np.testing.assert_allclose(c2.T_base_cam, c1.T_base_cam)
        np.testing.assert_allclose(c2.position, c1.position)
        assert c2.azimuth_deg == pytest.approx(c1.azimuth_deg)
        assert c2.tilt_deg == pytest.approx(c1.tilt_deg)

    # Corrupted JSON -> safely ignored and rebuilt.
    cache_files[0].write_text("{corrupt json", encoding="utf-8")
    active_bridge._VIEW_POOL_CACHE.clear()
    ik_calls[0] = 0
    bridge3 = make_mock_bridge(build_ik, cache_dir=tmp_path)
    pool3 = bridge3._get_view_pool()
    assert len(pool3) == 2 and ik_calls[0] == 2

    # Schema version mismatch -> safely ignored and rebuilt.
    payload = json.loads(cache_files[0].read_text(encoding="utf-8"))
    payload["schema_version"] = 999
    cache_files[0].write_text(json.dumps(payload), encoding="utf-8")
    active_bridge._VIEW_POOL_CACHE.clear()
    ik_calls[0] = 0
    bridge4 = make_mock_bridge(build_ik, cache_dir=tmp_path)
    pool4 = bridge4._get_view_pool()
    assert len(pool4) == 2 and ik_calls[0] == 2


@pytest.mark.parametrize("table", ["tilted", "horizontal"])
def test_view_pool_disk_cache_prewarms_real_tables(request, table):
    from sim_backend import SimSceneManager

    env = SimSceneManager().build("S1_Light", scene_seed=0, table=table)
    request.addfinalizer(env.close)
    env.advance(0.2)
    bridge = ActivePerceptionBridge(env)
    bridge._capture_view_anchor()
    pool = bridge._get_view_pool()
    assert len(pool) > 0
    cache_dir = bridge._resolve_view_pool_cache_dir()
    assert cache_dir == active_bridge._DEFAULT_VIEW_POOL_CACHE_DIR
    key_hash = active_bridge._pool_cache_hash(bridge._pool_cache_key())
    assert (cache_dir / f"pool_{key_hash[:16]}.json").is_file()


def _summary(instance_id, name, *, center, z_max, valid_points=120, expanded_iou=0.0):
    from sim_framework.contracts import InstanceSummary

    return InstanceSummary(
        instance_id=instance_id,
        body_name=name,
        label=name,
        z_max_base=z_max,
        z_min_base=0.0,
        center_base=list(center),
        depth_delta_m=0.0,
        expanded_iou=expanded_iou,
        valid_points=valid_points,
        bbox_xyxy=[0, 0, 10, 10],
    )


def test_fast_gate_l1_first_allows_side_obstacles_and_post_clear_but_blocks_top_stack_and_lost():
    from sim_framework.vlm_arbiter import FastGate

    gate = FastGate()
    target = _summary(1, "target", center=[0.40, 0.00, 0.02], z_max=0.04, valid_points=100)
    side_obs = _summary(2, "obs_side", center=[0.44, 0.07, 0.03], z_max=0.06, expanded_iou=0.25)
    top_obs = _summary(3, "obs_top", center=[0.41, 0.01, 0.07], z_max=0.09, expanded_iou=0.6)

    # 1) Nearby side obstacle (not top-stacked) + non-empty cleared_ids -> still passes L1-first!
    dec = gate.evaluate([target, side_obs], 1, cleared_ids={9}, failed_ids=set(), feedback=None)
    assert dec is not None and dec.action == "ATTEMPT_GRASP" and dec.source == "fast_gate"

    # 2) Top-stacked obstacle -> returns None (hand off to L3).
    assert gate.evaluate([target, top_obs], 1, cleared_ids=set(), failed_ids=set(), feedback=None) is None

    # 3) Top-stacked obstacle already in cleared_ids -> passes L1-first.
    dec2 = gate.evaluate([target, top_obs], 1, cleared_ids={3}, failed_ids=set(), feedback=None)
    assert dec2 is not None and dec2.action == "ATTEMPT_GRASP"

    # 4) Target missing or low valid_points -> returns None.
    assert gate.evaluate([side_obs], 1, cleared_ids=set(), failed_ids=set(), feedback=None) is None
    weak_target = _summary(1, "target", center=[0.40, 0.00, 0.02], z_max=0.04, valid_points=20)
    assert gate.evaluate([weak_target], 1, cleared_ids=set(), failed_ids=set(), feedback=None) is None

    # 5) Feedback present -> returns None.
    fb = PerceptionGraspFeedback(1, "UNGRASPABLE", True, failure_reason="OBSTACLE_BLOCKED", blocking_instance_ids=[2])
    assert gate.evaluate([target, side_obs], 1, cleared_ids=set(), failed_ids=set(), feedback=fb) is None


def test_rule_arbiter_avoids_blind_clear_and_restricts_queue_to_blocking_chain():
    from sim_framework.vlm_arbiter import VLMArbiter

    arbiter = VLMArbiter(FrameworkConfig(fast_gate=False, vlm_mode="rule"))
    target = _summary(1, "target", center=[0.40, 0.00, 0.02], z_max=0.04)
    blocker = _summary(2, "obs_blocker", center=[0.48, 0.02, 0.03], z_max=0.06, expanded_iou=0.2)
    above_blocker = _summary(3, "obs_above_blocker", center=[0.48, 0.03, 0.08], z_max=0.11, expanded_iou=0.1)
    far_unrelated = _summary(4, "obs_far", center=[0.20, 0.25, 0.05], z_max=0.12, expanded_iou=0.0)
    summaries = [target, blocker, above_blocker, far_unrelated]

    # 1) Pure non-obstacle failures with no blockers -> ABORT (no blind clear!).
    for reason in ("IK_UNREACHABLE", "TABLE_CLEARANCE", "PREFLIGHT_FAILED"):
        fb = PerceptionGraspFeedback(1, "UNGRASPABLE", True, failure_reason=reason, blocking_instance_ids=[])
        dec = arbiter._rule_decide(summaries, 1, cleared_ids=set(), failed_ids=set(), feedback=fb)
        assert dec.action == "ABORT"
        assert dec.candidate_queue == []
        assert "avoid blind clear" in dec.reason

    # 2) Explicit blocker -> queue contains ONLY blocking chain (above_blocker -> blocker), excluding far_unrelated!
    fb_blk = PerceptionGraspFeedback(
        1, "UNGRASPABLE", True, failure_reason="OBSTACLE_BLOCKED",
        blocking_instance_ids=[2], blocking_ratio={"2": 1.0},
    )
    dec_blk = arbiter._rule_decide(summaries, 1, cleared_ids=set(), failed_ids=set(), feedback=fb_blk)
    assert dec_blk.action == "CLEAR_OBSTACLE"
    assert dec_blk.candidate_queue == [3, 2]
    assert 4 not in dec_blk.candidate_queue


def test_state_machine_target_slip_allows_single_retry_without_blind_clear(monkeypatch):
    target = SimpleNamespace(id=1, name="target")
    obstacle = SimpleNamespace(id=2, name="obstacle")
    table = SimpleNamespace(id=3, name="table")
    bodies = {"target": target, "obstacle": obstacle, obstacle.id: obstacle, "table": table}
    env = SimpleNamespace(model=SimpleNamespace(body=bodies.__getitem__), object_names=["target", "obstacle"])
    monkeypatch.setattr(state_machine, "UnifiedExecutor", Mock())
    monkeypatch.setattr(state_machine, "ActivePerceptionBridge", Mock())

    arbiter = Mock()
    arbiter.decide.side_effect = [
        VLMDecision("ATTEMPT_GRASP", [], "first try", 0.0, "fast_gate"),
        VLMDecision("ATTEMPT_GRASP", [], "retry after slip", 0.0, "fast_gate"),
        VLMDecision("ABORT", [], "stop after second slip", 0.0, "rule"),
    ]
    controller = ThreeLayerController(env, FrameworkConfig(fast_gate=True, vlm_mode="rule"), arbiter=arbiter)
    controller.bridge.last_blocking_ratio = {}
    controller.bridge.acquire_and_select.return_value = (
        PerceptionGraspFeedback(target.id, "GRASPABLE", True),
        object(),
    )
    monkeypatch.setattr(
        controller,
        "_execute_candidates",
        lambda *_a, **_kw: (
            ExecutionResult("target", "target", "c0", success=False, preflight_passed=True,
                            execution_started=True, physical_grasp_success=False,
                            failure_stage="lift", failure_reason="lost_payload_during_lift"),
            [],
        ),
    )

    captures = []

    def fake_capture(label, _times):
        frame = _make_frame(label, target_visible=True, obs_visible=True)
        controller.archive.add_frame(frame)
        captures.append(label)
        return frame

    monkeypatch.setattr(controller, "_capture_initial_frame", fake_capture)

    res = controller.run_episode()

    assert res.status == "ABORTED"
    assert res.total_clear_rounds == 0
    assert len(captures) == 3
    # After 1st slip: feedback was reset to None for retry.
    assert arbiter.decide.call_args_list[1].kwargs["feedback"] is None
    assert res.decision_log[0].get("target_slip_retry") == 1
    # After 2nd slip: retry exhausted -> EXECUTION_FAILED feedback reported to L3.
    fb_after_second = arbiter.decide.call_args_list[2].kwargs["feedback"]
    assert fb_after_second is not None and fb_after_second.failure_reason == "EXECUTION_FAILED"


def test_sim_nbv_scoring_uses_probabilistic_nbv_m3_r1_soft_and_records_trace(request):
    from sim_backend import SimSceneManager
    from sim_framework.generators import HeuristicAntipodalGenerator

    env = SimSceneManager().build("S2_Moderate_Blind", scene_seed=0, table="tilted")
    request.addfinalizer(env.close)
    env.advance(1.2)
    cfg = FrameworkConfig(nbv_mode="adaptive", generator="heuristic", max_side_views_target=1)
    archive = ObservationArchive.for_scene(env)
    bridge = ActivePerceptionBridge(env, archive, config=cfg)
    target_id = env.model.body("target").id
    fb, cand = bridge.acquire_and_select(target_id, generator=HeuristicAntipodalGenerator())

    assert fb.status == "GRASPABLE" and cand is not None
    assert fb.used_side_views == 1
    assert len(bridge.last_trace["views"]) == 1
    vtrace = bridge.last_trace["views"][0]
    assert vtrace["scoring_backend"] == "probabilistic_nbv_r1_soft"
    assert vtrace["nbv_distance_model"] == "M3"
    assert vtrace["nbv_visibility_model"] == "R1_soft"
    assert vtrace["geometry_gain"] >= 0.0
    assert vtrace["grasp_gain"] >= 0.0
    assert vtrace["total_gain"] == pytest.approx(vtrace["geometry_gain"] + vtrace["grasp_gain"])
    assert vtrace["expected_entropy_drop_bits"] == pytest.approx(vtrace["total_gain"])
    assert vtrace["lazy_ik_calls"] == 0
    cold_s = fb.time_breakdown_s["nbv_select"]
    # Measure warm call latency (excluding one-time torch/CUDA import).
    obs = archive.build_instance_observation_from_archive(target_id)
    from time import perf_counter
    t0 = perf_counter()
    bridge._select_view(obs, SimpleNamespace(rows=[]), "adaptive")
    warm_s = perf_counter() - t0
    print(f"nbv_select cold={cold_s:.3f}s warm={warm_s:.3f}s device={active_bridge._nbv_scoring_device()}")
    assert cold_s < 3.5
    assert warm_s < 1.5





