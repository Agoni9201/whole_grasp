import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from real_nero_grasp import active_view, cli
from real_nero_grasp.paths import PROJECT_ROOT
from real_nero_grasp.probabilistic_nbv import load_candidate_pool
from real_nero_grasp.probabilistic_nbv import selector
from real_nero_grasp.probabilistic_nbv.view_optimizer import (
    SafetyCheck,
    ValidatedTrajectory,
    ViewSafetyChecks,
)
from real_nero_grasp.types import ActiveViewResult, MotionPreflightRejected
from test_probabilistic_nbv_session import INTRINSICS, _initial_pose, _render


CALIBRATION = PROJECT_ROOT / "config/2026-11-26_11-11-14_calibration.json"


def test_cli_strategy_and_yaml_overrides(monkeypatch):
    base = ["grasp", "--calib-json", str(CALIBRATION), "--phase", "grasp", "--active-view"]
    monkeypatch.setattr(sys, "argv", base)
    legacy = cli.parse_args()
    assert legacy.active_view_strategy == "legacy"
    assert Path(legacy.probabilistic_nbv_config) == selector.DEFAULT_CONFIG
    _, defaults, optimizer = selector._options(legacy)
    assert (defaults.distance_model, defaults.visibility_model, defaults.grasp_lambda, optimizer.eta) == (
        "M3", "R1_soft", 1.0, 0.90)
    assert defaults.device == "hybrid"
    assert defaults.sampling == "tiered" and defaults.tier_steps_px == (5, 8, 16)
    monkeypatch.setattr(sys, "argv", base + [
        "--active-view-strategy", "probabilistic_nbv", "--probabilistic-nbv-config",
        str(selector.DEFAULT_CONFIG), "--probabilistic-nbv-distance-model", "M2",
        "--probabilistic-nbv-visibility-model", "R1", "--probabilistic-nbv-grasp-lambda", "0",
        "--probabilistic-nbv-eta", ".95",
    ])
    args = cli.parse_args()
    assert args.active_view_strategy == "probabilistic_nbv"
    _, changed, optimizer = selector._options(args)
    assert (changed.distance_model, changed.visibility_model, changed.grasp_lambda, optimizer.eta) == (
        "M2", "R1", 0.0, 0.95)
    assert changed.resolution_wh == (160, 90)
    monkeypatch.setattr(sys, "argv", base + ["--active-view-strategy", "sim_evidence_nbv"])
    assert cli.parse_args().active_view_strategy == "sim_evidence_nbv"


@pytest.mark.parametrize("args", [SimpleNamespace(), SimpleNamespace(active_view_strategy="legacy")])
def test_legacy_route_leaves_observer_and_callback_untouched(monkeypatch, args):
    captured, final = object(), object()

    def observer(*values, hooks, try_center_grasp):
        assert try_center_grasp and hooks == "existing hooks"
        assert (yield captured) is True
        return final

    monkeypatch.setattr(active_view, "_observe_active_view", observer)
    monkeypatch.setattr(selector, "run_probabilistic_nbv_active_view", Mock(side_effect=AssertionError))
    center = Mock(return_value=True)
    assert active_view.run_optional_active_view(
        None, args, None, None, None, None, None, hooks="existing hooks", center_grasp=center) is final
    center.assert_called_once_with(captured)


def test_initial_voxel_depth_excludes_filled_pixels(tmp_path):
    import cv2

    xyz = np.ones((3, 5, 3), dtype=np.float32) * 0.5
    fill = np.zeros((3, 5), dtype=np.uint8)
    fill[1, 2] = 255
    assert cv2.imwrite(str(tmp_path / "target_depth_small_hole_fill.png"), fill)
    args = SimpleNamespace(_last_capture_out_dir=tmp_path, _last_capture_xyz_img=xyz,
                           _last_target_mask=np.ones((3, 5), dtype=bool),
                           _last_capture_intr=INTRINSICS)
    view = selector._read_view("initial", None, None, None, np.eye(4), np.zeros(7),
                               tmp_path, {"label": "target"}, args)
    assert view.depth[1, 2] == 0.0 and view.depth[0, 0] == 0.5
    assert xyz[1, 2, 2] == 0.5


@pytest.fixture(scope="module")
def full_pool():
    return load_candidate_pool(selector.DEFAULT_CONFIG)


def _cloud(points):
    points = np.asarray(points)
    return SimpleNamespace(points=points, select_by_index=lambda indices: _cloud(points[indices]))


def _transform(cloud, pose):
    points = cloud.points @ pose[:3, :3].T + pose[:3, 3]
    return _cloud(points)


def _merge(clouds, voxel, **options):
    return _cloud(np.concatenate([cloud.points for cloud in clouds]))


def _render_capture(pool, pose):
    depth, base_target, mask, obstacles = _render(pool, pose)
    y, x = np.indices(depth.shape)
    depth = np.where(np.isfinite(depth), depth, 0)
    xyz = np.stack(((x - INTRINSICS["cx"]) * depth / INTRINSICS["fx"],
                    (y - INTRINSICS["cy"]) * depth / INTRINSICS["fy"], depth), axis=-1)
    return xyz, mask, _transform(_cloud(base_target), np.linalg.inv(pose)), _cloud(xyz[depth > 0]), _cloud(xyz[obstacles])


def _setup(tmp_path, monkeypatch, full_pool, failure=None, grasp_lambda=0.0):
    candidates = tuple(c for c in full_pool.candidates if c.source_tilt_deg == 30
                       and c.source_azimuth_deg in {45, 135, 225, 315})
    assert len(candidates) >= 2
    pool = replace(full_pool, candidates=candidates)
    monkeypatch.setattr(selector, "load_candidate_pool", lambda config, *, for_selection: pool)
    pose = _initial_pose(pool)
    xyz, mask, target, scene, obstacles = _render_capture(pool, pose)
    correction = np.eye(4)
    correction[:3, 3] = [0.006, -0.004, 0.001]
    arm = SimpleNamespace(pose=pose, q=np.zeros(7))
    arm.get_joint_angles = lambda: arm.q.copy()
    inst = {"label": "banana"}
    starts, captures, registration, environments, scored, planned = [], [], [], [], [], []
    args = SimpleNamespace(
        active_view=True, active_view_strategy="probabilistic_nbv", execute=True, yes=False,
        motion_mode="ik_joint", trajectory_executor="mit", calib_json=str(CALIBRATION),
        handeye_convention="flange_camera_xyzw", table_plane=pool.table_plane,
        active_fusion_voxel=0.002, scene_voxel_size=0.003, outlier_neighbors=12, outlier_std_ratio=2.0,
        fusion_target_outlier_filter=False, fusion_scene_outlier_filter=False,
        probabilistic_nbv_grasp_lambda=grasp_lambda, _last_capture_out_dir=tmp_path,
        _last_capture_xyz_img=xyz, _last_target_mask=mask, _last_obstacle_cloud=obstacles,
        _last_capture_intr=INTRINSICS,
    )
    real_session_class = selector.ActiveObservationSession

    class Session(real_session_class):
        def score_remaining_candidates(self):
            scored.append((self.voxel_map.version, len(self._fused_points), self.executed_candidate_ids.copy(),
                           self._pose.copy()))
            return super().score_remaining_candidates()

    monkeypatch.setattr(selector, "ActiveObservationSession", Session)

    def safety_checks(args, *, current_joints_rad, scene_points_base, target_points_base, scene_capture_joints,
                      endpoint_self_collision_free_fn, trajectory_self_collision_free_fn,
                      observation_prism=None):
        assert len(scene_points_base) and len(target_points_base)
        np.testing.assert_array_equal(current_joints_rad, arm.q)

        def plan(candidate, start, goal):
            np.testing.assert_array_equal(start, current_joints_rad)
            planned.append((candidate.candidate_id, start.copy(), scene_capture_joints.copy()))
            if failure == "planning":
                return None
            route = SimpleNamespace(before_close=(candidate,), start_joints=start.copy())
            assert trajectory_self_collision_free_fn(candidate, route, "linear")
            return ValidatedTrajectory(route, 1.5)

        return ViewSafetyChecks(lambda candidate, initial: candidate.joints_rad,
                                lambda candidate, goal: (
                                    endpoint_self_collision_free_fn(candidate, goal)
                                    if endpoint_self_collision_free_fn is not None
                                    else SafetyCheck(False, "terminal self-collision verifier unavailable")
                                ), plan)

    monkeypatch.setattr(selector, "make_repository_view_checks", safety_checks)

    def execute(arm, stages, start, plan, args):
        np.testing.assert_array_equal(start, arm.q)
        assert len(stages) == 1
        starts.append((start.copy(), stages[0]))
        arm.q, arm.pose = stages[0].joints_rad.copy(), stages[0].T_base_cam.copy()

    def capture(capture_args, original, camera, center, name, **_):
        assert original is inst
        assert center.shape == (3,)
        assert name.startswith("active_nbv_") and capture_args is not args
        captures.append(name)
        if failure == "capture":
            raise RuntimeError("mock camera acquisition failure")
        xyz, mask, target, scene, obstacles = _render_capture(pool, camera)
        capture_args._active_nbv_rgbd = {"depth": xyz[:, :, 2], "target_mask": mask, "intrinsics": INTRINSICS}
        return None, target, scene, obstacles, tmp_path / name, {
            "label": inst.get("class_label", inst["label"]),
        }, INTRINSICS

    def register(names, targets, scenes, reference, directory, args, *, background_transforms):
        registration.append(tuple(names))
        for name in names[1:]:
            background_transforms[name] = correction.copy()
        targets = [targets[0], *[_transform(target, correction) for target in targets[1:]]]
        scenes = [scenes[0], *[_transform(scene, correction) for scene in scenes[1:]]]
        return targets, scenes, [True] + [failure != "registration"] * (len(names) - 1)

    def dynamic_environment(names, clouds, args, **kwargs):
        environments.append(tuple(names))
        return SimpleNamespace(hard_environment_base=np.concatenate([c.points for c in clouds]))

    grasp_ready = Mock(return_value=failure is None)
    potential = Mock(return_value=[])
    forbidden_center = Mock(side_effect=AssertionError("center/return motion must not run"))
    hooks = SimpleNamespace(
        handeye_transform=lambda *a: pool.T_flange_cam, transform_cloud=_transform,
        points_from_cloud=lambda cloud: cloud.points,
        active_motion_capture_base=lambda cloud, pose, *a: _transform(cloud, pose), merge_clouds=_merge,
        make_cloud_from_points_colors=lambda points, colors=None: _cloud(points),
        register_active_fusion_views=register, diagnose_active_fusion=lambda names, *a: [True] * len(names),
        active_side_capture_overlap_ok=Mock(return_value=failure != "overlap"),
        fuse_dynamic_environment_clouds=dynamic_environment,
        crop_scene_cloud_near_target=lambda cloud, *a, **kw: cloud,
        confirm_motion=Mock(return_value=True), execute_prevalidated_stages=execute,
        T_base_camera_from_flange=lambda arm, args: arm.pose.copy(),
        capture_active_projected_target_cloud=capture, preview_fused_cloud=Mock(),
        nbv_grasp_ready=grasp_ready, nbv_infer_grasp_potential=potential,
        nbv_endpoint_self_collision_free=Mock(return_value=(
            SafetyCheck(False, "self-collision clearance -20.00 mm (base_link / gripper_finger_-1)")
            if failure == "self_collision" else True)),
        nbv_trajectory_self_collision_free=Mock(return_value=True),
        move_tcp_pose=forbidden_center, move_flange_pose=forbidden_center,
        target_center_overhead_flange_pose_candidates=forbidden_center,
    )
    return SimpleNamespace(
        arm=arm, args=args, hooks=hooks, target=target, scene=scene, pose=pose, inst=inst, root=tmp_path,
        starts=starts, captures=captures, registration=registration, environments=environments, scored=scored,
        planned=planned,
        correction=correction, forbidden_center=forbidden_center, potential=potential,
    )


def _run(case, *, route=False):
    observer = active_view.run_optional_active_view if route else selector.run_probabilistic_nbv_active_view
    return observer(case.arm, case.args, case.target, case.scene, case.pose, case.inst,
                    case.root, hooks=case.hooks, center_grasp=case.forbidden_center)


def _audit(case):
    path, = case.root.glob("probabilistic_nbv_*/audit.json")
    return json.loads(path.read_text())


def test_direct_three_view_mock_reuses_fusion_and_updates_next_score(tmp_path, monkeypatch, full_pool):
    case = _setup(tmp_path, monkeypatch, full_pool, grasp_lambda=1.0)
    load_pool = selector.load_candidate_pool
    monkeypatch.setattr(selector, "load_candidate_pool", lambda config, *, for_selection: replace(
        load_pool(config, for_selection=for_selection), map_size_xyz_m=[.40, .80, .25]))
    case.args.grasp_table_reference_z = 0.0
    case.args.grasp_required_view_count = 3
    case.args.preview_active_clouds = True
    result = _run(case, route=True)
    assert isinstance(result, ActiveViewResult)
    assert (result.reason, result.used_multiview, result.kept_view_count, result.restore_ok, result.motion_sent) == (
        "fused", True, 3, True, True)
    assert result.motion_environment_map is not None
    assert result.motion_environment_cloud is not None
    np.testing.assert_array_equal(result.T_base_camera, case.pose)
    case.forbidden_center.assert_not_called()
    assert case.hooks.confirm_motion.call_count == 2
    start1, first = case.starts[0]
    start2, second = case.starts[1]
    np.testing.assert_array_equal(start1, np.zeros(7))
    np.testing.assert_array_equal(start2, first.joints_rad)
    assert first.candidate_id != second.candidate_id
    assert case.registration == case.environments == [
        ("initial", case.captures[0].removeprefix("active_")),
        ("initial", *(name.removeprefix("active_") for name in case.captures)),
    ]
    assert case.hooks.active_side_capture_overlap_ok.call_count == 2
    assert [version for version, *_ in case.scored] == [1, 2]
    assert case.scored[1][1] > case.scored[0][1]
    assert case.scored[1][2] == {first.candidate_id}
    np.testing.assert_allclose(case.scored[1][3], case.correction @ first.T_base_cam, atol=1e-9)
    audit = _audit(case)
    assert audit["map_version"] == 3 and audit["decision"] == "proceed_to_grasp"
    assert audit["stop_reason"] == "observation_budget_exhausted"
    assert audit["workspace_preview"] == "deferred_to_physical_table_reference"
    assert case.args._nbv_workspace_preview[0] == tmp_path.resolve()
    case.hooks.preview_fused_cloud.assert_not_called()
    assert audit["rounds"][-1]["grasp_preflight"] == "delegated_to_workflow"
    assert audit["rounds"][-1]["safe_grasp_ready"] is None
    case.hooks.nbv_grasp_ready.assert_not_called()
    assert [obs["map_version"] for obs in audit["observations"]] == [1, 2, 3]
    assert all(obs["target_region_source"] == "obb_fallback" for obs in audit["observations"])
    assert [row["genx_calls"] for row in audit["rounds"]] == [1, 1, 0]
    assert [c.args[0] for c in case.potential.call_args_list] == [1, 2]
    archives = [json.loads(path.read_text()) for path in tmp_path.glob("multiview_raw/*/metadata.json")]
    assert {meta["view_label"] for meta in archives} == {"initial", f"nbv_{first.candidate_id}",
                                                         f"nbv_{second.candidate_id}"}
    assert all(meta["status"]["fusion_used"] for meta in archives)
    for row, candidate in zip(audit["rounds"], (first, second)):
        assert row["selected_candidate_id"] == candidate.candidate_id
        assert row["selection_reason"] in ("shortest_planned_motion_time", "smallest_joint_displacement_proxy")
        assert row["confirmation_start_check"]["status"] == "unchanged"
        assert row["motion_time_s"] == 1.5 and row["proxy_cost"] is not None
        assert {"geometry_gain", "grasp_gain", "total_gain"} <= row["score"].keys()
        assert {"target_visibility", "view_novelty", "normalized_geometry_gain", "normalized_grasp_gain"} <= row["score"].keys()
        assert row["score"] in row["ranked_scores"]
        assert row["scoring_device_mode"] == "hybrid"
        assert row["scoring_devices"]["target_visibility"] == "cpu"
        assert row["effective_grasp_weight"] == pytest.approx(.5 * row["grasp_support_rho"])
        np.testing.assert_allclose(row["scene_correction"], case.correction)
    print("Mock closed loop:", [(r["map_version"], r.get("selected_candidate_id"), r["genx_calls"])
                                 for r in audit["rounds"]], audit["stop_reason"])


@pytest.mark.parametrize("compact", [True, False])
def test_workspace_preview_filters_isolated_points_without_resampling(tmp_path, monkeypatch, full_pool, compact):
    case = _setup(tmp_path, monkeypatch, full_pool)
    load_pool = selector.load_candidate_pool
    monkeypatch.setattr(selector, "load_candidate_pool", lambda config, *, for_selection: replace(
        load_pool(config, for_selection=for_selection), map_size_xyz_m=[.40, .80, .25]))
    case.args.preview_active_clouds = True
    case.args.motion_compact_noise_filter = compact
    case.args._planning_worker = True
    # A continuous thin edge has several old display samples per cleanup voxel.
    edge = [[x, .35, .02] for x in np.arange(-.04, .041, .002)]
    floating = [[0., .23, .205], [.004, .23, .205]]
    outside = [[0., .41, .02]]
    extra_base = full_pool.center_base_m + np.asarray(edge + floating + outside)
    extra_cam = _transform(_cloud(extra_base), np.linalg.inv(case.pose)).points
    original_scene = case.scene
    case.scene = _cloud(np.vstack([original_scene.points, extra_cam]))
    monkeypatch.setattr(active_view, "crop_table_capture", lambda target, scene, obstacles, transform, args, name: (
        target, original_scene if name == "initial" else scene, obstacles))

    result = _run(case)
    case.hooks.preview_fused_cloud.assert_called_once()
    preview_target, preview, _ = case.hooks.preview_fused_cloud.call_args.args
    assert preview_target is result.target_cloud
    matches = np.all(np.isclose(preview.points[None, :, :], extra_cam[:, None, :], atol=1e-7), axis=2).any(axis=1)
    np.testing.assert_array_equal(matches, [True] * len(edge) + [not compact] * len(floating) + [False])
    assert result.kept_view_count == 3


def test_registered_dense_preview_with_optional_builder_keeps_archived_table_extent(tmp_path):
    from real_nero_grasp.pointcloud_fusion import _make_cloud_from_points_colors, _points_from_cloud, merge_clouds, transform_cloud

    pose = np.diag([1., -1., -1., 1.])
    pose[2, 3] = .318
    correction = np.eye(4)
    correction[2, 3] = .002
    registered_pose = correction @ pose
    depth = np.full((80, 120), .32, dtype=np.float32)
    depth[39:41, 59:61] = .15
    bgr = np.broadcast_to(np.array([160, 70, 30], dtype=np.uint8), (*depth.shape, 3))
    view = SimpleNamespace(name="initial", directory=tmp_path, depth=depth, bgr=bgr, pose=pose, joints=np.zeros(7),
                           intrinsics=dict(fx=300., fy=300., cx=60., cy=40.))
    args = SimpleNamespace(scene_voxel_size=.004, min_depth=.05, max_depth=1.5,
                           outlier_neighbors=20, outlier_std_ratio=2., motion_compact_noise_filter=True)
    pool = SimpleNamespace(table_plane=[0., 0., 1., 0.], center_base_m=np.zeros(3),
                           map_size_xyz_m=np.array([.4, .8, .25]))
    hooks = SimpleNamespace(make_cloud_from_points_colors=None, points_from_cloud=_points_from_cloud,
                            active_motion_capture_base=lambda cloud, pose, *a: transform_cloud(cloud, pose),
                            transform_cloud=transform_cloud, merge_clouds=merge_clouds, preview_fused_cloud=Mock())
    report = {"views": [{"capture_source_dir": str(tmp_path), "T_registration": correction.tolist()}]}
    source_points = [[.26, 0., .32], [.24, 0., .21]]
    archive = _make_cloud_from_points_colors(source_points, [[.1, .2, .3], [.6, .2, .1]])
    target = _make_cloud_from_points_colors([[.12, 0., .29]])

    selector._registered_workspace_preview(target, archive, registered_pose, report, views=[view],
                                           pool=pool, args=args, hooks=hooks)

    hooks.preview_fused_cloud.assert_called_once()
    preview_target, preview, _ = hooks.preview_fused_cloud.call_args.args
    assert preview_target is target
    points = np.asarray(preview.points)
    assert len(points) > 2000
    assert np.any(np.all(np.isclose(points, source_points[0]), axis=1))
    np.testing.assert_allclose(points[:, 2], .32, atol=1e-7)


def test_sim_evidence_selection_reuses_real_guard_and_accepted_view_history(tmp_path, monkeypatch, full_pool):
    from real_nero_grasp import sim_view_evidence

    case = _setup(tmp_path, monkeypatch, full_pool, grasp_lambda=1.0)
    case.args.active_view_strategy = "sim_evidence_nbv"
    rank = sim_view_evidence.rank_evidence_views
    calls = []

    def record_ranking(candidates, target, scene, history, plane, joints):
        candidates = tuple(candidates)
        calls.append((tuple(history), tuple(c.candidate_id for c in candidates), joints.copy()))
        return rank(candidates, target, scene, history, plane, joints)

    monkeypatch.setattr(sim_view_evidence, "rank_evidence_views", record_ranking)
    result = _run(case, route=True)
    assert result.used_multiview and result.kept_view_count == 3
    case.potential.assert_not_called()
    case.forbidden_center.assert_not_called()
    first = case.starts[0][1]
    assert len(calls) == 2 and [len(history) for history, _, _ in calls] == [1, 2]
    assert first.candidate_id not in calls[1][1]
    np.testing.assert_allclose(calls[1][0][1].T_base_camera, case.correction @ first.T_base_cam)
    np.testing.assert_array_equal(calls[1][2], first.joints_rad)
    audit_path, = tmp_path.glob("sim_evidence_nbv_*/audit.json")
    audit = json.loads(audit_path.read_text())
    assert audit["strategy"] == "sim_evidence_nbv" and audit["decision"] == "proceed_to_grasp"
    assert all(r["genx_calls"] == 0 for r in audit["rounds"])


@pytest.mark.parametrize("wrong_identity", [False, True])
def test_sim_clear_observes_the_selected_box_from_fixed_views(tmp_path, monkeypatch, full_pool,
                                                        wrong_identity):
    import cv2

    case = _setup(tmp_path, monkeypatch, full_pool)
    case.args.active_view_strategy = "sim_evidence_nbv"
    case.args.enable_clear_obstacle = True
    case.args.active_strict_target_identity = True
    case.args.grasp_required_view_count = 2
    case.args.grasp_table_reference_z = 0.0
    source = tmp_path / "current_rgbd"
    source.mkdir()
    case.args._last_capture_out_dir = source
    expected_mask = case.args._last_target_mask
    assert cv2.imwrite(str(source / "selected_target_mask.png"), np.zeros_like(expected_mask, dtype=np.uint8))
    case.inst.update(label="clear_box", class_label="box", role="clear_obstacle", mask=expected_mask)
    case.root = tmp_path / "clear_round_1"
    case.hooks.nbv_clear_obstacle = Mock(side_effect=AssertionError("clear observation cannot trigger a nested clear"))
    capture = case.hooks.capture_active_projected_target_cloud

    def observe(*args, **kwargs):
        assert "appearance_reference" not in kwargs
        result = capture(*args, **kwargs)
        if wrong_identity:
            result[5]["observed_label"] = "banana"
        return result

    case.hooks.capture_active_projected_target_cloud = observe
    result = _run(case, route=True)
    audit_path, = case.root.glob("sim_evidence_nbv_*/audit.json")
    audit = json.loads(audit_path.read_text())
    assert (audit["target_label"], audit["target_role"]) == ("box", "clear_obstacle")
    assert audit["observations"][0]["capture_dir"] == str(source)
    initial_mask, = case.root.glob("multiview_raw/initial_*/selected_target_mask.png")
    np.testing.assert_array_equal(cv2.imread(str(initial_mask), cv2.IMREAD_GRAYSCALE) > 0, expected_mask)
    case.forbidden_center.assert_not_called()
    case.hooks.nbv_grasp_ready.assert_not_called()
    case.hooks.nbv_clear_obstacle.assert_not_called()
    assert all(any(c.candidate_id == stage.candidate_id for c in full_pool.candidates)
               for _, stage in case.starts)
    if wrong_identity:
        assert not result.restore_ok and not result.used_multiview
        assert "observed 'banana'" in audit["stop_reason"]
        assert not list(case.root.glob("multiview_raw/nbv_*"))
    else:
        assert result.restore_ok and result.used_multiview and result.kept_view_count >= 2
        assert audit["decision"] == "proceed_to_grasp"
        assert len(list(case.root.glob("multiview_raw/nbv_*"))) == result.kept_view_count - 1
    for round_info in audit["rounds"][:2]:
        scored = round_info["score"]
        item = scored["evidence"]
        combined = item["contact_unknown_gain"] + item["sweep_unknown_gain"] + item["conflict_gain"]
        expected = combined * item["predicted_visibility"] * item["angular_gain"] / item["motion_cost_s"]
        assert scored["total_gain"] == pytest.approx(expected) and expected > 0
        assert round_info["planning_checks"]


@pytest.mark.parametrize("drift_deg, tolerance, reject_path, status", [
    (0.001, None, False, "revalidated"),
    (2.01, None, False, "outside_tolerance"),
    (0.15, 0.10, False, "outside_tolerance"),
    (0.01, None, True, "revalidation_failed"),
])
def test_confirmation_uses_existing_joint_tolerance_and_rechecks_selected_route(
        tmp_path, monkeypatch, full_pool, drift_deg, tolerance, reject_path, status):
    case = _setup(tmp_path, monkeypatch, full_pool, failure="capture")
    drift = np.deg2rad([0, 0, -drift_deg, 0, 0, 0, 0])
    if tolerance is not None:
        case.args.motion_stage_start_joint_match_deg = tolerance

    def confirm(label):
        assert case.planned
        case.arm.q = drift.copy()
        return True

    def check_self_collision(candidate, plan, mode):
        if reject_path and np.array_equal(plan.start_joints, drift):
            raise ValueError("mock self-collision on updated path")
        return True

    case.hooks.confirm_motion.side_effect = confirm
    case.hooks.nbv_trajectory_self_collision_free.side_effect = check_self_collision
    result = _run(case)
    audit = _audit(case)
    round_info, = audit["rounds"]
    start_check = round_info["confirmation_start_check"]
    assert start_check["status"] == status
    assert start_check["tolerance_deg"] == (2.0 if tolerance is None else tolerance)
    assert start_check["max_abs_delta_deg"] == pytest.approx(drift_deg)
    np.testing.assert_allclose(start_check["delta_deg"], np.rad2deg(drift))
    assert len(case.scored) == 1 and audit["map_version"] == 1
    if status != "outside_tolerance":
        candidate_id, start, capture_joints = case.planned[-1]
        assert candidate_id == round_info["selected_candidate_id"]
        np.testing.assert_array_equal(start, drift)
        np.testing.assert_array_equal(capture_joints, np.zeros(7))
        assert sum(np.array_equal(start, drift) for _, start, _ in case.planned) == 1
    else:
        assert all(not np.any(start) for _, start, _ in case.planned)
    assert result.motion_sent is (status == "revalidated")
    if status == "revalidated":
        np.testing.assert_array_equal(case.starts[0][0], drift)
    else:
        assert not case.starts


def test_capture_uses_legacy_execution_arrival_without_center_joint_tolerance(
        tmp_path, monkeypatch, full_pool):
    case = _setup(tmp_path, monkeypatch, full_pool)
    case.args.active_center_joint_match_deg = 0.1
    execute = case.hooks.execute_prevalidated_stages
    measured_delta = np.deg2rad([0.5, 0, 0, 0, 0, 0, 0])

    def execute_at_measured_pose(arm, stages, start, plan, args):
        execute(arm, stages, start, plan, args)
        arm.q += measured_delta

    case.hooks.execute_prevalidated_stages = execute_at_measured_pose
    result = _run(case, route=True)
    assert result.kept_view_count == 3 and len(case.captures) == 2
    next_start, _ = case.starts[1]
    np.testing.assert_allclose(next_start, case.starts[0][1].joints_rad + measured_delta)


def test_live_preflight_rejection_retries_another_view_without_rescoring(
        tmp_path, monkeypatch, full_pool):
    case = _setup(tmp_path, monkeypatch, full_pool, grasp_lambda=1.0)
    execute = case.hooks.execute_prevalidated_stages
    attempted = []

    def reject_first(arm, stages, start, plan, args):
        attempted.append(stages[0].candidate_id)
        if len(attempted) == 1:
            raise MotionPreflightRejected("mock live path collision")
        execute(arm, stages, start, plan, args)

    case.hooks.execute_prevalidated_stages = reject_first
    result = _run(case, route=True)
    audit = _audit(case)
    rejected_round, retry_round = audit["rounds"][:2]
    assert rejected_round["map_version"] == retry_round["map_version"] == 1
    assert rejected_round["execution"] == dict(
        status="skipped_before_motion", motion_sent=False, reason="mock live path collision")
    assert retry_round["scoring_timing"] == dict(total_seconds=0.0, reused=True)
    assert not rejected_round["scoring_timing"].get("reused", False)
    assert retry_round["reused_view_scores"] and retry_round["genx_calls"] == 0
    assert rejected_round["eligible_candidate_count"] - retry_round["eligible_candidate_count"] == 1
    assert attempted[0] != attempted[1]
    assert [r.args[0] for r in case.potential.call_args_list] == [1, 2]
    assert case.hooks.confirm_motion.call_count == 3
    assert result.kept_view_count == 3 and len(case.captures) == 2


@pytest.mark.parametrize("sent, latched, moved", [
    (True, False, False), (False, True, False), (False, False, True),
])
def test_live_preflight_rejection_cannot_retry_after_motion_or_lost_start(
        tmp_path, monkeypatch, full_pool, sent, latched, moved):
    case = _setup(tmp_path, monkeypatch, full_pool)

    def reject(arm, *args):
        arm._safety_stop_latched = latched
        if moved:
            arm.q[0] += np.deg2rad(3.0)
        raise MotionPreflightRejected("mock live path collision", motion_sent=sent)

    case.hooks.execute_prevalidated_stages = Mock(side_effect=reject)
    result = _run(case)
    audit = _audit(case)
    row, = audit["rounds"]
    assert row["execution"]["status"] == "live_preflight_rejected"
    assert result.motion_sent is audit["motion_sent"] is sent
    assert audit["map_version"] == 1 and not case.captures and not result.restore_ok
    case.hooks.execute_prevalidated_stages.assert_called_once()


@pytest.mark.parametrize("check", ["registration", "diagnostics"])
def test_rejected_fusion_view_is_replaced_within_capture_budget(tmp_path, monkeypatch, full_pool, check):
    case = _setup(tmp_path, monkeypatch, full_pool, grasp_lambda=1.0)
    if check == "registration":
        register = case.hooks.register_active_fusion_views

        def reject_first(*args, **kwargs):
            targets, scenes, accepted = register(*args, **kwargs)
            if len(case.registration) == 1:
                accepted[-1] = False
            return targets, scenes, accepted

        case.hooks.register_active_fusion_views = reject_first
    else:
        case.hooks.diagnose_active_fusion = (
            lambda names, *args: [True] * (len(names) - 1) + [len(case.registration) > 1]
        )
    result = _run(case, route=True)
    audit = _audit(case)
    assert result.kept_view_count == 3 and result.restore_ok
    assert len(case.starts) == 3 and [event[0] for event in case.scored] == [1, 2]
    rejected, replacement = case.starts[0][1], case.starts[1]
    np.testing.assert_array_equal(replacement[0], rejected.joints_rad)
    assert rejected.candidate_id not in audit["executed_candidate_ids"]
    assert audit["rejected_registration_candidate_ids"] == [rejected.candidate_id]
    assert [obs["map_version"] for obs in audit["observations"]] == [1, 2, 3]
    assert audit["rounds"][0]["registration"]["status"] == "rejected"
    assert audit["rounds"][1]["reused_view_scores"] and audit["rounds"][1]["map_version"] == 1
    rejected_name = f"nbv_{rejected.candidate_id}"
    assert rejected_name not in case.registration[-1]
    assert rejected_name in case.environments[-1]
    assert [call.args[0] for call in case.potential.call_args_list] == [1, 2]


def test_registration_rejections_stop_at_attempt_budget_without_map_writes(tmp_path, monkeypatch, full_pool):
    case = _setup(tmp_path, monkeypatch, full_pool, failure="registration")
    case.args.active_side_max_capture_attempts = 2
    result = _run(case)
    audit = _audit(case)
    assert result.reason == "side_capture_attempt_budget_exhausted" and not result.restore_ok
    assert result.kept_view_count == 1 and len(case.captures) == 2
    assert audit["map_version"] == 1 and audit["executed_candidate_ids"] == []
    assert len(audit["rejected_registration_candidate_ids"]) == 2 and len(case.scored) == 1


@pytest.mark.parametrize("failure, moves, reason", [
    ("planning", 0, "no_safe_executable_view"),
    ("self_collision", 0, "no_safe_executable_view"),
    ("capture", 1, "capture: RuntimeError"),
    ("overlap", 1, "registration: ValueError: legacy capture overlap gate"),
])
def test_failed_round_keeps_map_and_never_plans_another_move(
        tmp_path, monkeypatch, full_pool, failure, moves, reason):
    case = _setup(tmp_path, monkeypatch, full_pool, failure=failure)
    result = _run(case)
    assert isinstance(result, ActiveViewResult) and not result.restore_ok
    assert result.reason.startswith(reason)
    assert result.kept_view_count == 1 and result.motion_sent is bool(moves)
    assert len(case.starts) == moves and len(case.scored) == 1
    assert _audit(case)["map_version"] == 1
    assert _audit(case)["executed_candidate_ids"] == []
    assert _audit(case)["decision"] == "safe_terminate"
    if failure in {"planning", "self_collision"}:
        checks = _audit(case)["rounds"][0]["planning_checks"]
        status = "trajectory_failed" if failure == "planning" else "terminal_collision"
        assert checks and all(check["status"] == status for check in checks)
        if failure == "self_collision":
            assert all("base_link / gripper_finger" in check["reason"] for check in checks)
    case.potential.assert_not_called()
    case.forbidden_center.assert_not_called()


def test_public_workflow_does_not_grasp_after_no_motion_failure(tmp_path, monkeypatch, full_pool):
    case = _setup(tmp_path, monkeypatch, full_pool, failure="self_collision")
    with pytest.raises(selector.ProbabilisticObservationStopped, match="no_safe_executable_view"):
        _run(case, route=True)
    assert not case.starts
    assert _audit(case)["decision"] == "safe_terminate"


def test_confirmed_clear_delegates_and_resets_without_exposing_preclear_cloud(
        tmp_path, monkeypatch, full_pool):
    case = _setup(tmp_path, monkeypatch, full_pool, failure="planning")
    case.args.enable_clear_obstacle = True
    case.hooks.nbv_obstacle_blocking = Mock(return_value=True)
    case.hooks.nbv_clear_obstacle = Mock(return_value=True)
    result = _run(case)
    assert not result.restore_ok and result.reason == "scene_changed_recapture_required"
    case.hooks.nbv_clear_obstacle.assert_called_once()
    audit = _audit(case)
    assert audit["decision"] == "call_obstacle_clear"
    assert audit["map_reset_reason"] == "obstacle_cleared"
    assert not case.starts


def test_sim_scores_all_85_views_then_delegates_clearing_if_routes_fail(tmp_path, monkeypatch):
    from real_nero_grasp.probabilistic_nbv import observation_prism

    selection_pool = load_candidate_pool(selector.DEFAULT_CONFIG, for_selection=True)
    case = _setup(tmp_path, monkeypatch, selection_pool, failure="planning")
    monkeypatch.setattr(selector, "load_candidate_pool", lambda config, *, for_selection: selection_pool)
    monkeypatch.setattr(observation_prism, "ObservationPrism", Mock())
    case.args.active_view_strategy = "sim_evidence_nbv"
    case.args.enable_clear_obstacle = True
    case.args.grasp_required_view_count = 3
    case.hooks.nbv_obstacle_blocking = Mock(return_value=True)
    case.hooks.nbv_clear_obstacle = Mock(side_effect=AssertionError("legacy workflow owns clearing"))
    result = _run(case, route=True)

    audit_path, = tmp_path.glob("sim_evidence_nbv_*/audit.json")
    audit = json.loads(audit_path.read_text())
    ids = {row["candidate_id"] for row in audit["rounds"][0]["view_scores"]}
    assert len(ids) == audit["candidate_count"] == 85
    endpoint_rejects = [row.candidate_id for row in selection_pool.candidates
                        if row.offline_path_status == "endpoint_collision"]
    assert len(endpoint_rejects) == 2 and ids.issuperset(endpoint_rejects)
    assert result.reason == "sim_evidence_clear_pending"
    assert result.center_observation.instance["label"] == case.inst["label"]
    assert not case.starts
    case.hooks.nbv_clear_obstacle.assert_not_called()


@pytest.mark.parametrize("view_budget_met", [False, True])
def test_sim_workflow_restarts_observation_from_fresh_capture_after_clear(tmp_path, monkeypatch, view_budget_met):
    from real_nero_grasp import runtime, workflow
    from real_nero_grasp.types import ActiveCenterObservation, GraspAttemptResult, GraspAttemptStatus

    monkeypatch.setattr(sys, "argv", ["grasp", "--calib-json", str(CALIBRATION),
                                    "--active-view", "--active-view-strategy", "sim_evidence_nbv", "--enable-clear-obstacle",
                                    "--grasp-required-view-count", "3"])
    args = cli.parse_args()
    mask = np.ones((2, 2), dtype=np.uint8)
    args._last_target_mask = mask
    arm = Mock()
    arm.get_joint_angles.return_value = np.zeros(7)
    arm_factory = Mock()
    arm_factory.return_value = Mock(__enter__=Mock(return_value=arm), __exit__=Mock(return_value=False))
    target, fresh_target = object(), object()
    inst = {"label": "banana"}
    initial = (None, target, None, str(tmp_path), inst, None)
    after_clear = (None, fresh_target, None, str(tmp_path), inst, None)
    first = ActiveViewResult(target, None, np.eye(4), view_budget_met, 3 if view_budget_met else 1,
                             "fused" if view_budget_met else "sim_evidence_clear_pending", True,
                             center_observation=ActiveCenterObservation(inst, mask))
    final = ActiveViewResult(fresh_target, None, np.eye(4), True, 3, "fused", True)
    success = GraspAttemptResult(GraspAttemptStatus.SUCCESS, False)
    failed = GraspAttemptResult(GraspAttemptStatus.PLANNING_FAILED, False)

    def clear(_arm, _args, captured, *, after_observation=False, observation_safety_cloud=None,
              collision_evidence=None):
        if after_observation:
            assert (collision_evidence is not None) == view_budget_met
            assert not hasattr(_args, "_grasp_collision_evidence")
            _args._occlusion_clears_done += 1
            return after_clear
        return captured

    monkeypatch.setattr(runtime, "recapture_original_target_after_clear", Mock(return_value=initial))
    hooks = replace(
        runtime._workflow_hooks(args),
        arm_factory=arm_factory, configure_amodal_clear_model=Mock(), test_current_flange_ik=Mock(),
        prepare_initial_pose_for_capture=Mock(), capture_target_cloud_with_retries=Mock(return_value=initial),
        preview_reconstructed_cloud=Mock(), T_base_camera_from_flange=Mock(return_value=np.eye(4)),
        maybe_clear_obstacles_before_active=Mock(side_effect=clear),
        run_optional_active_view=Mock(side_effect=[first, final]),
        plan_and_maybe_execute_grasp=Mock(side_effect=[failed, success] if view_budget_met else [success]),
        record_workflow_motion=workflow.record_workflow_motion, with_workflow_motion=workflow.with_workflow_motion,
    )
    assert workflow.run_single_grasp(args, hooks=hooks).succeeded
    assert [call.args[2] for call in hooks.run_optional_active_view.call_args_list] == [target, fresh_target]
    assert [call.args[2] for call in hooks.plan_and_maybe_execute_grasp.call_args_list] == (
        [target, fresh_target] if view_budget_met else [fresh_target])
    hooks.recapture_original_target_after_clear.assert_called_once_with(args, mask, inst)


def test_amodal_mask_from_instance_is_used_only_for_its_capture(tmp_path, monkeypatch, full_pool):
    from scipy.ndimage import binary_dilation

    case = _setup(tmp_path, monkeypatch, full_pool)
    case.inst["target_occlusion"] = {
        "valid": True, "label": case.inst["label"],
        "amodal_mask": binary_dilation(case.args._last_target_mask, iterations=3),
        "occlusion_ratio": 0.25,
    }
    result = _run(case)
    assert result.kept_view_count == 3
    observations = _audit(case)["observations"]
    assert observations[0]["target_region_source"] == "amodal_frustum"
    assert [view["target_region_source"] for view in observations[1:]] == ["obb_fallback"] * 2


def test_legacy_frame_local_amodal_report_and_mask_validation(tmp_path, monkeypatch):
    from real_nero_grasp import runtime

    visible = np.eye(5, dtype=bool)
    view = SimpleNamespace(directory=tmp_path, depth=np.ones((5, 5)), mask=visible,
                           bgr=np.zeros((5, 5, 3), dtype=np.uint8), instance={"label": "banana"})
    evidence = {"valid": True, "occlusion_ratio": 0.71, "label": "banana"}
    (tmp_path / "clear_obstacle_report.json").write_text(json.dumps({
        "target_label": "banana", "target_occlusion": evidence,
    }))
    assert selector._target_amodal(view, SimpleNamespace(), tmp_path / "unused") == (None, 0.71)
    view.instance["amodal_mask"] = np.full((5, 5), np.nan)
    matched = np.ones((5, 5), dtype=np.uint8)
    infer = Mock(return_value=dict(evidence, amodal_mask=matched))
    monkeypatch.setattr(runtime, "infer_target_amodal_occlusion", infer)
    mask, ratio = selector._target_amodal(view, SimpleNamespace(amodal_weights="configured"),
                                          tmp_path / "amodal")
    np.testing.assert_array_equal(mask, matched)
    assert ratio == 0.71
    infer.assert_called_once()


def test_adaptive_mode_uses_preflight_before_moving(tmp_path, monkeypatch, full_pool):
    case = _setup(tmp_path, monkeypatch, full_pool)
    options = selector._options

    def adaptive(args):
        config, session, optimizer = options(args)
        config["selection"]["adaptive_stop_enabled"] = True
        return config, session, optimizer

    monkeypatch.setattr(selector, "_options", adaptive)
    result = _run(case)
    assert result.kept_view_count == 1 and not case.starts
    case.hooks.nbv_grasp_ready.assert_called_once()
    assert _audit(case)["stop_reason"] == "adaptive_safe_grasp"


def test_direct_move_j_uses_waypoint_arrivals_without_early_handoffs(tmp_path, monkeypatch, full_pool):
    case = _setup(tmp_path, monkeypatch, full_pool, failure="capture")
    case.args.trajectory_executor = "move_j"
    case.args.smooth_open_space_handoff = True

    def execute(arm, plan, args, label, hook):
        assert args.trajectory_executor == "move_j"
        assert args.smooth_open_space_handoff is False
        hook(arm, plan.before_close, plan.start_joints, plan, args)

    monkeypatch.setattr(active_view, "_execute_active_route", execute)
    result = _run(case)
    assert result.motion_sent and len(case.starts) == 1
    assert case.args.smooth_open_space_handoff is True


@pytest.mark.parametrize("clear_enabled", [True, False])
def test_fixed_budget_with_high_occlusion_probes_if_clear_enabled(
        tmp_path, monkeypatch, full_pool, clear_enabled):
    case = _setup(tmp_path, monkeypatch, full_pool)
    case.args.enable_clear_obstacle = clear_enabled
    case.inst["target_occlusion"] = {"valid": True, "occlusion_ratio": 0.75}
    case.hooks.nbv_grasp_ready.return_value = False
    case.hooks.nbv_obstacle_blocking = Mock(return_value=True)
    case.hooks.nbv_clear_obstacle = Mock(return_value=False)
    result = _run(case)
    assert result.kept_view_count == 3
    audit = _audit(case)
    if clear_enabled:
        assert not result.restore_ok
        case.hooks.nbv_grasp_ready.assert_called_once()
        case.hooks.nbv_clear_obstacle.assert_called_once()
        assert audit["rounds"][-1]["grasp_preflight"] == "performed"
    else:
        assert result.restore_ok and result.reason == "fused"
        case.hooks.nbv_grasp_ready.assert_not_called()
        case.hooks.nbv_clear_obstacle.assert_not_called()
        assert audit["rounds"][-1]["grasp_preflight"] == "delegated_to_workflow"
