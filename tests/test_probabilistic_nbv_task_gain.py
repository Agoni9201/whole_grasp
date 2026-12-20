import json
from dataclasses import replace
from types import SimpleNamespace
from weakref import ref

import cv2
import numpy as np
import pytest

from real_nero_grasp.paths import PROJECT_ROOT
from real_nero_grasp.probabilistic_nbv import (
    GenXPotentialAdapter,
    GraspPotentialSnapshot,
    GraspRegionMapResult,
    VisibilityConfig,
    evaluate_geometry_gain,
    evaluate_task_gain,
    load_candidate_pool,
)
from real_nero_grasp.probabilistic_nbv import task_gain
from real_nero_grasp.probabilistic_nbv.distance_field import compute_distance_weights
from real_nero_grasp.probabilistic_nbv.sensor_model import L_HIT, update_from_depth_image
from real_nero_grasp.probabilistic_nbv.target_region import TargetRegionResult, build_target_region
from real_nero_grasp.probabilistic_nbv.visibility import _VisibilityContext
from real_nero_grasp.probabilistic_nbv.voxel_map import SemanticLabel, VoxelMap


def _mask(voxel_map, bbox):
    mask = np.zeros(voxel_map.shape, dtype=bool)
    mask[tuple(slice(lo, hi) for lo, hi in bbox)] = True
    return mask


def _target(voxel_map, bbox):
    target = _mask(voxel_map, bbox)
    return TargetRegionResult(target, target, target, bbox, "synthetic", None, None)


def _grasp_region(voxel_map, bbox):
    support = _mask(voxel_map, bbox)
    values = support.astype(np.float32) * np.float32(0.85)
    empty = np.zeros_like(support)
    return GraspRegionMapResult(values, support, empty, empty, empty, support, bbox, 1, 0.0, total_candidate_score=.85)


def _view(candidate_id, origin, direction=(0, 0, -1)):
    forward = np.asarray(direction, dtype=float)
    across = np.array([0, 1, 0])
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((across, np.cross(forward, across), forward))
    pose[:3, 3] = origin
    return SimpleNamespace(candidate_id=candidate_id, tilt_deg=0.0, azimuth_deg=0.0,
                           radius_m=float(np.linalg.norm(origin)), T_base_cam=pose)


def _symmetric_scene():
    voxel = VoxelMap([0, 0, 0], [0, 0, 1, 0])
    # Exactly reflected views and a symmetric patch centered around (x,y)=(0,0).
    cameras = [_view(1, [-0.065, 0, 0.43]), _view(2, [0.065, 0, 0.43])]
    target = _target(voxel, ((78, 82), (78, 82), (20, 24)))
    intr = {"fx": 110, "fy": 85, "cx": 31.5, "cy": 17.5, "width": 64, "height": 36}
    return voxel, target, cameras, intr


def _assert_geometric_equivalence(report, reference):
    assert report.union_bbox_ijk is not None and report.grasp_candidate_count == 0
    assert len(report.ranked_scores) == len(reference.ranked_scores)
    for tested, baseline in zip(report.ranked_scores, reference.ranked_scores):
        assert tested.candidate_id == baseline.candidate_id
        assert tested.total_gain == baseline.gain
        assert tested.geometry_gain == baseline.raw_geometry_gain
        assert tested.normalized_geometry_gain == baseline.normalized_geometry_gain
        assert tested.grasp_gain == tested.grasp_share == tested.weighted_grasp_gain == 0.0
        assert tested.visible_roi_voxels == baseline.visible_roi_voxels and tested.rays_in_roi == baseline.rays_in_roi


@pytest.mark.parametrize("enabled, weight", [(True, 0.0), (False, 1.0)])
def test_disabled_grasp_is_exact_stage7_and_never_queries_adapter_or_mapping(enabled, weight, monkeypatch):
    voxel, target, cameras, intr = _symmetric_scene()
    adapter = GenXPotentialAdapter(lambda version: pytest.fail("GenX queried"))
    monkeypatch.setattr(adapter, "get_or_compute", lambda *a, **k: pytest.fail("adapter queried"))
    monkeypatch.setattr(task_gain, "map_grasp_regions", lambda *a, **k: pytest.fail("mapping called"))
    baseline = evaluate_geometry_gain(cameras, voxel, target, intr, resolution_wh=(24, 13))
    report = evaluate_task_gain(cameras, voxel, target, intr, grasp_lambda=weight, grasp_enabled=enabled,
                                genx_adapter=adapter, resolution_wh=(24, 13))
    assert adapter.call_count == 0 and report.grasp_status == "disabled"
    assert report.union_bbox_ijk == target.eval_bbox_ijk
    _assert_geometric_equivalence(report, baseline)


@pytest.mark.parametrize("ready, status", [(False, "snapshot_not_ready"), (True, "no_grasp_candidates")])
def test_empty_snapshot_falls_back_and_records_reason(ready, status, monkeypatch):
    voxel, target, cameras, intr = _symmetric_scene()
    snapshot = GraspPotentialSnapshot(voxel.version, ready, "no_inference_candidates", 0, 0, (), 1)
    monkeypatch.setattr(task_gain, "map_grasp_regions", lambda *a, **k: pytest.fail("empty snapshot mapped"))
    baseline = evaluate_geometry_gain(cameras, voxel, target, intr, resolution_wh=(24, 13))
    report = evaluate_task_gain(cameras, voxel, target, intr, grasp_snapshot=snapshot, resolution_wh=(24, 13))
    assert report.grasp_status == status and report.grasp_reason == snapshot.reason
    _assert_geometric_equivalence(report, baseline)


def test_grasp_on_right_breaks_symmetric_tie_and_values_channel_50_mm_away():
    voxel, target, cameras, intr = _symmetric_scene()
    grasp = _grasp_region(voxel, ((90, 93), (78, 82), (20, 24)))
    distance = compute_distance_weights("M3", voxel, target)
    remote = (91, 80, 22)
    assert distance.distances_m[remote] == pytest.approx(0.050, abs=1e-7)
    assert distance.weights[remote] == 0 and grasp.potential_grid[remote] == np.float32(0.85)
    scores = evaluate_task_gain(cameras, voxel, target, intr, grasp_enabled=False, resolution_wh=(64, 36)).ranked_scores
    assert scores[0].total_gain == pytest.approx(scores[1].total_gain, abs=1e-6)
    assert scores[0].candidate_id == 1 and scores[0].total_gain > 0
    joint = evaluate_task_gain(cameras, voxel, target, intr, grasp_region=grasp, resolution_wh=(64, 36))
    best, other = joint.ranked_scores
    assert joint.grasp_status == "ready" and joint.union_bbox_ijk == ((78, 93), (78, 82), (20, 24))
    assert best.candidate_id == 2 and best.grasp_gain > 0 and other.grasp_gain == 0
    assert best.total_gain > other.total_gain
    print(f"\nSymmetric scene: geometry-only tie={scores[0].total_gain:.4f}, "
          f"joint winner={best.candidate_id}, I_G(right)={best.grasp_gain:.4f}, I_G(left)={other.grasp_gain:.4f}")


def test_known_blocker_stops_grasp_gain_in_one_direction_and_union_controls_decay():
    voxel = VoxelMap([0, 0, 0], [0, 0, 1, 0])
    target = _target(voxel, ((91, 92), (80, 81), (30, 31)))
    grasp = _grasp_region(voxel, ((87, 90), (80, 81), (30, 31)))
    origins = voxel.grid_to_world([[35, 80, 30], [135, 80, 30]])
    views = [_view(1, origins[0], (1, 0, 0)), _view(2, origins[1], (-1, 0, 0))]
    intr = {"fx": 1, "fy": 1, "cx": 0, "cy": 0, "width": 1, "height": 1}
    kwargs = dict(grasp_region=grasp, resolution_wh=(1, 1), grasp_weights=(1., 1., 1., 1.))
    both_clear = evaluate_task_gain(views, voxel, target, intr, **kwargs)
    left = next(score for score in both_clear.ranked_scores if score.candidate_id == 1)
    assert left.geometry_gain == pytest.approx(0.92 ** 3, abs=1e-7)

    blocker = (83, 80, 30)
    voxel.log_odds[blocker] = L_HIT
    voxel.occ_count[blocker] = voxel.obs_count[blocker] = 1
    voxel.semantic_label[blocker] = SemanticLabel.NON_TARGET
    blocked = evaluate_task_gain(views, voxel, target, intr, **kwargs)
    clear, hidden = blocked.ranked_scores
    # From this side the ray visits one geometry voxel, then three grasp voxels.
    assert clear.candidate_id == 2 and clear.geometry_gain == 1.0
    assert clear.grasp_gain == pytest.approx(0.85 * sum(0.92 ** k for k in range(1, 4)), abs=1e-6)
    assert hidden.candidate_id == 1 and hidden.grasp_gain == hidden.geometry_gain == hidden.total_gain == 0.0
    assert hidden.grasp_share == 0.0


@pytest.fixture(scope="module")
def pool():
    return load_candidate_pool(PROJECT_ROOT / "config/probabilistic_nbv.yaml")


def test_one_streamed_visibility_per_view_and_one_genx_call_for_75(pool, monkeypatch):
    voxel = VoxelMap.from_candidate_pool(pool)
    center = pool.center_base_m
    ijk = voxel.world_to_grid(center + [0, 0, 0.07])
    target = _target(voxel, tuple((int(i) - 2, int(i) + 3) for i in ijk))
    intr = {"fx": 110, "fy": 110, "cx": 31.5, "cy": 17.5, "width": 64, "height": 36}
    pose = np.eye(4)
    pose[:3, 3] = center + [0.0, 0.02, 0.10]
    calls = []

    def infer(version):
        calls.append(version)
        return [{"raw_score": 0.8, "genx_tcp_pose_camera": pose}]

    adapter = GenXPotentialAdapter(infer, open_gripper_vertices=[[0, 0, 0]])
    original = _VisibilityContext.compute
    views = []

    def track(context, *args, **kwargs):
        if views:
            assert views[-1]() is None
        result = original(context, *args, **kwargs)
        views.append(ref(result.visibility_local))
        return result

    monkeypatch.setattr(_VisibilityContext, "compute", track)
    opts = dict(genx_adapter=adapter, observation_T_base_cam=np.eye(4), scene_key="real-observation",
                grasp_lambda=1.7, resolution_wh=(8, 5), normalize_gain_terms=False,
                visibility_config=VisibilityConfig(unknown_transmittance=1., target_visibility_power=0.,
                                                   target_underneath_transmittance=1.))
    report = evaluate_task_gain(iter(pool.candidates), voxel, target, intr, **opts)
    assert calls == [voxel.version] and adapter.call_count == 1
    assert len(views) == len(report.ranked_scores) == 75 and views[-1]() is None
    assert report.grasp_candidate_count == 1 and any(s.grasp_gain > 0 for s in report.ranked_scores)
    for score in report.ranked_scores:
        assert score.weighted_grasp_gain == opts["grasp_lambda"] * score.grasp_gain
        assert score.total_gain == pytest.approx(score.geometry_gain + score.weighted_grasp_gain, abs=1e-6)
        if score.total_gain > 0:
            assert score.grasp_share == score.weighted_grasp_gain / score.total_gain
    evaluate_task_gain(pool.candidates[:1], voxel, target, intr, **opts)
    assert calls == [voxel.version] and len(views) == 76


def test_real_orbbec_frame_75_candidate_task_gain(pool):
    capture = PROJECT_ROOT / "logs/2026-12-03_18-37-11_178828_p1787822/2026-12-03_18-37-23_971717"
    paths = [capture / name for name in ("depth_m.npy", "selected_target_mask.png", "capture_meta.json",
                                          "grasp_candidates.json", "feedback/round_1/graspgenx/request.json")]
    scene_meta = capture.parent / "scene_0001/scene_meta.json"
    initial = tuple((capture / "multiview_raw").glob("initial_*/metadata.json"))
    if len(initial) != 1 or not all(path.is_file() for path in [*paths, scene_meta]):
        pytest.skip("local Orbbec and GenX capture archive is unavailable")
    depth_path, mask_path, meta_path, grasps_path, request_path = paths
    depth = np.load(depth_path, allow_pickle=False)
    visible = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0
    meta = json.loads(meta_path.read_text())
    intr = {**meta["intrinsics"], "width": meta["width"], "height": meta["height"]}
    depth_pose = np.asarray(json.loads(initial[0].read_text())["T_base_camera"])
    voxel = VoxelMap.from_candidate_pool(pool)
    assert depth.shape == visible.shape == (720, 1280)
    update_from_depth_image(voxel, depth, intr, depth_pose, target_mask=visible, non_target_mask=~visible)
    rows, cols = np.nonzero(visible & np.isfinite(depth) & (depth >= 0.10) & (depth <= 1.50))
    z = depth[rows, cols]
    camera_points = np.column_stack(((cols - intr["cx"]) * z / intr["fx"], (rows - intr["cy"]) * z / intr["fy"], z))
    points = camera_points @ depth_pose[:3, :3].T + depth_pose[:3, 3]
    target = build_target_region(voxel, points, depth_pose, intr, amodal_mask=visible)

    request = json.loads(request_path.read_text())
    scene = json.loads(scene_meta.read_text())
    generation_pose = np.asarray(request["T_base_camera"]) @ np.linalg.inv(scene["genx_model"]["T_camera_model_frame"])
    rows = json.loads(grasps_path.read_text())
    adapter = GenXPotentialAdapter(lambda _: rows, args=scene["configuration"])
    # Use archived GenX test hypotheses screened against the table, then score
    # them with all of the real depth-map occluders in the joint traversal.
    table_only = VoxelMap.from_candidate_pool(pool)
    snapshot = adapter.get_or_compute(table_only, generation_pose, scene_key="archived-table-test")
    assert snapshot.ready and len(snapshot.selected) == 2
    region = task_gain.map_grasp_regions(voxel, snapshot.selected, args=scene["configuration"])
    report = evaluate_task_gain(pool.candidates, voxel, target, intr, grasp_region=region)
    assert report.grasp_status == "ready" and report.grasp_candidate_count == 2
    assert report.resolution_wh == (160, 90) and len(report.ranked_scores) == 75
    assert any(s.grasp_gain > 0 for s in report.ranked_scores)
    assert report.ranked_scores[0].total_gain > report.ranked_scores[-1].total_gain
    print(f"\nOrbbec M3-R1_soft joint CPU: 75 views x 160x90, grasps={report.grasp_candidate_count}, "
          f"ROI={report.union_bbox_ijk}, elapsed={report.elapsed_s:.3f}s")
    for rank, score in enumerate(report.ranked_scores[:5], start=1):
        print(f"Top {rank} id={score.candidate_id:2d} tilt={score.tilt_deg:.3f}deg azimuth={score.azimuth_deg:.3f}deg "
              f"I_D={score.geometry_gain:.6f} I_G={score.grasp_gain:.6f} G={score.total_gain:.6f} "
              f"grasp_share={score.grasp_share:.2%}")


def test_external_blockers_shadow_and_complementary_underneath():
    from real_nero_grasp.probabilistic_nbv.visibility import ViewFactors

    voxel, _, _, intr = _symmetric_scene()
    target = _target(voxel, ((76, 84), (80, 81), (20, 22)))
    surface = _mask(voxel, ((78, 83), (80, 81), (21, 22)))
    target = replace(target, target_surface_mask=surface)
    wall = _mask(voxel, ((70, 74), (78, 83), (20, 21)))
    for mask, label in [(wall, SemanticLabel.NON_TARGET), (surface, SemanticLabel.TARGET)]:
        voxel.obs_count[mask] = voxel.occ_count[mask] = 1
        voxel.log_odds[mask] = L_HIT
        voxel.semantic_label[mask] = label
    point = voxel.grid_to_world([[80, 80, 20]])[0]
    left = _view(1, point - [.3, 0, 0], (1, 0, 0)).T_base_cam
    right = _view(2, point + [.3, 0, 0], (-1, 0, 0)).T_base_cam
    ctx = _VisibilityContext(voxel, target, VisibilityConfig(), "cpu", None)
    factors = ViewFactors(ctx, target, [point], intr, [left])
    assert factors.evaluate(left)[0] == 0 and factors.evaluate(right)[0] == 1
    assert ctx.external[72, 80, 19] and not ctx.external[74, 80, 19]
    assert not ctx.external[surface].any()
    values = np.ones(ctx.local_shape)
    factors.adjust_geometry(values)
    assert values[0, 0, 0] == .4
    assert np.all(values[2:7, 0, 0] == 1.4)
    assert not factors.shadow[ctx.underneath].any()
    # Remove just the wall to isolate attenuation through the target volume.
    voxel.occ_count[wall] = voxel.obs_count[wall] = 0
    voxel.log_odds[wall] = 0
    voxel.semantic_label[wall] = SemanticLabel.UNKNOWN
    clear = _VisibilityContext(voxel, target, VisibilityConfig(), "cpu", None)
    for sign in (1, -1):
        origin = point - [sign * .30, 0, 0]
        vis = clear.compute(origin, [[sign, 0, 0]], np.ones(1), False).visibility_local
        line = vis[::sign, 0, 0]
        start = 2 if sign == 1 else 1
        np.testing.assert_allclose(line[start:start+5], .92**start * .55**np.arange(5), rtol=1e-6)


def test_dual_novelty_angles_and_normalized_grasp_mix():
    from real_nero_grasp.probabilistic_nbv.visibility import view_novelty

    def xyz(degrees):
        angle = np.deg2rad(degrees)
        return np.array([np.sin(angle), 0, np.cos(angle)])

    history = [_view(0, xyz(0)).T_base_cam, _view(1, xyz(70)).T_base_cam]
    def novelty(angle):
        return view_novelty(xyz(angle), np.zeros(3), history, VisibilityConfig())

    assert novelty(25) == pytest.approx(1.)
    assert novelty(10) == pytest.approx(np.sin(np.deg2rad(10)) / np.sin(np.deg2rad(25)))
    assert novelty(40) == pytest.approx(.5 / np.sin(np.deg2rad(45)))
    assert novelty(70) == pytest.approx(0.)
    voxel, target, cameras, intr = _symmetric_scene()
    region = _grasp_region(voxel, target.eval_bbox_ijk)
    region = replace(region, closing_mask=region.approach_mask.copy(),
                     left_contact_mask=region.approach_mask.copy())
    region.closing_mask[81] = False
    region.left_contact_mask[79:] = False
    region.right_contact_mask[79] = region.approach_mask[79]
    weights = task_gain._grasp_weights(region, np.s_[78:82,78:82,20:24], (1.,1.,.8,.2))
    np.testing.assert_allclose(weights[:,0,0], [1,1,.8,.2])
    report = evaluate_task_gain(cameras, voxel, target, intr, grasp_region=region, grasp_lambda=3.,
                                resolution_wh=(64,36))
    for row in report.ranked_scores:
        assert 0 < row.normalized_geometry_gain <= 1
        assert row.normalized_grasp_gain == pytest.approx(row.grasp_gain / max(r.grasp_gain for r in report.ranked_scores))
        w = .75 * (1 - np.exp(-.85 / 1.85))
        assert row.base_gain == pytest.approx((1-w) * row.normalized_geometry_gain + w * row.normalized_grasp_gain)
        assert row.total_gain == pytest.approx(row.base_gain * row.target_visibility**2 * row.view_novelty)


@pytest.mark.parametrize("count", [0, 1, 3, 7, 20])
def test_round_maxima_and_support_weight(count):
    voxel, target, cameras, intr = _symmetric_scene()
    region = replace(_grasp_region(voxel, ((90, 93), (78, 82), (20, 24))),
                     total_candidate_score=count * .75, mapped_candidate_count=count)
    report = evaluate_task_gain(cameras, voxel, target, intr, grasp_region=region, resolution_wh=(64, 36))
    rho = 1 - np.exp(-count * .75 / 1.85)
    assert report.grasp_support_rho == pytest.approx(rho)
    assert report.effective_grasp_weight == pytest.approx(.6 * rho)
    scores = report.ranked_scores
    assert max(r.normalized_geometry_gain for r in scores) == 1.
    assert max(r.normalized_grasp_gain for r in scores) == float(count > 0)
    for row in scores:
        assert row.normalized_geometry_gain == pytest.approx(row.geometry_gain / max(r.geometry_gain for r in scores))
        assert row.weighted_grasp_gain == pytest.approx(.6 * rho * row.normalized_grasp_gain)


@pytest.mark.parametrize("joint", [False, True])
def test_hybrid_default_and_cpu_fallback(joint, monkeypatch):
    import torch

    voxel, target, cameras, intr = _symmetric_scene()
    blocker = (78, 80, 30)
    voxel.log_odds[blocker] = L_HIT
    voxel.occ_count[blocker] = voxel.obs_count[blocker] = 1
    voxel.semantic_label[blocker] = SemanticLabel.NON_TARGET
    opts = dict(resolution_wh=(24, 13), grasp_region=_grasp_region(voxel, target.eval_bbox_ijk) if joint else None)

    def score(**kwargs):
        return evaluate_task_gain(cameras, voxel, target, intr, **opts, **kwargs)

    cpu = score(device="cpu")
    default = score()
    assert default.timing["candidate_scoring"]["devices"] == {
        "dda": "cuda" if torch.cuda.is_available() else "cpu", "target_visibility": "cpu"}
    assert default.ranked_scores == cpu.ranked_scores
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    fallback = score(device="hybrid")
    assert fallback.timing["candidate_scoring"]["devices"] == {"dda": "cpu", "target_visibility": "cpu"}
    assert fallback.ranked_scores == cpu.ranked_scores
