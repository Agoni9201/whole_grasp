import json
from itertools import product

import cv2
import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt

from real_nero_grasp.paths import PROJECT_ROOT
from real_nero_grasp.probabilistic_nbv import load_candidate_pool
from real_nero_grasp.probabilistic_nbv.distance_field import compute_distance_weights
from real_nero_grasp.probabilistic_nbv.sensor_model import L_HIT, L_MISS, update_from_depth_image
from real_nero_grasp.probabilistic_nbv.target_region import TargetRegionResult, build_target_region
from real_nero_grasp.probabilistic_nbv.voxel_map import SemanticLabel, VoxelMap


def _tabletop_scene():
    voxel_map = VoxelMap([0, 0, 0], [0.03, -0.01, 1, -0.04])
    target_indices = np.array(list(product(range(78, 83), range(78, 83), [17])))
    points = voxel_map.grid_to_world(target_indices)
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[2, 3] = 0.5
    intrinsics = {"fx": 600, "fy": 600, "cx": 320, "cy": 240, "width": 640, "height": 480}
    mask = np.zeros((480, 640), dtype=bool)
    mask[200:281, 280:361] = True
    return voxel_map, points, pose, intrinsics, mask


def test_gaussian_weights_match_metric_distances():
    voxel_map = VoxelMap([0, 0, 0], [0, 0, 1, 0])
    region = np.zeros(voxel_map.shape, dtype=bool)
    roi = np.zeros_like(region)
    region[80, 80, 30] = True
    roi[80:101, 80, 30] = True
    target = TargetRegionResult(region, region, roi, ((80, 101), (80, 81), (30, 31)),
                                "obb_fallback", "synthetic", None)
    m3 = compute_distance_weights(voxel_map=voxel_map, target_region=target)
    assert m3.model == "M3"
    assert m3.sigma_d == 0.0284
    assert m3.weights.dtype == m3.distances_m.dtype == np.float32
    cells = [80, 82, 86, 90, 100]
    np.testing.assert_allclose(m3.distances_m[cells, 80, 30], [0, 0.01, 0.03, 0.05, 0.10], atol=1e-8)
    np.testing.assert_allclose(m3.weights[cells, 80, 30], [1, 0.940, 0.572, 0.212, 0.0020], atol=2e-3)
    assert m3.weights[80, 80, 30] == 1


def test_amodal_frustum_depth_extension_and_physical_carving():
    voxel_map, points, pose, intrinsics, mask = _tabletop_scene()
    non_target, known_free = (84, 80, 13), (80, 82, 13)
    measured, below, hidden = (80, 80, 17), (80, 80, 8), (83, 80, 13)
    voxel_map.log_odds[non_target] = L_HIT
    voxel_map.occ_count[non_target] = voxel_map.obs_count[non_target] = 1
    voxel_map.semantic_label[non_target] = SemanticLabel.NON_TARGET
    for index in (known_free, measured):
        voxel_map.log_odds[index] = L_MISS
        voxel_map.free_count[index] = voxel_map.obs_count[index] = 1
    arrays = (voxel_map.log_odds, voxel_map.occ_count, voxel_map.free_count,
              voxel_map.obs_count, voxel_map.semantic_label)
    before = [array.copy() for array in arrays]
    uncut = build_target_region(voxel_map, points, pose, intrinsics, mask)
    tight = build_target_region(voxel_map, points, pose, intrinsics, mask,
                                depth_padding_front=0, depth_padding_back=0, region_padding=0)

    assert uncut.source == "amodal_frustum" and uncut.fallback_reason is None
    assert uncut.depth_range_m == pytest.approx((0.3605, 0.4805))
    assert uncut.target_region_mask[hidden] and not tight.target_region_mask[hidden]
    assert uncut.target_region_mask[80, 80, 27]  # Extension toward the camera.
    assert not uncut.target_region_mask[80, 80, 33]  # Beyond depth and spatial padding.
    assert uncut.target_surface_mask[measured] and uncut.target_region_mask[measured]
    assert voxel_map.table_below_mask()[below]
    for index in (below, non_target, known_free):
        assert not uncut.target_region_mask[index]
    assert not uncut.eval_roi_mask[below] and not uncut.eval_roi_mask[non_target]
    assert uncut.eval_roi_mask[known_free]
    assert voxel_map.occupied_mask()[non_target]
    for current, initial in zip(arrays, before):
        np.testing.assert_array_equal(current, initial)
    assert voxel_map.version == 0


def test_amodal_dilation_scales_both_image_axes():
    voxel_map, _, pose, _, _ = _tabletop_scene()
    center = voxel_map.grid_to_world([80, 80, 17])
    z = pose[2, 3] - center[2]
    fx = fy = z * 1000
    intrinsics = {"fx": fx, "fy": fy, "cx": 640 - fx * center[0] / z,
                  "cy": 360 + fy * center[1] / z, "width": 1280, "height": 720}
    points = center + [[0, 0, 0], [0.001, 0, 0], [-0.001, 0, 0], [0, 0.001, 0], [0, -0.001, 0]]
    mask = np.zeros((720, 1280), dtype=bool)
    mask[360, 640] = True
    region = build_target_region(voxel_map, points, pose, intrinsics, mask, region_padding=0,
                                 depth_padding_front=0.001, depth_padding_back=0.001)
    assert region.source == "amodal_frustum"
    assert region.target_region_mask[82, 80, 17]      # 10 pixels horizontally.
    assert region.target_region_mask[80, 81, 17]      # 5 pixels vertically.
    assert not region.target_region_mask[80, 82, 17]  # 10 exceeds the vertical radius of 7.5.


def test_region_padding_is_euclidean():
    voxel_map, points, pose, intrinsics, amodal = _tabletop_scene()
    core = build_target_region(voxel_map, points, pose, intrinsics, amodal, region_padding=0)
    padded = build_target_region(voxel_map, points, pose, intrinsics, amodal)
    distance = distance_transform_edt(~core.target_region_mask, sampling=voxel_map.resolution)
    expected = (distance <= 0.01) & ~voxel_map.table_below_mask()
    np.testing.assert_array_equal(padded.target_region_mask, expected)


def test_obb_fallback_padding_and_empty_target_rejection():
    voxel_map, _, pose, intrinsics, mask = _tabletop_scene()
    center = voxel_map.grid_to_world([80, 80, 25])
    points = center + np.array(list(product([-0.02, 0.02], [-0.01, 0.01], [-0.005, 0.005])))
    for amodal, reason in ((None, "amodal_missing"), (np.zeros_like(mask), "amodal_empty")):
        region = build_target_region(voxel_map, points, pose, intrinsics, amodal)
        assert region.source == "obb_fallback" and region.fallback_reason == reason
        assert region.target_region_mask[88, 80, 25]
        assert not region.target_region_mask[90, 80, 25]
        assert region.target_region_mask[80, 86, 25]
        assert not region.target_region_mask[80, 88, 25]
        ijk = np.argwhere(region.target_region_mask)
        expected = tuple(zip(np.maximum(ijk.min(axis=0) - 14, 0),
                             np.minimum(ijk.max(axis=0) + 15, voxel_map.shape)))
        assert region.eval_bbox_ijk == expected
        assert all(isinstance(lo, int) and isinstance(hi, int) for lo, hi in region.eval_bbox_ijk)
    with pytest.raises(ValueError, match="empty"):
        build_target_region(voxel_map, [], pose, intrinsics)
    with pytest.raises(ValueError, match="at least 5"):
        build_target_region(voxel_map, np.vstack([points[:4], [np.nan, 0, 0]]), pose, intrinsics)
    with pytest.raises(ValueError, match="no measured surface"):
        build_target_region(voxel_map, points - [0, 0, 0.10], pose, intrinsics)
    with pytest.raises(ValueError, match="at least 5 measured points"):
        build_target_region(voxel_map, np.vstack([points[:4], points[4:] + [1, 0, 0]]), pose, intrinsics)


def test_surface_is_preserved_at_semantic_conflict_but_roi_excludes_obstacle():
    voxel_map, points, pose, intrinsics, mask = _tabletop_scene()
    cell = (80, 80, 17)
    voxel_map.log_odds[cell] = L_HIT
    voxel_map.occ_count[cell] = voxel_map.obs_count[cell] = 1
    voxel_map.semantic_label[cell] = SemanticLabel.NON_TARGET
    region = build_target_region(voxel_map, points, pose, intrinsics, mask)
    assert region.target_surface_mask[cell] and region.target_region_mask[cell]
    assert not region.eval_roi_mask[cell]
    assert voxel_map.occupied_mask()[cell]
    assert compute_distance_weights("M3", voxel_map, region).weights[cell] == 0


def test_m1_m2_m3_share_roi_and_m3_prioritizes_hidden_volume():
    voxel_map, points, pose, intrinsics, mask = _tabletop_scene()
    region = build_target_region(voxel_map, points, pose, intrinsics, mask)
    m1 = compute_distance_weights("m1", voxel_map, region)
    m2 = compute_distance_weights("M2", voxel_map, region, target_points_base=points)
    m3 = compute_distance_weights("m3", voxel_map, region)
    for field in (m1, m2, m3):
        np.testing.assert_array_equal(field.weights > 0, region.eval_roi_mask)
        assert field.weights.dtype == np.float32
    assert m1.distances_m is None
    assert m2.distances_m.dtype == np.float32
    assert np.all(m1.weights[region.eval_roi_mask] == 1)
    assert np.all(m3.weights[region.target_region_mask] == 1)
    hidden = (84, 80, 11)
    assert region.target_region_mask[hidden] and not region.target_surface_mask[hidden]
    assert m3.distances_m[hidden] == 0
    assert m2.distances_m[hidden] > 0.025
    assert 0 < m2.weights[hidden] < 0.65 < m3.weights[hidden]

    narrow = compute_distance_weights("M3", voxel_map, region, sigma_d=0.001)
    np.testing.assert_array_equal(narrow.weights > 0, region.eval_roi_mask)
    with pytest.raises(ValueError, match="model must"):
        compute_distance_weights("M4", voxel_map, region)
    with pytest.raises(ValueError, match="requires target_points_base"):
        compute_distance_weights("M2", voxel_map, region)


def test_real_orbbec_target_region_and_weights():
    capture = PROJECT_ROOT / "logs/2026-12-03_18-37-11_178828_p1787822/2026-12-03_18-37-23_971717"
    depth_path, mask_path, meta_path = [capture / name for name in (
        "depth_m.npy", "selected_target_mask.png", "capture_meta.json",
    )]
    if not all(path.is_file() for path in (depth_path, mask_path, meta_path)):
        pytest.skip("local Orbbec capture archive is unavailable")
    depth = np.load(depth_path, allow_pickle=False)
    visible = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0
    meta = json.loads(meta_path.read_text())
    intrinsics = {**meta["intrinsics"], "width": meta["width"], "height": meta["height"]}
    assert depth.shape == visible.shape == (720, 1280)
    pool = load_candidate_pool(PROJECT_ROOT / "config/probabilistic_nbv.yaml")
    candidate = next(c for c in pool.candidates if (c.tilt_deg, c.azimuth_deg) == (20, 0))
    pose = candidate.T_base_cam
    voxel_map = VoxelMap.from_candidate_pool(pool)
    update_from_depth_image(voxel_map, depth, intrinsics, pose, target_mask=visible, non_target_mask=~visible)

    rows, cols = np.nonzero(visible & np.isfinite(depth) & (depth >= 0.10) & (depth <= 1.50))
    z = depth[rows, cols]
    camera_points = np.column_stack(((cols - intrinsics["cx"]) * z / intrinsics["fx"],
                                     (rows - intrinsics["cy"]) * z / intrinsics["fy"], z))
    points = camera_points @ pose[:3, :3].T + pose[:3, 3]
    # The logged visible mask stands in for an Amodal prediction in this replay.
    region = build_target_region(voxel_map, points, pose, intrinsics, visible)
    m1 = compute_distance_weights("M1", voxel_map, region)
    m2 = compute_distance_weights("M2", voxel_map, region, target_points_base=points)
    m3 = compute_distance_weights("M3", voxel_map, region)
    assert region.source == "amodal_frustum"
    target_size = np.count_nonzero(region.target_region_mask)
    roi_size = np.count_nonzero(region.eval_roi_mask)
    bbox_size = tuple(hi - lo for lo, hi in region.eval_bbox_ijk)
    assert 0 < np.count_nonzero(region.target_surface_mask) < target_size < roi_size
    for field in (m1, m2, m3):
        np.testing.assert_array_equal(field.weights > 0, region.eval_roi_mask)
    print(f"\nOrbbec 1280x720, offline candidate 20deg/0deg, R_target={target_size}, R_eval={roi_size}, "
          f"eval_bbox_ijk={region.eval_bbox_ijk}, size={bbox_size}, "
          f"M2={m2.elapsed_s:.3f}s, M3={m3.elapsed_s:.3f}s")
