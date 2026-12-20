import json
from dataclasses import replace
from time import perf_counter

import cv2
import numpy as np
import pytest
import yaml

from real_nero_grasp.paths import PROJECT_ROOT
from real_nero_grasp.probabilistic_nbv import (
    VisibilityConfig,
    build_occlusion_mask,
    compute_view_visibility,
    compute_views_visibility,
    generate_virtual_camera_rays,
    load_candidate_pool,
)
from real_nero_grasp.probabilistic_nbv.sensor_model import L_HIT, L_MISS, update_from_depth_image
from real_nero_grasp.probabilistic_nbv.target_region import TargetRegionResult, build_target_region
from real_nero_grasp.probabilistic_nbv.voxel_map import SemanticLabel, VoxelMap


def _map_and_roi(x_range, y_range=(80, 81), z_range=(30, 31)):
    voxel_map = VoxelMap([0, 0, 0], [0, 0, 1, 0])
    return voxel_map, _roi(voxel_map, (x_range, y_range, z_range))


def _roi(voxel_map, bbox):
    empty = np.zeros(voxel_map.shape, dtype=bool)
    mask = empty.copy()
    mask[tuple(slice(lo, hi) for lo, hi in bbox)] = True
    return TargetRegionResult(empty, empty, mask, bbox, "obb_fallback", "synthetic_test", None)


def _hit(voxel_map, cell, label=SemanticLabel.NON_TARGET):
    voxel_map.log_odds[cell] = L_HIT
    voxel_map.occ_count[cell] = voxel_map.obs_count[cell] = 1
    voxel_map.semantic_label[cell] = label


def _free(voxel_map, cell):
    voxel_map.log_odds[cell] = L_MISS
    voxel_map.free_count[cell] = voxel_map.obs_count[cell] = 1


def _origin_on_x_face(voxel_map, ix, iy=80, iz=30):
    origin = voxel_map.grid_to_world([ix, iy, iz])
    origin[0] = voxel_map.bounds_min[0] + ix * voxel_map.resolution
    return origin


def _view(voxel_map, roi, origins, directions, config, *, stats=False, device="cpu"):
    return compute_view_visibility(voxel_map, roi, origins, directions, cos_z=1.0, config=config,
                                   device=device, return_ray_statistics=stats)


def _value(result, x, y=80, z=30):
    return result.visibility_local[tuple(i - lo for i, (lo, _) in zip((x, y, z), result.eval_bbox_ijk))]


def test_hard_occlusion_scores_first_blocker_and_observes_target_from_other_side():
    voxel_map, roi = _map_and_roi((50, 90))
    _hit(voxel_map, (63, 80, 30))
    config = VisibilityConfig(model="R1", non_target_dilation_voxels=0)
    blocked = _view(voxel_map, roi, _origin_on_x_face(voxel_map, 20), [[1, 0, 0]], config)
    clear = _view(voxel_map, roi, _origin_on_x_face(voxel_map, 115), [[-1, 0, 0]], config)
    assert _value(blocked, 62) == 1
    assert _value(blocked, 63) == 1  # The blocker is visible before it stops the ray.
    assert _value(blocked, 70) == 0  # Unknown target behind the obstacle.
    assert _value(clear, 70) == 1


def test_non_target_margin_stops_grazing_ray_and_preserves_map():
    voxel_map, roi = _map_and_roi((50, 90))
    _hit(voxel_map, (63, 81, 30))
    _hit(voxel_map, (74, 81, 30), SemanticLabel.TARGET)
    arrays = tuple(getattr(voxel_map, key) for key in (
        "log_odds", "occ_count", "free_count", "obs_count", "semantic_label",
    ))
    before = [array.copy() for array in arrays]
    blocking = build_occlusion_mask(voxel_map)
    assert blocking[63, 80, 30]
    assert not blocking[63, 80, 29]  # Diagonal gap is larger than 5 mm.
    assert not blocking[74, 80, 30]  # Target occupancy doesn't seed dilation.

    config = VisibilityConfig(model="R1")
    origin = _origin_on_x_face(voxel_map, 20)
    inflated = _view(voxel_map, roi, origin, [[1, 0, 0]], config)
    raw = _view(voxel_map, roi, origin, [[1, 0, 0]], replace(config, non_target_dilation_voxels=0))
    assert _value(inflated, 63) == 1 and _value(inflated, 69) == 0
    assert _value(raw, 69) == 1
    for current, initial in zip(arrays, before):
        np.testing.assert_array_equal(current, initial)
    assert voxel_map.version == 0


@pytest.mark.parametrize("model", ["R1", "R1_soft", "R2"])
def test_inferred_support_blocks_side_rays_without_gain_at_the_first_hit(model):
    voxel_map, roi = _map_and_roi((55, 80), z_range=(25, 26))
    _hit(voxel_map, (63, 80, 30))
    config = VisibilityConfig(model=model, non_target_dilation_voxels=0, transmission_cutoff=0)
    origin = _origin_on_x_face(voxel_map, 20, iz=25)
    filled = _view(voxel_map, roi, origin, [[1, 0, 0]], config, stats=True)
    surface_only = _view(voxel_map, roi, origin, [[1, 0, 0]],
                         replace(config, non_target_support_columns=False))
    assert _value(filled, 62, z=25) > 0
    assert _value(filled, 63, z=25) == _value(filled, 70, z=25) == 0
    assert _value(surface_only, 70, z=25) > 0
    assert filled.ray_statistics.transmission_end[0] == 0
    assert roi.eval_roi_mask[63, 80, 25]
    assert voxel_map.unobserved_mask()[63, 80, 25]
    assert voxel_map.probabilities()[63, 80, 25] == .5


def test_support_follows_tilted_normal_and_keeps_measured_free_space():
    voxel_map = VoxelMap([0, 0, 0], [.2, 0, 1, 0])
    _hit(voxel_map, (63, 80, 30))
    _hit(voxel_map, (74, 80, 30), SemanticLabel.TARGET)
    _free(voxel_map, (62, 80, 26))
    mask = build_occlusion_mask(voxel_map, non_target_dilation_voxels=0)
    assert mask[62, 80, 27]
    assert not mask[63, 80, 27]  # Base Z would stay in the source column.
    assert not mask[62, 80, 26]  # Measured free space takes precedence.
    assert not mask[73, 80, 27]  # The selected target does not seed support.
    assert not mask[voxel_map.table_below_mask()].any()


def test_r1_soft_air_unknown_conflict_and_gamma_one_equivalence():
    voxel_map, roi = _map_and_roi((100, 115))
    _free(voxel_map, (slice(0, 60), 80, 30))  # 30 cm of measured free space.
    # There are then 40 unknown cells (20 cm) before the ROI.
    conflict = (101, 80, 30)
    voxel_map.occ_count[conflict] = voxel_map.free_count[conflict] = 1
    voxel_map.obs_count[conflict] = 2
    config = VisibilityConfig()
    origin = _origin_on_x_face(voxel_map, 0)
    soft = _view(voxel_map, roi, origin, [[1, 0, 0]], config)
    assert _value(soft, 100) == 1
    np.testing.assert_allclose(soft.visibility_local[:, 0, 0], 0.92 ** np.arange(15), atol=5e-7, rtol=0)
    assert voxel_map.conflicted_mask()[conflict]
    everywhere = _view(voxel_map, roi, origin, [[1, 0, 0]], replace(config, apply_unknown_decay_only_in_roi=False))
    assert _value(everywhere, 100) == pytest.approx(0.92 ** 40, abs=1e-7)

    soft_ones = _view(voxel_map, roi, origin, [[1, 0, 0]], replace(config, unknown_transmittance=1.0))
    r1 = _view(voxel_map, roi, origin, [[1, 0, 0]], VisibilityConfig(model="r1"))
    np.testing.assert_array_equal(soft_ones.visibility_local, r1.visibility_local)

    roi.eval_roi_mask[104, 80, 30] = False
    with_hole = _view(voxel_map, roi, origin, [[1, 0, 0]], config)
    assert _value(with_hole, 104) == 0.0
    assert _value(with_hole, 105) == pytest.approx(0.92 ** 4, abs=1e-7)


def test_r2_arrival_first_hit_normalization_and_cutoff():
    voxel_map, ten_cells = _map_and_roi((20, 30))
    origin = _origin_on_x_face(voxel_map, 20)
    no_cutoff = VisibilityConfig(model="R2", transmission_cutoff=0, valid_depth_range=(0, 1.50))
    exact = _view(voxel_map, ten_cells, origin, [[1, 0, 0]], no_cutoff, stats=True)
    stats = exact.ray_statistics
    assert stats.steps[0] == 10
    assert _value(exact, 20) == 1  # Arrival T, while q at this cell is 0.5.
    np.testing.assert_allclose(exact.visibility_local[:, 0, 0], 0.5 ** np.arange(10), atol=1e-7, rtol=0)
    assert stats.transmission_end[0] == pytest.approx(0.5 ** 10, abs=1e-12)
    assert stats.hit_probability_sum[0] == pytest.approx(1 - 0.5 ** 10, abs=1e-12)
    assert abs(stats.hit_probability_sum[0] + stats.transmission_end[0] - 1.0) < 1e-6

    long_roi = _roi(voxel_map, ((20, 55), (80, 81), (30, 31)))
    truncated = _view(voxel_map, long_roi, origin, [[1, 0, 0]], replace(no_cutoff, transmission_cutoff=1e-4), stats=True)
    assert truncated.ray_statistics.steps[0] == 14
    assert _value(truncated, 33) == pytest.approx(0.5 ** 13, abs=1e-12)
    assert _value(truncated, 34) == 0
    assert truncated.ray_statistics.transmission_end[0] == pytest.approx(0.5 ** 14, abs=1e-12)

    # An occupied semantic cell still contributes its measured p, not a hard stop in R2.
    _hit(voxel_map, (20, 80, 30))
    mixed = _view(voxel_map, ten_cells, origin, [[1, 0, 0]], no_cutoff, stats=True)
    assert _value(mixed, 21) == pytest.approx(0.2, abs=1e-7)
    assert abs(mixed.ray_statistics.hit_probability_sum[0] + mixed.ray_statistics.transmission_end[0] - 1) < 1e-6


def test_multi_ray_max_aggregation_uses_larger_arrival():
    voxel_map, roi = _map_and_roi((50, 95))
    _free(voxel_map, (slice(71, 95), 80, 30))
    left, right = [_origin_on_x_face(voxel_map, x) for x in (20, 115)]
    config = VisibilityConfig()
    attenuated = _view(voxel_map, roi, left, [[1, 0, 0]], config)
    clear = _view(voxel_map, roi, right, [[-1, 0, 0]], config)
    both = _view(voxel_map, roi, [left, right], [[1, 0, 0], [-1, 0, 0]], config)
    assert 0 < _value(attenuated, 70) < _value(clear, 70) == 1
    np.testing.assert_array_equal(both.visibility_local,
                                  np.maximum(attenuated.visibility_local, clear.visibility_local))
    assert both.visibility_local.dtype == np.float32


def test_min_depth_blocks_scoring_but_preserves_earlier_blockers():
    voxel_map, roi = _map_and_roi((20, 90))
    config = VisibilityConfig(model="R1", non_target_dilation_voxels=0)
    origin = _origin_on_x_face(voxel_map, 20)
    unblocked = _view(voxel_map, roi, origin, [[1, 0, 0]], config)
    assert _value(unblocked, 33) == 0  # This cell is entirely closer than 0.10 m.
    assert _value(unblocked, 44) == 1
    _hit(voxel_map, (33, 80, 30))
    blocked = _view(voxel_map, roi, origin, [[1, 0, 0]], config)
    assert _value(blocked, 33) == 0 and _value(blocked, 44) == 0


@pytest.mark.parametrize("model", ["R1", "R1_soft", "R2"])
def test_roi_preclip_matches_full_traversal_with_blockers_outside_roi(model):
    voxel_map, roi = _map_and_roi((60, 100), (75, 86), (30, 33))
    _hit(voxel_map, (43, 80, 30))  # Blocks before entering the evaluation box.
    _hit(voxel_map, (72, 81, 30))
    # Make the shared ROI mask nonrectangular, as in real tabletop scenes.
    roi.eval_roi_mask[85:88, 79, 30] = False
    origins = [_origin_on_x_face(voxel_map, 4, y, z) for y, z in ((80, 30), (85, 31), (70, 30), (75, 30))]
    origins.append(voxel_map.grid_to_world([-15, 85, 31]))
    directions = [[1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0.075, 0.025], [1, 0, 0]]
    config = VisibilityConfig(model=model, non_target_dilation_voxels=0, transmission_cutoff=0)
    clipped = _view(voxel_map, roi, origins, directions, config, device="auto")
    full = _view(voxel_map, roi, origins, directions, replace(config, roi_preclip=False), device="auto")
    assert clipped.visibility_local.shape == (40, 11, 3)
    assert clipped.rays_in_roi == full.rays_in_roi == clipped.rays_traced == 4
    assert full.rays_traced == 5
    assert np.any(full.visibility_local)
    np.testing.assert_allclose(clipped.visibility_local, full.visibility_local, atol=1e-6, rtol=0)
    if model != "R2":
        assert _value(clipped, 71) == 0


def test_benchmark_75_real_candidates_r1_soft():
    import torch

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
    config_path = PROJECT_ROOT / "config/probabilistic_nbv.yaml"
    profile = yaml.safe_load(config_path.read_text())
    pool = load_candidate_pool(config_path)
    capture_pose = next(c.T_base_cam for c in pool.candidates if (c.tilt_deg, c.azimuth_deg) == (20, 0))
    voxel_map = VoxelMap.from_candidate_pool(pool)
    update_from_depth_image(voxel_map, depth, intrinsics, capture_pose, target_mask=visible, non_target_mask=~visible)
    rows, cols = np.nonzero(visible & np.isfinite(depth) & (depth >= 0.10) & (depth <= 1.50))
    z = depth[rows, cols]
    camera_points = np.column_stack(((cols - intrinsics["cx"]) * z / intrinsics["fx"],
                                     (rows - intrinsics["cy"]) * z / intrinsics["fy"], z))
    points = camera_points @ capture_pose[:3, :3].T + capture_pose[:3, 3]
    roi = build_target_region(voxel_map, points, capture_pose, intrinsics, visible)
    rays = generate_virtual_camera_rays(intrinsics, profile["scoring"]["full_resolution_wh"])
    assert len(pool.candidates) == 75 and rays.resolution_wh == (160, 90)
    config = VisibilityConfig(model=profile["raycast"]["model"],
                              unknown_transmittance=profile["raycast"]["unknown_transmittance"],
                              max_ray_distance=profile["raycast"]["max_ray_distance"])
    assert config.model == "R1_soft" and config.roi_preclip
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = perf_counter()
    results = compute_views_visibility(voxel_map, roi, (c.T_base_cam for c in pool.candidates), rays, config=config)
    elapsed = perf_counter() - start
    before = sum(view.rays_total for view in results)
    after = sum(view.rays_in_roi for view in results)
    assert before == 1_080_000 and 0 < after < before
    assert all(view.rays_in_roi == view.rays_traced for view in results)
    assert any(np.any(view.visibility_local) for view in results)
    assert all(view.device.startswith("cuda" if torch.cuda.is_available() else "cpu") for view in results)
    print(f"\nFull-75 Orbbec R1_soft: device={results[0].device}, resolution=160x90, views={len(results)}, "
          f"rays_before={before:,}, rays_in_roi={after:,} ({after / before:.2%}), "
          f"total={elapsed:.3f}s, mean_per_view={elapsed * 1000 / len(results):.2f}ms")


def test_160x90_shadow_buffer_covers_continuous_5mm_wall():
    from real_nero_grasp.probabilistic_nbv.visibility import _shadow_mask

    voxel = VoxelMap([0, 0, 0], [0, 0, 1, 0])
    wall = np.zeros(voxel.shape, bool)
    wall[65:95, 65:95, 20] = True
    pose = np.eye(4)
    pose[:3, 3] = [0., 0., -.4]
    roi = np.ones((16, 16, 8), bool)
    intr = (700., 700., 639.5, 359.5, 1280, 720)
    shadow = _shadow_mask(voxel, wall, roi, np.array([72, 72, 18]), [pose], intr)
    assert not shadow[:, :, :3].any()
    assert shadow[:, :, 4:].all()
