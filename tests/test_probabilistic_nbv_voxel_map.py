import json
from time import perf_counter

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from real_nero_grasp.paths import PROJECT_ROOT
from real_nero_grasp.probabilistic_nbv import load_candidate_pool
from real_nero_grasp.probabilistic_nbv.entropy import binary_entropy, effective_entropy
from real_nero_grasp.probabilistic_nbv.sensor_model import (
    update_from_depth_image,
    update_from_registered_points,
)
from real_nero_grasp.probabilistic_nbv.voxel_map import SemanticLabel, VoxelMap
from real_nero_grasp.table_plane import TablePlane


def _map():
    return VoxelMap([0, 0, 0], TablePlane.from_table_z(0.0))


def _vertical_ray(voxel_map, index):
    endpoint = voxel_map.grid_to_world(index)
    origin = np.r_[endpoint[:2], voxel_map.bounds_max[2] + 0.1]
    return origin, endpoint


def test_probability_log_odds_and_entropy():
    voxel_map = _map()
    hit, miss = (80, 80, 20), (80, 80, 25)
    origin, point = _vertical_ray(voxel_map, hit)
    hit_expected = [0.8000, 0.9412, 0.9800, 0.9800, 0.9800]
    free_expected = [0.3000, 0.1552, 0.0730, 0.0326, 0.0200]
    h_hit_expected = [0.7219, 0.3228, 0.1414, 0.1414, 0.1414]
    h_free_expected = [0.8813, 0.6227, 0.3770, 0.2074, 0.1414]
    for frame, (p_hit, p_free, h_hit, h_free) in enumerate(
        zip(hit_expected, free_expected, h_hit_expected, h_free_expected), start=1
    ):
        update_from_registered_points(voxel_map, [point], origin)
        p = voxel_map.probabilities()
        np.testing.assert_allclose([p[hit], p[miss]], [p_hit, p_free], atol=1e-3, rtol=0)
        np.testing.assert_allclose(binary_entropy([p[hit], p[miss]]), [h_hit, h_free], atol=1e-3, rtol=0)
        assert voxel_map.version == voxel_map.occ_count[hit] == voxel_map.free_count[miss] == frame
    np.testing.assert_allclose(binary_entropy([0, 0.5, 0.8, 0.3, 0.02, 0.98, 1]),
                               [0, 1, 0.7219, 0.8813, 0.1414, 0.1414, 0], atol=1e-4)


def test_map_bounds_index_conversion_and_batched_aabb():
    voxel_map = _map()
    assert voxel_map.shape == (160, 160, 60)
    assert voxel_map.resolution == 0.005
    assert voxel_map.frame == "base_link"
    assert voxel_map.log_odds.dtype == np.float32
    assert voxel_map.obs_count.dtype == voxel_map.occ_count.dtype == voxel_map.free_count.dtype == np.uint16
    assert voxel_map.semantic_label.dtype == np.uint8
    np.testing.assert_allclose(voxel_map.bounds_min, [-0.4, -0.4, -0.008])
    np.testing.assert_allclose(voxel_map.bounds_max, [0.4, 0.4, 0.292])
    indices = np.array([[0, 0, 0], [159, 159, 59], [80, 3, 12]])
    np.testing.assert_array_equal(voxel_map.world_to_grid(voxel_map.grid_to_world(indices)), indices)
    bounds = np.asarray([voxel_map.bounds_min, voxel_map.bounds_max])
    np.testing.assert_array_equal(voxel_map.in_bounds(voxel_map.world_to_grid(bounds)), [True, False])
    origins = [[0, 0, 0.4], [0, 0, 0.0], [0.4, 0, 0.4], [-0.4, 0, 0.4]]
    enter, leave, intersects = voxel_map.ray_aabb_intersect(origins, [0, 0, -1])
    np.testing.assert_allclose(enter[[0, 1, 3]], [0.108, -0.292, 0.108])
    np.testing.assert_allclose(leave[[0, 1, 3]], [0.408, 0.008, 0.408])
    np.testing.assert_array_equal(intersects, [True, True, False, True])


def test_outside_camera_clips_at_aabb_and_protects_surface_band():
    voxel_map = _map()
    hit = (80, 80, 39)
    origin, point = _vertical_ray(voxel_map, hit)
    assert not voxel_map.in_bounds(voxel_map.world_to_grid(origin))
    update_from_registered_points(voxel_map, [point], origin)
    p = voxel_map.probabilities()
    np.testing.assert_allclose(p[80, 80, [59, 41, 40, 39, 38]], [0.3, 0.3, 0.5, 0.8, 0.5], atol=1e-6)
    np.testing.assert_array_equal(voxel_map.free_count[80, 80, [59, 41, 40, 39, 38]], [1, 1, 0, 0, 0])
    assert voxel_map.occ_count[hit] == 1
    assert voxel_map.obs_count[80, 80, 40] == voxel_map.obs_count[80, 80, 38] == 0


def test_endpoint_outside_map_can_clear_traversed_cells():
    voxel_map = _map()
    origin, point = _vertical_ray(voxel_map, (80, 80, -5))
    assert update_from_registered_points(voxel_map, [point], origin) == (0, 60)
    assert voxel_map.free_mask()[80, 80].all()
    assert not voxel_map.occupied_mask().any()


def test_dda_corner_crossings_do_not_mark_edge_only_neighbors():
    voxel_map = _map()
    origin = voxel_map.grid_to_world([-2, -2, 10])
    point = voxel_map.grid_to_world([10, 10, 10])
    update_from_registered_points(voxel_map, [point], origin)
    np.testing.assert_array_equal(np.argwhere(voxel_map.free_count[:, :, 10]),
                                  np.column_stack((np.arange(9), np.arange(9))))
    assert voxel_map.occ_count[10, 10, 10] == 1


def test_frame_dedup_and_hit_priority_and_semantic_merge():
    voxel_map = _map()
    near, far = (80, 80, 39), (80, 80, 30)
    origin, point = _vertical_ray(voxel_map, near)
    far_point = voxel_map.grid_to_world(far)
    points = [point, point + [0.001, 0, 0], far_point]
    update_from_registered_points(voxel_map, points, origin, point_labels=[0, 1, 2])
    assert voxel_map.probabilities()[near] == pytest.approx(0.8)
    assert voxel_map.occ_count[near] == voxel_map.obs_count[near] == 1
    assert voxel_map.free_count[near] == 0
    assert voxel_map.semantic_label[near] == SemanticLabel.TARGET
    assert voxel_map.semantic_label[far] == SemanticLabel.NON_TARGET
    assert voxel_map.semantic_label[80, 80, 59] == SemanticLabel.UNKNOWN

    update_from_registered_points(voxel_map, points[:2], origin, point_labels=[1, 2])
    assert voxel_map.semantic_label[near] == SemanticLabel.UNKNOWN
    assert voxel_map.occ_count[near] == 2


def test_unobserved_and_conflicted_and_effective_entropy():
    voxel_map = _map()
    conflict, occupied, free, unknown = (80, 80, 39), (80, 80, 30), (80, 80, 55), (0, 0, 0)
    origin, point = _vertical_ray(voxel_map, conflict)
    update_from_registered_points(voxel_map, [point], origin)
    update_from_registered_points(voxel_map, [voxel_map.grid_to_world(occupied)], origin)
    assert not voxel_map.unobserved_mask()[conflict]
    assert voxel_map.conflicted_mask()[conflict]
    assert voxel_map.unobserved_mask()[unknown]
    assert not voxel_map.conflicted_mask()[unknown]
    assert not np.any(voxel_map.unobserved_mask() & voxel_map.conflicted_mask())
    assert voxel_map.occupied_mask()[occupied]
    assert voxel_map.free_mask()[free]
    raw = effective_entropy(voxel_map, zero_gain_for_known_free=False)
    effective = effective_entropy(voxel_map)
    assert effective[free] == 0.0 < raw[free]
    for index in (occupied, unknown, conflict):
        assert effective[index] == raw[index] > 0


def test_invalid_depth_and_rigid_registration_of_points_and_origin():
    voxel_map, reference = _map(), _map()
    K = {"fx": 100.0, "fy": 100.0, "cx": 0.0, "cy": 0.0}
    depth = np.array([[0, np.nan, np.inf], [-0.2, 0.099, 1.501]])
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[:3, 3] = [0.015, -0.04, 0.4]
    assert update_from_depth_image(voxel_map, depth, K, pose) == (0, 0)
    assert voxel_map.version == 0
    assert voxel_map.unobserved_mask().all()

    depth[1, 2] = 0.23
    T_reg = np.eye(4)
    T_reg[:3, :3] = Rotation.from_euler("xyz", [10, -5, 25], degrees=True).as_matrix()
    T_reg[:3, 3] = [0.034, -0.02, 0.016]
    target = depth == 0.23
    update_from_depth_image(voxel_map, depth, K, pose, T_reg=T_reg, target_mask=target)
    camera_point = [2 * 0.23 / 100, 1 * 0.23 / 100, 0.23, 1.0]
    registered_point = (T_reg @ (pose @ camera_point))[:3]
    registered_origin = (T_reg @ pose[:, 3])[:3]
    update_from_registered_points(reference, [registered_point], registered_origin,
                                  point_labels=[SemanticLabel.TARGET])
    assert np.count_nonzero(voxel_map.occ_count) == 1
    assert np.count_nonzero(voxel_map.free_count) > 0
    for field in ("log_odds", "obs_count", "occ_count", "free_count", "semantic_label"):
        np.testing.assert_array_equal(getattr(voxel_map, field), getattr(reference, field))


def test_reset_invalidates_version_and_counters_saturate():
    voxel_map = _map()
    hit = (80, 80, 39)
    origin, point = _vertical_ray(voxel_map, hit)
    voxel_map.obs_count[hit] = voxel_map.occ_count[hit] = np.iinfo(np.uint16).max
    update_from_registered_points(voxel_map, [point], origin, point_labels=[SemanticLabel.TABLE])
    assert voxel_map.occ_count[hit] == voxel_map.obs_count[hit] == np.iinfo(np.uint16).max
    assert voxel_map.semantic_label[hit] == SemanticLabel.TABLE
    voxel_map.reset()
    assert voxel_map.version == 2
    assert voxel_map.unobserved_mask().all()
    assert not any(array.any() for array in (
        voxel_map.log_odds, voxel_map.occ_count, voxel_map.free_count, voxel_map.semantic_label,
    ))


def test_table_mask_uses_calibrated_tilt():
    path = PROJECT_ROOT / "config/pipeline_orbbec.yaml"
    plane = TablePlane.from_plane(yaml.safe_load(path.read_text())["grasp"]["table_plane"])
    pool = load_candidate_pool(PROJECT_ROOT / "config/probabilistic_nbv.yaml")
    voxel_map = VoxelMap.from_candidate_pool(pool)
    all_indices = np.indices(voxel_map.shape, dtype=np.int16).reshape(3, -1).T
    expected = plane.signed_height(voxel_map.grid_to_world(all_indices)) < 0
    mask = voxel_map.table_below_mask()
    np.testing.assert_array_equal(mask.ravel(), expected)
    assert mask[:, :, 0].any() and not mask[:, :, 0].all()


def test_offline_real_orbbec_frame():
    capture = PROJECT_ROOT / "logs/2026-12-03_18-37-11_178828_p1787822/2026-12-03_18-37-23_971717"
    depth_path = capture / "depth_m.npy"
    metadata_path = capture / "capture_meta.json"
    if not depth_path.is_file() or not metadata_path.is_file():
        pytest.skip("local Orbbec capture archive is unavailable")
    depth = np.load(depth_path, allow_pickle=False)
    metadata = json.loads(metadata_path.read_text())
    assert depth.shape == (720, 1280)
    assert metadata["backend"] == "orbbec" and metadata["depth_unit"] == "metre"

    pool = load_candidate_pool(PROJECT_ROOT / "config/probabilistic_nbv.yaml")
    candidate = pool.candidates[0]  # Smallest available tilt, stable source-angle order.
    voxel_map = VoxelMap.from_candidate_pool(pool)
    assert not voxel_map.in_bounds(voxel_map.world_to_grid(candidate.T_base_cam[:3, 3]))
    start = perf_counter()
    hits, misses = update_from_depth_image(voxel_map, depth, metadata["intrinsics"], candidate.T_base_cam)
    elapsed = perf_counter() - start
    occupied = np.count_nonzero(voxel_map.occupied_mask())
    free = np.count_nonzero(voxel_map.free_mask())
    unknown = np.count_nonzero(voxel_map.unobserved_mask())
    print(f"\nOrbbec {depth.shape[1]}x{depth.shape[0]}, offline candidate "
          f"{candidate.tilt_deg:g}deg/{candidate.azimuth_deg:g}deg, update={elapsed:.3f}s, "
          f"occupied={occupied}, free={free}, unobserved={unknown}")
    assert 0 < hits == occupied < misses == free
    assert hits + misses + unknown == voxel_map.log_odds.size
    assert voxel_map.version == 1
