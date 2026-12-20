import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from real_nero_grasp.paths import PROJECT_ROOT
from real_nero_grasp.probabilistic_nbv import (
    GraspPotentialCandidate,
    GraspPotentialSnapshot,
    load_candidate_pool,
    load_nero_gripper_geometry,
    map_grasp_regions,
)
from real_nero_grasp.probabilistic_nbv.sensor_model import update_from_registered_points
from real_nero_grasp.probabilistic_nbv.voxel_map import VoxelMap


MASK_NAMES = ("left_contact_mask", "right_contact_mask", "closing_mask", "approach_mask")


def _map():
    return VoxelMap([0, 0, 0], [0, 0, 1, 0])


def _candidate(index, xyz=(0, 0, 0.142), *, score=0.75, rotation=None, opening=0.10):
    grasp = np.eye(4)
    grasp[:3, 3] = xyz
    if rotation is not None:
        grasp[:3, :3] = rotation
    pregrasp = grasp.copy()
    pregrasp[:3, 3] -= 0.05 * grasp[:3, 0]
    return GraspPotentialCandidate(index, score, grasp, pregrasp, opening, 0.02, True)


def _bounds(voxel_map, mask):
    points = voxel_map.grid_to_world(np.argwhere(mask))
    return points.min(axis=0), points.max(axis=0)


def _at(voxel_map, mask, xyz):
    index = voxel_map.world_to_grid(xyz)
    assert voxel_map.in_bounds(index)
    return mask[tuple(index)]


def test_nero_cad_axes_contact_padding_closing_sweep_and_rotated_pose():
    geometry = load_nero_gripper_geometry(0.10)
    assert geometry is load_nero_gripper_geometry(0.10)
    assert (geometry.tool_approach_axis, geometry.tcp_gripper_width_axis) == ("x", "z")
    left_inner = geometry.left_finger_bounds_m[1][2]
    right_inner = geometry.right_finger_bounds_m[0][2]
    assert left_inner < 0 < right_inner
    midpoint = (left_inner + right_inner) * 0.5
    assert right_inner - left_inner == pytest.approx(geometry.opening_m, abs=2e-6)
    geometry85 = load_nero_gripper_geometry(0.085)
    gap85 = geometry85.right_finger_bounds_m[0][2] - geometry85.left_finger_bounds_m[1][2]
    assert gap85 == pytest.approx(geometry85.opening_m, abs=2e-6)

    voxel_map, candidate = _map(), _candidate(0)
    tcp = candidate.T_base_tcp[:3, 3]
    result = map_grasp_regions(voxel_map, [candidate])
    assert result.mapped_candidate_count == 1
    for mask, plane in ((result.left_contact_mask, left_inner), (result.right_contact_mask, right_inner)):
        lo, hi = _bounds(voxel_map, mask)
        assert lo[2] >= tcp[2] + plane - 0.010 and hi[2] <= tcp[2] + plane + 0.010
        assert lo[2] < tcp[2] + plane - 0.005 and hi[2] > tcp[2] + plane + 0.005
    left_mid = np.mean(np.argwhere(result.left_contact_mask)[:, 2])
    right_mid = np.mean(np.argwhere(result.right_contact_mask)[:, 2])
    center_of_contact_bands = voxel_map.grid_to_world([0, 0, (left_mid + right_mid) / 2])[2]
    assert center_of_contact_bands == pytest.approx(tcp[2] + midpoint, abs=voxel_map.resolution / 2)

    close_lo, close_hi = _bounds(voxel_map, result.closing_mask)
    assert tcp[2] + left_inner <= close_lo[2] < close_hi[2] <= tcp[2] + right_inner
    assert _at(voxel_map, result.closing_mask, tcp + [0, 0, midpoint])
    assert not _at(voxel_map, result.approach_mask, tcp + [0, 0, midpoint])

    # At the left finger's width, the rear palm can also contribute to the sweep.
    left_box = geometry.left_finger_bounds_m
    z_finger = np.mean([left_box[0][2], left_box[1][2]])
    y_idx, z_idx = voxel_map.world_to_grid(tcp + [0, 0, z_finger])[1:]
    scan = voxel_map.grid_to_world(np.column_stack((np.arange(160), np.full(160, y_idx), np.full(160, z_idx)))) - tcp
    expected = np.zeros(160, dtype=bool)
    for lower, upper in (left_box, geometry.right_finger_bounds_m, *geometry.body_bounds_m):
        # The reference checks interval overlap for each part throughout the 50 mm translation.
        expected |= (scan[:, 0] <= upper[0]) & (scan[:, 0] + 0.05 >= lower[0]) & np.all(
            (scan[:, 1:] >= lower[1:]) & (scan[:, 1:] <= upper[1:]), axis=1
        )
    np.testing.assert_array_equal(result.approach_mask[:, y_idx, z_idx], expected)
    assert _at(voxel_map, result.approach_mask, tcp + [-0.150, 0, z_finger])
    assert not _at(voxel_map, result.approach_mask, tcp + [left_box[1][0] + 0.010, 0, z_finger])

    rotated = _candidate(1, rotation=Rotation.from_euler("z", 90, degrees=True).as_matrix())
    turned = map_grasp_regions(voxel_map, [rotated])
    for name in MASK_NAMES:
        original = getattr(result, name)
        np.testing.assert_array_equal(np.rot90(original, axes=(0, 1)), getattr(turned, name))


def test_overlap_is_maximum_and_uncovered_or_low_only_voxels_keep_own_values():
    voxel_map = _map()
    low = _candidate(0, score=0.45)
    high = _candidate(1, xyz=(0.03, 0.015, 0.142), score=0.85)
    low_mask = map_grasp_regions(voxel_map, [low]).grasp_roi_mask
    high_mask = map_grasp_regions(voxel_map, [high]).grasp_roi_mask
    result = map_grasp_regions(voxel_map, [high, low], aggregation="max")
    assert result.mapped_candidate_count == 2
    overlap = low_mask & high_mask
    low_only = low_mask & ~high_mask
    assert overlap.any() and low_only.any()
    assert (result.potential_grid[overlap] == np.float32(0.85)).all()
    assert (result.potential_grid[low_only] == np.float32(0.45)).all()
    assert (result.potential_grid[~(low_mask | high_mask)] == 0).all()
    np.testing.assert_array_equal(result.grasp_roi_mask, low_mask | high_mask)
    np.testing.assert_array_equal(result.grasp_roi_mask,
                                  np.logical_or.reduce([getattr(result, name) for name in MASK_NAMES]))
    occupied = np.argwhere(result.grasp_roi_mask)
    assert result.grasp_bbox_ijk == tuple(zip(occupied.min(axis=0), occupied.max(axis=0) + 1))


def test_calibrated_tilt_crops_every_mask_and_leaves_map_unchanged():
    pool = load_candidate_pool(PROJECT_ROOT / "config/probabilistic_nbv.yaml")
    voxel_map = VoxelMap.from_candidate_pool(pool)
    cx, cy, cz = pool.center_base_m
    update_from_registered_points(voxel_map, [[cx, cy, cz + 0.06]], [cx, cy, cz + 0.5])
    arrays = (voxel_map.log_odds, voxel_map.obs_count, voxel_map.occ_count, voxel_map.free_count, voxel_map.semantic_label)
    saved = [array.copy() for array in arrays]
    version = voxel_map.version
    candidate = _candidate(0, xyz=(cx, cy, cz + 0.007))
    result = map_grasp_regions(voxel_map, [candidate])
    below = voxel_map.table_below_mask()
    assert below.any() and result.mapped_candidate_count == 1
    assert (result.potential_grid[below] == 0).all()
    for name in ("grasp_roi_mask", *MASK_NAMES):
        assert not getattr(result, name)[below].any()
    for actual, before in zip(arrays, saved):
        np.testing.assert_array_equal(actual, before)
    assert voxel_map.version == version


@pytest.mark.parametrize("grasps", [[], GraspPotentialSnapshot(1, False, "inference_unavailable", 0, 0, (), 0)])
def test_no_candidates_returns_empty_regions(grasps):
    voxel_map = _map()
    result = map_grasp_regions(voxel_map, grasps)
    assert result.grasp_bbox_ijk is None and result.mapped_candidate_count == 0
    assert result.potential_grid.shape == voxel_map.shape and result.potential_grid.dtype == np.float32
    assert not result.potential_grid.any()
    for name in ("grasp_roi_mask", *MASK_NAMES):
        mask = getattr(result, name)
        assert mask.shape == voxel_map.shape and mask.dtype == np.bool_ and not mask.any()


def test_cad_clips_to_map_edges_and_rejects_nonaxial_pregrasp():
    voxel_map = _map()
    edge = map_grasp_regions(voxel_map, [_candidate(0, xyz=(0.399, 0.399, 0.142)),
                                        _candidate(1, xyz=(0.8, 0.8, 0.142))])
    assert edge.mapped_candidate_count == 1
    assert edge.grasp_bbox_ijk[0][1] == edge.grasp_bbox_ijk[1][1] == 160
    good = _candidate(2)
    shifted = good.T_base_pregrasp_tcp.copy()
    shifted[1, 3] += 0.01
    bad = GraspPotentialCandidate(good.candidate_index, good.score, good.T_base_tcp,
                                  shifted, good.opening_m, good.table_clearance_m, True)
    with pytest.raises(ValueError, match="retreat along"):
        map_grasp_regions(voxel_map, [bad])


def test_40_candidate_mapping_benchmark():
    voxel_map = _map()
    geometry = load_nero_gripper_geometry(0.10)  # Time mapping with the reusable CAD cache warm.
    candidates = [
        _candidate(i, xyz=(0.03 * (i % 5), 0.025 * (i % 7 - 3), 0.12 + 0.01 * (i % 3)),
                   score=0.35 + 0.015 * i,
                   rotation=Rotation.from_euler("zy", [9 * i, 5 * (i % 5 - 2)], degrees=True).as_matrix())
        for i in range(40)
    ]
    result = map_grasp_regions(voxel_map, candidates)
    counts = [np.count_nonzero(getattr(result, name)) for name in MASK_NAMES]
    assert all(count > 0 for count in counts)
    assert result.mapped_candidate_count == 40
    assert result.elapsed_s < 1.0
    print(f"\n{geometry.asset} CAD in TCP (mm):")
    for side, box in (("left", geometry.left_finger_bounds_m), ("right", geometry.right_finger_bounds_m)):
        lower, upper = np.asarray(box) * 1000
        print(f"  {side}: min={np.round(lower, 3).tolist()}, max={np.round(upper, 3).tolist()}, "
              f"length={upper[0] - lower[0]:.3f}, width-axis thickness={upper[2] - lower[2]:.3f}")
    print(f"40 candidates: elapsed={result.elapsed_s:.4f}s, bbox={result.grasp_bbox_ijk}, "
          f"left={counts[0]:,}, right={counts[1]:,}, closing={counts[2]:,}, approach={counts[3]:,}, "
          f"union={np.count_nonzero(result.grasp_roi_mask):,}")


def test_noisy_or_counts_each_grasp_once_and_saturates():
    voxel = _map()
    previous = 0.
    for count in (1, 3, 7, 20, 40):
        grasps = [_candidate(i) for i in range(count)]
        grasps.append(_candidate(count, xyz=(2., 2., 2.)))
        result = map_grasp_regions(voxel, grasps)
        assert result.total_candidate_score == count * .75
        expected = .6 * (1 - (1 - .43 * .75)**count)
        np.testing.assert_allclose(result.potential_grid[result.grasp_roi_mask], expected, atol=1e-7)
        assert not result.potential_grid[~result.grasp_roi_mask].any()
        assert previous < expected <= .60
        previous = expected
    assert previous == pytest.approx(.60, abs=1e-6)
