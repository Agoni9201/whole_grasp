import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest
import torch
import yaml

from real_nero_grasp.paths import PROJECT_ROOT
from real_nero_grasp.probabilistic_nbv import (
    BatchedDDA,
    batch_raycast_first_hit,
    compute_ray_bounds,
    generate_virtual_camera_rays,
    load_candidate_pool,
    trace_single_ray_dda,
    transform_rays_to_base,
)
from real_nero_grasp.probabilistic_nbv.sensor_model import update_from_depth_image
from real_nero_grasp.probabilistic_nbv.voxel_map import VoxelMap


CAPTURE = PROJECT_ROOT / "logs/2026-12-03_18-37-11_178828_p1787822/2026-12-03_18-37-23_971717"
CONFIG = PROJECT_ROOT / "config/probabilistic_nbv.yaml"


def _orbbec_intrinsics(capture: Path):
    meta_path = capture / "capture_meta.json"
    if not meta_path.is_file():
        pytest.skip("local Orbbec capture metadata is unavailable")
    meta = json.loads(meta_path.read_text())
    assert meta["backend"] == "orbbec" and meta["depth_unit"] == "metre"
    return {**meta["intrinsics"], "width": meta["width"], "height": meta["height"]}


def test_virtual_pixels_preserve_border_fov_and_optical_depth():
    intr = _orbbec_intrinsics(CAPTURE)
    assert (intr["width"], intr["height"]) == (1280, 720)
    for width, height in ((160, 90), (80, 45)):
        rays = generate_virtual_camera_rays(intr, (width, height))
        assert generate_virtual_camera_rays(dict(intr), (width, height)) is rays
        assert rays.dirs_cam.shape == (width * height, 3)
        assert rays.dirs_cam.dtype == rays.cos_z.dtype == np.float32
        assert not rays.dirs_cam.flags.writeable
        np.testing.assert_array_equal(rays.cos_z, rays.dirs_cam[:, 2])
        fx, fy, cx, cy = rays.intrinsics_virtual
        for count, original, focal, center, suffix in (
            (width, intr["width"], fx, cx, "x"), (height, intr["height"], fy, cy, "y"),
        ):
            f0, c0 = intr[f"f{suffix}"], intr[f"c{suffix}"]
            angle = np.arctan2(np.array([-0.5, count - 0.5]) - center, focal)
            expected = np.arctan2(np.array([-0.5, original - 0.5]) - c0, f0)
            np.testing.assert_allclose(angle, expected, atol=1e-14, rtol=0)

        u, v = (np.array([0, 0.0]) + 0.5) * np.array([1280 / width, 720 / height]) - 0.5
        expected = np.array([(u - intr["cx"]) / intr["fx"], (v - intr["cy"]) / intr["fy"], 1.0])
        np.testing.assert_allclose(rays.dirs_cam[0], expected / np.linalg.norm(expected), atol=1e-7, rtol=0)
        travel = 0.8
        pose = np.diag([-1.0, -1.0, 1.0, 1.0])
        pose[:3, 3] = [0.1, -0.2, 0.3]
        origin, base_dirs = transform_rays_to_base(pose, rays)
        assert origin.dtype == base_dirs.dtype == np.float32
        np.testing.assert_allclose(np.linalg.norm(base_dirs, axis=1), 1, atol=1e-7, rtol=0)
        base_endpoint = origin.astype(float) + travel * base_dirs[0]
        optical_z = (pose[:3, :3].T @ (base_endpoint - origin))[2]
        assert 0 < optical_z < travel
        assert optical_z == pytest.approx(travel * rays.cos_z[0], abs=1e-7)


def _indices_and_times(path, voxel_map):
    cells = np.asarray([hit[:3] for hit in path])
    intervals = np.asarray([hit[3:] for hit in path])
    assert np.all(voxel_map.in_bounds(cells))
    assert len(np.unique(cells, axis=0)) == len(cells)
    assert np.all(intervals[:, 0] < intervals[:, 1])
    np.testing.assert_allclose(intervals[:-1, 1], intervals[1:, 0], atol=1e-12, rtol=0)
    return cells, intervals


def test_single_dda_axes_map_entry_half_open_faces_and_corner_ties():
    voxel_map = VoxelMap([0, 0, 0], [0, 0, 1, 0])
    origin = voxel_map.grid_to_world([80, 80, 65])
    path = trace_single_ray_dda(origin, [0, 0, -1], voxel_map, t_start=0.0, t_end=1.0)
    cells, times = _indices_and_times(path, voxel_map)
    np.testing.assert_array_equal(cells[:, 2], np.arange(59, -1, -1))
    np.testing.assert_array_equal(cells[:, :2], np.full((60, 2), 80))
    assert times[0, 0] == pytest.approx(origin[2] - voxel_map.bounds_max[2])
    assert times[-1, 1] == pytest.approx(origin[2] - voxel_map.bounds_min[2])

    for indices, direction, expected in (
        ([-2, -2, 10], [1, 1, 0], np.column_stack((np.arange(160), np.arange(160), np.full(160, 10)))),
        ([-2, -2, -2], [1, 1, 1], np.tile(np.arange(60)[:, None], (1, 3))),
    ):
        origin = voxel_map.grid_to_world(indices)
        path = trace_single_ray_dda(origin, direction, voxel_map, t_start=0.0, t_end=2.0)
        cells, _ = _indices_and_times(path, voxel_map)
        np.testing.assert_array_equal(cells, expected)

    # Parallel along a grid face chooses its half-open cell. Moving negatively
    # from an exact face chooses the cell into which the ray travels.
    origin = np.asarray(voxel_map.bounds_min) + [0.4, 0.4, 0.1525]
    path = trace_single_ray_dda(origin, [-1, 0, 0], voxel_map, t_start=0.0, t_end=0.010)
    assert [entry[:3] for entry in path] == [(79, 80, 30), (78, 80, 30)]
    assert path[0][3] == 0.0 and path[-1][4] == pytest.approx(0.010)
    assert trace_single_ray_dda([voxel_map.bounds_max[0], 0, 0.4], [0, 0, -1], voxel_map,
                                t_start=0.0, t_end=1.0) == []
    assert trace_single_ray_dda([0.5, 0.5, 0.4], [0, 0, -1], voxel_map, t_start=0.0, t_end=1.0) == []


def test_tilted_table_clipping_preserves_blockers_before_min_optical_depth():
    voxel_map = VoxelMap([0, 0, 0], [0.2, -0.1, 1.0, -0.10])
    origin = voxel_map.grid_to_world([85, 75, 55])
    dirs = np.array([[0, 0, -1], [0.5, 0, -np.sqrt(0.75)]])
    cos_z = -dirs[:, 2]
    bounds = compute_ray_bounds(origin, dirs, voxel_map, cos_z=cos_z)
    assert bounds.valid_mask.all()
    np.testing.assert_array_equal(bounds.t_traverse_start, [0, 0])
    np.testing.assert_allclose(bounds.t_score_min, 0.10 / cos_z)
    np.testing.assert_allclose(bounds.t_score_max, 1.2)
    expected = -voxel_map.table_plane.signed_height(origin) / (dirs @ voxel_map.table_plane.normal)
    np.testing.assert_allclose(bounds.t_table, expected)
    np.testing.assert_allclose(bounds.t_traverse_end, expected)
    for i, direction in enumerate(dirs):
        path = trace_single_ray_dda(origin, direction, voxel_map, t_start=bounds.t_traverse_start[i],
                                    t_end=bounds.t_traverse_end[i])
        exits = np.asarray([step[4] for step in path])
        heights = voxel_map.table_plane.signed_height(origin + exits[:, None] * direction)
        assert np.min(heights) >= -1e-12 and abs(heights[-1]) < 1e-12

    mask = np.zeros(voxel_map.shape, dtype=bool)
    mask[85, 75, 50] = True
    result = batch_raycast_first_hit(origin, dirs, voxel_map, mask,
                                     t_start=bounds.t_traverse_start, t_end=bounds.t_traverse_end, device="cpu")
    assert result.hit_mask[0]
    np.testing.assert_array_equal(result.hit_indices[0], [85, 75, 50])
    assert 0 < result.t_hit[0] * cos_z[0] < 0.10

    # Optical Z limits are converted to distances on an angled ray.
    short = compute_ray_bounds(origin, dirs, voxel_map, cos_z=cos_z,
                               max_ray_distance=0.25, valid_depth_range=(0.02, 0.08))
    np.testing.assert_allclose(short.t_traverse_end, 0.08 / cos_z)
    assert short.t_traverse_start[1] == 0


def test_batched_frontier_supports_individual_ray_termination():
    voxel_map = VoxelMap([0, 0, 0], [0, 0, 1, 0])
    origins = voxel_map.grid_to_world([[80, 80, 25], [80, 90, 25]])
    directions = [[1, 0, 0], [0, 0, -1]]
    dda = BatchedDDA(origins, directions, voxel_map, t_start=0.0, t_end=[0.020, 0.011], device="cpu")
    first = dda.current()
    np.testing.assert_array_equal(first.ray_indices.numpy(), [0, 1])
    np.testing.assert_array_equal(first.voxel_indices.numpy(), [[80, 80, 25], [80, 90, 25]])
    np.testing.assert_allclose(first.t_exit.numpy(), [0.0025, 0.0025])
    dda.advance(stop=torch.tensor([True, False]))
    second = dda.current()
    np.testing.assert_array_equal(second.ray_indices.numpy(), [1])
    np.testing.assert_array_equal(second.voxel_indices.numpy(), [[80, 90, 24]])
    dda.advance()
    np.testing.assert_allclose(dda.current().t_exit.numpy(), [0.011])
    dda.advance()
    assert dda.current() is None
    np.testing.assert_array_equal(first.voxel_indices.numpy(), [[80, 80, 25], [80, 90, 25]])


def test_almost_parallel_ray_does_not_cross_a_nearby_face_early():
    voxel_map = VoxelMap([0, 0, 0], [0, 0, 1, 0])
    origin = [1e-13, 0, voxel_map.grid_to_world([80, 80, 30])[2]]
    direction = [-1e-14, 1, 0]
    path = trace_single_ray_dda(origin, direction, voxel_map, t_start=0, t_end=0.01)
    assert [entry[:3] for entry in path] == [(80, 80, 30), (80, 81, 30)]
    blocking = np.zeros(voxel_map.shape, dtype=bool)
    blocking[79, 80, 30] = True
    blocking[80, 81, 30] = True
    hit = batch_raycast_first_hit(origin, [direction], voxel_map, blocking, t_start=0, t_end=0.01, device="cpu")
    np.testing.assert_array_equal(hit.hit_indices[0], [80, 81, 30])
    assert hit.t_hit[0] == pytest.approx(0.005)
    assert hit.steps[0] == 2


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
])
def test_batch_first_hit_matches_reference_on_random_and_boundary_rays(device):
    voxel_map = VoxelMap([0, 0, 0], [0.02, 0.01, 1, 0])
    rng = np.random.default_rng(20261207)
    origins = rng.uniform([-0.7, -0.7, 0.01], [0.7, 0.7, 0.7], size=(100, 3))
    targets = rng.uniform([-0.4, -0.4, 0.01], [0.4, 0.4, 0.29], size=(100, 3))
    directions = targets - origins
    origins = np.vstack((origins, voxel_map.grid_to_world([[-2, -2, -2], [80, 80, 65], [40, 40, 40]]),
                         [0.4, 0, 0.40]))
    directions = np.vstack((directions, [[1, 1, 1], [0, 0, -1], [1, 0, 0], [0, 0, -1]]))
    start = np.r_[rng.uniform(0, 0.15, size=100), [0.0, 0.0, 0.0, 0.0]]
    end = np.r_[rng.uniform(0.10, 1.0, size=100), [2.0, 1.0, 0.02, 1.0]]
    blocking = rng.random(voxel_map.shape) < 0.012
    blocking[20, 20, 20] = True
    blocking[40, 40, 40] = True
    result = batch_raycast_first_hit(origins, directions, voxel_map, blocking, t_start=start, t_end=end, device=device)
    assert result.device.startswith(device)
    assert 0 < result.hit_mask.sum() < len(origins)
    assert result.t_hit[-2] == 0.0
    for i, (origin, direction) in enumerate(zip(origins, directions)):
        path = trace_single_ray_dda(origin, direction, voxel_map, t_start=start[i], t_end=end[i])
        first = next(((n, entry) for n, entry in enumerate(path, start=1) if blocking[entry[:3]]), None)
        if first is None:
            np.testing.assert_array_equal(result.hit_indices[i], [-1, -1, -1])
            assert np.isposinf(result.t_hit[i])
            assert result.steps[i] == len(path)
        else:
            count, entry = first
            np.testing.assert_array_equal(result.hit_indices[i], entry[:3])
            assert result.t_hit[i] == pytest.approx(entry[3], abs=1e-11, rel=0)
            assert result.steps[i] == count


def test_benchmark_75_real_candidates_full_resolution():
    intrinsics = _orbbec_intrinsics(CAPTURE)
    depth_path = CAPTURE / "depth_m.npy"
    if not depth_path.is_file():
        pytest.skip("local Orbbec depth archive is unavailable")
    depth = np.load(depth_path, allow_pickle=False)
    assert depth.shape == (720, 1280)
    config = yaml.safe_load(CONFIG.read_text())
    assert config["scoring"]["mode"] == "full"
    assert config["raycast"]["resolutions_wh"] == [[80, 45], [160, 90]]
    resolution = tuple(config["scoring"]["full_resolution_wh"])
    assert resolution == (160, 90)
    assert config["raycast"]["max_ray_distance"] == 1.2
    pool = load_candidate_pool(CONFIG)
    assert len(pool.candidates) == 75
    voxel_map = VoxelMap.from_candidate_pool(pool)
    capture_candidate = next(c for c in pool.candidates if (c.tilt_deg, c.azimuth_deg) == (20, 0))
    hits, misses = update_from_depth_image(voxel_map, depth, intrinsics, capture_candidate.T_base_cam)
    assert hits > 0 and misses > 0
    device = "cuda" if torch.cuda.is_available() else "cpu"
    blocking = torch.as_tensor(voxel_map.occupied_mask(), device=device)
    rays = generate_virtual_camera_rays(intrinsics, resolution)
    if device == "cuda":
        torch.cuda.synchronize()
    start = perf_counter()
    ray_count = hit_count = 0
    for candidate in pool.candidates:
        origin, directions = transform_rays_to_base(candidate.T_base_cam, rays)
        bounds = compute_ray_bounds(origin, directions, voxel_map, cos_z=rays.cos_z,
                                    max_ray_distance=config["raycast"]["max_ray_distance"])
        result = batch_raycast_first_hit(origin, directions, voxel_map, blocking, device="auto",
                                         t_start=bounds.t_traverse_start, t_end=bounds.t_traverse_end)
        assert result.device.startswith(device)
        assert np.all(result.t_hit[result.hit_mask] <= bounds.t_traverse_end[result.hit_mask])
        ray_count += len(result.t_hit)
        hit_count += np.count_nonzero(result.hit_mask)
    total = perf_counter() - start
    assert ray_count == 1_080_000
    assert 0 < hit_count < ray_count
    print(f"\nFull-75 Orbbec raycast: device={result.device}, resolution={resolution[0]}x{resolution[1]}, "
          f"views={len(pool.candidates)}, rays={ray_count:,}, hits={hit_count:,}, "
          f"total={total:.3f}s, mean_per_view={total * 1000 / len(pool.candidates):.2f}ms")


@pytest.mark.parametrize("width,height", [(1280, 720), (640, 360)])
def test_tiered_pixels_are_unique_and_nested(width, height):
    intr = dict(width=width, height=height, fx=700, fy=710, cx=width/2-.5, cy=height/2-.5)
    rays = generate_virtual_camera_rays(intr, sampling="tiered")
    np.testing.assert_array_equal(rays.cos_z, rays.dirs_cam[:, 2])
    xy = rays.dirs_cam[:, :2] / rays.cos_z[:, None] * [700, 710] + [intr["cx"], intr["cy"]]
    np.testing.assert_allclose(xy, xy.round(), atol=1e-4)
    pixels = xy.round().astype(int)
    assert len(np.unique(pixels, axis=0)) == len(xy)
    assert np.all((pixels >= 0) & (pixels < [width, height]))
    assert 14500 < len(xy) < 16000
    radius = np.max(abs((2*pixels+1)/[width,height]-1), axis=1)
    for lo, hi, step in [(0,.5,5), (.5,.75,8), (.75,1.,16)]:
        ring = pixels[(radius >= lo) & (radius < hi)]
        for axis in (0, 1):
            delta = np.diff(np.unique(ring[:,axis]))
            assert abs(delta.mean() - step * width/1280) < .05
