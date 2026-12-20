"""Virtual optical rays and ordered, memory-bounded voxel traversal."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from .camera_pose import validate_se3
from .target_region import _pinhole_with_size

if TYPE_CHECKING:
    from torch import Tensor


# Roundoff tolerances for grid-face entry and simultaneous edge crossings.
_FACE_EPS_CELLS = 1e-10
_CROSSING_EPS_M = 1e-12


@dataclass(frozen=True, slots=True, eq=False)
class VirtualCameraRays:
    resolution_wh: tuple[int, int]
    intrinsics_virtual: tuple[float, float, float, float]
    dirs_cam: np.ndarray
    cos_z: np.ndarray


def _tiered_pixels(width, height, steps):
    # Strides refer to a 1280 x 720 image. Snap rescaled centers to real pixels
    # before assigning rectangular rings, so small sensors never repeat a pixel.
    samples = []
    for step, inner, outer in zip(steps, (0., .5, .75), (.5, .75, 1.)):
        def axis(size, reference):
            stride = max(1., step * size / reference)
            return np.floor(np.arange(stride / 2, size, stride)).astype(int)

        x, y = np.meshgrid(axis(width, 1280), axis(height, 720))
        radius = np.maximum(abs((2*x+1)/width-1), abs((2*y+1)/height-1))
        keep = (radius >= inner) & (radius < outer)
        samples.append((x[keep], y[keep]))
    return tuple(np.concatenate(parts) for parts in zip(*samples))


@lru_cache(maxsize=8)
def _cached_camera_rays(fx, fy, cx, cy, width, height, virtual_w, virtual_h, sampling, steps):
    # Pixel coordinates use integer centers; image borders are at -0.5 and size-0.5.
    sx, sy = virtual_w / width, virtual_h / height
    fx_v, fy_v = fx * sx, fy * sy
    cx_v, cy_v = (cx + 0.5) * sx - 0.5, (cy + 0.5) * sy - 0.5
    if sampling == "uniform":
        u, v = np.meshgrid(np.arange(virtual_w), np.arange(virtual_h))
    else:
        x, y = _tiered_pixels(width, height, steps)
        u, v = (x + .5) * sx - .5, (y + .5) * sy - .5
    directions = np.column_stack(((u.ravel() - cx_v) / fx_v, (v.ravel() - cy_v) / fy_v, np.ones(u.size)))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    # Immutable storage keeps shared rays safe across candidates and callers.
    directions = np.frombuffer(directions.astype(np.float32).tobytes(), dtype=np.float32).reshape(-1, 3)
    return VirtualCameraRays((virtual_w, virtual_h), (fx_v, fy_v, cx_v, cy_v), directions, directions[:, 2])


def generate_virtual_camera_rays(intrinsics, resolution_wh=(160, 90), *, sampling: str = "uniform",
                                 tier_steps_px=(5, 8, 16)) -> VirtualCameraRays:
    """Sample pixel centers at the requested resolution with the original image FOV."""
    width, height = resolution_wh
    if (not isinstance(width, (int, np.integer)) or not isinstance(height, (int, np.integer))
            or min(width, height) <= 0):
        raise ValueError("resolution_wh must contain two positive integers")
    if sampling not in ("uniform", "tiered"):
        raise ValueError("sampling must be uniform or tiered")
    steps = tuple(tier_steps_px)
    if len(steps) != 3 or not all(isinstance(s, (int, np.integer)) and 0 < s <= 720 for s in steps):
        raise ValueError("tier_steps_px needs three positive pixel strides up to 720")
    return _cached_camera_rays(*_pinhole_with_size(intrinsics), int(width), int(height), sampling, steps)


def transform_rays_to_base(T_base_cam, rays_cam: VirtualCameraRays):
    """Return the base-frame camera origin and rotated unit rays, both float32."""
    pose = validate_se3(T_base_cam, "T_base_cam")
    directions = np.einsum("ij,kj->ik", rays_cam.dirs_cam, pose[:3, :3])
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return pose[:3, 3].astype(np.float32), directions.astype(np.float32)


@dataclass(frozen=True, slots=True, eq=False)
class RayBounds:
    t_aabb_enter: np.ndarray
    t_aabb_exit: np.ndarray
    t_table: np.ndarray
    t_traverse_start: np.ndarray
    t_traverse_end: np.ndarray
    t_score_min: np.ndarray
    t_score_max: np.ndarray
    valid_mask: np.ndarray


def _prepare_rays(origins_or_origin, dirs_base):
    dirs = np.asarray(dirs_base, dtype=np.float64)
    origins = np.asarray(origins_or_origin, dtype=np.float64)
    if dirs.ndim != 2 or dirs.shape[1] != 3:
        raise ValueError("dirs_base must have shape (N, 3)")
    if origins.shape != (3,) and origins.shape != dirs.shape:
        raise ValueError("origins must have shape (3,) or match dirs_base")
    origins = np.broadcast_to(origins, dirs.shape)
    length = np.linalg.norm(dirs, axis=1, keepdims=True)
    unit = np.divide(dirs, length, out=np.zeros_like(dirs), where=np.isfinite(length) & (length > 0))
    return origins, unit


def _ray_values(values, count, name):
    values = np.asarray(values, dtype=float)
    if values.shape not in ((), (count,)):
        raise ValueError(f"{name} must be scalar or have one value per ray")
    return np.broadcast_to(values, (count,))


def compute_ray_bounds(origin_base, dirs_base, voxel_map, *, cos_z, max_ray_distance=1.2,
                       valid_depth_range=(0.10, 1.50)) -> RayBounds:
    """Clip traversal by the AABB, tabletop and far limit; score only past min Z."""
    lo, hi = valid_depth_range
    if (not np.isfinite([lo, hi, max_ray_distance]).all() or not 0 <= lo <= hi
            or max_ray_distance <= 0):
        raise ValueError("expected ordered finite depth bounds and a positive ray distance")
    origins, dirs = _prepare_rays(origin_base, dirs_base)
    cos_z = _ray_values(cos_z, len(dirs), "cos_z")
    optical_forward = np.isfinite(cos_z) & (cos_z > 0) & (cos_z <= 1)
    t_score_min = np.full(len(dirs), np.inf)
    t_score_max = np.full(len(dirs), np.inf)
    np.divide(lo, cos_z, out=t_score_min, where=optical_forward)
    np.divide(hi, cos_z, out=t_score_max, where=optical_forward)
    t_score_max = np.minimum(t_score_max, max_ray_distance)

    t_enter, t_exit, aabb_hit = voxel_map.ray_aabb_intersect(origins, dirs)
    normal = np.asarray(voxel_map.table_plane.normal)
    height = voxel_map.table_plane.signed_height(origins)
    normal_speed = np.einsum("ij,j->i", dirs, normal)
    t_table = np.full(len(dirs), np.inf)
    np.divide(-height, normal_speed, out=t_table, where=(height >= 0) & (normal_speed < 0))
    start = np.maximum(t_enter, 0)
    end = np.minimum(np.minimum(t_exit, t_table), t_score_max)
    valid = aabb_hit & optical_forward & (height >= 0) & (end > start)
    return RayBounds(t_enter, t_exit, t_table, np.where(valid, start, 0), np.where(valid, end, 0),
                     t_score_min, t_score_max, valid)


def _clip_intervals(origins, dirs, voxel_map, t_start, t_end):
    enter, leave, hit = voxel_map.ray_aabb_intersect(origins, dirs)
    start = np.maximum(np.maximum(enter, 0), _ray_values(t_start, len(dirs), "t_start"))
    end = np.minimum(leave, _ray_values(t_end, len(dirs), "t_end"))
    valid = hit & (end > start)
    return start, end, valid


def _initial_cells(origins, dirs, start, voxel_map):
    grid = (origins + dirs * start[:, None] - voxel_map.bounds_min) / voxel_map.resolution
    nearest = np.rint(grid)
    near_face = np.abs(grid - nearest) <= _FACE_EPS_CELLS
    # Compare in ray distance near a face. A spatial bias alone can move an
    # almost parallel ray across a face it would never reach in this interval.
    face = np.asarray(voxel_map.bounds_min) + nearest * voxel_map.resolution
    face_t = np.full_like(grid, np.inf)
    moving = dirs != 0
    np.divide(face - origins, dirs, out=face_t, where=near_face & moving)
    at_entry = np.abs(start[:, None] - face_t) <= _CROSSING_EPS_M
    higher = np.where(dirs > 0, start[:, None] > face_t, start[:, None] < face_t)
    higher = np.where(at_entry, dirs > 0, higher)
    higher = np.where(moving, higher, origins >= face)
    cells = np.where(near_face, nearest - ~higher, np.floor(grid))
    return np.clip(cells, 0, np.asarray(voxel_map.shape) - 1).astype(np.int64)


def trace_single_ray_dda(origin_base, dir_base, voxel_map, *, t_start, t_end):
    """Reference DDA returning (ix, iy, iz, enter_m, exit_m) in traversal order."""
    origins, dirs = _prepare_rays(origin_base, np.asarray(dir_base)[None, :])
    start, end, valid = _clip_intervals(origins, dirs, voxel_map, t_start, t_end)
    if not valid[0]:
        return []
    cell = _initial_cells(origins, dirs, start, voxel_map)[0].tolist()
    origin = origins[0].tolist()
    t, limit = float(start[0]), float(end[0])
    size = voxel_map.resolution
    lower = voxel_map.bounds_min
    direction = dirs[0].tolist()
    steps = [1 if value > 0 else -1 if value < 0 else 0 for value in direction]

    def crossing(axis):
        if not steps[axis]:
            return float("inf")
        face = lower[axis] + (cell[axis] + (steps[axis] > 0)) * size
        return (face - origin[axis]) / direction[axis]

    edges = [crossing(axis) for axis in range(3)]
    result = []
    while all(0 <= index < length for index, length in zip(cell, voxel_map.shape)):
        next_t = min(edges)
        exit_t = min(next_t, limit)
        if exit_t > t:
            result.append((*cell, t, exit_t))
        if next_t >= limit - _CROSSING_EPS_M:
            break
        for axis in range(3):
            if edges[axis] <= next_t + _CROSSING_EPS_M:
                cell[axis] += steps[axis]
                edges[axis] = crossing(axis)
        t = max(t, next_t)
    return result


@dataclass(frozen=True, slots=True, eq=False)
class DDAStep:
    ray_indices: Tensor
    flat_indices: Tensor
    t_enter: Tensor
    t_exit: Tensor
    grid_shape: tuple[int, int, int]

    @property
    def voxel_indices(self) -> Tensor:
        stride = self.grid_shape[1] * self.grid_shape[2]
        x = self.flat_indices // stride
        y = (self.flat_indices % stride) // self.grid_shape[2]
        z = self.flat_indices % self.grid_shape[2]
        # Import lazily so camera-only callers do not initialize PyTorch.
        import torch
        return torch.stack((x, y, z), dim=1)


class BatchedDDA:
    """Current voxel frontier in torch; advance or stop any active ray in place.

    Call current() then advance(stop=...). stop is a boolean tensor in the
    order of the current frontier. Only per-ray state is stored.
    """

    def __init__(self, origins_or_origin, dirs_base, voxel_map, *, t_start, t_end, device="auto"):
        import torch

        self._torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.grid_shape = voxel_map.shape
        origins, dirs = _prepare_rays(origins_or_origin, dirs_base)
        self.ray_count = len(dirs)
        start, end, valid = _clip_intervals(origins, dirs, voxel_map, t_start, t_end)
        ray_ids = np.flatnonzero(valid)
        origins, dirs, start, end = origins[valid], dirs[valid], start[valid], end[valid]
        cells = _initial_cells(origins, dirs, start, voxel_map)
        steps = np.sign(dirs).astype(np.int64)
        stride = np.array([voxel_map.shape[1] * voxel_map.shape[2], voxel_map.shape[2], 1])
        faces = np.asarray(voxel_map.bounds_min) + (cells + (steps > 0)) * voxel_map.resolution
        edges = np.full(dirs.shape, np.inf)
        intervals = np.full(dirs.shape, np.inf)
        np.divide(faces - origins, dirs, out=edges, where=steps != 0)
        np.divide(voxel_map.resolution, np.abs(dirs), out=intervals, where=steps != 0)

        def to_device(array):
            return torch.as_tensor(np.ascontiguousarray(array), device=self.device)

        self._rays = to_device(ray_ids)
        self._flat = to_device(cells @ stride)
        self._enter = to_device(start)
        self._end = to_device(end)
        self._edge = to_device(edges.T)
        self._interval = to_device(intervals.T)
        self._step = to_device((stride * steps).T)

    def _next_crossing(self):
        minimum = self._torch.minimum
        return minimum(minimum(self._edge[0], self._edge[1]), self._edge[2])

    def current(self) -> DDAStep | None:
        if not self._rays.numel():
            return None
        t_exit = self._torch.minimum(self._next_crossing(), self._end)
        return DDAStep(self._rays, self._flat, self._enter, t_exit, self.grid_shape)

    def advance(self, stop=None):
        if not self._rays.numel():
            return
        torch = self._torch
        next_t = self._next_crossing()
        advance = next_t < self._end - _CROSSING_EPS_M
        if stop is not None:
            advance &= ~stop
        keep = torch.nonzero(advance, as_tuple=True)[0]
        if keep.numel() != self._rays.numel():
            self._rays = self._rays.index_select(0, keep)
            if not keep.numel():
                return
            self._flat = self._flat.index_select(0, keep)
            self._end = self._end.index_select(0, keep)
            self._edge = self._edge.index_select(1, keep)
            self._interval = self._interval.index_select(1, keep)
            self._step = self._step.index_select(1, keep)
            next_t = next_t.index_select(0, keep)
        self._enter = next_t
        tied_at = next_t + _CROSSING_EPS_M
        updated_edges = []
        for axis in range(3):
            crossed = self._edge[axis] <= tied_at
            self._flat = self._flat + self._step[axis] * crossed
            updated_edges.append(torch.where(crossed, self._edge[axis] + self._interval[axis], self._edge[axis]))
        self._edge = torch.stack(updated_edges)


@dataclass(frozen=True, slots=True, eq=False)
class BatchRaycastResult:
    hit_indices: np.ndarray
    t_hit: np.ndarray
    steps: np.ndarray
    device: str

    @property
    def hit_mask(self) -> np.ndarray:
        return self.hit_indices[:, 0] >= 0


def batch_raycast_first_hit(origins_or_origin, dirs_base, voxel_map, blocking_mask, *, t_start, t_end,
                            device="auto") -> BatchRaycastResult:
    """Find each first blocking cell using torch and return CPU result arrays.

    A miss has indices (-1, -1, -1) and t_hit=inf. Steps count visited cells,
    including the blocking cell. A ray starting inside a blocker hits at t_start.
    """
    import torch

    dda = BatchedDDA(origins_or_origin, dirs_base, voxel_map, t_start=t_start, t_end=t_end, device=device)
    blocked_grid = torch.as_tensor(blocking_mask, dtype=torch.bool, device=dda.device)
    if tuple(blocked_grid.shape) != voxel_map.shape:
        raise ValueError("blocking_mask must match voxel_map.shape")
    blocked_grid = blocked_grid.reshape(-1)
    flat_hit = torch.full((dda.ray_count,), -1, dtype=torch.int64, device=dda.device)
    hit_time = torch.full((dda.ray_count,), torch.inf, dtype=torch.float64, device=dda.device)
    steps = torch.zeros(dda.ray_count, dtype=torch.int32, device=dda.device)
    depth = 0
    while (frontier := dda.current()) is not None:
        depth += 1
        blocked = blocked_grid.index_select(0, frontier.flat_indices)
        blocked_rows = torch.nonzero(blocked, as_tuple=True)[0]
        blocked_rays = frontier.ray_indices.index_select(0, blocked_rows)
        flat_hit.index_copy_(0, blocked_rays, frontier.flat_indices.index_select(0, blocked_rows))
        hit_time.index_copy_(0, blocked_rays, frontier.t_enter.index_select(0, blocked_rows))
        steps.index_fill_(0, frontier.ray_indices, depth)
        dda.advance(stop=blocked)

    flat = flat_hit.cpu().numpy()
    hits = flat >= 0
    indices = np.full((dda.ray_count, 3), -1, dtype=np.int64)
    indices[hits] = np.column_stack(np.unravel_index(flat[hits], voxel_map.shape))
    return BatchRaycastResult(indices, hit_time.cpu().numpy(), steps.cpu().numpy(), str(dda.device))
