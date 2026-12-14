"""Integrate reliable, single-frame optical depth into the voxel grid."""

from collections.abc import Mapping
from math import prod

import numpy as np

from .camera_pose import validate_se3
from .voxel_map import SemanticLabel


P_PRIOR = 0.50
P_HIT = 0.80
P_MISS = 0.30
P_MIN = 0.02
P_MAX = 0.98
SURFACE_GUARD_DISTANCE_M = 0.005


def _logit(p):
    return np.float32(np.log(p / (1 - p)))


L_HIT = _logit(P_HIT) - _logit(P_PRIOR)
L_MISS = _logit(P_MISS) - _logit(P_PRIOR)
L_MIN = _logit(P_MIN)
L_MAX = _logit(P_MAX)


def _pinhole_intrinsics(intrinsics):
    if isinstance(intrinsics, Mapping):
        fx, fy, cx, cy = (float(intrinsics[key]) for key in ("fx", "fy", "cx", "cy"))
    else:
        matrix = np.asarray(intrinsics, dtype=float)
        if matrix.shape != (3, 3):
            raise ValueError("intrinsics must be a pinhole mapping or 3x3 matrix")
        fx, fy, cx, cy = matrix[0, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2]
    if not np.isfinite([fx, fy, cx, cy]).all() or fx <= 0 or fy <= 0:
        raise ValueError("intrinsics must be finite with positive focal lengths")
    return fx, fy, cx, cy


def update_from_depth_image(voxel_map, depth_m, intrinsics, T_base_cam, *,
                            valid_depth_range=(0.10, 1.50), target_mask=None,
                            non_target_mask=None, T_reg=None):
    """Integrate aligned optical-Z metres. Return (occupied_count, free_count).

    T_reg must be the rigid correction shared by the entire input frame and
    its camera, for example a scene registration. A target-only correction is
    inappropriate for rays carrying both target and background measurements.
    """
    depth = np.asarray(depth_m)
    if depth.ndim != 2:
        raise ValueError("depth_m must be a two-dimensional depth image")
    lo, hi = valid_depth_range
    if not np.isfinite([lo, hi]).all() or not 0 <= lo <= hi:
        raise ValueError("invalid depth range in metres")
    fx, fy, cx, cy = _pinhole_intrinsics(intrinsics)
    pose = validate_se3(T_base_cam, "T_base_cam")
    if T_reg is not None:
        pose = validate_se3(T_reg, "T_reg") @ pose

    masks = []
    for mask in (target_mask, non_target_mask):
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            if mask.shape != depth.shape:
                raise ValueError("semantic masks must have the same shape as depth_m")
        masks.append(mask)
    rows, cols = np.nonzero(np.isfinite(depth) & (depth > 0) & (depth >= lo) & (depth <= hi))
    z = depth[rows, cols]
    points_cam = np.column_stack(((cols - cx) * z / fx, (rows - cy) * z / fy, z))
    origin = pose[:3, 3]
    points_base = np.einsum("ij,kj->ik", points_cam, pose[:3, :3]) + origin

    # A bit set represents semantic evidence, including overlap between masks.
    label_bits = None
    if any(mask is not None for mask in masks):
        label_bits = np.zeros(len(z), dtype=np.uint8)
        for label, mask in zip((SemanticLabel.TARGET, SemanticLabel.NON_TARGET), masks):
            if mask is not None:
                label_bits[mask[rows, cols]] |= 1 << label
    return _integrate_frame(voxel_map, points_base, origin, label_bits)


def update_from_registered_points(voxel_map, points_base, camera_origin_base, *, point_labels=None):
    """Integrate one frame of endpoints and its camera origin in the same base frame."""
    points = np.asarray(points_base, dtype=float)
    origin = np.asarray(camera_origin_base, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_base must have shape (N, 3)")
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("camera_origin_base must be a finite XYZ vector")
    label_bits = None
    if point_labels is not None:
        labels = np.asarray(point_labels)
        if labels.shape != (len(points),) or not np.isin(labels, list(SemanticLabel)).all():
            raise ValueError("point_labels must provide one valid semantic label per point")
        labels = labels.astype(np.uint8)
        label_bits = np.where(labels == SemanticLabel.UNKNOWN, 0, 1 << labels).astype(np.uint8)

    valid = np.isfinite(points).all(axis=1) & np.any(points != origin, axis=1)
    return _integrate_frame(voxel_map, points[valid], origin, None if label_bits is None else label_bits[valid])


def _deduplicate_endpoints(indices, label_bits):
    """Keep one original ray per endpoint cell, even when the cell is outside the map."""
    minimum = indices.min(axis=0)
    span = tuple(int(high) - int(low) + 1 for high, low in zip(indices.max(axis=0), minimum))
    if prod(span) <= np.iinfo(np.int64).max:
        x, y, z = indices.T - minimum[:, None]
        keys = (x * span[1] + y) * span[2] + z
        axis = None
    else:
        keys = indices
        axis = 0
    if label_bits is None:
        _, first = np.unique(keys, axis=axis, return_index=True)
        return first, None
    _, first, inverse = np.unique(keys, axis=axis, return_index=True, return_inverse=True)
    merged = np.zeros(len(first), dtype=np.uint8)
    np.bitwise_or.at(merged, inverse, label_bits)
    return first, merged


def _ray_free_voxels(voxel_map, origin, directions, distances):
    """Run DDA in batches of rays and mark cells before the protected surface band."""
    t_enter, t_exit, hit = voxel_map.ray_aabb_intersect(origin, directions)
    start = np.maximum(t_enter, 0.0)
    stop = np.minimum(t_exit, distances - SURFACE_GUARD_DISTANCE_M)
    usable = hit & (stop > start)
    free = np.zeros(voxel_map.log_odds.size, dtype=bool)
    if not np.any(usable):
        return free

    start, stop = start[usable], stop[usable]
    directions = directions[usable]
    size = voxel_map.resolution
    stride = np.array([voxel_map.shape[1] * voxel_map.shape[2], voxel_map.shape[2], 1])
    lower = np.asarray(voxel_map.bounds_min)
    entry = origin + start[:, None] * directions
    step = np.sign(directions).astype(np.int8)
    # Pick the cell just inside a face when entry lies exactly on a grid plane.
    cell = np.clip(np.floor((entry - lower) / size + step * 1e-10), 0, np.asarray(voxel_map.shape) - 1)
    flat = cell.astype(np.int64) @ stride
    next_face = lower + size * (cell + (step > 0))
    step_flat = step * stride
    edge_time = np.full(directions.shape, np.inf)
    interval = np.full(directions.shape, np.inf)
    np.divide(next_face - origin, directions, out=edge_time, where=step != 0)
    np.divide(size, np.abs(directions), out=interval, where=step != 0)
    edge_time = np.ascontiguousarray(edge_time.T)
    interval = np.ascontiguousarray(interval.T)
    step_flat = np.ascontiguousarray(step_flat.T)

    # The loop is over crossing layers, with all remaining rays advanced together.
    # Mark only cells whose traversal ends before the guard. A cell overlapping
    # the guard keeps its prior along this ray, even if partially traversed.
    eps = 1e-12
    while len(flat):
        t_next = np.minimum.reduce(edge_time, axis=0)
        free[flat[t_next <= stop + eps]] = True
        advance = t_next < stop - eps
        if not np.any(advance):
            break
        flat, stop = flat[advance], stop[advance]
        edge_time = edge_time.compress(advance, axis=1)
        interval = interval.compress(advance, axis=1)
        step_flat = step_flat.compress(advance, axis=1)
        crosses = edge_time <= t_next[advance] + eps
        flat += np.sum(step_flat * crosses, axis=0)
        np.add(edge_time, interval, out=edge_time, where=crosses)
    return free


def _accumulate(log_odds, evidence_count, obs_count, indices, increment):
    log_odds[indices] = np.clip(log_odds[indices] + increment, L_MIN, L_MAX)
    limit = np.iinfo(np.uint16).max
    evidence_count[indices] += evidence_count[indices] < limit
    obs_count[indices] += obs_count[indices] < limit


def _integrate_frame(voxel_map, points, origin, label_bits):
    if len(points) == 0:
        return 0, 0
    cell = voxel_map.world_to_grid(points)
    first, merged = _deduplicate_endpoints(cell, label_bits)
    cell = cell[first]
    inside = voxel_map.in_bounds(cell)
    occupied = np.ravel_multi_index(cell[inside].T, voxel_map.shape)
    vectors = points[first] - origin
    distances = np.linalg.norm(vectors, axis=1)
    free_mask = _ray_free_voxels(voxel_map, origin, vectors / distances[:, None], distances)
    free_mask[occupied] = False
    free = np.flatnonzero(free_mask)
    if not len(occupied) and not len(free):
        return 0, 0

    log_odds, obs = voxel_map.log_odds.ravel(), voxel_map.obs_count.ravel()
    _accumulate(log_odds, voxel_map.occ_count.ravel(), obs, occupied, L_HIT)
    _accumulate(log_odds, voxel_map.free_count.ravel(), obs, free, L_MISS)
    if merged is not None:
        bits = merged[inside]
        labelled = bits != 0
        labels = np.zeros(len(occupied), dtype=np.uint8)
        for label in (SemanticLabel.TARGET, SemanticLabel.NON_TARGET, SemanticLabel.TABLE):
            labels[bits == 1 << label] = label
        # One explicit label wins over unlabeled points. Conflicting labels in
        # the same cell and frame are left UNKNOWN while retaining the hit.
        voxel_map.semantic_label.ravel()[occupied[labelled]] = labels[labelled]
    voxel_map.version += 1
    return len(occupied), len(free)
