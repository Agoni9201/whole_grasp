"""Derive target-region and shared evaluation masks without updating the map."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt

from .camera_pose import validate_se3
from .voxel_map import SemanticLabel


@dataclass(frozen=True, slots=True, eq=False)
class TargetRegionResult:
    target_surface_mask: np.ndarray
    target_region_mask: np.ndarray
    eval_roi_mask: np.ndarray
    eval_bbox_ijk: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
    source: str
    fallback_reason: str | None
    depth_range_m: tuple[float, float] | None


def _finite_target_points(points, min_count):
    points = np.asarray(points, dtype=float)
    if not points.size:
        raise ValueError("target_points_base is empty")
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("target_points_base must have shape (N, 3)")
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < min_count:
        raise ValueError(f"target_points_base needs at least {min_count} finite XYZ points")
    return points


def _index_bbox(mask, padding_cells):
    indices = np.nonzero(mask)
    return tuple(
        (max(0, int(axis.min()) - padding_cells), min(size, int(axis.max()) + 1 + padding_cells))
        for axis, size in zip(indices, mask.shape)
    )


def _bbox_slices(bbox):
    return tuple(slice(lo, hi) for lo, hi in bbox)


def _centers_in_box(voxel_map, below_table, bounds_min, bounds_max):
    lower = np.maximum(voxel_map.world_to_grid(bounds_min), 0)
    upper = np.minimum(voxel_map.world_to_grid(bounds_max) + 1, voxel_map.shape)
    if np.any(lower >= upper):
        return np.empty((0, 3), dtype=np.int64), np.empty((0, 3))
    crop = _bbox_slices(zip(lower, upper))
    indices = np.argwhere(~below_table[crop]) + lower
    return indices, voxel_map.grid_to_world(indices)


def _pinhole_with_size(intrinsics):
    try:
        if isinstance(intrinsics, Mapping):
            values = [intrinsics[key] for key in ("fx", "fy", "cx", "cy", "width", "height")]
        else:
            values = [getattr(intrinsics, key) for key in ("fx", "fy", "cx", "cy", "width", "height")]
        fx, fy, cx, cy, width, height = np.asarray(values, dtype=float)
    except (KeyError, AttributeError, TypeError, ValueError) as error:
        raise ValueError("intrinsics must provide fx, fy, cx, cy, width and height") from error
    if (not np.isfinite([fx, fy, cx, cy, width, height]).all() or min(fx, fy, width, height) <= 0
            or width % 1 or height % 1):
        raise ValueError("intrinsics need finite values, positive focal lengths and integer image dimensions")
    return fx, fy, cx, cy, int(width), int(height)


def _frustum_indices(voxel_map, below_table, points, pose, intrinsics, mask,
                     percentiles, padding_front, padding_back, dilate_px):
    fx, fy, cx, cy, width, height = _pinhole_with_size(intrinsics)
    if mask.shape != (height, width):
        raise ValueError("amodal_mask shape must match the intrinsics image height and width")
    pose = validate_se3(pose, "T_base_cam")
    rotation, origin = pose[:3, :3], pose[:3, 3]
    z_target = (points - origin) @ rotation[:, 2]
    z_target = z_target[z_target > 0]
    if len(z_target) < 5:
        return None, None, "insufficient_positive_target_depth"
    z_low, z_high = np.percentile(z_target, percentiles)
    z_low, z_high = max(z_low - padding_front, 0.01), z_high + padding_back
    if z_high < z_low:
        return None, None, "empty_target_depth_interval"

    if dilate_px:
        # Measure distance in pixels of the 640 x 480 reference image.
        mask = distance_transform_edt(~mask, sampling=(480 / height, 640 / width)) <= dilate_px
    rows, cols = np.nonzero(mask)
    u, v, z = np.meshgrid([cols.min() - 0.5, cols.max() + 0.5],
                          [rows.min() - 0.5, rows.max() + 0.5], [z_low, z_high], indexing="ij")
    corners_cam = np.column_stack((((u - cx) * z / fx).ravel(), ((v - cy) * z / fy).ravel(), z.ravel()))
    corners_base = corners_cam @ rotation.T + origin
    indices, centers = _centers_in_box(voxel_map, below_table, corners_base.min(axis=0), corners_base.max(axis=0))

    # Project voxel centers into the correct optical frame and pixel centers.
    camera = (centers - origin) @ rotation
    z = camera[:, 2]
    within_depth = (z >= z_low) & (z <= z_high)
    x, y, z = camera[within_depth].T
    u = np.floor(fx * x / z + cx + 0.5).astype(np.int64)
    v = np.floor(fy * y / z + cy + 0.5).astype(np.int64)
    within_image = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    selected = indices[within_depth][within_image][mask[v[within_image], u[within_image]]]
    if not len(selected):
        return None, (z_low, z_high), "amodal_frustum_has_no_tabletop_voxels"
    return selected, (z_low, z_high), None


def _obb_indices(voxel_map, below_table, points, padding):
    origin = points.mean(axis=0)
    centered = points - origin
    _, axes = np.linalg.eigh(centered.T @ centered)
    local = centered @ axes
    lower, upper = local.min(axis=0) - padding, local.max(axis=0) + padding
    obb_center = origin + axes @ ((lower + upper) * 0.5)
    obb_extent = np.abs(axes) @ ((upper - lower) * 0.5)
    indices, centers = _centers_in_box(voxel_map, below_table, obb_center - obb_extent, obb_center + obb_extent)
    local = (centers - origin) @ axes
    return indices[np.all((local >= lower) & (local <= upper), axis=1)]


def build_target_region(voxel_map, target_points_base, T_base_cam, intrinsics, amodal_mask=None, *,
                        depth_percentiles=(5.0, 95.0), depth_padding_front=0.06, depth_padding_back=0.06,
                        amodal_dilate_px=5, region_padding=0.01, fallback_obb_padding=0.025,
                        evaluation_roi_padding=0.07):
    """Build a hypothesized target region and a common, half-open evaluation ROI.

    Measured in-map surface voxels above the table take precedence in the target
    mask. Known non-target occupied cells are still excluded from the scoring ROI.
    """
    points = _finite_target_points(target_points_base, min_count=5)
    paddings = np.asarray([
        depth_padding_front, depth_padding_back, amodal_dilate_px, region_padding,
        fallback_obb_padding, evaluation_roi_padding,
    ])
    if not np.isfinite(paddings).all() or np.any(paddings < 0):
        raise ValueError("region and depth paddings must be finite and nonnegative")
    p_low, p_high = depth_percentiles
    if not 0 <= p_low <= p_high <= 100:
        raise ValueError("depth_percentiles must be ordered and in [0, 100]")

    below_table = voxel_map.table_below_mask()
    known_non_target = voxel_map.occupied_mask() & (voxel_map.semantic_label == SemanticLabel.NON_TARGET)
    indices = voxel_map.world_to_grid(points)
    indices = indices[voxel_map.in_bounds(indices)]
    indices = indices[~below_table[tuple(indices.T)]]
    if not len(indices):
        raise ValueError("target_points_base has no measured surface voxels on the tabletop in the map")
    if len(indices) < 5:
        raise ValueError("target_points_base needs at least 5 measured points on the tabletop in the map")
    surface = np.zeros(voxel_map.shape, dtype=bool)
    surface[tuple(indices.T)] = True

    region = surface.copy()
    source, reason, depth_range = "obb_fallback", "amodal_missing", None
    if amodal_mask is not None:
        mask = np.asarray(amodal_mask, dtype=bool)
        if mask.ndim != 2:
            raise ValueError("amodal_mask must be two-dimensional")
        reason = "amodal_empty"
        if mask.any():
            frustum, depth_range, reason = _frustum_indices(
                voxel_map, below_table, points, T_base_cam, intrinsics, mask,
                (p_low, p_high), depth_padding_front, depth_padding_back, amodal_dilate_px,
            )
            if frustum is not None:
                source = "amodal_frustum"
                region[tuple(frustum.T)] = True
                if region_padding:
                    cells = int(np.ceil(region_padding / voxel_map.resolution))
                    crop = _bbox_slices(_index_bbox(region, cells))
                    distance = distance_transform_edt(~region[crop], sampling=voxel_map.resolution)
                    region[crop] = distance <= region_padding
    if source == "obb_fallback":
        obb = _obb_indices(voxel_map, below_table, points, fallback_obb_padding)
        region[tuple(obb.T)] = True

    region &= ~(below_table | known_non_target | voxel_map.free_mask())
    region |= surface
    pad_cells = int(np.ceil(np.nextafter(evaluation_roi_padding / voxel_map.resolution, -np.inf)))
    bbox = _index_bbox(region, pad_cells)
    crop = _bbox_slices(bbox)
    roi = np.zeros(voxel_map.shape, dtype=bool)
    roi[crop] = ~(below_table[crop] | known_non_target[crop])
    return TargetRegionResult(surface, region, roi, bbox, source, reason, depth_range)
