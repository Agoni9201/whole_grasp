"""Fixed base_link log-odds grid and its geometry for probabilistic NBV."""

from enum import IntEnum
from numbers import Integral

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.special import expit

from ..table_plane import TablePlane


class SemanticLabel(IntEnum):
    UNKNOWN = 0
    TARGET = 1
    NON_TARGET = 2
    TABLE = 3


class VoxelMap:
    """A half-open, axis-aligned grid indexed in (x, y, z) order."""

    resolution = 0.005
    shape = (160, 160, 60)
    frame = "base_link"

    def __init__(self, center_base_m, table_plane, *, size_xyz_m=None):
        center = np.asarray(center_base_m, dtype=float)
        if center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError("center_base_m must be a finite XYZ vector")
        self.center_base_m = tuple(center)
        self.table_plane = table_plane if isinstance(table_plane, TablePlane) else TablePlane.from_plane(table_plane)
        self.bounds_min = (center[0] - 0.4, center[1] - 0.4, -0.008)
        self.bounds_max = (center[0] + 0.4, center[1] + 0.4, 0.292)
        if size_xyz_m is not None:
            size = np.asarray(size_xyz_m, dtype=float)
            cells = np.rint(size / self.resolution).astype(int)
            if not np.all(cells > 0) or not np.allclose(cells * self.resolution, size, atol=1e-9, rtol=0):
                raise ValueError("map dimensions must be positive whole multiples of the voxel size")
            self.shape = tuple(map(int, cells))
            xmin, ymin = center[:2] - size[:2] / 2
            self.bounds_min = (xmin, ymin, self.bounds_min[2])
            self.bounds_max = (xmin + size[0], ymin + size[1], self.bounds_min[2] + size[2])
        self.log_odds = np.zeros(self.shape, dtype=np.float32)
        self.obs_count = np.zeros(self.shape, dtype=np.uint16)
        self.occ_count = np.zeros(self.shape, dtype=np.uint16)
        self.free_count = np.zeros(self.shape, dtype=np.uint16)
        self.semantic_label = np.zeros(self.shape, dtype=np.uint8)
        self.version = 0

    @classmethod
    def from_candidate_pool(cls, candidate_pool):
        return cls(candidate_pool.center_base_m, candidate_pool.table_plane,
                   size_xyz_m=candidate_pool.map_size_xyz_m)

    def reset(self):
        """Restore the prior and advance the version to invalidate cached maps."""
        for array in (self.log_odds, self.obs_count, self.occ_count, self.free_count, self.semantic_label):
            array.fill(0)
        self.version += 1

    def erase_region(self, region_mask_or_points, *, dilate_voxels: int = 1, non_target_only: bool = True) -> int:
        """Reset voxels inside a cleared region back to UNKNOWN without clearing the rest of the map."""
        if not isinstance(dilate_voxels, Integral) or isinstance(dilate_voxels, bool) or dilate_voxels < 0:
            raise ValueError("dilate_voxels must be a non-negative integer")
        if not isinstance(non_target_only, bool):
            raise ValueError("non_target_only must be a boolean")

        arr = np.asarray(region_mask_or_points)
        if arr.dtype == np.bool_ and arr.shape == self.shape:
            mask = arr.copy()
        else:
            pts = np.asarray(region_mask_or_points, dtype=float)
            if pts.ndim != 2 or pts.shape[1] != 3:
                raise ValueError("region_mask_or_points must be a (X, Y, Z) bool mask or an (N, 3) point cloud")
            mask = np.zeros(self.shape, dtype=bool)
            if len(pts):
                finite = np.isfinite(pts).all(axis=1)
                if np.any(finite):
                    idx = self.world_to_grid(pts[finite])
                    valid = self.in_bounds(idx)
                    if np.any(valid):
                        ix, iy, iz = idx[valid].T
                        mask[ix, iy, iz] = True

        if dilate_voxels > 0 and np.any(mask):
            mask = binary_dilation(mask, iterations=int(dilate_voxels))
        if non_target_only:
            mask &= (self.semantic_label != SemanticLabel.TARGET) & ~self.table_below_mask()

        populated = (self.obs_count > 0) | (self.log_odds != 0) | (self.semantic_label != SemanticLabel.UNKNOWN)
        effective = mask & populated
        erased = int(np.count_nonzero(effective))
        if erased > 0:
            for array in (self.log_odds, self.obs_count, self.occ_count, self.free_count, self.semantic_label):
                array[effective] = 0
            self.version += 1
        return erased

    def probabilities(self):
        return expit(self.log_odds)

    def occupied_mask(self):
        return (self.log_odds >= np.float32(np.log(0.70 / 0.30))) & (self.occ_count >= 1)

    def free_mask(self):
        return (self.log_odds <= np.float32(np.log(0.30 / 0.70))) & (self.free_count >= 1)

    def unobserved_mask(self):
        return self.obs_count == 0

    def conflicted_mask(self):
        return (self.occ_count >= 1) & (self.free_count >= 1)

    def world_to_grid(self, points):
        """Return voxel indices, including out-of-bounds indices for external points."""
        points = np.asarray(points, dtype=float)
        relative = (points - self.bounds_min) / self.resolution
        indices = np.floor(relative).astype(np.int64)
        # Correct a rounded quotient on an exact grid face using its world coordinate.
        lower = np.asarray(self.bounds_min) + indices * self.resolution
        upper = np.asarray(self.bounds_min) + (indices + 1) * self.resolution
        indices -= points < lower
        indices += points >= upper
        # The configured outer faces define the half-open box even after roundoff.
        indices = np.where(points < self.bounds_max, np.minimum(indices, np.asarray(self.shape) - 1),
                           np.maximum(indices, self.shape))
        return indices

    def grid_to_world(self, indices):
        """Return the center of each voxel in metres in base_link."""
        return np.asarray(self.bounds_min) + (np.asarray(indices) + 0.5) * self.resolution

    def in_bounds(self, indices):
        indices = np.asarray(indices)
        return np.all((indices >= 0) & (indices < self.shape), axis=-1)

    def table_below_mask(self):
        """Mark centers with negative signed height relative to the calibrated table."""
        x, y, z = np.ogrid[:self.shape[0], :self.shape[1], :self.shape[2]]
        nx, ny, nz = self.table_plane.normal
        x0, y0, z0 = self.bounds_min
        heights = (
            nx * (x0 + (x + 0.5) * self.resolution)
            + ny * (y0 + (y + 0.5) * self.resolution)
            + nz * (z0 + (z + 0.5) * self.resolution)
            + self.table_plane.d
        )
        return heights < 0

    def ray_aabb_intersect(self, origins, dirs):
        """Return (t_enter, t_exit, hit) for broadcastable rays o + t*d, t >= 0.

        Times use the scale of dirs. An inside origin may have negative t_enter.
        A ray confined to an excluded upper face or touching a single point misses.
        """
        origins, dirs = np.broadcast_arrays(np.asarray(origins, dtype=float), np.asarray(dirs, dtype=float))
        if dirs.shape[-1:] != (3,):
            raise ValueError("ray origins and directions must end in an XYZ dimension")
        moving = dirs != 0
        near = np.full(dirs.shape, -np.inf)
        far = np.full(dirs.shape, np.inf)
        low = np.where(dirs >= 0, self.bounds_min, self.bounds_max)
        high = np.where(dirs >= 0, self.bounds_max, self.bounds_min)
        np.divide(low - origins, dirs, out=near, where=moving)
        np.divide(high - origins, dirs, out=far, where=moving)
        t_enter = near.max(axis=-1)
        t_exit = far.min(axis=-1)
        inside_parallel = moving | ((origins >= self.bounds_min) & (origins < self.bounds_max))
        hit = (
            (t_exit > np.maximum(t_enter, 0.0))
            & np.all(inside_parallel & np.isfinite(origins) & np.isfinite(dirs), axis=-1)
            & np.any(moving, axis=-1)
        )
        return t_enter, t_exit, hit
