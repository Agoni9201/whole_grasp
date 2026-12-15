"""Export VoxelMap occupancy into table-aligned four-state obstacle SDF arrays."""

from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt

from .voxel_map import SemanticLabel, VoxelMap


SDF_VOXEL_M = 0.005
SDF_MIN_M = (-0.22, -0.22, -0.01)
SDF_MAX_M = (0.22, 0.22, 0.24)
OBSTACLE_HEIGHT_M = 0.006


class FourStateVoxel(IntEnum):
    UNKNOWN = 0
    OBSERVED_OCCUPIED = 1
    RAY_CONFIRMED_FREE = 2
    INFERRED_OCCUPIED = 3


@dataclass(frozen=True, slots=True, eq=False)
class FourStateSdfExport:
    distances: np.ndarray       # [Z, Y, X] float32 signed distance in metres
    states: np.ndarray          # [Z, Y, X] uint8 FourStateVoxel values
    origin: np.ndarray          # [3] float64 base_link origin of voxel (0, 0, 0)
    base_to_voxel: np.ndarray   # [3, 3] float64 base_link -> voxel index matrix
    last_voxel: np.ndarray      # [3] intp (nx - 1, ny - 1, nz - 1)
    basis: np.ndarray           # [3, 3] float64 table-aligned [right, forward, up]
    voxel_size_m: float

    def state_counts(self) -> dict[str, int]:
        return {
            "unknown": int(np.count_nonzero(self.states == FourStateVoxel.UNKNOWN)),
            "observed_occupied": int(np.count_nonzero(self.states == FourStateVoxel.OBSERVED_OCCUPIED)),
            "ray_confirmed_free": int(np.count_nonzero(self.states == FourStateVoxel.RAY_CONFIRMED_FREE)),
            "inferred_occupied": int(np.count_nonzero(self.states == FourStateVoxel.INFERRED_OCCUPIED)),
        }

    def to_torch_obstacle_sdf(self, device="cpu"):
        """Lazily convert to genx_adapter.energy_guidance.LocalObstacleSDF."""
        import torch

        try:
            from genx_adapter.energy_guidance import LocalObstacleSDF
        except ImportError:
            workspace_root = str(Path(__file__).resolve().parents[3])
            if workspace_root not in sys.path:
                sys.path.insert(0, workspace_root)
            from genx_adapter.energy_guidance import LocalObstacleSDF

        return LocalObstacleSDF(
            torch.as_tensor(self.distances, dtype=torch.float32, device=device),
            torch.as_tensor(self.states, device=device),
            torch.as_tensor(self.origin, dtype=torch.float32, device=device),
            torch.as_tensor(self.base_to_voxel, dtype=torch.float32, device=device),
            torch.as_tensor(self.last_voxel, dtype=torch.float32, device=device),
        )


def export_four_state_sdf(
    voxel_map: VoxelMap,
    target_points_base,
    *,
    obstacle_height_m: float = OBSTACLE_HEIGHT_M,
    grid_min_m: tuple[float, float, float] = SDF_MIN_M,
    grid_max_m: tuple[float, float, float] = SDF_MAX_M,
    voxel_size_m: float = SDF_VOXEL_M,
) -> FourStateSdfExport:
    """Export VoxelMap non-target occupancy & free evidence into a 4-state SDF grid."""
    if not np.isfinite(voxel_size_m) or voxel_size_m <= 0:
        raise ValueError("voxel_size_m must be finite and positive")
    if not np.isfinite(obstacle_height_m):
        raise ValueError("obstacle_height_m must be finite")
    gmin = np.asarray(grid_min_m, dtype=np.float64)
    gmax = np.asarray(grid_max_m, dtype=np.float64)
    if gmin.shape != (3,) or gmax.shape != (3,) or not np.isfinite(gmin).all() or not np.isfinite(gmax).all():
        raise ValueError("grid_min_m and grid_max_m must be finite 3-vectors")
    if np.any(gmax <= gmin):
        raise ValueError("grid_max_m must be strictly greater than grid_min_m")

    obj = np.asarray(target_points_base, dtype=np.float64)
    if obj.ndim != 2 or obj.shape[1] != 3 or not len(obj) or not np.isfinite(obj).all():
        raise ValueError("Expected a nonempty finite [N, 3] target_points_base array")

    plane = np.asarray(voxel_map.table_plane.to_list(), dtype=np.float64)
    normal_length = np.linalg.norm(plane[:3])
    if not np.isfinite(plane).all() or normal_length == 0:
        raise ValueError("Expected a finite tabletop plane with an upward normal")
    up = plane[:3] / normal_length
    axis = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.99 else np.array([0.0, 1.0, 0.0])
    right = axis - (axis @ up) * up
    right /= np.linalg.norm(right)
    basis = np.column_stack((right, np.cross(up, right), up))

    center = obj.mean(axis=0)
    table_center = center - (center @ up + plane[3] / normal_length) * up
    origin = table_center + basis @ gmin
    shape = np.rint((gmax - gmin) / voxel_size_m).astype(np.intp) + 1  # (X, Y, Z)
    last = shape - 1
    base_to_voxel = basis / voxel_size_m

    gx = np.arange(shape[0], dtype=np.float64) * voxel_size_m
    gy = np.arange(shape[1], dtype=np.float64) * voxel_size_m
    gz = np.arange(shape[2], dtype=np.float64) * voxel_size_m
    zz, yy, xx = np.meshgrid(gz, gy, gx, indexing="ij")  # [Z, Y, X]
    grid_shape_zyx = zz.shape

    world_pts = (
        origin
        + xx[..., None] * basis[:, 0]
        + yy[..., None] * basis[:, 1]
        + zz[..., None] * basis[:, 2]
    ).reshape(-1, 3)

    vm_indices = voxel_map.world_to_grid(world_pts)
    in_bounds = voxel_map.in_bounds(vm_indices)
    valid_flat = np.flatnonzero(in_bounds)

    vm_occ_non_target = voxel_map.occupied_mask() & (voxel_map.semantic_label == SemanticLabel.NON_TARGET)
    vm_free = voxel_map.free_mask()

    observed_flat = np.zeros(world_pts.shape[0], dtype=bool)
    free_flat = np.zeros(world_pts.shape[0], dtype=bool)
    if len(valid_flat):
        ix, iy, iz = vm_indices[valid_flat].T
        observed_flat[valid_flat] = vm_occ_non_target[ix, iy, iz]
        free_flat[valid_flat] = vm_free[ix, iy, iz]

    heights_m = gz[:, None, None] + gmin[2]
    observed = observed_flat.reshape(grid_shape_zyx) & (heights_m > obstacle_height_m)
    free = free_flat.reshape(grid_shape_zyx)

    heights_idx = np.arange(shape[2])[:, None, None]
    highest = np.where(observed, heights_idx, -1).max(axis=0)
    inferred = (heights_idx <= highest) & (heights_m >= obstacle_height_m)
    inferred &= ~(observed | free)

    states = np.full(grid_shape_zyx, FourStateVoxel.UNKNOWN, dtype=np.uint8)
    states[free] = FourStateVoxel.RAY_CONFIRMED_FREE
    states[observed] = FourStateVoxel.OBSERVED_OCCUPIED
    states[inferred] = FourStateVoxel.INFERRED_OCCUPIED

    solid = observed | inferred
    if solid.any():
        distances = distance_transform_edt(~solid)
        bounds = []
        for axis_idx, size in enumerate(solid.shape):
            occupied = np.flatnonzero(solid.any(axis=tuple(i for i in range(3) if i != axis_idx)))
            bounds.append(slice(max(0, occupied[0] - 1), min(size, occupied[-1] + 2)))
        roi = tuple(bounds)
        distances[roi] -= distance_transform_edt(solid[roi])
        distances = (distances * voxel_size_m).astype(np.float32, copy=False)
    else:
        distances = np.full(grid_shape_zyx, float(np.linalg.norm(last) * voxel_size_m), dtype=np.float32)

    return FourStateSdfExport(
        distances=distances,
        states=states,
        origin=origin,
        base_to_voxel=base_to_voxel,
        last_voxel=last,
        basis=basis,
        voxel_size_m=float(voxel_size_m),
    )
