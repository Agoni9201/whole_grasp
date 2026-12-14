"""M1/M2/M3 spatial weights for a common probabilistic NBV evaluation ROI."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from .target_region import _finite_target_points


@dataclass(frozen=True, slots=True, eq=False)
class DistanceFieldResult:
    model: str
    sigma_d: float
    weights: np.ndarray
    distances_m: np.ndarray | None
    elapsed_s: float


def _gaussian_weight(distance_m, sigma_d):
    with np.errstate(over="ignore"):
        weights = np.exp(-0.5 * np.square(distance_m / sigma_d))
    # Preserve the common nonzero ROI even when the Gaussian underflows float32.
    return np.maximum(weights, np.finfo(np.float32).smallest_subnormal)


def compute_distance_weights(model="M3", voxel_map=None, target_region=None, *, target_points_base=None, sigma_d=0.0284):
    """Return weights in the evaluation ROI and distances in metres.

    M2 requires the actual target cloud and leaves unevaluated distances at +inf.
    M3 returns the full-grid Euclidean distance to the target-region mask.
    """
    start = perf_counter()
    if not isinstance(model, str) or model.upper() not in {"M1", "M2", "M3"}:
        raise ValueError("model must be M1, M2 or M3")
    model = model.upper()
    sigma_d = float(sigma_d)
    if not np.isfinite(sigma_d) or sigma_d <= 0:
        raise ValueError("sigma_d must be positive and finite")
    if voxel_map is None or target_region is None:
        raise ValueError("voxel_map and target_region are required")

    roi = target_region.eval_roi_mask
    region = target_region.target_region_mask
    if roi.shape != voxel_map.shape or region.shape != voxel_map.shape:
        raise ValueError("target region masks must match the voxel_map shape")
    weights = np.zeros(voxel_map.shape, dtype=np.float32)
    distances = None
    if model == "M1":
        weights[roi] = 1.0
    elif model == "M2":
        if target_points_base is None:
            raise ValueError("M2 requires target_points_base")
        points = _finite_target_points(target_points_base, min_count=1)
        centers = voxel_map.grid_to_world(np.argwhere(roi))
        nearby, _ = cKDTree(points).query(centers)
        distances = np.full(voxel_map.shape, np.inf, dtype=np.float32)
        distances[roi] = nearby
        weights[roi] = _gaussian_weight(nearby, sigma_d)
    else:
        if not region.any():
            raise ValueError("M3 requires a nonempty target_region_mask")
        euclidean = distance_transform_edt(~region, sampling=voxel_map.resolution)
        distances = euclidean.astype(np.float32)
        weights[roi] = _gaussian_weight(euclidean[roi], sigma_d)
    return DistanceFieldResult(model, sigma_d, weights, distances, perf_counter() - start)
