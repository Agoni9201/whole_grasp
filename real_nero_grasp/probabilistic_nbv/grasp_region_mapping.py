"""Map Nero grasp evidence to voxels without changing observed occupancy."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from tools.real_nero_point_test import DEFAULT_TCP_OFFSET

from ..grasp_geometry import _axis_vector
from ..graspgenx_integration import gripper_asset
from ..gripper_geometry import gripper_body_cad, open_finger_cad
from .genx_potential import GraspPotentialCandidate, GraspPotentialSnapshot


GraspBox = tuple[tuple[float, float, float], tuple[float, float, float]]
IndexBox = tuple[tuple[int, int], tuple[int, int], tuple[int, int]]


@dataclass(frozen=True, slots=True)
class NeroGripperGeometry:
    """CAD bounds in the TCP approach, transverse and width basis, in metres."""

    asset: str
    opening_m: float
    tool_approach_axis: str
    tcp_gripper_width_axis: str
    left_finger_bounds_m: GraspBox
    right_finger_bounds_m: GraspBox
    body_bounds_m: tuple[GraspBox, ...]


@dataclass(frozen=True, slots=True, eq=False)
class GraspRegionMapResult:
    potential_grid: np.ndarray
    grasp_roi_mask: np.ndarray
    left_contact_mask: np.ndarray
    right_contact_mask: np.ndarray
    closing_mask: np.ndarray
    approach_mask: np.ndarray
    grasp_bbox_ijk: IndexBox | None
    mapped_candidate_count: int
    elapsed_s: float
    total_candidate_score: float = 0.0


def _basis(approach_axis, width_axis):
    approach = _axis_vector(approach_axis)
    width = _axis_vector(width_axis)
    if np.dot(approach, width) != 0:
        raise ValueError("Nero approach and width axes must be perpendicular")
    return np.column_stack((approach, np.cross(width, approach), width))


def _part_bounds(part, basis):
    corners = np.asarray(list(product(*zip(part.lower, part.upper))))
    tcp = corners @ part.T_tcp_mesh[:3, :3].T + part.T_tcp_mesh[:3, 3]
    local = tcp @ basis
    return tuple(local.min(axis=0)), tuple(local.max(axis=0))


@lru_cache(maxsize=8)
def _load_geometry(asset, opening, tcp_offset, approach_axis, width_axis):
    args = SimpleNamespace(tcp_offset=tcp_offset, tool_approach_axis=approach_axis,
                           tcp_gripper_width_axis=width_axis, gripper_open_width=opening)
    basis = _basis(approach_axis, width_axis)
    fingers = open_finger_cad(args)
    left = _part_bounds(fingers["gripper_finger_-1"], basis)
    right = _part_bounds(fingers["gripper_finger_+1"], basis)
    body = tuple(_part_bounds(part, basis) for part in gripper_body_cad(args).parts)
    if not left[1][2] < right[0][2]:
        raise ValueError("Nero open finger CAD bounds have no clearance across the width axis")
    return NeroGripperGeometry(asset, opening, approach_axis, width_axis, left, right, body)


def load_nero_gripper_geometry(opening_m, *, args=None) -> NeroGripperGeometry:
    """Resolve the 85/100 mm GenX asset and cache part-wise Nero CAD bounds.

    Pass the same TCP/axis settings used to create the GenX snapshot. Left and
    right denote the repository's negative and positive configured jaw sides.
    """
    def setting(name, default):
        return args.get(name, default) if isinstance(args, Mapping) else getattr(args, name, default)

    approach_axis = str(setting("tool_approach_axis", "x")).strip().lower()
    width_axis = str(setting("tcp_gripper_width_axis", "z")).strip().lower()
    tcp_offset = tuple(setting("tcp_offset", DEFAULT_TCP_OFFSET))
    asset, opening = gripper_asset(SimpleNamespace(gripper_open_width=opening_m))
    return _load_geometry(asset, opening, tcp_offset, approach_axis, width_axis)


def _contact_and_closing_boxes(geometry, padding):
    left, right = geometry.left_finger_bounds_m, geometry.right_finger_bounds_m
    inner_left, inner_right = left[1][2], right[0][2]
    left_face = np.array(left)
    right_face = np.array(right)
    left_face[:, 2] = inner_left
    right_face[:, 2] = inner_right
    left_contact = left_face + np.array([[-padding], [padding]])
    right_contact = right_face + np.array([[-padding], [padding]])

    # Use the opposed part of both finger footprints in the closing gap.
    closing = np.array([np.maximum(left[0], right[0]), np.minimum(left[1], right[1])])
    closing[:, 2] = [inner_left, inner_right]
    return left_contact, right_contact, closing


def _candidate_crop(voxel_map, bounds, rotation, origin):
    lower, upper = bounds
    center = rotation @ ((lower + upper) * 0.5) + origin
    extent = np.abs(rotation) @ ((upper - lower) * 0.5)
    first, last = voxel_map.world_to_grid([center - extent, center + extent])
    first = np.maximum(first, 0)
    end = np.minimum(last + 1, voxel_map.shape)
    return first, end


def _inside_box(local, box):
    lower, upper = box
    x, y, z = local
    return ((x >= lower[0]) & (x <= upper[0]) & (y >= lower[1]) & (y <= upper[1])
            & (z >= lower[2]) & (z <= upper[2]))


def _map_candidate(voxel_map, candidate, geometry, contact_padding, above_table, grids, kappa):
    pose, pregrasp = candidate.T_base_tcp, candidate.T_base_pregrasp_tcp
    rotation = pose[:3, :3] @ _basis(geometry.tool_approach_axis, geometry.tcp_gripper_width_axis)
    origin = pose[:3, 3]
    retreat = (pregrasp[:3, 3] - origin) @ rotation
    if (not np.allclose(pose[:3, :3], pregrasp[:3, :3], atol=1e-6, rtol=0)
            or not np.allclose(retreat[1:], 0, atol=1e-6, rtol=0) or retreat[0] > 1e-6):
        raise ValueError(f"candidate {candidate.candidate_index}: pregrasp must retreat along the TCP approach axis")

    fixed = _contact_and_closing_boxes(geometry, contact_padding)
    swept = np.array((geometry.left_finger_bounds_m, geometry.right_finger_bounds_m, *geometry.body_bounds_m))
    # An axis-aligned part envelope swept by parallel translation is exactly
    # the same box extended by that distance along its approach coordinate.
    swept[:, 0, 0] += min(retreat[0], 0.0)
    boxes = np.concatenate((fixed, swept))
    first, end = _candidate_crop(voxel_map, (boxes[:, 0].min(axis=0), boxes[:, 1].max(axis=0)), rotation, origin)
    if np.any(first >= end):
        return False

    crop = tuple(slice(lo, hi) for lo, hi in zip(first, end))
    axes = [lower + (np.arange(lo, hi) + 0.5) * voxel_map.resolution - offset
            for lower, lo, hi, offset in zip(voxel_map.bounds_min, first, end, origin)]
    x, y, z = np.ix_(*axes)
    local = tuple(x * a + y * b + z * c for a, b, c in rotation.T)
    tabletop = above_table[crop]
    left, right, closing = (_inside_box(local, box) & tabletop for box in fixed)
    approach = np.zeros(left.shape, dtype=bool)
    for box in swept:
        approach |= _inside_box(local, box)
    approach &= tabletop
    relevant = left | right | closing | approach
    if not relevant.any():
        return False

    potential, roi, *masks = grids
    potential_crop = potential[crop]
    if kappa is None:
        np.maximum(potential_crop, np.float32(candidate.score), out=potential_crop, where=relevant)
    else:
        # The union mask counts this grasp exactly once even where its parts overlap.
        np.multiply(potential_crop, 1. - kappa * candidate.score, out=potential_crop, where=relevant)
    roi[crop] |= relevant
    for grid, mask in zip(masks, (left, right, closing, approach)):
        grid[crop] |= mask
    return True


def map_grasp_regions(voxel_map, grasps: GraspPotentialSnapshot | Sequence[GraspPotentialCandidate], *,
                      args=None, contact_padding=0.01, aggregation: str = "noisy_or",
                      noisy_or_kappa: float = 0.43, noisy_or_cap: float = 0.60) -> GraspRegionMapResult:
    """Map four CAD envelope regions per grasp and aggregate by noisy OR or maximum.

    Bounds are half-open voxel indices. Candidates that do not cover a voxel
    center above the table are excluded from mapped_candidate_count.
    """
    start = perf_counter()
    if aggregation not in ("noisy_or", "max"):
        raise ValueError("aggregation must be noisy_or or max")
    if not 0 <= noisy_or_kappa <= 1 or not 0 <= noisy_or_cap <= 1:
        raise ValueError("noisy_or_kappa and noisy_or_cap must be in [0, 1]")
    padding = float(contact_padding)
    if not np.isfinite(padding) or padding < 0:
        raise ValueError("contact_padding must be finite and nonnegative")
    candidates = grasps.selected if isinstance(grasps, GraspPotentialSnapshot) else grasps
    candidates = tuple(candidate for candidate in candidates if candidate.passed_known_obstacle_filter)
    potential = np.zeros(voxel_map.shape, dtype=np.float32)
    masks = tuple(np.zeros(voxel_map.shape, dtype=bool) for _ in range(5))
    if not candidates:
        return GraspRegionMapResult(potential, *masks, None, 0, perf_counter() - start)

    above_table = ~voxel_map.table_below_mask()
    geometries = {opening: load_nero_gripper_geometry(opening, args=args)
                  for opening in dict.fromkeys(candidate.opening_m for candidate in candidates)}
    kappa = noisy_or_kappa if aggregation == "noisy_or" else None
    if kappa is not None:
        potential.fill(1.)  # survival probability until all grasps have been processed
    mapped, total_score = 0, 0.
    for candidate in candidates:
        if _map_candidate(voxel_map, candidate, geometries[candidate.opening_m], padding,
                          above_table, (potential, *masks), kappa):
            mapped += 1
            total_score += float(candidate.score)
    if kappa is not None:
        np.subtract(1., potential, out=potential)
        potential *= noisy_or_cap
    bbox = None
    if mapped:
        roi = masks[0]
        axes = [np.flatnonzero(roi.any(axis=other)) for other in ((1, 2), (0, 2), (0, 1))]
        bbox = tuple((int(axis[0]), int(axis[-1]) + 1) for axis in axes)
    return GraspRegionMapResult(potential, *masks, bbox, mapped, perf_counter() - start, total_score)
