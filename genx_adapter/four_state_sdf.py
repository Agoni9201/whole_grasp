"""Fuse table-aligned four-state obstacle evidence into NumPy SDF arrays."""
from concurrent.futures import ThreadPoolExecutor
from enum import IntEnum
from functools import partial

import numpy as np
from scipy.ndimage import distance_transform_edt


SDF_VOXEL_M = .005
SDF_MIN_M = (-.22, -.22, -.01)
SDF_MAX_M = (.22, .22, .24)
SDF_SHAPE = tuple(np.rint(np.subtract(SDF_MAX_M, SDF_MIN_M) / SDF_VOXEL_M).astype(np.intp) + 1)  # XYZ
OBSTACLE_HEIGHT_M = .006
RAY_STOP_VOXELS = 1.5
# Fixed-point tenths keep repeated updates exact at the decoding thresholds.
LOG_ODDS_OCC = 15
LOG_ODDS_FREE = -8
LOG_ODDS_LIMIT = 40
LOG_ODDS_OCC_THRESHOLD = 5
LOG_ODDS_FREE_THRESHOLD = -5


class VoxelState(IntEnum):
    UNKNOWN = 0
    OBSERVED_OCCUPIED = 1
    RAY_CONFIRMED_FREE = 2
    INFERRED_OCCUPIED = 3


def _ray_confirmed_free(camera, hits, shape_xyz):
    """Traverse camera rays in voxel coordinates, with centers at integer indices."""
    free = np.zeros(tuple(shape_xyz[::-1]), dtype=bool)
    if not len(hits):
        return free
    # Keep an original measured hit per voxel, including hits beyond the grid
    # whose rays can still confirm free space inside it.
    hit_voxels = np.floor(hits + .5).astype(np.intp)
    low = hit_voxels.min(axis=0)
    keys = np.ravel_multi_index((hit_voxels - low).T, hit_voxels.max(axis=0) - low + 1)
    _, keep = np.unique(keys, return_index=True)
    directions = hits[keep] - camera
    lengths = np.linalg.norm(directions, axis=1)
    directions = directions[lengths > RAY_STOP_VOXELS]
    stop = 1 - RAY_STOP_VOXELS / lengths[lengths > RAY_STOP_VOXELS]

    # Clip segments to the grid's voxel faces. Traverse each clipped segment by
    # recording its entry voxel and the voxel entered at every internal face.
    moving = directions != 0
    divisor = np.where(moving, directions, 1.)
    upper = shape_xyz - .5
    a = (-.5 - camera) / divisor
    b = (upper - camera) / divisor
    enter = np.maximum(0., np.where(moving, np.minimum(a, b), -np.inf).max(axis=1))
    leave = np.minimum(stop, np.where(moving, np.maximum(a, b), np.inf).min(axis=1))
    valid = (enter < leave) & (moving | ((camera >= -.5) & (camera < upper))).all(axis=1)
    directions, enter, leave = directions[valid], enter[valid], leave[valid]

    # At a face, choose the cell on the ray's forward side, including ties
    # where the ray crosses two or three faces at once.
    advance = np.sign(directions) * 1e-9
    first = np.floor(camera + enter[:, None] * directions + .5 + advance).astype(np.intp)
    x, y, z = np.clip(first, 0, shape_xyz - 1).T
    free[z, y, x] = True
    # Bound the size of temporary crossing arrays for dense depth frames.
    for start_ray in range(0, len(directions), 4096):
        batch = slice(start_ray, start_ray + 4096)
        batch_directions, batch_advance = directions[batch], advance[batch]
        for axis, size in enumerate(shape_xyz):
            velocity = batch_directions[:, axis]
            start = camera[axis] + enter[batch] * velocity
            end = camera[axis] + leave[batch] * velocity
            lo, hi = np.minimum(start, end), np.maximum(start, end)
            # Enumerate only the half-integer faces strictly inside each segment.
            start_face = np.clip(np.floor(lo - .5).astype(np.int32) + 1, 0, size - 1)
            end_face = np.clip(np.ceil(hi - .5).astype(np.int32), 0, size - 1)
            counts = np.maximum(end_face - start_face, 0)
            offsets = counts.cumsum(dtype=np.int32) - counts
            rays = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
            crossings = np.arange(len(rays), dtype=np.int32) + (start_face - offsets)[rays]
            t = (crossings + .5 - camera[axis]) / velocity[rays]
            indices = [None] * 3
            indices[axis] = crossings + (velocity[rays] > 0)
            for other in range(3):
                if other != axis:
                    position = camera[other] + t * batch_directions[rays, other]
                    index = np.floor(position + .5 + batch_advance[rays, other]).astype(np.intp)
                    indices[other] = np.clip(index, 0, shape_xyz[other] - 1)
            free[tuple(indices[::-1])] = True
    return free


def _view_evidence(view, *, origin, base_to_voxel, last):
    env_points, obj_points, transform = view
    env = np.asarray(env_points, dtype=np.float64)
    obj = np.asarray(obj_points, dtype=np.float64)
    camera = np.asarray(transform, dtype=np.float64)[:3, 3]
    env_voxel = np.einsum("ni,ij->nj", env - origin, base_to_voxel)
    obj_voxel = (obj - origin) @ base_to_voxel
    camera_voxel = (camera - origin) @ base_to_voxel

    above_table = env_voxel[:, 2] * SDF_VOXEL_M + SDF_MIN_M[2] > OBSTACLE_HEIGHT_M
    in_grid = ((env_voxel >= 0) & (env_voxel <= last)).all(axis=1)
    x, y, z = np.rint(env_voxel[above_table & in_grid]).astype(np.intp).T
    free = _ray_confirmed_free(camera_voxel, np.concatenate((env_voxel, obj_voxel)), last + 1)
    evidence = free.astype(np.int8)
    evidence *= LOG_ODDS_FREE
    evidence[z, y, x] = LOG_ODDS_OCC
    return evidence


def _build_four_state_arrays(views, table_plane):
    """Fuse ordered views on the first target observation's grid."""
    plane = np.asarray(table_plane, dtype=np.float64)
    normal_length = np.linalg.norm(plane[:3])
    if not np.isfinite(plane).all() or normal_length == 0:
        raise ValueError("Expected a finite tabletop plane with an upward normal")
    up = plane[:3] / normal_length
    axis = np.array([1., 0., 0.]) if abs(up[0]) < .99 else np.array([0., 1., 0.])
    right = axis - (axis @ up) * up
    right /= np.linalg.norm(right)
    basis = np.column_stack((right, np.cross(up, right), up))
    obj = np.asarray(views[0][1], dtype=np.float64)
    if obj.ndim != 2 or obj.shape[1] != 3 or not len(obj):
        raise ValueError("Expected a nonempty [N, 3] target cloud in the first view")
    center = obj.mean(axis=0)
    table_center = center - (center @ up + plane[3] / normal_length) * up
    origin = table_center + basis @ SDF_MIN_M
    shape = np.asarray(SDF_SHAPE)
    last = shape - 1
    base_to_voxel = basis / SDF_VOXEL_M
    frame_evidence = partial(_view_evidence, origin=origin, base_to_voxel=base_to_voxel, last=last)
    if len(views) == 1:
        log_odds = frame_evidence(views[0])
    else:
        log_odds = np.zeros(tuple(shape[::-1]), dtype=np.int8)
        # Ray traversal is independent across views. Fuse in acquisition order
        # because clamping each update gives recent observations more weight.
        with ThreadPoolExecutor(max_workers=min(3, len(views))) as pool:
            for evidence in pool.map(frame_evidence, views):
                log_odds += evidence
                np.clip(log_odds, -LOG_ODDS_LIMIT, LOG_ODDS_LIMIT, out=log_odds)

    observed = log_odds >= LOG_ODDS_OCC_THRESHOLD
    free = log_odds <= LOG_ODDS_FREE_THRESHOLD
    heights = np.arange(shape[2])[:, None, None]
    highest = np.where(observed, heights, -1).max(axis=0)
    inferred = (heights <= highest) & (heights * SDF_VOXEL_M + SDF_MIN_M[2] >= OBSTACLE_HEIGHT_M)
    inferred &= ~(observed | free)

    states = np.full(observed.shape, VoxelState.UNKNOWN, dtype=np.uint8)
    states[free] = VoxelState.RAY_CONFIRMED_FREE
    states[observed] = VoxelState.OBSERVED_OCCUPIED
    states[inferred] = VoxelState.INFERRED_OCCUPIED
    solid = observed | inferred
    if solid.any():
        distances = distance_transform_edt(~solid)
        # An interior distance need only be calculated where solid exists.
        # A one-voxel halo inside the grid preserves the exact nearest exterior.
        bounds = []
        for axis, size in enumerate(solid.shape):
            occupied = np.flatnonzero(solid.any(axis=tuple(i for i in range(3) if i != axis)))
            bounds.append(slice(max(0, occupied[0] - 1), min(size, occupied[-1] + 2)))
        roi = tuple(bounds)
        distances[roi] -= distance_transform_edt(solid[roi])
        distances *= SDF_VOXEL_M
    else:
        distances = np.full(solid.shape, np.linalg.norm(last) * SDF_VOXEL_M, dtype=np.float32)

    return distances, states, origin, base_to_voxel, last, basis
