"""Conservative multiview rejection of depth ghosts beside measured fingers.

All points and camera transforms must share the final registered base frame.
An unseen or occluded pixel is unknown, never evidence of free space.
"""
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def load_observation(folder, transform, name, *, min_depth=.05, max_depth=1.5):
    """Use the capture's validated silhouette, never a guessed/resized ROI."""
    folder = Path(folder)
    required = [folder / filename for filename in
                ("depth_m.npy", "camera_self_mask.png", "camera_self_mask_report.json")]
    if not all(path.is_file() for path in required):
        return None
    report = json.loads(required[2].read_text())
    if not report.get("validation_passed", False):
        return None
    metadata_path = folder / "metadata.json"
    if not metadata_path.is_file():
        metadata_path = folder / "view.json"
    metadata = json.loads(metadata_path.read_text())
    intrinsics = metadata.get("intrinsics")
    if not intrinsics:
        return None
    depth = np.load(required[0], allow_pickle=False)
    mask = cv2.imread(str(required[1]), cv2.IMREAD_GRAYSCALE)
    if depth.ndim != 2 or mask is None or mask.shape != depth.shape or not np.any(mask):
        return None
    intr = np.array([intrinsics[key] for key in ("fx", "fy", "cx", "cy")], dtype=float)
    T = np.asarray(transform, dtype=float)
    if (T.shape != (4, 4) or not np.isfinite(T).all() or not np.isfinite(intr).all()
            or np.any(intr[:2] <= 0) or not np.allclose(T[3], [0, 0, 0, 1])
            or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(T[:3, :3]), 1.)):
        raise ValueError("Gripper fringe observations need finite rigid poses and camera intrinsics")
    valid = np.isfinite(depth) & (depth > min_depth) & (depth < max_depth) & (mask == 0)
    # All nine samples must be measured, unmasked and from a locally smooth
    # surface. A silhouette edge or depth hole cannot carve an obstacle away.
    kernel = np.ones((3, 3), np.uint8)
    stable = cv2.erode(valid.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    low = cv2.erode(np.where(valid, depth, np.inf).astype(np.float32), kernel)
    high = cv2.dilate(np.where(valid, depth, -np.inf).astype(np.float32), kernel)
    stable &= (high.astype(np.float64) - low.astype(np.float64)) <= .010
    protected = np.zeros(depth.shape, dtype=np.uint8)
    target_path = folder / "selected_target_mask.png"
    if target_path.is_file():
        target_mask = cv2.imread(str(target_path), cv2.IMREAD_GRAYSCALE)
        if target_mask is None or target_mask.shape != depth.shape:
            return None
        protected = cv2.dilate((target_mask > 0).astype(np.uint8), np.ones((17, 17), np.uint8))
    return dict(name=str(name), transform=T, intrinsics=intr, depth=depth,
                low=low, high=high, stable=stable, protected=protected > 0,
                fringe_distance=cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 5),
                self_mask=mask > 0)


def project(points, observation):
    T = observation["transform"]
    camera = (points - T[:3, 3]) @ T[:3, :3]
    z = camera[:, 2]
    uv = np.full((len(points), 2), -1, dtype=np.int64)
    front = np.isfinite(camera).all(1) & (z > 0)
    fx, fy, cx, cy = observation["intrinsics"]
    uv[front] = np.rint(camera[front, :2] / z[front, None] * [fx, fy] + [cx, cy]).astype(np.int64)
    height, width = observation["depth"].shape
    u, v = uv.T
    valid = front & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    return uv, z, valid


def pose_groups(observations):
    """Repeated captures from the same pose cannot manufacture extra votes."""
    groups = []
    for index, observation in enumerate(observations):
        if observation is None:
            continue
        T = observation["transform"]
        for group in groups:
            # Require proximity to every member to prevent a chain of nearby
            # camera poses from merging widely separated endpoints.
            close = True
            for member in group:
                other = observations[member]["transform"]
                angle = np.rad2deg(np.arccos(np.clip((np.trace(T[:3, :3].T @ other[:3, :3]) - 1) / 2, -1., 1.)))
                close &= np.linalg.norm(T[:3, 3] - other[:3, 3]) < .030 and angle < 10.
            if close:
                group.append(index)
                break
        else:
            groups.append([index])
    return groups


def _linear_structure_mask(points):
    """Keep a continuous single-view rim/wire even when other views miss it."""
    result = np.zeros(len(points), dtype=bool)
    if len(points) < 3:
        return result
    edges = cKDTree(points).query_pairs(.020, output_type="ndarray")
    graph = coo_matrix((np.ones(len(edges), np.uint8), (edges[:, 0], edges[:, 1])),
                       shape=(len(points), len(points))).tocsr()
    count, labels = connected_components(graph, directed=False)
    for label in range(count):
        indices = np.flatnonzero(labels == label)
        patch = points[indices]
        if len(patch) < 3 or np.linalg.norm(np.ptp(patch, axis=0)) < .050:
            continue
        centered = patch - patch.mean(axis=0)
        axis = np.linalg.svd(centered, full_matrices=False)[2][0]
        transverse = centered - (centered @ axis)[:, None] * axis
        if 2 * np.linalg.norm(transverse, axis=1).max() <= .010:
            result[indices] = True
    return result


def _depth_votes(points, observations, groups, source=None, *, free_depth_margin=.030):
    support = np.zeros((len(observations), len(points)), dtype=bool)
    free = np.zeros_like(support)
    for index, observation in enumerate(observations):
        if observation is None:
            continue
        uv, z, valid = project(points, observation)
        indices = np.flatnonzero(valid)
        u, v = uv[indices].T
        indices = indices[observation["stable"][v, u]]
        u, v = uv[indices].T
        support[index, indices] = ((z[indices] >= observation["low"][v, u] - .010)
                                   & (z[indices] <= observation["high"][v, u] + .010))
        free[index, indices] = observation["low"][v, u] - z[indices] >= free_depth_margin
    supported_groups = np.zeros((len(groups), len(points)), dtype=bool)
    free_groups = np.zeros_like(supported_groups)
    for index, group in enumerate(groups):
        supported_groups[index] = support[group].any(axis=0)
        if source not in group:
            free_groups[index] = free[group].any(axis=0) & ~supported_groups[index]
    return supported_groups.sum(axis=0), free_groups.sum(axis=0), free_groups


def source_fringe_mask(points, observation, *, fringe_px=100., max_camera_depth=.350):
    result = np.zeros(len(points), dtype=bool)
    if observation is None:
        return result
    uv, z, valid = project(points, observation)
    indices = np.flatnonzero(valid & (z <= max_camera_depth))
    u, v = uv[indices].T
    result[indices] = ((observation["fringe_distance"][v, u] <= fringe_px)
                       & ~observation["self_mask"][v, u] & ~observation["protected"][v, u])
    return result


def component_consensus_keep_mask(points, observations, target_base, table_plane, fringe_mask,
                                  *, target_margin=.015, free_depth_margin=.030):
    """Close only compact, detached ghost clusters with dominant free-space evidence.

    Unknown pixels never vote for free space. Instead, at least 60% of the
    ENTIRE component must be contradicted by two independent pose groups.
    This lets an otherwise established ghost's uncertain edge be removed,
    while a coherent multiview surface, target, rim or table stays protected.
    """
    from .table_plane import TablePlane
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    fringe = np.asarray(fringe_mask, dtype=bool)
    if fringe.shape != (len(points),) or not np.isfinite(points).all():
        raise ValueError("Component consensus requires finite points and one fringe flag per point")
    target = np.asarray(target_base, dtype=float).reshape(-1, 3)
    if not len(target) or not np.isfinite(target).all():
        raise ValueError("Component consensus requires a finite protected target")
    if (not np.isfinite([target_margin, free_depth_margin]).all()
            or target_margin <= 0 or free_depth_margin <= .010):
        raise ValueError("Component consensus margins must be finite and positive")
    plane = TablePlane.from_plane(table_plane)
    keep = np.ones(len(points), bool)
    groups = pose_groups(observations)
    audit = dict(enabled=True, removed_points=0, removed_voxels=0, removed_components=0,
                 components=[], options=dict(voxel_m=.005, connection_radius_m=.020,
                    min_voxels=8, max_voxels=200, max_extent_m=.180,
                    min_table_height_m=.030, minimum_fringe_fraction=.75,
                    minimum_two_free_fraction=.60, maximum_multiview_support_fraction=.10,
                    target_margin_m=float(target_margin), free_depth_margin_m=float(free_depth_margin)))
    if len(groups) < 3 or not len(points) or not fringe.any():
        audit["insufficient_views_or_candidates"] = True
        return keep, audit
    _, first, inverse = np.unique(np.floor(points / .005 + 1e-5).astype(np.int64),
                                  axis=0, return_index=True, return_inverse=True)
    representatives = points[first]
    edges = cKDTree(representatives).query_pairs(.020, output_type="ndarray")
    graph = coo_matrix((np.ones(len(edges), np.uint8), (edges[:, 0], edges[:, 1])),
                       shape=(len(first), len(first))).tocsr()
    count, labels = connected_components(graph, directed=False)
    near = np.zeros(len(first), bool)
    protected = np.zeros(len(first), bool)
    height = np.full(len(first), np.inf)
    np.logical_or.at(near, inverse, fringe)
    np.logical_or.at(protected, inverse, cKDTree(target).query(points)[0] <= target_margin)
    np.minimum.at(height, inverse, plane.signed_height(points))
    rejected_cells = np.zeros(len(first), bool)
    for label in range(count):
        cells = np.flatnonzero(labels == label)
        if not near[cells].any():
            continue
        patch = representatives[cells]
        row = dict(voxels=len(cells), bounds_m=[patch.min(0).tolist(), patch.max(0).tolist()],
                   fringe_fraction=float(near[cells].mean()), decision="keep")
        audit["components"].append(row)
        if len(cells) < 8 or len(cells) > 200:
            row["reason"] = "outside_compact_size_range"
            continue
        if protected[cells].any():
            row["reason"] = "near_target"
            continue
        if height[cells].min() <= .030:
            row["reason"] = "table_connected_or_low_surface"
            continue
        raw = points[np.isin(inverse, cells)]
        if np.linalg.norm(np.ptp(raw, axis=0)) > .180:
            row["reason"] = "extended_structure"
            continue
        if row["fringe_fraction"] < .75:
            row["reason"] = "outside_source_fringe"
            continue
        if _linear_structure_mask(patch).any():
            row["reason"] = "continuous_thin_structure"
            continue
        supported, free, free_groups = _depth_votes(patch, observations, groups,
                                                   free_depth_margin=free_depth_margin)
        row.update(two_free_fraction=float((free >= 2).mean()),
                   multiview_support_fraction=float((supported >= 2).mean()),
                   free_fraction_by_pose_group=free_groups.mean(axis=1).tolist())
        if row["multiview_support_fraction"] >= .10:
            row["reason"] = "coherent_multiview_surface"
            continue
        if (row["two_free_fraction"] < .60
                or (free_groups.mean(axis=1) >= .60).sum() < 2):
            row["reason"] = "insufficient_component_free_space_evidence"
            continue
        rejected_cells[cells] = True
        row.update(decision="reject", reason="compact_detached_fringe_ghost_consensus")
    keep = ~rejected_cells[inverse]
    if not keep.any() and len(keep):
        keep[:] = True
        for row in audit["components"]:
            if row["decision"] == "reject":
                row.update(decision="keep", reason="all_removal_refused")
        audit["all_removal_refused"] = True
    else:
        audit.update(removed_points=int((~keep).sum()), removed_voxels=int(rejected_cells.sum()),
                     removed_components=sum(row["decision"] == "reject" for row in audit["components"]))
    return keep, audit


def filter_views(point_views, observations, target_base, *, fringe_px=100.,
                 max_camera_depth=.350, free_depth_margin=.030, target_margin=.015,
                 table_plane=None, multiview_residual=True, residual_target_base=None):
    """Return source-row masks before occupancy, including residual cleanup.

    Rejection requires two other pose groups to measure a smooth surface at
    least free_depth_margin behind the candidate. Two groups supporting the
    surface veto pointwise rejection. Pointwise candidates come from their
    OWN source's finger fringe; distant obstacles are never globally cropped.
    With a physical table plane, compact detached components can also be
    rejected collectively when two views contradict most of the component.
    The registered multiview residual pass is independent of the source finger
    ROI/depth limit. Its protection uses the current fused planning target when
    provided, rather than protecting stale target positions from every capture.
    """
    if len(point_views) != len(observations):
        raise ValueError("Point views must match their source observations")
    options = np.asarray([fringe_px, max_camera_depth, free_depth_margin, target_margin], float)
    if not np.isfinite(options).all() or np.any(options <= 0) or free_depth_margin <= .010:
        raise ValueError("Gripper fringe filter distances must be finite and positive")
    target = np.asarray(target_base, dtype=float).reshape(-1, 3)
    if not len(target) or not np.isfinite(target).all():
        raise ValueError("Gripper fringe filtering requires a finite protected target")
    tree = cKDTree(target)
    groups = pose_groups(observations)
    result, details, source_fringe = [], [], []
    for source, raw_points in enumerate(point_views):
        points = np.asarray(raw_points, dtype=float).reshape(-1, 3)
        if not np.isfinite(points).all():
            raise ValueError("Gripper fringe filtering requires finite source points")
        keep = np.ones(len(points), dtype=bool)
        row = dict(source_index=source, input_points=len(points), candidate_points=0,
                   removed_points=0, supported_points=0, source_available=observations[source] is not None)
        result.append(keep)
        details.append(row)
        local_fringe = source_fringe_mask(points, observations[source], fringe_px=fringe_px,
                                          max_camera_depth=max_camera_depth)
        source_fringe.append(local_fringe)
        if observations[source] is None or len(groups) < 3 or not len(points):
            continue
        candidate = np.flatnonzero(local_fringe)
        candidate = candidate[tree.query(points[candidate])[0] > target_margin]
        row["candidate_points"] = len(candidate)
        if not len(candidate):
            continue
        thin_structure = _linear_structure_mask(points[candidate])
        row["thin_structure_points"] = int(thin_structure.sum())
        candidate = candidate[~thin_structure]
        if not len(candidate):
            continue
        patch = points[candidate]
        support_votes, free_votes, _ = _depth_votes(patch, observations, groups, source,
                                                   free_depth_margin=free_depth_margin)
        rejected = (free_votes >= 2) & (support_votes < 2)
        keep[candidate[rejected]] = False
        # Missing evidence must never empty a complete observation.
        if not keep.any() and len(keep):
            keep[:] = True
            row["all_removal_refused"] = True
        row.update(removed_points=int((~keep).sum()), supported_points=int((support_votes >= 2).sum()))
    consensus = dict(enabled=False)
    if table_plane is not None and len(point_views):
        combined = np.vstack(point_views)
        component_keep, consensus = component_consensus_keep_mask(
            combined, observations, target, table_plane, np.concatenate(source_fringe),
            target_margin=target_margin, free_depth_margin=free_depth_margin)
        offset = 0
        for mask, points, row in zip(result, point_views, details):
            row["pointwise_removed_points"] = int((~mask).sum())
            mask &= component_keep[offset:offset + len(points)]
            offset += len(points)
            if len(mask) and not mask.any():
                mask[:] = True
                row["all_removal_refused"] = True
            row["removed_points"] = int((~mask).sum())
            row["component_additional_removed_points"] = max(0, row["removed_points"] - row["pointwise_removed_points"])
    residual_report = dict(enabled=False)
    if table_plane is not None and multiview_residual:
        from .multiview_residual import residual_keep_masks
        residual_masks, residual_report = residual_keep_masks(
            point_views, observations,
            target if residual_target_base is None else residual_target_base, table_plane,
            target_margin=target_margin, free_depth_margin=free_depth_margin)
        for keep, residual_keep, row in zip(result, residual_masks, details):
            previous_removed = int((~keep).sum())
            keep &= residual_keep
            if len(keep) and not keep.any():
                keep[:] = True
                row["all_removal_refused"] = True
            row["removed_points"] = int((~keep).sum())
            row["residual_additional_removed_points"] = max(0, row["removed_points"] - previous_removed)
    return result, dict(filter_version=3, pose_groups=groups, source_views=details, component_consensus=consensus,
                        multiview_residual=residual_report,
                        removed_points=sum(row["removed_points"] for row in details),
                        options=dict(fringe_px=float(fringe_px), max_camera_depth_m=float(max_camera_depth),
                                     free_depth_margin_m=float(free_depth_margin), target_margin_m=float(target_margin)),
                        policy="finger fringe and registered multiview residual rejection before occupancy; protect target, table and coherent surfaces")
