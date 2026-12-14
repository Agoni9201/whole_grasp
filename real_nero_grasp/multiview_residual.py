"""Remove contradicted registered obstacle returns before occupancy fusion."""
import numpy as np
from scipy.spatial import cKDTree

from .gripper_fringe import _depth_votes, _linear_structure_mask, pose_groups
from .table_plane import TablePlane


def residual_keep_masks(point_views, observations, target_base, table_plane,
                        *, target_margin=.015, free_depth_margin=.030):
    """Require two independent free-space observations, without a finger ROI.

    Inputs are the registered source rows, including their original view
    provenance. Missing/occluded/self-masked pixels cannot vote for removal.
    A second supporting view vetoes deletion. Targets, table and thin structures
    retain their own protection; no changes are made to source arrays.
    """
    if len(point_views) != len(observations):
        raise ValueError("Residual cleanup needs one observation per source")
    if (not np.isfinite([target_margin, free_depth_margin]).all()
            or target_margin <= 0. or free_depth_margin <= .010):
        raise ValueError("Invalid residual cleanup distances")
    target = np.asarray(target_base, dtype=float).reshape(-1, 3)
    if not len(target) or not np.isfinite(target).all():
        raise ValueError("Residual cleanup requires a measured protected target")
    plane = TablePlane.from_plane(table_plane)
    tree = cKDTree(target)
    groups = pose_groups(observations)
    masks, rows = [], []
    for source, raw in enumerate(point_views):
        points = np.asarray(raw, dtype=float).reshape(-1, 3)
        if not np.isfinite(points).all():
            raise ValueError("Residual cleanup requires finite registered points")
        keep = np.ones(len(points), dtype=bool)
        masks.append(keep)
        row = dict(source_index=source, input_points=len(points), candidate_points=0,
                   removed_points=0, thin_structure_points=0, independently_supported_points=0)
        rows.append(row)
        if len(groups) < 3 or observations[source] is None or not len(points):
            continue
        candidate = np.flatnonzero((plane.signed_height(points) > .020)
                                   & (tree.query(points, workers=1)[0] > target_margin))
        row["candidate_points"] = len(candidate)
        if not len(candidate):
            continue
        # Scene and non-target obstacle clouds share many rows. Query evidence
        # once per exact point; map decisions back to every original consumer.
        patch, inverse = np.unique(points[candidate], axis=0, return_inverse=True)
        thin = _linear_structure_mask(patch)
        supported, free, _ = _depth_votes(patch, observations, groups, source,
                                          free_depth_margin=free_depth_margin)
        rejected = (free >= 2) & (supported < 2) & ~thin
        keep[candidate[rejected[inverse]]] = False
        row.update(thin_structure_points=int(thin[inverse].sum()),
                   independently_supported_points=int((supported[inverse] >= 2).sum()))
        if len(keep) and not keep.any():
            keep[:] = True
            row["all_removal_refused"] = True
        row["removed_points"] = int((~keep).sum())
    return masks, dict(enabled=True, policy="two_independent_free_views_without_source_finger_ROI",
                        pose_groups=groups, source_views=rows,
                        removed_points=sum(row["removed_points"] for row in rows),
                        options=dict(target_margin_m=target_margin, free_depth_margin_m=free_depth_margin,
                                     minimum_table_height_m=.020, minimum_free_pose_groups=2,
                                     supporting_pose_groups_veto=2))
