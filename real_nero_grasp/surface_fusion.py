"""Measured complementary planar faces; never estimates an object transform."""
import numpy as np


def _dominant_plane(points, voxel):
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(points) < 24 or not np.isfinite(points).all():
        return None
    work = points[np.linspace(0, len(points)-1, min(len(points), 2000), dtype=int)]
    rng = np.random.default_rng(31)
    threshold = max(.003, float(voxel))
    best, score = None, 0
    for _ in range(96):
        a, b, c = work[rng.choice(len(work), 3, replace=False)]
        normal = np.cross(b-a, c-a)
        norm = np.linalg.norm(normal)
        if norm < 1e-10:
            continue
        normal /= norm
        selected = np.abs((work-a) @ normal) <= threshold
        if selected.sum() > score:
            best, score = selected, int(selected.sum())
    if best is None or score < .70 * len(work):
        return None
    patch = work[best]
    center = patch.mean(0)
    _, singular, axes = np.linalg.svd(patch-center, full_matrices=False)
    # A line or a tiny edge cannot establish a surface orientation.
    span = np.ptp((patch-center) @ axes[:2].T, axis=0)
    if min(span) < max(3*voxel, .008) or singular[1] <= 1e-8:
        return None
    normal = axes[-1]
    residual = np.abs((work-center) @ normal)
    selected = residual <= threshold
    if selected.mean() < .70:
        return None
    return dict(points=work[selected], normal=normal, center=center,
                fraction=float(selected.mean()), residual_p95=float(np.quantile(residual[selected], .95)))


def complementary_faces(reference, source, args):
    """Validate a partial box side against the boundary of a measured face.

    The side need not contain the shared edge (occlusion/partial masks). Its
    supporting plane must run next to a reference boundary, stay on one side
    of it, and have its measured longitudinal extent inside that boundary.
    Face depth is bounded by the observed reference diameter. This is fusion
    evidence only; callers must independently verify tabletop registration.
    """
    result = dict(accepted=False, reason="disabled")
    if not getattr(args, "active_fusion_complementary_faces", True):
        return result
    voxel = float(getattr(args, "active_reg_voxel", .0025))
    first = _dominant_plane(reference, voxel)
    second = _dominant_plane(source, voxel)
    if first is None or second is None:
        return dict(accepted=False, reason="no_supported_planar_faces")
    a, b = first["points"], second["points"]
    n1, n2 = first["normal"], second["normal"]
    angle = float(np.rad2deg(np.arccos(np.clip(abs(n1@n2), 0., 1.))))
    result.update(reason="faces_not_perpendicular", angle_deg=angle,
                  reference_plane_fraction=first["fraction"], source_plane_fraction=second["fraction"],
                  reference_plane_p95_m=first["residual_p95"], source_plane_p95_m=second["residual_p95"])
    if not 65. <= angle <= 90.:
        return result
    tolerance = max(2*voxel, float(getattr(args, "active_fusion_face_boundary_tolerance", .015)))
    # A source plane through the interior of the reference is not an adjacent
    # face. Use robust extremes to tolerate measured boundary noise.
    lateral = (a-second["center"]) @ n2
    low, high = np.quantile(lateral, [.02, .98])
    boundary_gap = min(abs(low), abs(high))
    result.update(boundary_gap_m=float(boundary_gap), boundary_tolerance_m=tolerance)
    if boundary_gap > tolerance or (low < -tolerance and high > tolerance):
        result["reason"] = "source_plane_not_at_reference_boundary"
        return result
    edge = np.cross(n1, n2)
    edge /= np.linalg.norm(edge)
    a_range = np.quantile(a@edge, [.01, .99])
    b_range = np.quantile(b@edge, [.01, .99])
    common = max(0., min(a_range[1], b_range[1])-max(a_range[0], b_range[0]))
    smaller = min(np.diff(a_range)[0], np.diff(b_range)[0])
    result.update(edge_common_extent_m=float(common), edge_coverage=float(common/max(smaller, 1e-9)))
    if common < max(3*voxel, .008) or common < .80*smaller:
        result["reason"] = "faces_do_not_share_longitudinal_extent"
        return result
    # Require the entire partial patch to lie within the reference edge,
    # allowing only the same bounded calibration envelope at its endpoints.
    if b_range[0] < a_range[0]-tolerance or b_range[1] > a_range[1]+tolerance:
        result["reason"] = "source_extends_beyond_reference_edge"
        return result
    height = (b-first["center"]) @ n1
    height_low, height_high = np.quantile(height, [.02, .98])
    diameter = float(np.linalg.norm(np.ptp(a, axis=0)))
    result.update(source_face_depth_m=float(max(abs(height_low), abs(height_high))),
                  maximum_face_depth_m=diameter+tolerance)
    if ((height_low < -tolerance and height_high > tolerance)
            or max(abs(height_low), abs(height_high)) > diameter+tolerance):
        result["reason"] = "source_crosses_or_is_too_far_from_reference_face"
        return result
    result.update(accepted=True, reason="adjacent_measured_faces")
    return result
