"""Optional View80 tie-break on already planned target grasps, in base-frame metres."""
import math

import numpy as np

from .active_view import _active_target_shape_profile
from .graspgenx_integration import open_gripper_vertices_tcp
from .transforms import _make_T_from_pose


def visible_span(target_base):
    """Use the existing view planner's high-confidence horizontal axis."""
    points = np.asarray(target_base, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        return None
    profile = _active_target_shape_profile(points)
    if profile["bilateral_confidence"] < 1.0:
        return None
    axis = profile["long_axis_base"]
    lo, hi = np.quantile(points @ axis, [.025, .975])
    if hi <= lo:
        return None
    return (*axis.tolist(), float(lo), float(hi))


def _free_length(row, span, vertices):
    # The planned TCP includes contact advance and the chosen wrist orientation.
    tcp = np.asarray(row.get("_workflow_grasp_tcp"), dtype=float)
    if tcp.shape != (6,) or not np.isfinite(tcp).all():
        return None
    axis = np.asarray(span[:3])
    lo, hi = span[3:]
    pose = _make_T_from_pose(tcp)
    shadow = vertices @ (pose[:3, :3].T @ axis) + pose[:3, 3] @ axis
    left, right = shadow.min(), shadow.max()
    if right <= lo or left >= hi:
        return None
    return float(max(0., left - lo, hi - right))


def prefer_exposed_end(rows, best, args):
    """Keep the reference recommendation unless a comparable native plan leaves more room."""
    floor, delta = args.handover_tiebreak
    top = float(best["experiment_priority"])
    audit = dict(min_score=floor, delta=delta, baseline_idx=int(best["idx"]),
                 best_score=top, changed=False)

    def keep(reason):
        return best, dict(audit, reason=reason)

    if (getattr(args, "genx_adapter_model", None) != "View80"
            or getattr(args, "_experiment_clear", False)
            or not getattr(args, "grasp_motion_path_guard", False)
            or not all(r.get("workflow_preflight_ok") and r.get("_workflow_motion_plan") is not None
                       for r in rows)):
        return keep("not_preflighted_target_pool")
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in (floor, delta, top)) or top < floor:
        return keep("outside_score_gate")

    # Compare against the original maximum, never against the last promoted row.
    near = [r for r in rows if floor <= r["experiment_priority"] <= top
            and (top - r["experiment_priority"] <= delta
                 or math.isclose(top - r["experiment_priority"], delta, rel_tol=1e-12))]
    if len(near) < 2:
        return keep("no_close_alternative")
    span = best.get("_handover_span")
    if span is None or any(r.get("_handover_span") != span or r.get("nero_refinement_applied")
                           or not r.get("genx_native_table_safe") for r in near):
        return keep("no_shared_native_span")
    try:
        vertices = np.asarray(open_gripper_vertices_tcp(args), dtype=float)
    except (OSError, RuntimeError, ValueError):
        # Only the preference is unavailable. Mandatory collision checks run independently.
        return keep("missing_gripper_geometry")
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
            or not np.isfinite(vertices).all()):
        return keep("invalid_gripper_geometry")
    lengths = {int(r["idx"]): _free_length(r, span, vertices) for r in near}
    if None in lengths.values():
        return keep("missing_planned_geometry")
    audit["free_length_m"] = lengths
    chosen = max(near, key=lambda r: (round(lengths[int(r["idx"])], 9),
                                      r["experiment_priority"], -int(r["idx"])))
    return chosen, dict(audit, changed=chosen is not best, reason="compared_free_length")
