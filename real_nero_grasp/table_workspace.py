"""Opt-in tabletop-only workspace shared by fusion and collision consumers.

The first full observation establishes a frozen visible-table footprint in
base_link. Raw archives are never edited. Per-view plane fits classify height;
they do not move points, FK, hand-eye calibration, or the configured table guard.
"""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import label as connected_labels
from scipy.spatial import ConvexHull

from .table_plane import TablePlane
from .types import UnsafeMotionTarget


def enabled(args):
    return bool(getattr(args, "table_workspace_crop", False))


def _state(args):
    state = getattr(args, "table_workspace_state", None)
    if not isinstance(state, dict) or state.get("frame_id") != "base_link":
        raise UnsafeMotionTarget("Table workspace is unavailable; refusing an uncropped fallback")
    return state


def _audit(args, record, *, snapshot=False):
    if not getattr(args, "save_dir", None):
        return
    folder = Path(args.save_dir) / "table_workspace"
    folder.mkdir(parents=True, exist_ok=True)
    if snapshot:
        (folder / "workspace.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    else:
        with (folder / "crop_events.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")


def _fit(points, target_center, reference_z=0., reference_plane=None):
    from .table_reference import fit_table_reference
    try:
        _, report = fit_table_reference(points, target_center[:2], reference_z, reference_plane=reference_plane)
    except (ValueError, RuntimeError) as exc:
        raise UnsafeMotionTarget(f"Table workspace plane is not verified: {exc}") from exc
    return np.asarray(report["plane"], dtype=float), report


def initialize(points_base, target_base, args, *, source="initial"):
    """Estimate the connected visible tabletop; freeze one footprint per session."""
    if not enabled(args):
        return None
    points = np.asarray(points_base, dtype=float).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    target = np.asarray(target_base, dtype=float).reshape(-1, 3)
    if len(target) == 0 or not np.isfinite(target).all():
        raise UnsafeMotionTarget("Table workspace needs a finite selected target")
    center = np.median(target, axis=0)
    reference_z = float(getattr(args, "table_z", 0.))
    plane, report = _fit(points, center, reference_z, TablePlane.from_args(args))
    support = points[np.abs(points @ plane[:3] + plane[3]) <= .005, :2]
    if len(support) < 500:
        raise UnsafeMotionTarget("Table workspace has insufficient planar support")
    # Split disconnected coplanar furniture before taking a hull. The grid is
    # only for connectivity; actual measured XY support defines the boundary.
    cell = .020
    origin = support.min(axis=0)
    keys = np.floor((support - origin) / cell).astype(int)
    shape = keys.max(axis=0) + 1
    if np.prod(shape.astype(np.int64)) > 1_000_000:
        raise UnsafeMotionTarget("Table workspace support spans an implausible area")
    occupied = np.zeros(tuple(shape), dtype=bool)
    occupied[keys[:, 0], keys[:, 1]] = True
    labels, _ = connected_labels(occupied, structure=np.ones((3, 3)))
    point_labels = labels[keys[:, 0], keys[:, 1]]
    near_target = np.linalg.norm(support - center[:2], axis=1) <= .15
    eligible = np.unique(point_labels[near_target])
    if not len(eligible):
        raise UnsafeMotionTarget("No connected tabletop support near selected target")
    sizes = np.bincount(point_labels)
    selected = int(eligible[np.argmax(sizes[eligible])])
    patch = support[point_labels == selected]
    try:
        hull = ConvexHull(patch)
    except Exception as exc:
        raise UnsafeMotionTarget("Table workspace boundary is degenerate") from exc
    if len(patch) < 500 or hull.volume < .04:
        raise UnsafeMotionTarget("Table workspace support is too small or narrow")
    state = dict(frame_id="base_link", source=source, physical_table_z_m=reference_z,
                 physical_table_plane_base=TablePlane.from_args(args).to_list(),
                 polygon_xy=patch[hull.vertices].tolist(), equations=hull.equations.tolist(),
                 initial_plane_base=plane.tolist(), target_center_base=center.tolist(),
                 margin_m=float(getattr(args, "table_workspace_margin", .020)),
                 below_plane_m=.020, above_plane_m=float(getattr(args, "motion_environment_map_z_above_table", .60)),
                 support_points=len(patch), area_m2=float(hull.volume),
                 plane_fit_rms_m=float(report["plane_fit_rms_m"]),
                 boundary_method="convex_hull_of_connected_visible_table_support")
    args.table_workspace_state = state
    args.table_workspace_registered = False
    # Never silently cut an object at the estimated table edge.
    validate_target(target, keep_mask(target, args, plane=plane), args)
    _audit(args, state, snapshot=True)
    print(f"[table-workspace] source={source} support={len(patch)} area={hull.volume:.3f}m2 "
          f"margin={state['margin_m']*1000:.1f}mm table_z={reference_z:.4f}m scope=fusion_and_collision")
    return state


def keep_mask(points_base, args, *, plane=None, registered=False):
    points = np.asarray(points_base, dtype=float).reshape(-1, 3)
    keep = np.isfinite(points).all(axis=1)
    if not enabled(args):
        return keep
    state = _state(args)
    equations = np.asarray(state["equations"])
    # Hull normals are unit length: margin has metric units.
    for a, b, c in equations:
        keep &= points[:, 0] * a + points[:, 1] * b + c <= state["margin_m"] + 1e-7
    if registered:
        height = TablePlane.from_plane(state["physical_table_plane_base"]).signed_height(points)
    elif plane is not None:
        plane = np.asarray(plane)
        height = points @ plane[:3] + plane[3]
    else:
        # Aggregates already passed their own per-capture height filter.
        return keep
    return keep & (height >= -state["below_plane_m"]) & (height <= state["above_plane_m"])


def validate_target(points, keep, args):
    if len(points) == 0 or np.mean(keep) < .98:
        raise UnsafeMotionTarget("Table workspace would truncate the selected target; capture rejected")


def crop_points(points_base, args, *, registered=None):
    points = np.asarray(points_base).reshape(-1, 3)
    if not enabled(args):
        return points
    if registered is None:
        registered = bool(getattr(args, "table_workspace_registered", False))
    return points[keep_mask(points, args, registered=registered)]


def crop_capture(target, scene, obstacle, transform, args, label):
    """Select corresponding camera-frame XYZ/RGB after raw view archival."""
    if not enabled(args):
        return target, scene, obstacle
    transform = np.asarray(transform, dtype=float).reshape(4, 4)
    def base(cloud):
        points = np.asarray(cloud.points)
        return points @ transform[:3, :3].T + transform[:3, 3]
    target_base, scene_base = base(target), base(scene)
    if getattr(args, "table_workspace_state", None) is None:
        initialize(scene_base, target_base, args, source=label)
    validate_target(target_base, keep_mask(target_base, args), args)
    plane, report = _fit(scene_base, np.median(target_base, axis=0),
                         _state(args)["physical_table_z_m"], TablePlane.from_args(args))
    output, counts = [], {}
    for kind, cloud in (("target", target), ("scene", scene), ("obstacle", obstacle)):
        if cloud is None:
            output.append(None)
            continue
        points = base(cloud)
        keep = keep_mask(points, args, plane=plane)
        if kind == "target":
            validate_target(points, keep, args)
        if not keep.any():
            raise UnsafeMotionTarget(f"Table workspace removed all {kind} points in {label}")
        output.append(cloud.select_by_index(np.flatnonzero(keep).tolist()))
        counts[kind] = {"input": len(points), "kept": int(keep.sum()), "removed": int((~keep).sum())}
    _audit(args, dict(label=label, frame_id="base_link", physical_table_z_m=_state(args)["physical_table_z_m"],
                      classification_plane_base=plane.tolist(), coordinate_transform_applied=False,
                      plane_fit_rms_m=report["plane_fit_rms_m"], counts=counts))
    print(f"[table-workspace][crop] {label} " + " ".join(f"{k}={v['kept']}/{v['input']}" for k, v in counts.items()))
    return tuple(output)


def crop_cloud(cloud, transform, args, *, registered=False):
    if not enabled(args):
        return cloud
    transform = np.asarray(transform)
    points = np.asarray(cloud.points) @ transform[:3, :3].T + transform[:3, 3]
    return cloud.select_by_index(np.flatnonzero(keep_mask(points, args, registered=registered)).tolist())


def bounds(args):
    state = _state(args)
    polygon = np.asarray(state["polygon_xy"])
    margin = state["margin_m"]
    result = np.array([[*(polygon.min(0) - margin), -state["below_plane_m"]],
                       [*(polygon.max(0) + margin), state["above_plane_m"]]])
    if bool(getattr(args, "table_workspace_registered", False)):
        plane = TablePlane.from_plane(state["physical_table_plane_base"])
        heights = plane.z_at(polygon)
        result[0, 2] = heights.min() - state["below_plane_m"] / plane.normal[2]
        result[1, 2] = heights.max() + state["above_plane_m"] / plane.normal[2]
    else:
        n = np.asarray(state["initial_plane_base"])
        heights = -(polygon @ n[:2] + n[3]) / n[2]
        result[0, 2] += heights.min()
        result[1, 2] += heights.max()
    return result
