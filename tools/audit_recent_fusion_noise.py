#!/usr/bin/env python3
"""Read-only audit of recent archived fusion stages and actual planner inputs.

Detached elevated components are diagnostic suspects, not proven sensor noise.
No capture, robot connection, point removal, or runtime configuration changes.
"""
import argparse
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def read_ply(path):
    """Read the scalar binary PLY format emitted by multiview_archive."""
    types = {"double": "<f8", "float": "<f4", "uchar": "u1"}
    fields = []
    count = None
    with path.open("rb") as stream:
        if stream.readline().strip() != b"ply":
            raise ValueError(f"not a PLY: {path}")
        if stream.readline().strip() != b"format binary_little_endian 1.0":
            raise ValueError(f"unsupported PLY encoding: {path}")
        while True:
            line = stream.readline()
            if not line:
                raise ValueError(f"truncated PLY header: {path}")
            words = line.decode("ascii").split()
            if words[:2] == ["element", "vertex"]:
                count = int(words[2])
            elif words[:1] == ["element"]:
                raise ValueError(f"unsupported non-vertex element: {path}")
            elif words[:1] == ["property"]:
                fields.append((words[2], types[words[1]]))
            elif words == ["end_header"]:
                break
        if count is None:
            raise ValueError(f"missing vertex count: {path}")
        data = np.fromfile(stream, dtype=fields, count=count)
        if len(data) != count:
            raise ValueError(f"truncated PLY vertices: {path}")
    points = np.column_stack([data[axis] for axis in "xyz"])
    colors = (np.column_stack([data[key] for key in ("red", "green", "blue")]) / 255.
              if "red" in data.dtype.names else None)
    if not np.isfinite(points).all():
        raise ValueError(f"nonfinite points: {path}")
    return points, colors


def component_audit(points, target, radius, plane, minimum_height, target_margin):
    if len(points) == 0:
        raise ValueError("empty planner environment")
    tree = cKDTree(points)
    edges = tree.query_pairs(radius, output_type="ndarray")
    graph = coo_matrix((np.ones(len(edges), dtype=np.uint8), (edges[:, 0], edges[:, 1])),
                       shape=(len(points), len(points))).tocsr()
    count, labels = connected_components(graph, directed=False)
    target_tree = cKDTree(target) if len(target) else None
    suspects = np.zeros(len(points), dtype=bool)
    details = []
    for component_id in range(count):
        indices = np.flatnonzero(labels == component_id)
        patch = points[indices]
        low, high = patch.min(0), patch.max(0)
        distance = float(target_tree.query(patch)[0].min()) if target_tree else None
        minimum_plane_height = float((patch @ plane[:3] + plane[3]).min())
        is_suspect = bool(minimum_plane_height > minimum_height and
                          (distance is None or distance > target_margin))
        suspects[indices] = is_suspect
        cells = np.unique(np.floor(patch / .005 + 1e-5).astype(np.int64), axis=0)
        details.append(dict(component_id=component_id, points=len(indices),
                            cells_5mm=len(cells), bounds_m=[low.tolist(), high.tolist()],
                            extent_m=float(np.linalg.norm(high - low)),
                            minimum_plane_height_m=minimum_plane_height,
                            min_target_distance_m=distance,
                            detached_elevated_suspect=is_suspect))
    details.sort(key=lambda item: item["points"], reverse=True)
    support = tree.query_ball_point(points, .020, return_length=True)
    return dict(points=len(points), components=count,
                detached_elevated_components=sum(d["detached_elevated_suspect"] for d in details),
                detached_elevated_points=int(suspects.sum()),
                sparse_points_lt8_in_20mm=int((support < 8).sum()),
                bounds_m=[points.min(0).tolist(), points.max(0).tolist()],
                component_details=details), suspects


def depth_consistency(points_camera0, views):
    """Screen for free-space contradictions using measured poses and 3x3 depth.

    Valid unknown/occluded observations never vote for removal. Fusion's later
    per-view registration is not in pose.json, so these remain *suspects*.
    """
    initial = next(pose for _, pose, _ in views if pose["label"] == "initial")
    T0 = np.asarray(initial["T_base_camera"])
    base = points_camera0 @ T0[:3, :3].T + T0[:3, 3]
    votes = np.zeros((len(base), 3), dtype=np.int32)
    for folder, pose, metadata in views:
        transform = np.asarray(pose["T_base_camera"])
        camera = (base - transform[:3, 3]) @ transform[:3, :3]
        z = camera[:, 2]
        intrinsics = metadata["intrinsics"]
        depth = np.load(folder / "depth_m.npy", allow_pickle=False)
        candidates = np.flatnonzero(np.isfinite(camera).all(1) & (z > 0))
        uv = np.rint(camera[candidates, :2] / z[candidates, None]
                     * [intrinsics["fx"], intrinsics["fy"]]
                     + [intrinsics["cx"], intrinsics["cy"]]).astype(int)
        u, v = uv.T
        inside = (u >= 1) & (u < depth.shape[1] - 1) & (v >= 1) & (v < depth.shape[0] - 1)
        indices, u, v = candidates[inside], u[inside], v[inside]
        patch = np.array([depth[v + dy, u + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
        valid = (np.isfinite(patch).all(0) & (patch.min(0) > metadata["min_depth"])
                 & (patch.max(0) < metadata["max_depth"]) & (np.ptp(patch, axis=0) < .010))
        indices = indices[valid]
        residual = np.median(patch[:, valid], axis=0) - z[indices]
        votes[indices, 0] += np.abs(residual) < .010
        votes[indices, 1] += residual > .020
        votes[indices, 2] += residual < -.020
    suspect = (votes[:, 0] == 0) & (votes[:, 1] >= 2)
    return suspect, votes


def recent_runs(root, count):
    records = []
    for path in root.rglob("experiment_result.json"):
        record = json.loads(path.read_text())
        records.append((datetime.fromisoformat(record["started_at"]), path, record))
    return sorted(records, key=lambda item: item[0], reverse=True)[:count]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs-root", type=Path, default=Path("logs"))
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--selection", type=Path, help="Reuse experiment paths from an earlier audit.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--connection-radius", type=float, default=.020)
    parser.add_argument("--minimum-height", type=float, default=.030)
    parser.add_argument("--target-margin", type=float, default=.015)
    args = parser.parse_args()
    if args.count < 1 or min(args.connection_radius, args.minimum_height, args.target_margin) <= 0:
        parser.error("counts and distances must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report = dict(definition={
        "frame": "base_link for actual environment_points.npy; archived PLY stays in camera0",
        "connectivity_radius_m": args.connection_radius,
        "suspect_definition": "entire connected component above table+minimum_height and outside target margin",
        "minimum_height_m": args.minimum_height, "target_margin_m": args.target_margin,
        "caution": "A suspect may be a real obstacle. This audit does not remove points.",
    }, experiments=[])
    plotted = []
    interactive = []
    if args.selection:
        selection = json.loads(args.selection.read_text())
        selected = []
        for item in selection["experiments"]:
            path = Path(item["path"]) / "experiment_result.json"
            experiment = json.loads(path.read_text())
            selected.append((datetime.fromisoformat(experiment["started_at"]), path, experiment))
    else:
        selected = recent_runs(args.logs_root, args.count)
    for _, result_path, experiment in selected:
        run = result_path.parent
        item = dict(run_id=experiment["run_id"], path=str(run),
                    target=experiment["target"], started_at=experiment["started_at"],
                    outcome=experiment["outcome"], path_clearance=experiment["path_clearance"])
        report["experiments"].append(item)
        views = []
        for path in sorted(run.glob("pointcloud_diagnostics/views/*/pose.json")):
            views.append((path.parent, json.loads(path.read_text()),
                          json.loads((path.parent / "view.json").read_text())))
        item["fusion_stages"] = []
        final_clouds = []
        for path in sorted(run.glob("pointcloud_diagnostics/fusion/*/fusion.json")):
            stages = json.loads(path.read_text())
            item["fusion_stages"].append(dict(path=str(path.parent), **stages))
            for cloud in stages["clouds"].values():
                points, _ = read_ply(path.parent / cloud["file"])
                if len(points) != cloud["points"]:
                    raise ValueError(f"cloud count mismatch: {path}")
            if views:
                points, colors = read_ply(path.parent / "final_scene.ply")
                suspect, votes = depth_consistency(points, views)
                item["fusion_stages"][-1]["ray_consistency"] = dict(
                    suspects=int(suspect.sum()),
                    definition="no stable 3x3 depth within 10mm; >=2 captures measure a surface >20mm behind point",
                    distinct_capture_count=len(views),
                    caveat="uses measured poses before fusion registration; not a ground-truth noise label")
                final_clouds.append((points, colors, suspect, votes))
        item["scenes"] = []
        for path in sorted(run.glob("scene_*/scene_meta.json")):
            meta = json.loads(path.read_text())
            if not meta["environment_points"]["available"]:
                item["scenes"].append(dict(path=str(path.parent), unavailable=True))
                continue
            points = np.load(path.parent / "environment_points.npy", allow_pickle=False)
            target = np.load(path.parent / "object_points.npy", allow_pickle=False)
            if meta["environment_points"]["frame"] != "base_link" or meta["object_points"]["frame"] != "base_link":
                raise ValueError(f"unsupported scene coordinates: {path}")
            plane = np.asarray(meta["configuration"].get("table_plane") or
                               [0., 0., 1., -meta["table_height_m"]], dtype=float)
            plane /= np.copysign(np.linalg.norm(plane[:3]), plane[2])
            audit, suspects = component_audit(points, target, args.connection_radius,
                                             plane, args.minimum_height,
                                             args.target_margin)
            refined = json.loads((path.parent / "refined_grasps.json").read_text())
            audit.update(path=str(path.parent), table_plane=plane.tolist(),
                         recorded_source=meta["environment_points"]["source"],
                         failure_categories=dict(Counter(r.get("failure_category") for r in refined)),
                         path_failures=[dict(variant_id=r["variant_id"], reason=r.get("failure_reason"),
                                             evidence=r.get("failure_evidence"))
                                        for r in refined if r.get("failure_category") == "path_failure"])
            item["scenes"].append(audit)
            ray_near = np.zeros(len(points), dtype=bool)
            actual_suspects = ray_near.copy()
            if final_clouds:
                fused, colors, ray_suspects, votes = final_clouds[-1]
                T = np.asarray(meta["T_base_camera"])
                registered = fused @ T[:3, :3].T + T[:3, 3]
                distances, nearest = cKDTree(points).query(registered[ray_suspects])
                ray_near[nearest[distances <= .005]] = True
                audit["near_ray_suspects"] = dict(
                    fusion_suspects=int(ray_suspects.sum()),
                    within_5mm_of_planner_points=int((distances <= .005).sum()),
                    unique_planner_points=int(ray_near.sum()),
                    caveat="geometric co-location after center registration; per-view residual corrections differ")
                camera0 = (points - T[:3, 3]) @ T[:3, :3]
                _, actual_votes = depth_consistency(camera0, views)
                elevated = points @ plane[:3] + plane[3] > .020
                outside_target = cKDTree(target).query(points)[0] > args.target_margin
                actual_suspects = ((actual_votes[:, 0] <= 1) & (actual_votes[:, 1] >= 2)
                                   & elevated & outside_target)
                audit["planner_depth_conflicts"] = dict(
                    points=int(actual_suspects.sum()),
                    no_support_points=int((actual_suspects & (actual_votes[:, 0] == 0)).sum()),
                    definition="height above configured table >20mm; >15mm from target; <=1 supporting capture, >=2 free-space contradictions",
                    supporting_depth_tolerance_m=.010, free_space_tolerance_m=.020,
                    caveat="center registration recovered exactly; side-view residual registration not archived, so counts are screening estimates")
                for component in audit["component_details"]:
                    if component["detached_elevated_suspect"]:
                        lo, hi = np.asarray(component["bounds_m"])
                        ix = np.all((points >= lo) & (points <= hi), axis=1)
                        component["depth_conflict_points_in_bounds"] = int((actual_suspects & ix).sum())
                np.savez_compressed(args.output_dir / f"{run.name}_{path.parent.name}_depth_conflicts.npz",
                                    points_base=points[actual_suspects], votes=actual_votes[actual_suspects])
                interactive.append((experiment, fused, colors, (votes[:, 0] <= 1) & (votes[:, 1] >= 2),
                                    points, target, actual_suspects))
            np.savez_compressed(args.output_dir / f"{run.name}_{path.parent.name}_suspects.npz",
                                points_base=points[suspects], target_base=target)
            plotted.append((experiment, path.parent.name, points, target, actual_suspects, audit))
        print(run.name, "scenes=", [(s.get("points"), s.get("detached_elevated_points"),
                                       s.get("detached_elevated_components")) for s in item["scenes"]], flush=True)
    (args.output_dir / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    with (args.output_dir / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["run_id", "target", "planner_points", "detached_elevated_points",
                         "estimated_depth_conflict_points", "no_support_subset", "path_failure_records"])
        for item in report["experiments"]:
            for scene in item["scenes"]:
                if scene.get("unavailable"):
                    continue
                conflicts = scene.get("planner_depth_conflicts", {})
                writer.writerow([item["run_id"], item["target"]["selected_label"], scene["points"],
                                 scene["detached_elevated_points"], conflicts.get("points"),
                                 conflicts.get("no_support_points"), len(scene["path_failures"])])
    if plotted:
        fig, axes = plt.subplots(len(plotted), 2, figsize=(14, 3.1 * len(plotted)), squeeze=False)
        for row, (experiment, scene, points, target, suspects, audit) in enumerate(plotted):
            for col, horizontal in enumerate((0, 1)):
                ax = axes[row, col]
                regular = points[~suspects]
                ax.scatter(regular[:, horizontal], regular[:, 2], s=.3, color="#7894a4", alpha=.45, rasterized=True)
                ax.scatter(points[suspects, horizontal], points[suspects, 2], s=3, color="#d93f2c", rasterized=True)
                ax.scatter(target[:, horizontal], target[:, 2], s=.5, color="#239c55", rasterized=True)
                ax.axhline(0., color="black", lw=.5)
                ax.set_xlabel("XY"[horizontal] + " (m)")
                ax.set_ylabel("Z (m)")
                ax.set_ylim(-.03, .16)
                ax.grid(alpha=.15)
                target_label = experiment["target"].get("selected_label", "unknown")
                ax.set_title(experiment["run_id"][:19] + " | " + target_label +
                             f" | red: {int(suspects.sum())} depth-conflict suspects", fontsize=9)
        fig.suptitle("Actual planner input | red: depth-conflict screening estimates (not proven noise); green: target", y=1.001)
        fig.tight_layout()
        fig.savefig(args.output_dir / "planner_environment_overview.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    if interactive:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        fig = make_subplots(rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "scene"}]],
                            subplot_titles=("融合最终场景（camera0）", "实际规划环境（base_link，红点为冲突疑点估计）"))
        menus = []
        for i, (experiment, fused, colors, suspects, points, target, ray_near) in enumerate(interactive):
            for col, cloud, mask, rgb in ((1, fused, suspects, colors), (2, points, ray_near, None)):
                regular = np.flatnonzero(~mask)[::2]
                color = ([f"rgb({r},{g},{b})" for r, g, b in np.rint(rgb[regular] * 255).astype(int)]
                         if rgb is not None else "#8da6b6")
                for indices, marker_color, size, label in (
                    (regular, color, 1.5, "场景"),
                    (np.flatnonzero(mask), "#f22918", 5, "深度冲突疑点"),
                ):
                    patch = cloud[indices]
                    fig.add_trace(go.Scatter3d(x=patch[:, 0], y=patch[:, 1], z=patch[:, 2],
                                              mode="markers", marker=dict(size=size, color=marker_color),
                                              name=label, visible=i == 0, showlegend=False), row=1, col=col)
            fig.add_trace(go.Scatter3d(x=target[:, 0], y=target[:, 1], z=target[:, 2],
                                      mode="markers", marker=dict(size=2, color="#2ca657"),
                                      name="目标", visible=i == 0, showlegend=False), row=1, col=2)
            menus.append(dict(label=experiment["run_id"][:19] + " " + experiment["target"]["selected_label"],
                              method="update", args=[dict(visible=[j // 5 == i for j in range(len(interactive) * 5)])]))
        fig.update_layout(title="最近十次融合检查：红点为深度矛盾疑点，不能直接作为删点依据",
                          updatemenus=[dict(buttons=menus, x=0, y=1.12)], height=800,
                          margin=dict(l=0, r=0, b=0, t=110),
                          scene=dict(aspectmode="data", camera=dict(eye=dict(x=0, y=0, z=-2), up=dict(x=0, y=-1, z=0))),
                          scene2=dict(aspectmode="data", camera=dict(eye=dict(x=1, y=-1, z=.8))))
        fig.write_html(args.output_dir / "fusion_review.html", include_plotlyjs=True, full_html=True)


if __name__ == "__main__":
    main()
