#!/usr/bin/env python3
"""Offline fringe-filter screening of saved planner inputs; no hardware imports.

Old compact runs lack source-row provenance and per-side registration. Their
source memberships and poses are estimates, not an exact planning replay.
Original experiment files are never written or relabelled.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from real_nero_grasp.gripper_fringe import (
    load_observation, filter_views, project, source_fringe_mask, component_consensus_keep_mask,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    audit = json.loads(args.audit.read_text())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = dict(mode="historical_screening_estimate", filter_version=2,
                  caveat="center registration is exact; other poses use the center correction; source membership estimated by <=10mm measured depth agreement; no IK paths replayed",
                  experiments=[])
    plotted = []
    for experiment in audit["experiments"]:
        run = Path(experiment["path"])
        for scene in experiment["scenes"]:
            if scene.get("unavailable"):
                continue
            folder = Path(scene["path"])
            meta = json.loads((folder / "scene_meta.json").read_text())
            points = np.load(folder / "environment_points.npy", allow_pickle=False)
            target = np.load(folder / "object_points.npy", allow_pickle=False)
            views = [(p.parent, json.loads(p.read_text()))
                     for p in sorted(run.glob("pointcloud_diagnostics/views/*/pose.json"))]
            T0 = np.asarray(next(pose["T_base_camera"] for _, pose in views if pose["label"] == "initial"))
            center_correction = np.asarray(meta["T_base_camera"]) @ np.linalg.inv(T0)
            observations = [load_observation(p, center_correction @ np.asarray(pose["T_base_camera"]), pose["label"])
                            for p, pose in views]
            source_indices = []
            for obs in observations:
                if obs is None:
                    source_indices.append(np.empty(0, dtype=int))
                    continue
                uv, z, valid = project(points, obs)
                ids = np.flatnonzero(valid)
                u, v = uv[ids].T
                depth = obs["depth"][v, u]
                matching = (np.isfinite(depth) & (depth > .05) & ~obs["self_mask"][v, u]
                            & (np.abs(depth - z[ids]) <= .010))
                source_indices.append(ids[matching])
            masks, stats = filter_views([points[ids] for ids in source_indices], observations, target)
            assigned = np.zeros(len(points), bool)
            retained = np.zeros(len(points), bool)
            for ids, mask in zip(source_indices, masks):
                assigned[ids] = True
                retained[ids[mask]] = True
            removed = assigned & ~retained
            pointwise_removed = removed.copy()
            fringe = np.zeros(len(points), bool)
            for ids, obs in zip(source_indices, observations):
                fringe[ids] |= source_fringe_mask(points[ids], obs)
            plane = meta["configuration"].get("table_plane") or [0., 0., 1., -meta["table_height_m"]]
            component_keep, component_audit = component_consensus_keep_mask(
                points, observations, target, plane, fringe)
            removed |= ~component_keep
            stats["component_consensus"] = component_audit
            # A point with any retained estimated source remains occupied.
            cleaned = points[~removed]
            protected = cKDTree(target).query(points)[0] <= .015
            assert not (removed & protected).any()
            item = dict(run_id=experiment["run_id"], scene=folder.name,
                        target=experiment["target"]["selected_label"],
                        input_points=len(points), retained_points=len(cleaned),
                        removed_points=int(removed.sum()), target_guard_removed=0,
                        pointwise_removed_points=int(pointwise_removed.sum()),
                        component_additional_removed_points=int((removed & ~pointwise_removed).sum()),
                        unassigned_points_retained=int((~assigned).sum()), filter_audit=stats,
                        detached_components=[])
            for component in scene["component_details"]:
                if component["detached_elevated_suspect"]:
                    low, high = np.asarray(component["bounds_m"])
                    member = np.all((points >= low) & (points <= high), axis=1)
                    item["detached_components"].append(dict(original_points=int(member.sum()),
                                                            remaining_points=int((member & ~removed).sum())))
            report["experiments"].append(item)
            np.savez_compressed(args.output_dir / f"{run.name}_{folder.name}.npz",
                                environment_before_base=points, environment_after_base=cleaned,
                                removed_base=points[removed], target_base=target)
            plotted.append((item, points, target, removed))
            print(item["run_id"], "removed=", item["removed_points"],
                  "detached=", item["detached_components"], flush=True)
    (args.output_dir / "replay.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    with (args.output_dir / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["run_id", "target", "input_points", "estimated_removed", "retained_points", "target_guard_removed",
                         "pointwise_removed_points", "component_additional_removed_points"])
        for item in report["experiments"]:
            writer.writerow([item[k] for k in ("run_id", "target", "input_points", "removed_points", "retained_points", "target_guard_removed",
                                             "pointwise_removed_points", "component_additional_removed_points")])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(plotted), 2, figsize=(13, 2.7 * len(plotted)), squeeze=False)
    for row, (item, points, target, removed) in enumerate(plotted):
        for col in range(2):
            ax = axes[row, col]
            p = points if col == 0 else points[~removed]
            ax.scatter(p[:, 0], p[:, 2], s=.4, color="#849caa", alpha=.5, rasterized=True)
            if col == 0:
                ax.scatter(points[removed, 0], points[removed, 2], s=5, color="#e7442e", rasterized=True)
            ax.scatter(target[:, 0], target[:, 2], s=.7, color="#269c55", rasterized=True)
            ax.set_ylim(-.03, .16)
            ax.set_xlabel("X (m)");ax.set_ylabel("Z (m)")
            ax.grid(alpha=.15)
            ax.set_title(item["run_id"][11:19] + " " + item["target"] +
                         (f" | before; {item['removed_points']} red candidates" if col == 0 else " | after screening"), fontsize=9)
    fig.suptitle("Historical screening estimates | registered side poses/source membership incomplete", y=1.001)
    fig.tight_layout()
    fig.savefig(args.output_dir / "before_after.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    # A compact close-up of the most recent run, suitable for reviewing the
    # detached cluster without opening the tall ten-run overview.
    if plotted:
        item, points, target, removed = plotted[0]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for i, ax in enumerate(axes):
            p = points if i == 0 else points[~removed]
            ax.scatter(p[:, 1], p[:, 2], s=1, color="#829caa", alpha=.6)
            if i == 0:
                ax.scatter(points[removed, 1], points[removed, 2], s=9, color="#e7442e")
            ax.scatter(target[:, 1], target[:, 2], s=1, color="#269c55")
            ax.set_xlim(-.05, .30);ax.set_ylim(-.02, .16)
            ax.set_xlabel("Y (m)");ax.set_ylabel("Z (m)")
            ax.set_title("Before: red = candidate removals" if i == 0 else "After point and component screening")
            ax.grid(alpha=.15)
        fig.suptitle(item["run_id"][:19] + " | historical pose/provenance estimates")
        fig.tight_layout()
        fig.savefig(args.output_dir / "latest_closeup.png", dpi=170)
        plt.close(fig)


if __name__ == "__main__":
    main()
