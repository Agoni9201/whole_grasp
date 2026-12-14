"""Replay saved poses and point clouds without connecting to the robot."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
RUN = ROOT / "logs/sim_evidence_nbv_real_20261209/banana_e3/2026-12-09_12-37-21_152571_p61303"
PRIMARY = RUN / "2026-12-09_12-37-54_027039"
SCENE = RUN / "scene_0001"
AUDIT_ALL = "--all" in sys.argv
sys.path.insert(0, str(ROOT))

from real_nero_grasp.cli import parse_args
from real_nero_grasp.collision import (
    _motion_configuration_metrics,
    _motion_joint_path_metrics,
    _tcp_transform_from_joints,
    _bounded_motion_points,
)
from real_nero_grasp.ik_solver import _solve_ik_solutions_for_flange_pose
from real_nero_grasp.motion_planning import _motion_context
from real_nero_grasp.transforms import _as_pose_list
from real_nero_grasp.types import MotionSafetyScene, PlanNotExecutable


def read_json(path):
    return json.loads(path.read_text())


def transform(points, matrix):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def solve(pose, q_start, args, label):
    try:
        return _solve_ik_solutions_for_flange_pose(
            None, _as_pose_list(pose), args, label,
            current_joints_override=q_start, seed_limit=8, top_k=2, quiet=True,
        )
    except PlanNotExecutable:
        return []


def path(q_start, q_end, context, args):
    delta = np.max(np.abs(np.rad2deg(q_end - q_start)))
    record = dict(q_start_deg=np.rad2deg(q_start).tolist(),
                  q_end_deg=np.rad2deg(q_end).tolist(), sweep_deg=float(delta))
    if delta > float(args.motion_path_max_joint_delta_deg):
        return record
    metrics = _motion_joint_path_metrics(q_start, q_end, context, args)
    alpha = metrics["sample_index"] / (metrics["samples"] - 1)
    q_sample = q_start + alpha * (q_end - q_start)
    # Obtain all violating points for the limiting primitive at this sample.
    args._preoffset_collision_feedback = {}
    try:
        metrics.update(_motion_configuration_metrics(q_sample, context, args))
    finally:
        del args._preoffset_collision_feedback
    record.update(metrics=metrics, q_sample_deg=np.rad2deg(q_sample).tolist(),
                  T_base_tcp_sample=_tcp_transform_from_joints(q_sample, args).tolist())
    return record


def main():
    import open3d as o3d

    meta = read_json(SCENE / "scene_meta.json")
    sys.argv = [sys.argv[0], "--calib-json", meta["configuration"]["calib_json"]]
    args = parse_args()
    vars(args).update(meta["configuration"])
    args._planning_worker = True
    table = read_json(PRIMARY / "table_reference/table_reference_report.json")
    args.table_workspace_state = table["table_workspace_state"]
    args.save_dir = None
    env = np.load(SCENE / "environment_points.npy")
    camera_target = np.asarray(o3d.io.read_point_cloud(str(PRIMARY / "graspnet_target_full.ply")).points)
    target = _bounded_motion_points(transform(camera_target, np.array(meta["T_base_camera"])), args)
    full = _bounded_motion_points(np.vstack([env, target]), args)
    print(f"Point counts (full/local environment/final target): {len(full)}, {len(env)}, {len(target)}", flush=True)
    scene = MotionSafetyScene(full_scene_base=full, environment_base=env, target_base=target)
    free = _motion_context(scene, "free_open")
    approach = _motion_context(scene, "target_approach")
    source_trees = (cKDTree(env), cKDTree(target))
    rows = read_json(SCENE / "refined_grasps.json")
    examples = {"g34:v1", "g34:v1273", "g34:v1276", "g22:v1323"}
    offsets = (.05, .04, .07, .09)
    replay = []
    for row in rows:
        suffix = row["variant_id"].split(":", 1)[1]
        if suffix not in examples and not (
            AUDIT_ALL and row["attempt_stage"] == "pickup_path"
            and row["failure_category"] == "path_failure"
        ):
            continue
        call = row["pregrasp_ik_calls"][0]
        offset = offsets[row["attempt_index"]]
        q_start = np.array(meta["teacher_joint_states"][call["seed_q_ref"]]["value_rad"])
        pre = np.array(call["pose_base_tcp"])
        flange = np.array(call["pose_base_flange"])
        grasp = pre.copy()
        grasp[:3, 3] += offset * pre[:3, 0]
        grasp_flange = flange.copy()
        grasp_flange[:3, 3] += offset * pre[:3, 0]
        end_options = solve(flange, q_start, args, call["label"] + "_plan")
        result = dict(variant=suffix, failure=row["failure_reason"], offset_m=offset,
                      historical_ik=call, tcp_pre=pre.tolist(), tcp_grasp=grasp.tolist(),
                      flange_pre=flange.tolist(), q_start_deg=np.rad2deg(q_start).tolist(),
                      pregrasp=[], approach=[])
        for q_pre in end_options:
            pre_record = path(q_start, q_pre, free, args)
            result["pregrasp"].append(pre_record)
            if pre_record.get("metrics", {}).get("margin", -1) < 0:
                continue
            for q_grasp in solve(grasp_flange, q_pre, args, "offline_grasp_plan"):
                result["approach"].append(path(q_pre, q_grasp, approach, args))
        for stage in ("pregrasp", "approach"):
            for record in result[stage]:
                metrics = record.get("metrics", {})
                if "nearest_point_base" in metrics:
                    metrics["distance_to_environment_m"], metrics["distance_to_target_m"] = [
                        float(tree.query(metrics["nearest_point_base"])[0]) for tree in source_trees
                    ]
                print(suffix, stage, record["sweep_deg"], {
                    key: metrics.get(key) for key in (
                        "primitive", "source", "nearest_clearance", "sample_index", "samples",
                        "nearest_point_base", "distance_to_environment_m", "distance_to_target_m",
                    )
                }, flush=True)
        print(suffix, "pregrasp IK branches", len(end_options), flush=True)
        replay.append(result)
    filename = "replay_all.json" if AUDIT_ALL else "replay.json"
    (OUT / filename).write_text(json.dumps(replay, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
