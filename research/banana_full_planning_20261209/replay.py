"""Replay saved grasp planning with the production fast/full and refinement code."""

import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import open3d as o3d

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
INPUT = ROOT / "logs/sim_evidence_nbv_real_20261209/banana_e3"
sys.path.insert(0, str(ROOT))

from real_nero_grasp import grasp_planner, planning_process
from real_nero_grasp.cli import parse_args
from real_nero_grasp.collision import _tcp_transform_from_joints, prepare_motion_safety_scene
from real_nero_grasp.grasp_candidates import (
    annotate_grasp_candidate_physical_aperture,
    annotate_grasp_candidate_reachability,
)
from real_nero_grasp.nero_refinement import refine_failed_candidates
from real_nero_grasp.planning_process import close_planning_process
from real_nero_grasp.transforms import _as_pose_list, _make_T_from_pose
from real_nero_grasp.types import DynamicEnvironmentMap, PlanNotExecutable, UnsafeMotionTarget


class FrozenArm:
    """Recorded joint feedback and software FK, with no motion interface."""

    def __init__(self, q, args):
        self.joints = np.array(q, dtype=float)
        self.tcp_pose = _as_pose_list(_tcp_transform_from_joints(q, args))
        self.tcp_inverse = np.linalg.inv(_make_T_from_pose(args.tcp_offset))

    def get_joint_angles(self):
        return self.joints.copy()

    def get_tcp_pose(self):
        return self.tcp_pose.copy()

    def get_tcp2flange_pose(self, pose):
        return _as_pose_list(_make_T_from_pose(pose) @ self.tcp_inverse)


def read(path):
    return json.loads(path.read_text())


def cloud(arrays, label):
    result = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(arrays[label + "_points"]))
    colors = arrays[label + "_colors"]
    if len(colors):
        result.colors = o3d.utility.Vector3dVector(colors)
    return result


def restore_candidates(capture):
    rows = read(capture / "grasp_candidates.json")
    for row in rows:
        row["grasp"] = SimpleNamespace(
            width=row["graspnet_width"], depth=row["graspnet_depth"],
            height=row["graspnet_height"], score=row["graspnet_score"],
            translation=np.array(row["graspnet_translation_camera"]),
            rotation_matrix=np.array(row["graspnet_rotation_matrix_camera"]),
            nero_tcp_pose_camera=np.array(row["genx_tcp_pose_camera"]),
            nero_tcp_contact_advance=row["genx_contact_advance_m"],
        )
    return rows


def replay(run, mode, refinement_budget, candidate_ids, resume_result):
    experiment = read(run / "experiment_result.json")
    archived = read(run / "scene_0001/scene_meta.json")
    capture = ROOT / experiment["artifacts"]["primary_capture_dir"]
    table_dir = capture / "table_reference"
    table = read(table_dir / "table_reference_report.json")
    with patch.object(sys, "argv", experiment["command"]):
        args = parse_args()
    vars(args).update(archived["configuration"])
    args.grasp_progressive_full_fallback = mode == "full"
    args.table_workspace_state = table["table_workspace_state"]
    args.table_workspace_registered = True
    args._active_target_label = archived["object_id"]
    if refinement_budget is not None:
        args.nero_refine_timeout_s = refinement_budget
    key = run.name[11:16] + "_" + mode
    if refinement_budget is not None:
        key += f"_{refinement_budget:g}s"
    if candidate_ids:
        key += "_c" + "-".join(map(str, candidate_ids))
    failures = set()
    if resume_result is not None:
        previous = read(resume_result)
        if (previous["run_id"] != run.name or previous["mode"] != mode
                or previous["candidate_ids"] != candidate_ids or previous["valid"]):
            raise ValueError("Resume requires a matching replay with no accepted candidate")
        failures = {(r["idx"], r["family"], r["advance_m"])
                    for r in previous["refinement"]["attempts"] if not r["accepted"]}
        key += "_resume"
    output = OUT / key
    output.mkdir(exist_ok=True)
    args.save_dir = str(output)
    args.genx_training_capture = False
    args.genx_training_log_mode = "full"

    target = o3d.io.read_point_cloud(str(capture / "graspnet_target_full.ply"))
    with np.load(table_dir / "registered_scene.npz", allow_pickle=False) as arrays:
        scene, environment = cloud(arrays, "scene"), cloud(arrays, "environment")
        camera = arrays["T_base_camera"]
        map_fields = {field[4:]: arrays[field] for field in arrays.files if field.startswith("map_")}
        environment_map = DynamicEnvironmentMap(**(table["environment_map_metadata"] | map_fields))
    arm = FrozenArm(archived["q_planning_start"]["value_rad"], args)
    reconstructed = prepare_motion_safety_scene(
        target, scene, camera, args, current_joints=arm.get_joint_angles(),
        motion_environment_cloud=environment, environment_map=environment_map,
    )
    saved_points = np.load(run / "scene_0001/environment_points.npy")
    if not np.array_equal(reconstructed.environment_base, saved_points):
        raise ValueError("Reconstructed planner environment differs from the archive")
    rows = restore_candidates(capture)
    if candidate_ids:
        rows = [row for row in rows if row["idx"] in candidate_ids]
        if len(rows) != len(candidate_ids):
            raise ValueError("A requested candidate was absent from the archive")
    aperture = annotate_grasp_candidate_physical_aperture
    reachability = annotate_grasp_candidate_reachability
    preflight = grasp_planner.annotate_grasp_candidate_workflow_preflight
    route_planner = grasp_planner.plan_up_and_over_grasp_sequence
    request = planning_process.checked_request
    route_attempts = []
    options = dict(place_xyz=args.place_xyz, motion_environment_cloud=environment,
                   motion_environment_map=environment_map)

    def timed_route(*route_args, **kwargs):
        label = route_args[9]
        trial = dict(label=label, mode=route_args[8]._planning_ik_mode)
        started = time.perf_counter()
        try:
            result = route_planner(*route_args, **kwargs)
        except (PlanNotExecutable, UnsafeMotionTarget) as exc:
            trial.update(passed=False, error=str(exc))
            raise
        else:
            trial.update(passed=True)
            return result
        finally:
            trial["seconds"] = time.perf_counter() - started
            route_attempts.append(trial)
            if trial["mode"] == "full":
                print(f"[replay][full] {label} passed={trial.get('passed')} seconds={trial['seconds']:.3f}", flush=True)

    def skip_finished_refinements(operation, data, request_args):
        groups = request(operation, data, request_args)
        if operation == "nero_grasp_geometry" and failures:
            for group in groups:
                proposals = group["proposals"][:args.nero_refine_max_route_variants]
                group["proposals"] = [
                    p for p in proposals if (group["idx"], p["family"], p["advance_m"]) not in failures
                ]
        return groups

    label = archived["plan_label"]
    print(f"[replay] {run.name} {mode} rows={len(rows)} original_budget={args.nero_refine_timeout_s}s", flush=True)
    start = time.perf_counter()
    with (
        patch.object(grasp_planner, "plan_up_and_over_grasp_sequence", timed_route),
        patch.object(planning_process, "checked_request", skip_finished_refinements),
    ):
        filtered = aperture(rows, target, camera, arm.get_tcp_pose(), args)
        filtered = reachability(filtered, camera, arm.get_tcp_pose(), args, arm=arm)
        filtered = preflight(filtered, arm, args, target, scene, camera, arm.get_tcp_pose(), label, **options)
        initial_seconds = time.perf_counter() - start
        filtered = refine_failed_candidates(
            filtered, arm, args, target, scene, camera, arm.get_tcp_pose(), label, output,
            preflight=preflight, aperture=aperture, reachability=reachability, preflight_options=options,
        )
    elapsed = time.perf_counter() - start
    valid = []
    for row in filtered:
        if not row.get("nero_full_route_ok"):
            continue
        plan = row["_workflow_motion_plan"]
        valid.append(dict(candidate=row["idx"], generator_index=row["generator_index"],
                          refinement=row.get("nero_refinement_family"),
                          before_close=[stage.label for stage in plan.before_close],
                          after_close=[stage.label for stage in plan.after_close],
                          hold=[stage.label for stage in row.get("_nero_joint_hold_stages", ())]))
    result = dict(run_id=run.name, mode=mode, full_fallback=args.grasp_progressive_full_fallback,
                  refinement_budget_s=args.nero_refine_timeout_s, environment_points=len(saved_points),
                  candidate_ids=candidate_ids,
                  resume_result=str(resume_result) if resume_result else None,
                  target_points=len(target.points), start_q_deg=np.rad2deg(arm.joints).tolist(),
                  initial_seconds=initial_seconds, refinement_and_hold_seconds=elapsed-initial_seconds,
                  planner_seconds=elapsed, valid=valid, route_attempts=route_attempts,
                  refinement=read(output / "nero_refinement.json"),
                  historical_refinement=archived["refinement_search"])
    (output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"[replay] complete {key} valid={len(valid)} planning_seconds={elapsed:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("fast", "full"), required=True)
    parser.add_argument("--run", choices=("12-37", "13-08"), nargs="+", default=("12-37", "13-08"))
    parser.add_argument("--refinement-budget", type=float)
    parser.add_argument("--candidate-ids", type=int, nargs="+")
    parser.add_argument("--resume-result", type=Path)
    opts = parser.parse_args()
    for start in opts.run:
        run = next(INPUT.glob(f"2026-12-09_{start}-*"))
        try:
            replay(run, opts.mode, opts.refinement_budget, opts.candidate_ids, opts.resume_result)
        finally:
            close_planning_process()


if __name__ == "__main__":
    main()
