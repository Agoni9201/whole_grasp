"""Replay the December 10 banana experiments with paired planning settings."""

import argparse
from functools import wraps
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "banana_full_planning_20261209"))
from replay import (FrozenArm, INPUT, cloud, o3d, parse_args, read, restore_candidates)

from real_nero_grasp import grasp_planner
from real_nero_grasp.collision import prepare_motion_safety_scene
from real_nero_grasp.grasp_candidates import (
    annotate_grasp_candidate_physical_aperture as aperture,
    annotate_grasp_candidate_reachability as reachability,
)
from real_nero_grasp.genx_training_log import plain
from real_nero_grasp.nero_refinement import refine_failed_candidates
from real_nero_grasp.planning_process import close_planning_process
from real_nero_grasp.planning_timing import GraspPlanningTiming
from real_nero_grasp.types import DynamicEnvironmentMap, PlanNotExecutable, UnsafeMotionTarget

RUNS = {"15-50": "2026-12-10_15-50-07_961952_p504158",
        "16-01": "2026-12-10_16-01-16_873598_p513399"}


def replay(run, output, reverse, refinement_budget):
    experiment = read(run / "experiment_result.json")
    archive = read(run / "scene_0001/scene_meta.json")
    capture = Path(experiment["artifacts"]["primary_capture_dir"])
    table_dir = capture / "table_reference"
    table = read(table_dir / "table_reference_report.json")
    with patch.object(sys, "argv", experiment["command"]):
        args = parse_args()
    vars(args).update(archive["configuration"])
    original_reverse = args.grasp_reverse_pregrasp_search
    args.grasp_reverse_pregrasp_search = reverse
    args.table_workspace_state = table["table_workspace_state"]
    args.table_workspace_registered = True
    args._active_target_label = archive["object_id"]
    args.save_dir = str(output)
    args.execute = False
    if refinement_budget is not None:
        args.nero_refine_timeout_s = refinement_budget
    args._grasp_planning_timing = GraspPlanningTiming(archive["plan_label"], True)

    target = o3d.io.read_point_cloud(str(capture / "graspnet_target_full.ply"))
    with np.load(table_dir / "registered_scene.npz", allow_pickle=False) as arrays:
        scene, environment = cloud(arrays, "scene"), cloud(arrays, "environment")
        camera = arrays["T_base_camera"]
        map_fields = {k[4:]: arrays[k] for k in arrays.files if k.startswith("map_")}
    environment_map = DynamicEnvironmentMap(**(table["environment_map_metadata"] | map_fields))
    arm = FrozenArm(archive["q_planning_start"]["value_rad"], args)
    options = dict(place_xyz=args.place_xyz, motion_environment_cloud=environment,
                   motion_environment_map=environment_map)
    reconstructed = prepare_motion_safety_scene(
        target, scene, camera, args, current_joints=arm.get_joint_angles(),
        motion_environment_cloud=environment, environment_map=environment_map,
    )
    archived_points = np.load(run / "scene_0001/environment_points.npy", allow_pickle=False)
    if not np.array_equal(reconstructed.environment_base, archived_points):
        raise ValueError("Reconstructed collision map differs from the archived environment points")

    rows = restore_candidates(capture)
    label = archive["plan_label"]
    tcp = arm.get_tcp_pose()
    preflight = grasp_planner.annotate_grasp_candidate_workflow_preflight
    plan_route = grasp_planner.plan_up_and_over_grasp_sequence
    route_attempts = []

    @wraps(plan_route)
    def timed_route(*route_args, **kwargs):
        route_label = route_args[9]
        before = perf_counter()
        record = dict(label=route_label)
        try:
            result = plan_route(*route_args, **kwargs)
        except (PlanNotExecutable, UnsafeMotionTarget) as exc:
            record.update(passed=False, reason=str(exc))
            raise
        else:
            record.update(passed=True, direction=result.reverse_pregrasp_direction)
            return result
        finally:
            record["seconds"] = perf_counter() - before
            route_attempts.append(record)
            print(f"[replay][route] {route_label} passed={record.get('passed')} "
                  f"seconds={record['seconds']:.3f}", flush=True)

    print(f"[replay] {run.name} reverse={reverse} candidates={len(rows)} "
          f"verified_environment_points={len(archived_points)} budget={args.nero_refine_timeout_s}s",
          flush=True)
    started = perf_counter()
    with patch.object(grasp_planner, "plan_up_and_over_grasp_sequence", timed_route):
        rows = aperture(rows, target, camera, tcp, args)
        rows = reachability(rows, camera, tcp, args, arm=arm)
        rows = preflight(rows, arm, args, target, scene, camera, tcp, label, **options)
        before_refinement = perf_counter()
        rows = refine_failed_candidates(
            rows, arm, args, target, scene, camera, tcp, label, output,
            preflight=preflight, aperture=aperture, reachability=reachability,
            preflight_options=options,
        )
    finished = perf_counter()

    def stages(values):
        return [dict(label=stage.label, phase=stage.phase, tcp_pose=stage.tcp_pose,
                     joints_deg=np.rad2deg(stage.joints),
                     path_clearance_margin_m=stage.path_clearance_margin)
                for stage in values]

    valid = []
    for row in rows:
        if row.get("nero_full_route_ok"):
            plan = row["_workflow_motion_plan"]
            valid.append(dict(
                candidate=row["idx"], generator_index=row["generator_index"],
                refinement=row.get("nero_refinement_family"),
                direction=plan.reverse_pregrasp_direction,
                retreat_mm=np.linalg.norm(plan.before_close[-1].tcp_pose[:3]
                                          - plan.before_close[-2].tcp_pose[:3]) * 1000.0,
                before_close=stages(plan.before_close), after_close=stages(plan.after_close),
                hold=stages(row.get("_nero_joint_hold_stages", ())),
            ))
    result = dict(
        run_id=run.name, archive_reverse_pregrasp=original_reverse, reverse_pregrasp=reverse,
        full_fallback=args.grasp_progressive_full_fallback,
        trajectory_executor=args.trajectory_executor, refinement_budget_s=args.nero_refine_timeout_s,
        verified_environment_points=len(archived_points), target_points=len(target.points),
        start_joints_deg=np.rad2deg(arm.get_joint_angles()),
        planner_seconds=finished - started, native_preflight_seconds=before_refinement - started,
        refinement_seconds=finished - before_refinement, valid=valid,
        timing=args._grasp_planning_timing.summary(), route_attempts=route_attempts,
        refinement=read(output / "nero_refinement.json"),
    )
    (output / "result.json").write_text(json.dumps(plain(result), indent=2, allow_nan=False) + "\n")
    print(f"[replay] complete valid={len(valid)} planning_seconds={result['planner_seconds']:.3f}",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=RUNS)
    parser.add_argument("mode", choices=("fixed", "reverse"))
    parser.add_argument("--refinement-budget", type=float)
    opts = parser.parse_args()
    suffix = "" if opts.refinement_budget is None else f"_{opts.refinement_budget:g}s"
    output = OUT / f"{opts.run}_{opts.mode}{suffix}"
    output.mkdir(exist_ok=True)
    try:
        replay(INPUT / RUNS[opts.run], output, opts.mode == "reverse", opts.refinement_budget)
    finally:
        close_planning_process()


if __name__ == "__main__":
    main()
