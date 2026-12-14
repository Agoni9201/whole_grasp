"""Time the saved pregrasp IK calls and their open-gripper transit checks offline."""

import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import open3d as o3d

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
RUN = ROOT / "logs/sim_evidence_nbv_real_20261209/banana_e3/2026-12-10_13-25-36_732248_p441904"
sys.path.insert(0, str(ROOT))

from real_nero_grasp.collision import _bounded_motion_points, validate_motion_joint_path
from real_nero_grasp.ik_solver import _get_ik_solver, _solve_ik_solutions_for_flange_pose
from real_nero_grasp.motion_planning import _check_motion_joint_margin, _motion_context
from real_nero_grasp.transforms import _as_pose_list
from real_nero_grasp.types import MotionSafetyScene, PlanNotExecutable, UnsafeMotionTarget


def read(path):
    return json.loads(path.read_text())


def check_transit(solutions, start, context, args):
    rows = []
    for rank, joints in enumerate(solutions, 1):
        started = perf_counter()
        result = dict(rank=rank)
        try:
            _check_motion_joint_margin(joints, args, "offline_pregrasp")
            metrics = validate_motion_joint_path(
                start, joints, context, args, f"offline_pregrasp_ik_option{rank}"
            )
        except (PlanNotExecutable, UnsafeMotionTarget) as exc:
            result.update(passed=False, reason=str(exc))
        else:
            result.update(passed=True, margin_mm=metrics["margin"] * 1000)
        result["seconds"] = perf_counter() - started
        rows.append(result)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("banana", "clear"))
    parser.add_argument("--range", type=int, nargs=2, metavar=("START", "STOP"))
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--output", type=Path, default=OUT)
    opts = parser.parse_args()
    case = opts.case
    run, output = opts.run.resolve(), opts.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    scene_dir = run / ("scene_0001" if case == "banana" else "scene_0002")
    archive = read(scene_dir / "scene_meta.json")
    primary = Path(read(run / "experiment_result.json")["artifacts"]["primary_capture_dir"])
    capture = primary if case == "banana" else next(run.glob("*/clear_round_1"))
    table = capture / "table_reference"
    args = argparse.Namespace(**archive["configuration"])
    args._planning_worker = True
    args._planning_ik_mode = "fast"
    args.table_workspace_state = read(table / "table_reference_report.json")["table_workspace_state"]
    args.table_workspace_registered = True
    args.save_dir = None
    with np.load(table / "registered_scene.npz") as arrays:
        camera = arrays["T_base_camera"]
    target_camera = np.asarray(o3d.io.read_point_cloud(str(capture / "graspnet_target_full.ply")).points)
    target = _bounded_motion_points(target_camera @ camera[:3, :3].T + camera[:3, 3], args)
    env = np.load(scene_dir / "environment_points.npy")
    scene = MotionSafetyScene(_bounded_motion_points(np.vstack([env, target]), args), env, target)
    context = _motion_context(scene, "free_open")
    historical = [
        call for row in read(scene_dir / "refined_grasps.json") if row["attempt_stage"] == "pickup_path"
        for call in row.get("pregrasp_ik_calls", [])
    ]
    assert len({(row["teacher_context_id"], row["label"]) for row in historical}) == len(historical)
    output_name = case
    if opts.range is not None:
        first, last = opts.range
        if not 0 <= first < last <= len(historical):
            parser.error("--range must select a nonempty slice of the archived calls")
        historical = historical[first:last]
        output_name += f"_{first}-{last}"
    # Keep solver initialization and file IO outside the individual IK measurements.
    _get_ik_solver(args)
    rows = []
    seeds = []
    for call in historical:
        start = np.array(archive["teacher_joint_states"][call["seed_q_ref"]]["value_rad"])
        flange = _as_pose_list(np.array(call["pose_base_flange"]))
        started = perf_counter()
        try:
            solutions = _solve_ik_solutions_for_flange_pose(
                None, flange, args, call["label"] + "_plan",
                current_joints_override=start, seed_limit=args.grasp_fast_ik_seed_limit,
                top_k=args.grasp_fast_ik_solution_topk, quiet=True,
            )
        except PlanNotExecutable:
            solutions = []
        elapsed = perf_counter() - started
        rows.append(dict(label=call["label"], historical_status=call["status"], replay_solutions=len(solutions),
                         historical_solutions=call["retained_solution_count"], endpoint_ik_seconds=elapsed))
        seeds.append((start, solutions))
    ik_total = sum(row["endpoint_ik_seconds"] for row in rows)
    print(f"[{case}] replayed {len(rows)} pregrasp IK calls in {ik_total:.3f}s", flush=True)
    with (output / f"{output_name}_endpoint_ik.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row, (start, solutions) in zip(rows, seeds):
        row["transit_checks"] = check_transit(solutions, start, context, args)
    checks = [check for row in rows for check in row["transit_checks"]]
    summary = dict(case=case, source_run=run.name, env_points=len(env), target_points=len(target),
                   endpoint_ik_calls=len(rows), endpoint_ik_seconds=ik_total,
                   endpoint_status_matches=sum((row["replay_solutions"] > 0)
                                               == (row["historical_status"] == "pass") for row in rows),
                   retained_solution_count_matches=sum(row["replay_solutions"] == (row["historical_solutions"] or 0)
                                                       for row in rows),
                   transit_checks=len(checks), transit_seconds=sum(check["seconds"] for check in checks),
                   trials=rows)
    (output / f"{output_name}_pregrasp_replay.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"[{case}] {len(checks)} transit collision guard calls in {summary['transit_seconds']:.3f}s", flush=True)


if __name__ == "__main__":
    main()
