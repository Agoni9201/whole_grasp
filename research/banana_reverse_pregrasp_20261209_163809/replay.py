"""Compare grasp-first and fixed-retreat planning using frozen capture data."""

import argparse
from contextlib import redirect_stdout
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location(
    "full_replay", ROOT / "research/banana_full_planning_20261209/replay.py")
source = importlib.util.module_from_spec(spec)
spec.loader.exec_module(source)

from real_nero_grasp import collision, grasp_planner, ik_solver
from real_nero_grasp.execution import _collision_context_for_planned_stage
from real_nero_grasp.motion_planning import _motion_context
from real_nero_grasp.nero_refinement import qualify_hold
from real_nero_grasp.transforms import _as_pose_list
from real_nero_grasp.types import DynamicEnvironmentMap, MotionSafetyScene, PlanNotExecutable, UnsafeMotionTarget

REJECTIONS = (PlanNotExecutable, UnsafeMotionTarget)


class CheckRecorder:
    """Time all sampled paths and keep the validation outcome and limiting point."""

    def __init__(self):
        self.validation = collision.validate_motion_joint_path
        self.metrics = collision._motion_joint_path_metrics
        self.solve = ik_solver._ranked_ik_solution_records_for_flange_pose
        self.active = None
        self.paths = []
        self.ik = []

    def validate(self, start, end, context, args, label, **kwargs):
        row = dict(label=label, phase=context.phase, path_model=kwargs.get("path_model", "linear"),
                   kind="endpoint" if np.max(np.abs(np.asarray(start) - end)) < 1e-7 else "swept",
                   q_start_deg=np.rad2deg(start).tolist(), q_end_deg=np.rad2deg(end).tolist())
        self.paths.append(row)
        previous, self.active = self.active, row
        started = perf_counter()
        try:
            result = self.validation(start, end, context, args, label, **kwargs)
        except REJECTIONS as exc:
            row.update(passed=False, error=str(exc))
            raise
        else:
            row["passed"] = True
            return result
        finally:
            row["guard_seconds"] = perf_counter() - started
            self.active = previous

    def sample(self, *args, **kwargs):
        started = perf_counter()
        result = self.metrics(*args, **kwargs)
        if self.active is not None:
            self.active["sampling_seconds"] = perf_counter() - started
            for key in ("nearest_clearance", "required_clearance", "margin", "primitive", "source",
                        "sample_index", "samples", "nearest_point_base", "geometric_nearest_clearance"):
                if key in result:
                    self.active[key] = result[key]
        return result

    def rank(self, arm, flange, args, label, *positional, **kwargs):
        row = dict(label=label)
        started = perf_counter()
        try:
            solutions = self.solve(arm, flange, args, label, *positional, **kwargs)
        except REJECTIONS as exc:
            row.update(passed=False, solutions=0, error=str(exc))
            raise
        else:
            row.update(passed=True, solutions=len(solutions))
            return solutions
        finally:
            row["seconds"] = perf_counter() - started
            self.ik.append(row)

    def install(self):
        return (
            patch.object(collision, "validate_motion_joint_path", self.validate),
            patch.object(collision, "_motion_joint_path_metrics", self.sample),
            patch.object(ik_solver, "_ranked_ik_solution_records_for_flange_pose", self.rank),
        )


def args_for(experiment, archive, table, reverse, width):
    with patch.object(sys, "argv", experiment["command"]):
        args = source.parse_args()
    vars(args).update(archive["configuration"])
    args.table_workspace_state = table["table_workspace_state"]
    args.table_workspace_registered = True
    args._active_target_label = archive["object_id"]
    args.grasp_reverse_pregrasp_search = reverse
    args.genx_training_capture = False
    args.genx_training_log_mode = "full"
    args.save_dir = None
    args.grasp_stage_beam_width = args.grasp_fast_stage_beam_width
    args.ik_solution_topk = args.grasp_fast_ik_solution_topk
    args._planning_ik_seed_limit = args.grasp_fast_ik_seed_limit
    args._planning_ik_mode = "fast"
    args._planning_closed_gripper_width = width
    return args


def check_guard(recorder, start, end, context, args, label, model):
    try:
        recorder.validate(start, end, context, args, label, path_model=model)
    except REJECTIONS:
        pass
    return recorder.paths[-1]


def trial(mode, arm, args, geometry, target, scene, camera, options):
    initial_pre, grasp, lift = geometry
    recorder = CheckRecorder()
    validate, sample, solve = recorder.install()
    failures = []
    chosen = None
    before_wall = perf_counter()

    def replace_for_diagnostic(obj, **changes):
        # Isolate the search order and retreat grid under the archived guard.
        # The production flag, strict guard, and all executable settings stay unchanged.
        if (mode == "reverse_archived_guard" and isinstance(obj, MotionSafetyScene)
                and changes == {"strict_open_gripper": True}):
            return obj
        return replace(obj, **changes)

    with validate, sample, solve, patch.object(grasp_planner, "replace", replace_for_diagnostic):
        offsets = (None,) if args.grasp_reverse_pregrasp_search else (50, 40, 70, 90)
        unit = (initial_pre[:3] - grasp[:3]) / np.linalg.norm(initial_pre[:3] - grasp[:3])
        for offset in offsets:
            pre = initial_pre.copy()
            if offset is not None:
                pre[:3] = grasp[:3] + offset / 1000 * unit

            label = mode if offset is None else f"{mode}_{offset}mm"
            try:
                plan = grasp_planner.plan_up_and_over_grasp_sequence(
                    arm, pre, grasp, lift, None, target, scene, camera, args, label,
                    validation_only=True, **options)
                row = dict(workflow_preflight_ok=True, _workflow_motion_plan=plan)
                if not qualify_hold(row, args, label):
                    failures.append(dict(offset_mm=offset, reason=row["workflow_preflight_reason"]))
                    continue
            except REJECTIONS as exc:
                failures.append(dict(offset_mm=offset, reason=str(exc)))
                continue
            chosen = plan
            break
        elapsed = perf_counter() - before_wall
        planner_paths = recorder.paths[:]
        planner_ik = recorder.ik[:]
        final_paths = []
        if chosen is not None:
            all_stages = (*chosen.before_close, *chosen.after_close, *row.get("_nero_joint_hold_stages", ()))
            start = chosen.start_joints
            for stage in all_stages:
                context = _collision_context_for_planned_stage(chosen, stage)
                for model in ("linear", "nero_async"):
                    final_paths.append(check_guard(
                        recorder, start, stage.joints, context, args, stage.label, model))
                start = stage.joints
    distance = None if chosen is None else float(np.linalg.norm(
        chosen.before_close[-2].tcp_pose[:3] - grasp[:3]) * 1000)
    return dict(mode=mode, passed=chosen is not None, wall_seconds=elapsed, failures=failures,
                distance_mm=distance, direction=None if chosen is None else chosen.reverse_pregrasp_direction,
                planning_path_checks=planner_paths, final_path_checks=final_paths, ik_calls=planner_ik)


def witness(args, safety, original):
    recorder = CheckRecorder()
    validate, sample, _ = recorder.install()
    q_start = np.deg2rad(original["start_joints_deg"])
    q_pre, q_grasp = [np.deg2rad(item["joints_deg"]) for item in original["before_close"]]
    with validate, sample:
        for strict in (False, True):
            local_scene = replace(safety, strict_open_gripper=strict)
            prefix = "strict" if strict else "legacy"
            for tag, q0, q1, phase in (
                ("grasp_endpoint", q_grasp, q_grasp, "target_approach"),
                ("pregrasp_endpoint", q_pre, q_pre, "target_approach"),
                ("transit", q_start, q_pre, "free_open"),
                ("approach", q_pre, q_grasp, "target_approach"),
            ):
                for model in ("linear",) if np.array_equal(q0, q1) else ("linear", "nero_async"):
                    check_guard(recorder, q0, q1, _motion_context(local_scene, phase), args,
                                f"{prefix}_{tag}", model)
        grasp_tcp = np.asarray(original["before_close"][-1]["tcp_pose"])
        attached = collision._target_points_in_tcp(safety.target_base, grasp_tcp, args)
        support = collision._build_initial_support_release(safety, grasp_tcp, args)
        start = q_grasp
        for stage in original["after_close"]:
            phase = stage["phase"]
            end = np.deg2rad(stage["joints_deg"])
            context = _motion_context(
                safety, phase, attached_target_tcp=attached, min_tcp_z=stage["min_tcp_z"],
                runtime_min_tcp_z_slack=stage["runtime_min_tcp_z_slack"],
                initial_support_release=support if phase == "support_release" else None,
                closed_gripper_width=original["closed_gripper_width"],
                require_support_release_latch_at_endpoint=stage["require_support_release_latch_at_endpoint"],
            )
            for model in ("linear", "nero_async"):
                check_guard(recorder, start, end, context, args, f"archived_{phase}", model)
            start = end
    return recorder.paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=int, choices=(9, 10, 11))
    parser.add_argument("--diagnostic", action="store_true",
                        help="Evaluate the reverse search using only the archived guard, entirely offline")
    parser.add_argument("--archived-path", action="store_true",
                        help="Only revalidate the archived joints for candidate 10")
    parsed = parser.parse_args()
    candidate = parsed.candidate
    if parsed.archived_path and (candidate != 10 or parsed.diagnostic):
        parser.error("--archived-path requires candidate 10 and no --diagnostic")
    run = next(source.INPUT.glob("2026-12-09_16-38-09*"))
    experiment = source.read(run / "experiment_result.json")
    archive = source.read(run / "scene_0001/scene_meta.json")
    capture = Path(experiment["artifacts"]["primary_capture_dir"])
    table_dir = capture / "table_reference"
    table = source.read(table_dir / "table_reference_report.json")
    original = source.read(capture / "whole_workflow_motion_plan.json")
    target = source.o3d.io.read_point_cloud(str(capture / "graspnet_target_full.ply"))
    with np.load(table_dir / "registered_scene.npz", allow_pickle=False) as arrays:
        scene, environment = source.cloud(arrays, "scene"), source.cloud(arrays, "environment")
        camera = arrays["T_base_camera"]
        map_fields = {k[4:]: arrays[k] for k in arrays.files if k.startswith("map_")}
        environment_map = DynamicEnvironmentMap(**(table["environment_map_metadata"] | map_fields))
    options = dict(motion_environment_cloud=environment, motion_environment_map=environment_map)
    args = args_for(experiment, archive, table, False, original["closed_gripper_width"])
    if candidate == 10:
        initial_q = np.deg2rad(original["start_joints_deg"])
        geometry = [np.asarray(r["tcp_pose"]) for r in (*original["before_close"], original["after_close"][0])]
        variant_id = archive["passed_variant_ids"][0]
    else:
        suffix = {9: "g32:v1378", 11: "g17:v1392"}[candidate]
        rows = source.read(run / "scene_0001/refined_grasps.json")
        variant = next(v for v in rows if v["variant_id"].endswith(":" + suffix))
        call = variant["pregrasp_ik_calls"][0]
        initial_q = archive["teacher_joint_states"][call["seed_q_ref"]]["value_rad"]
        pre = np.array(call["pose_base_tcp"])
        grasp = pre.copy()
        grasp[:3, 3] += variant["pregrasp_offset_m"] * grasp[:3, 0]
        lift = grasp.copy()
        lift[2, 3] += 0.025
        geometry = [_as_pose_list(T) for T in (pre, grasp, lift)]
        variant_id = variant["variant_id"]
    arm = source.FrozenArm(initial_q, args)
    safety = collision.prepare_motion_safety_scene(
        target, scene, camera, args, current_joints=arm.get_joint_angles(), **{
            "motion_environment_cloud": environment, "environment_map": environment_map})
    assert np.array_equal(safety.environment_base, np.load(run / "scene_0001/environment_points.npy"))
    result = dict(candidate=candidate, variant_id=variant_id, geometry=[x.tolist() for x in geometry], trials=[])
    if parsed.archived_path:
        modes, name = (), f"candidate_{candidate}_archived_path"
    elif parsed.diagnostic:
        modes, name = ("reverse_archived_guard",), f"candidate_{candidate}_diagnostic"
    else:
        modes, name = ("legacy", "reverse"), f"candidate_{candidate}"
    with (OUT / f"{name}.log").open("w") as stream, redirect_stdout(stream):
        for mode in modes:
            local = args_for(experiment, archive, table, mode != "legacy", original["closed_gripper_width"])
            outcome = trial(mode, arm, local, geometry, target, scene, camera, options)
            result["trials"].append(outcome)
            print(f"[replay] {candidate} {mode} passed={outcome['passed']} seconds={outcome['wall_seconds']:.3f}", flush=True)
        if candidate == 10 and not parsed.diagnostic:
            result["archived_joint_witness"] = witness(args, safety, original)
    def sanitize(value):
        if isinstance(value, dict):
            return {k: sanitize(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [sanitize(v) for v in value]
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            return None
        return value
    (OUT / f"{name}.json").write_text(json.dumps(sanitize(result), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
