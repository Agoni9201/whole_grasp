#!/usr/bin/env python3
"""Capture a stationary RGB-D scene and preview native or adapted GenX poses."""

import argparse
from datetime import datetime
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from real_nero_grasp import runtime
from real_nero_grasp.genx_training_log import TrainingRun
from real_nero_grasp.grasp_workflow import _prepare_graspnet_target_cloud
from real_nero_grasp.graspgenx_integration import (
    adapter_options, adapter_scene_context, generate_graspgenx_candidates,
)
from real_nero_grasp.grasp_geometry import _axis_vector
from real_nero_grasp.transforms import _as_pose_list, _make_T_from_pose
from real_nero_grasp.types import PlanNotExecutable
from real_nero_grasp.visualization import draw_open3d_preview
from tools.calibrate_d435i_charuco import NeroReadOnlyFeedback, stationary_pair


def check_endpoint_ik(rows, arm, args, asset_tcp):
    tool_to_flange = np.linalg.inv(_make_T_from_pose(args.tcp_offset))
    approach = _axis_vector(args.tool_approach_axis)
    for row in rows:
        goal = np.asarray(row["pose_base_asset"]) @ asset_tcp
        pre = goal.copy()
        pre[:3, 3] -= args.pregrasp_offset * (goal[:3, :3] @ approach)
        for key, pose in (("target_ik", goal), ("pregrasp_ik", pre)):
            try:
                runtime._solve_ik_for_flange_pose(
                    arm, _as_pose_list(pose @ tool_to_flange), args, key, quiet=True)
            except PlanNotExecutable:
                row[key] = "no_solution"
            else:
                row[key] = "pass"


def summarize(rows):
    summary = {}
    for name, group in (("all", rows), ("retained", [r for r in rows if r["retained_by_sampler_topk"]])):
        table = [row["table"] for row in group]
        ik = [row.get("target_ik", "not_checked") for row in group]
        joint = ["fail" if a == "fail" or b == "no_solution" else
                 "pass" if a == b == "pass" else "not_checked" for a, b in zip(table, ik)]
        summary[name] = {"total": len(group), **{
            key: dict(passed=values.count("pass"), failed=values.count("fail") + values.count("no_solution"),
                      unknown=values.count("not_checked"))
            for key, values in (("table", table), ("target_ik", ik), ("joint", joint))}}
    return summary


def show(cloud, rows, camera, args):
    o3d = runtime.get_o3d()
    top = max((r for r in rows if r["retained_by_sampler_topk"]), key=lambda r: r["genx_score"])
    inverse = np.linalg.inv(camera)
    points, lines, colors = [], [], []
    for row in rows:
        pose = inverse @ np.asarray(row["pose_base_asset"])
        local = np.array([[-.05, 0, 0], [.05, 0, 0], [-.05, 0, .035], [.05, 0, .035],
                          [0., 0., 0.], [0., 0., -.035]])
        offset = len(points)
        points.extend(local @ pose[:3, :3].T + pose[:3, 3])
        lines.extend(offset + np.array([[0, 1], [0, 2], [1, 3], [4, 5]]))
        if row is top:
            color = [1., 1., 0.]
        elif row["table"] == "fail":
            color = [.95, .22, .18]
        elif row.get("target_ik") == "no_solution":
            color = [.95, .55, .12]
        elif row["retained_by_sampler_topk"]:
            color = [.12, .85, .48]
        else:
            color = [.42, .47, .55]
        colors.extend([color] * 4)
    geometry = o3d.geometry.LineSet(o3d.utility.Vector3dVector(points), o3d.utility.Vector2iVector(lines))
    geometry.colors = o3d.utility.Vector3dVector(colors)
    print("[preview] yellow=top score, red=table failure, orange=IK no solution, green=retained, gray=other")
    draw_open3d_preview([cloud, geometry], f"{args.genx_adapter_model} stationary GenX candidates", args)


def main():
    extra = argparse.ArgumentParser(add_help=False)
    extra.add_argument("--check-ik", action="store_true", help="Check pregrasp and target endpoint IK for all candidates")
    options, grasp_argv = extra.parse_known_args()
    sys.argv[1:] = ["--genx-training-log-mode", "compact", *grasp_argv,
                    "--phase", "grasp", "--grasp-generator", "graspgenx"]
    args = runtime.parse_args()
    if args.execute or args.active_view or args.graspgenx_table_only:
        extra.error("stationary preview uses one current view and a read-only robot connection")
    root = Path(args.save_dir) / ("genx_preview_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    root.mkdir(parents=True)
    recording = TrainingRun(args, root)
    outcome = dict(status="error", motion_sent=False)
    try:
        with NeroReadOnlyFeedback(args.nero_channel, args.nero_firmware, args.nero_enable_timeout) as feedback:
            _, before, before_stamp = feedback.read()
            captured = runtime.capture_target_cloud_with_retries(args)
            if captured is None:
                raise RuntimeError("No stationary RGB-D capture")
            _, cloud, scene_cloud, out_dir, instance, _ = captured
            _, after, after_stamp = feedback.read()
            stationary_pair(before, after, before_stamp, after_stamp)
            camera = after @ runtime.handeye_transform(args.calib_json, args.handeye_convention)
            arm = SimpleNamespace(get_joint_angles=lambda: feedback.read_joints()[0])
            scene = recording.begin(args, arm, "stationary_preview")
            args._genx_training_scene = scene
            scene.meta["object_id"] = str(instance.get("label", args.target_class))
            context = adapter_scene_context(arm, args, cloud, scene_cloud, camera,
                                            getattr(args, "_last_obstacle_cloud", None), None)
            if adapter_options(args) is None:
                context()
            proposal = _prepare_graspnet_target_cloud(cloud, args, T_base_camera=camera)
            runtime.release_vision_model_caches()
            payload = generate_graspgenx_candidates(
                proposal, camera, args, out_dir, proposal_only=True, adapter_context=context)
        if options.check_ik:
            q = np.asarray(scene.meta["q_generation_start"]["value_rad"], dtype=float)
            scene.meta["q_planning_start"] = dict(scene.meta["q_generation_start"],
                                                  event="stationary_preview_frozen_ik_seed")
            check_endpoint_ik(scene.raw, SimpleNamespace(get_joint_angles=lambda: q.copy()), args, scene.asset_tcp)
        summary = summarize(scene.raw)
        top = max((row for row in scene.raw if row["retained_by_sampler_topk"]),
                  key=lambda row: row["genx_score"])
        scene.meta["stationary_preview"] = dict(model=args.genx_adapter_model, view_count=1, metrics=summary,
            generation_seconds=payload["generation_seconds"], top1={
                key: top.get(key) for key in ("candidate_id", "genx_score", "table", "target_ik", "pregrasp_ik")})
        print(summary, flush=True)
        show(cloud, scene.raw, camera, args)
        outcome["status"] = "preview_complete"
    finally:
        recording.finish(outcome)


if __name__ == "__main__":
    main()
