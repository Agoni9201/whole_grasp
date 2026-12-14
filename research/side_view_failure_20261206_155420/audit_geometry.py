"""Numerical-only oriented IK audit of the failed camera shell; no motion API."""
import copy
import json
import math
import socket
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# The audit exposes only a frozen state, and additionally blocks CAN sockets.
OriginalSocket = socket.socket
class NoCANSocket(OriginalSocket):
    def __init__(self, family=socket.AF_INET, *args, **kwargs):
        if family == getattr(socket, "AF_CAN", None):
            raise RuntimeError("Offline audit cannot open CAN")
        super().__init__(family, *args, **kwargs)
socket.socket = NoCANSocket

from real_nero_grasp import active_view as av, ik_solver as ik
from real_nero_grasp.cli import parse_args
from real_nero_grasp.planning_process import _FrozenArm, _numerical_nbv_hooks
from real_nero_grasp.transforms import _as_pose_list, _make_T_from_pose

OUT = Path(__file__).parent
RUN = ROOT / "logs/genx_collect_v2/train/game box_20261206_155420/workflow/2026-12-06_15-54-20_981862_p298558"
record = json.loads((RUN / "experiment_result.json").read_text())
sys.argv = list(record["command"])
args = parse_args()
args.execute = False
args._planning_worker = True
args.save_dir = str(OUT)
poses = {d["label"]: d for d in [json.loads(p.read_text()) for p in RUN.glob("pointcloud_diagnostics/views/*/pose.json")]}
q = np.array(poses["center"]["capture_joints"])
T = np.array(poses["center"]["T_base_camera"])
handeye = np.array(json.loads(Path(args.calib_json).read_text())["matrix_4x4"])
flange = T @ np.linalg.inv(handeye)
state = dict(joints=q, flange=_as_pose_list(flange), tcp=_as_pose_list(flange @ _make_T_from_pose(args.tcp_offset)))
arm = _FrozenArm(state)
hooks = _numerical_nbv_hooks(handeye)
calls = []

def solve(*values, **keywords):
    start = time.monotonic()
    item = dict(label=values[3], seed_limit=keywords.get("seed_limit"))
    calls.append(item)
    try:
        result = ik._solve_ik_for_flange_pose(*values, **keywords)
        delta = np.rad2deg(result - q)
        item.update(joints_deg=np.rad2deg(result).tolist(), delta_deg=delta.tolist(),
                    max_delta_deg=float(np.abs(delta).max()), l2_delta_deg=float(np.linalg.norm(delta)))
        return result
    except Exception as exc:
        item.update(error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        item["seconds"] = time.monotonic() - start

hooks = replace(hooks, solve_ik_for_flange_pose=solve)
target = np.array([-.280275, -.319222, .053374])  # logged fixed target center
radius = max(float(np.linalg.norm(T[:3, 3] - target)), float(args.active_orbit_min_radius))
anchor = T[:3, 3] - target
rows = []
with threadpool_limits(limits=1):
    for tilt in av._require_hook(hooks, "parse_active_orbit_tilts")(args):
        for azimuth in np.arange(0, 360., args.active_nbv_azimuth_step_deg):
            camera = hooks.active_spherical_camera_position(target, radius, np.deg2rad(azimuth), tilt)
            direction = camera - target
            disparity = np.rad2deg(np.arccos(np.clip(anchor @ direction / (np.linalg.norm(anchor) * np.linalg.norm(direction)), -1., 1.)))
            row = dict(tilt_deg=tilt, azimuth_deg=float(azimuth), camera_position=camera.tolist(),
                       anchor_disparity_deg=float(disparity))
            rows.append(row)
            if disparity < args.active_anchor_min_disparity_deg:
                row["reason"] = "anchor_disparity"
                continue
            offset = len(calls)
            try:
                solutions = av._rank_active_lookat_roll_solutions(
                    arm, args, camera, target, np.linalg.inv(handeye), state["flange"], q,
                    f"audit_t{tilt:g}_a{azimuth:g}", allow_full_retry=False, hooks=hooks)
                row.update(reason="endpoint_valid", best_max_delta_deg=solutions[0]["joint_max_delta_deg"],
                           best_l2_deg=solutions[0]["joint_l2_delta_deg"], feasible_rolls=len(solutions))
            except Exception as exc:
                row.update(reason="roll_rejected", detail=str(exc))
            row["solve_calls"] = [offset, len(calls)]
            returned = [x for x in calls[offset:] if "max_delta_deg" in x]
            if returned:
                row["minimum_returned_joint_max_deg"] = min(x["max_delta_deg"] for x in returned)
                row["minimum_returned_joint_l2_deg"] = min(x["l2_delta_deg"] for x in returned)
            print(f"tilt={tilt:g} azimuth={azimuth:g} {row['reason']} "
                  f"jmax={row.get('minimum_returned_joint_max_deg')} l2={row.get('minimum_returned_joint_l2_deg')}", flush=True)

summary = dict(run=str(RUN), method="64 camera shell positions; bounded seed prefix for each sampled roll; no obstacle/path validation",
               limitations=["Uses saved argv plus current defaults; target center rounded to logged micrometres.",
                            "No full-rescue retry; success is only endpoint feasibility, not executable path."],
               radius_m=radius, limits={key:getattr(args,key) for key in (
                   "active_anchor_min_disparity_deg", "active_side_max_joint_delta_deg", "active_side_max_joint_l2_deg",
                   "active_side_roll_samples", "active_side_roll_plan_candidates", "active_side_roll_ik_seed_limit")},
               outcome_counts=dict(Counter(row["reason"] for row in rows)), positions=rows, ik_calls=calls)
(OUT / "geometry_audit.json").write_text(json.dumps(summary, indent=2) + "\n")
print("SUMMARY", summary["outcome_counts"], flush=True)
assert "real_nero_grasp.runtime" not in sys.modules
