#!/usr/bin/env python3
"""Empty-air bench test for smooth continuous joint-position motion on Nero v1.11.

Compares three position-control strategies (no MIT / no dynamics identification)
while logging hard smoothness and 7-axis synchronization metrics:

  1. lookahead     : Standard move_j with 3 waypoints, sending the next waypoint
                     when remaining error <= --handoff-deg (default 6 deg).
  2. stream_move_j : Standard move_j streamed at 20 Hz along a quintic
                     7-axis synchronized trajectory with a small lookahead lead.
  3. stream_move_js: Nero native move_js streamed at 50 Hz along a quintic
                     7-axis synchronized trajectory (strict per-step clamp).

Usage (from project root, in grasp_yolo26 env):
  # Dry-run preview (no robot connection):
  python scripts/test_nero_smooth_motion.py --mode lookahead

  # Real robot Test A (standard move_j early handoff):
  python scripts/test_nero_smooth_motion.py --mode lookahead --execute

  # Real robot Test A2 (standard move_j 20 Hz streaming):
  python scripts/test_nero_smooth_motion.py --mode stream_move_j --execute

  # Real robot Test B (move_js 50 Hz streaming, only if Test A/A2 still pauses):
  python scripts/test_nero_smooth_motion.py --mode stream_move_js --execute
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def quintic_s(u: float) -> float:
    """Minimum-jerk C2 scaling s(u) in [0, 1] with zero vel/acc at endpoints."""
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def path_sync_residual_deg(q: np.ndarray, q_start: np.ndarray, q_goal: np.ndarray) -> float:
    """Max per-joint deviation (deg) from the straight 7-DOF line q_start -> q_goal."""
    d = q_goal - q_start
    denom = float(np.dot(d, d))
    if denom < 1e-12:
        return 0.0
    alpha = float(np.clip(np.dot(q - q_start, d) / denom, 0.0, 1.0))
    q_line = q_start + alpha * d
    return float(np.rad2deg(np.max(np.abs(q - q_line))))


def summarize_trace(name: str, samples: list[tuple[float, np.ndarray]], q_start: np.ndarray, q_goal: np.ndarray):
    """Print quantitative smoothness & synchronization metrics from recorded joints."""
    if len(samples) < 3:
        print(f"[{name}] too few samples ({len(samples)})")
        return
    t0 = samples[0][0]
    duration = samples[-1][0] - t0
    residuals = [path_sync_residual_deg(q, q_start, q_goal) for _, q in samples]
    # Compute primary-axis speed (deg/s) over ~100ms windows
    speeds = []
    primary = int(np.argmax(np.abs(q_goal - q_start)))
    for i in range(1, len(samples)):
        dt = samples[i][0] - samples[i - 1][0]
        if dt >= 0.015:
            dq_deg = abs(float(np.rad2deg(samples[i][1][primary] - samples[i - 1][1][primary])))
            speeds.append((samples[i][0] - t0, dq_deg / dt))
    # Middle 60% of motion (cruise window, excluding start accel & end decel)
    cruise_speeds = [
        v for t_rel, v in speeds if 0.20 * duration <= t_rel <= 0.80 * duration
    ]
    final_err_deg = float(np.rad2deg(np.linalg.norm(samples[-1][1] - q_goal)))
    cruise_min = min(cruise_speeds) if cruise_speeds else 0.0
    cruise_max = max(cruise_speeds) if cruise_speeds else 0.0
    cruise_mean = float(np.mean(cruise_speeds)) if cruise_speeds else 0.0
    stalls = sum(1 for v in cruise_speeds if v < 1.0)
    print(
        f"[{name}][metrics] duration={duration:.2f}s "
        f"final_err={final_err_deg:.2f}deg "
        f"max_sync_residual={max(residuals):.2f}deg "
        f"cruise_J{primary + 1}_speed(min/mean/max)="
        f"{cruise_min:.1f}/{cruise_mean:.1f}/{cruise_max:.1f} deg/s "
        f"cruise_pause_samples(<1deg/s)={stalls}/{len(cruise_speeds)}"
    )


def run_lookahead_move_j(arm, q_start: np.ndarray, q_goal: np.ndarray, args, label: str):
    """Test A: split into N waypoints and send next move_j before braking."""
    n_seg = max(int(args.waypoints), 2)
    handoff_rad = np.deg2rad(max(float(args.handoff_deg), 1.0))
    final_tol_rad = np.deg2rad(2.0)
    waypoints = [
        q_start + (k / n_seg) * (q_goal - q_start) for k in range(1, n_seg + 1)
    ]
    samples = []
    t_start = time.monotonic()
    for idx, wp in enumerate(waypoints):
        is_last = idx == len(waypoints) - 1
        tol = final_tol_rad if is_last else handoff_rad
        arm.move_j(wp)
        wp_sent = time.monotonic()
        print(
            f"[{label}] sent move_j wp {idx + 1}/{n_seg} "
            f"(t={wp_sent - t_start:.2f}s, trigger_tol={np.rad2deg(tol):.1f}deg)"
        )
        deadline = wp_sent + 10.0
        while time.monotonic() < deadline:
            q_now = np.asarray(arm.get_joint_angles(), dtype=float).reshape(7)
            now = time.monotonic()
            samples.append((now, q_now))
            err = float(np.max(np.abs(q_now - wp)))
            if err <= tol:
                break
            time.sleep(0.02)
        else:
            print(f"[{label}][warn] timeout waiting for wp {idx + 1}/{n_seg} (err={np.rad2deg(err):.2f}deg)")
            break
    summarize_trace(label, samples, q_start, q_goal)


def run_stream_move_j(arm, q_start: np.ndarray, q_goal: np.ndarray, args, label: str):
    """Test A2: stream standard move_j at 20 Hz with a small lead time."""
    hz = max(float(args.rate_hz), 5.0)
    dt = 1.0 / hz
    duration = max(float(args.duration), 1.0)
    lead_s = max(float(args.lead_s), 0.0)
    samples = []
    t0 = time.monotonic()
    step = 0
    while True:
        now = time.monotonic()
        elapsed = now - t0
        q_now = np.asarray(arm.get_joint_angles(), dtype=float).reshape(7)
        samples.append((now, q_now))
        u_cmd = min((elapsed + lead_s) / duration, 1.0)
        q_cmd = q_start + quintic_s(u_cmd) * (q_goal - q_start)
        arm.move_j(q_cmd)
        if elapsed >= duration:
            break
        step += 1
        sleep_s = t0 + step * dt - time.monotonic()
        if sleep_s > 0.0:
            time.sleep(sleep_s)
    # Final settle to exact q_goal
    arm.move_j(q_goal)
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        q_now = np.asarray(arm.get_joint_angles(), dtype=float).reshape(7)
        samples.append((time.monotonic(), q_now))
        if float(np.max(np.abs(q_now - q_goal))) <= np.deg2rad(2.0):
            break
        time.sleep(0.02)
    summarize_trace(label, samples, q_start, q_goal)


def run_stream_move_js(arm, q_start: np.ndarray, q_goal: np.ndarray, args, label: str):
    """Test B: stream Nero native move_js at 50 Hz along a quintic trajectory."""
    hz = max(float(args.js_rate_hz), 20.0)
    dt = 1.0 / hz
    duration = max(float(args.duration), 1.5)
    max_step_rad = np.deg2rad(0.8)  # hard per-tick safety clamp
    driver = arm.arm
    samples = []
    q_prev_cmd = q_start.copy()
    t0 = time.monotonic()
    step = 0
    try:
        driver.set_motion_mode("js")
        while True:
            now = time.monotonic()
            elapsed = now - t0
            q_now = np.asarray(arm.get_joint_angles(), dtype=float).reshape(7)
            samples.append((now, q_now))
            u = min(elapsed / duration, 1.0)
            q_cmd = q_start + quintic_s(u) * (q_goal - q_start)
            delta = q_cmd - q_prev_cmd
            if float(np.max(np.abs(delta))) > max_step_rad:
                raise RuntimeError(
                    f"safety abort: move_js step {np.rad2deg(np.max(np.abs(delta))):.2f}deg > limit"
                )
            driver.move_js(q_cmd.tolist())
            q_prev_cmd = q_cmd
            if elapsed >= duration:
                break
            step += 1
            sleep_s = t0 + step * dt - time.monotonic()
            if sleep_s > 0.0:
                time.sleep(sleep_s)
        # Hold briefly at q_goal in js then cleanly hand back to standard move_j
        for _ in range(5):
            driver.move_js(q_goal.tolist())
            q_now = np.asarray(arm.get_joint_angles(), dtype=float).reshape(7)
            samples.append((time.monotonic(), q_now))
            time.sleep(dt)
    finally:
        driver.set_motion_mode("j")
        q_hold = np.asarray(arm.get_joint_angles(), dtype=float).reshape(7)
        arm.move_j(q_hold)
    summarize_trace(label, samples, q_start, q_goal)


def main():
    parser = argparse.ArgumentParser(
        description="Safe empty-air bench test for smooth Nero v1.11 joint motion."
    )
    parser.add_argument(
        "--mode",
        choices=("lookahead", "stream_move_j", "stream_move_js"),
        default="lookahead",
    )
    parser.add_argument("--execute", action="store_true", help="Connect and move real arm")
    parser.add_argument("--channel", default="can0")
    parser.add_argument("--speed-percent", type=int, default=12)
    parser.add_argument(
        "--delta-deg",
        type=float,
        nargs=7,
        default=[30.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0],
        help="7-joint relative sweep in degrees (default: J1 +30deg, J7 +10deg to test 7-axis sync)",
    )
    parser.add_argument("--waypoints", type=int, default=3, help="Number of waypoints for lookahead mode")
    parser.add_argument("--handoff-deg", type=float, default=6.0, help="Early handoff threshold (deg) for lookahead mode")
    parser.add_argument("--duration", type=float, default=3.0, help="Trajectory duration (s) for streaming modes")
    parser.add_argument("--rate-hz", type=float, default=20.0, help="Command rate (Hz) for stream_move_j")
    parser.add_argument("--lead-s", type=float, default=0.25, help="Lookahead lead time (s) for stream_move_j")
    parser.add_argument("--js-rate-hz", type=float, default=50.0, help="Command rate (Hz) for stream_move_js")
    args = parser.parse_args()

    delta_deg = np.asarray(args.delta_deg, dtype=float).reshape(7)
    if float(np.max(np.abs(delta_deg))) > 45.0:
        raise SystemExit("Safety guard: max per-joint --delta-deg is capped at 45 deg for bench tests.")

    if not args.execute:
        print(
            f"[dry-run] mode={args.mode} speed={args.speed_percent}% "
            f"delta_deg={delta_deg.tolist()} duration={args.duration}s\n"
            "Add --execute to run on the real robot."
        )
        return

    from real_nero_grasp.arm import RealNeroGraspArm

    with RealNeroGraspArm(
        "socketcan",
        args.channel,
        1000000,
        "V111",
        10.0,
        int(args.speed_percent),
        gripper_enabled=False,
    ) as arm:
        q0 = np.asarray(arm.get_joint_angles(), dtype=float).reshape(7)
        q1 = q0 + np.deg2rad(delta_deg)
        print(f"[bench] current q0 (deg) = {np.round(np.rad2deg(q0), 2).tolist()}")
        print(f"[bench] target  q1 (deg) = {np.round(np.rad2deg(q1), 2).tolist()}")
        print(f"[bench] mode={args.mode} speed={args.speed_percent}% (will sweep q0 -> q1 -> q0)")
        reply = input("确认机械臂周围空旷无障碍，按 Enter 开始执行（输入 no 取消）: ").strip().lower()
        if reply in {"n", "no"}:
            print("[bench] cancelled by user")
            return

        runner = {
            "lookahead": run_lookahead_move_j,
            "stream_move_j": run_stream_move_j,
            "stream_move_js": run_stream_move_js,
        }[args.mode]

        runner(arm, q0, q1, args, f"{args.mode}_outbound")
        time.sleep(0.5)
        runner(arm, q1, q0, args, f"{args.mode}_return")
        print("[bench] completed cleanly.")


if __name__ == "__main__":
    main()
