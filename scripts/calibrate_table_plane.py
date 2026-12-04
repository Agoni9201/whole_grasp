#!/usr/bin/env python3
"""Fit a physical table from base_link contact points (metres).

Offline: python scripts/calibrate_table_plane.py --points-json contacts.json
Live: manually jog the configured TCP tip onto 4–5 spread-out table spots.
This script reads feedback only; it never enables or moves the arm.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from real_nero_grasp.table_plane import fit_plane_svd


def report(points):
    plane, rms, residuals = fit_plane_svd(points)
    print(f"Tilt: {plane.tilt_deg():.6f} deg; RMS: {rms * 1000:.6f} mm")
    for index, residual in enumerate(residuals, 1):
        print(f"  Point {index}: {residual * 1000:+.6f} mm")
    print("grasp:\n  table_plane: [" + ", ".join(f"{v:.12g}" for v in plane.to_list()) + "]")
    return plane, rms, residuals


def live_points(args):
    from pyAgxArm import AgxArmFactory, create_agx_arm_config
    from real_nero_grasp.collision import _tcp_transform_from_joints
    from real_nero_grasp.graspgenx_integration import open_gripper_vertices_tcp
    robot = AgxArmFactory.create_arm(create_agx_arm_config(
        robot="nero", comm="can", channel=args.channel,
        interface=args.interface, firmeware_version=args.firmware))
    robot.connect(start_read_thread=True)
    points = []
    try:
        for index in range(args.count):
            input(f"Jog {'TCP tip' if args.contact == 'tcp' else 'open gripper lowest CAD point'} "
                  f"to touch spread-out table spot {index + 1}/{args.count}, then press Enter: ")
            feedback = robot.get_joint_angles()
            if feedback is None:
                raise RuntimeError("Joint feedback unavailable")
            joints = np.asarray(feedback.msg, dtype=float).reshape(7)
            transform = _tcp_transform_from_joints(joints, args)
            point = transform[:3, 3]
            if args.contact == "cad":
                vertices = open_gripper_vertices_tcp(args)
                world = vertices @ transform[:3, :3].T + transform[:3, 3]
                point = world[np.argmin(world[:, 2])]
            points.append(point.tolist())
            print(f"  Contact base_link: {points[-1]}")
    finally:
        robot.disconnect()
    return points


def main():
    from real_nero_grasp.paths import DEFAULT_IK_URDF
    from tools.real_nero_point_test import DEFAULT_TCP_OFFSET
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points-json", type=Path)
    parser.add_argument("--channel", default="can0")
    parser.add_argument("--interface", default="socketcan")
    parser.add_argument("--firmware", type=str.lower, default="v111",
                        choices=("default", "v111", "v112", "v120", "v121"))
    parser.add_argument("--count", type=int, choices=(4, 5), default=5)
    parser.add_argument("--contact", choices=("tcp", "cad"), default="tcp",
                        help="TCP tip, or lowest vertex of the fully open CAD gripper")
    parser.add_argument("--tcp-offset", type=float, nargs=6, default=DEFAULT_TCP_OFFSET)
    parser.add_argument("--ik-urdf", default=DEFAULT_IK_URDF)
    parser.add_argument("--ik-base-link", default="base_link")
    parser.add_argument("--ik-tip-link", default="link7")
    parser.add_argument("--tool-approach-axis", default="x")
    parser.add_argument("--tcp-gripper-width-axis", default="z")
    parser.add_argument("--gripper-open-width", type=float, default=.100)
    parser.add_argument("--gripper-hardware-max-width", type=float, default=.100)
    args = parser.parse_args()
    points = json.loads(args.points_json.read_text()) if args.points_json else live_points(args)
    report(points)


if __name__ == "__main__":
    main()
