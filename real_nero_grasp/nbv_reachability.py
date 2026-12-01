"""Empirical IK failures scoped to a target placement and center configuration."""

import hashlib
import json
from pathlib import Path

import numpy as np


_SETTINGS = (
    "ik_base_link", "ik_tip_link", "ik_solver_type", "ik_timeout",
    "ik_epsilon", "ik_max_joint_delta", "ik_joint7_weight",
    "ik_all_joint_seed_count", "ik_seed_limit_margin_deg",
    "active_side_max_joint_delta_deg", "active_side_max_joint_l2_deg",
    "active_direct_min_joint_limit_margin_deg", "motion_path_min_joint_limit_margin_deg",
    "active_side_roll_samples", "active_side_roll_plan_candidates",
    "active_side_roll_ik_seed_limit", "active_side_roll_full_retry_candidates",
    "active_nbv_selective_ik_rescue", "active_nbv_selective_ik_rescue_all_joint_seeds",
    "active_nbv_selective_ik_rescue_seed_limit",
)


def profile_settings(args):
    settings = {name: getattr(args, name, None) for name in _SETTINGS}
    settings["urdf_sha256"] = hashlib.sha256(Path(args.ik_urdf).read_bytes()).hexdigest()
    return settings


def angle_key(azimuth_rad, tilt_deg):
    return round(float(np.rad2deg(azimuth_rad)) % 360.0, 3) % 360.0, round(abs(float(tilt_deg)), 3)


def deferred_angles(path, args, target, joints, radius, handeye):
    """Find angles with matching failure evidence in every nearby sample."""
    profile = json.loads(Path(path).read_text(encoding="utf-8"))
    if profile["version"] != 1:
        raise ValueError("unsupported reachability profile version")
    if profile["settings"] != profile_settings(args) or not np.allclose(
        np.asarray(profile["handeye"], dtype=float).reshape(4, 4), handeye, rtol=0.0, atol=1e-7,
    ):
        print("[ActiveNBV][reachability] kinematic configuration differs from profile; regular search")
        return set(), 0
    nearby_failures = []
    for sample in profile["samples"]:
        delta = np.asarray(sample["target_m"], dtype=float).reshape(3) - target
        joint_delta = np.asarray(sample["center_joints_rad"], dtype=float).reshape(7) - joints
        radius_delta = float(sample["radius_m"]) - radius
        if (np.linalg.norm(delta[:2]) <= 0.050 and abs(delta[2]) <= 0.035
                and np.max(np.abs(joint_delta)) <= np.deg2rad(12.0)
                and abs(radius_delta) <= 0.015):
            nearby_failures.append({tuple(angle) for angle in sample["failed_angles"]})
    if len(nearby_failures) < 2:
        return set(), len(nearby_failures)
    return set.intersection(*nearby_failures), len(nearby_failures)
