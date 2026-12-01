"""Single source of truth for the validated Nero Cartesian impedance profile."""

from __future__ import annotations

import numpy as np

from .data_types import ImpedanceConfig

VALIDATED_CARTESIAN_KP = np.array(
    [200.0, 200.0, 200.0, 5.0, 5.0, 5.0], dtype=np.float64
)
VALIDATED_CARTESIAN_KD = np.array(
    [5.0, 5.0, 5.0, 0.2, 0.2, 0.2], dtype=np.float64
)
VALIDATED_JOINT_WEIGHTS = np.array(
    [1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5], dtype=np.float64
)
VALIDATED_COULOMB = np.array(
    [0.0, 0.4, 0.0, 0.4, 0.0, 0.0, 0.0], dtype=np.float64
)
VALIDATED_GRAVITY_FACTORS = np.array(
    [1.0, 1.25, 1.0, 1.25, 1.0, 1.0, 1.5], dtype=np.float64
)
VALIDATED_TASK_TORQUE_LIMIT = 10.0
VALIDATED_TOTAL_TORQUE_LIMIT = 14.0
VALIDATED_VELOCITY_SIGNS = np.array(
    [-1.0, -1.0, -1.0, -1.0, -1.0, 1.0, -1.0], dtype=np.float64
)


def build_cartesian_impedance(args, position, rotation, q_rest, q_follow, follow_kp):
    """Common arm controller parameters for planned and visual references."""
    return ImpedanceConfig(
        active=True,
        target_tcp=np.asarray(position, dtype=np.float64),
        R_target=np.asarray(rotation, dtype=np.float64),
        max_position_error=float(args.impedance_max_position_error),
        max_orientation_error_rad=np.deg2rad(float(args.impedance_max_orientation_error_deg)),
        K=VALIDATED_CARTESIAN_KP * float(args.cart_k_scale),
        B=VALIDATED_CARTESIAN_KD * float(args.cart_b_scale),
        target_twist=np.zeros(6),
        joint_damping=np.zeros(7),
        tau_limit_per_joint=np.full(7, VALIDATED_TOTAL_TORQUE_LIMIT),
        q_rest=np.asarray(q_rest, dtype=np.float64),
        q_follow=np.asarray(q_follow, dtype=np.float64),
        follow_kp=np.asarray(follow_kp, dtype=np.float64).copy(),
        follow_max_error=float(getattr(args, "follow_max_error_rad", 0.03)),
        dls_lambda=float(args.dls_lambda),
        use_dls_mapping=bool(args.use_dls),
        kp_joint=np.zeros(7),
        kd_joint=np.array([1.0, 1.0, 1.0, 0.5, 0.3, 0.2, 0.2]),
        joint_hold_kp=np.zeros(7),
        joint_hold_kd=np.zeros(7),
        vel_filter_tau=float(args.vel_filter_tau),
        qdot_trip_fast=2.0,
        use_real_velocity=True,
        velocity_signs=VALIDATED_VELOCITY_SIGNS.copy(),
        joint_weights=VALIDATED_JOINT_WEIGHTS.copy(),
        task_torque_limit=VALIDATED_TASK_TORQUE_LIMIT,
        coulomb=VALIDATED_COULOMB.copy(),
    )
