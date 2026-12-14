"""Rigid transforms for the Nero flange and the Orbbec color optical frame."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..active_view import _look_at_camera_pose
from ..collision import _urdf_chain_frames
from ..paths import DEFAULT_IK_URDF


def validate_se3(transform, name="transform"):
    """Return a numeric transform after checking its shape and rigid rotation."""
    matrix = np.asarray(transform, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f"{name}: expected a finite 4x4 transform")
    rotation = matrix[:3, :3]
    if (
        not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6, rtol=0)
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6, rtol=0)
        or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6, rtol=0)
    ):
        raise ValueError(f"{name}: expected a proper SE(3) transform")
    return matrix


def load_handeye_transform(calibration_path):
    """Load the optical-to-flange transform with its direction checked."""
    path = Path(calibration_path)
    record = json.loads(path.read_text(encoding="utf-8"))
    for key, value in (
        ("parent_frame", "flange"),
        ("child_frame", "camera_color_optical_frame"),
        ("transform", "camera_to_flange"),
    ):
        if record.get(key) != value:
            raise ValueError(f"{path}: expected {key}={value!r}")
    return validate_se3(record["matrix_4x4"], str(path))


def flange_pose_from_camera_pose(T_base_cam, T_flange_cam):
    """Return ^base T_flange from ^base T_cam and ^flange T_cam."""
    return validate_se3(T_base_cam, "T_base_cam") @ np.linalg.inv(
        validate_se3(T_flange_cam, "T_flange_cam")
    )


def camera_pose_from_flange_pose(T_base_flange, T_flange_cam):
    """Return ^base T_cam from ^base T_flange and ^flange T_cam."""
    return validate_se3(T_base_flange, "T_base_flange") @ validate_se3(
        T_flange_cam, "T_flange_cam"
    )


def flange_and_camera_poses_from_joints(joints_deg, T_flange_cam, urdf_path=DEFAULT_IK_URDF):
    """Run the repository's URDF FK from base_link to the calibrated link7 flange."""
    joints_deg = np.asarray(joints_deg, dtype=float)
    if joints_deg.shape != (7,) or not np.isfinite(joints_deg).all():
        raise ValueError("expected seven finite joint angles in degrees")
    args = SimpleNamespace(ik_urdf=urdf_path, ik_base_link="base_link", ik_tip_link="link7")
    _, T_base_flange, _ = _urdf_chain_frames(np.deg2rad(joints_deg), args)
    return T_base_flange, camera_pose_from_flange_pose(T_base_flange, T_flange_cam)


def _angular_separation_deg(a, b):
    return float(np.rad2deg(np.arctan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b))))


def validate_observation_pose(T_base_cam, center_base_m, position_m, radius_m,
                              tilt_deg, azimuth_deg, roll_deg):
    """Cross-check FK against the stored spherical position, aim and optical roll."""
    position = T_base_cam[:3, 3]
    offset = position - center_base_m
    tilt = np.rad2deg(np.arctan2(np.linalg.norm(offset[:2]), offset[2]))
    azimuth = np.rad2deg(np.arctan2(offset[1], offset[0]))

    # Compare against the repository's zero-roll orientation at the FK position.
    # This only measures roll; the candidate's full FK rotation is retained.
    look_at = _look_at_camera_pose(position, center_base_m)
    relative = look_at[:3, :3].T @ T_base_cam[:3, :3]
    roll = np.rad2deg(np.arctan2(relative[1, 0], relative[0, 0]))
    checks = (
        ("position", np.linalg.norm(position - position_m), 0.001, "m"),
        ("radius", abs(np.linalg.norm(offset) - radius_m), 0.001, "m"),
        ("aim", _angular_separation_deg(T_base_cam[:3, 2], -offset), 0.1, "deg"),
        ("tilt", abs(tilt - tilt_deg), 0.1, "deg"),
        ("azimuth", abs((azimuth - azimuth_deg + 180) % 360 - 180), 0.1, "deg"),
        ("roll", abs((roll - roll_deg + 180) % 360 - 180), 0.1, "deg"),
    )
    for label, error, limit, unit in checks:
        if error >= limit:
            raise ValueError(f"FK {label} error {error:.6g} {unit} exceeds limit < {limit} {unit}")
