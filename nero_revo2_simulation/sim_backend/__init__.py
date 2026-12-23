"""Local MuJoCo backend. Select a GL backend before importing MuJoCo."""
import os
os.environ.setdefault("MUJOCO_GL","egl")

from .arm import SimNeroRevo2Arm, SimNeroGraspArm
from .camera import SimWristCamera
from .env import NeroRevo2SimEnv, NeroSimEnv
from .ik import NeroRevo2IK, UnreachablePose
from .scenes import SimSceneManager

NeroIK = NeroRevo2IK

__all__ = [
    "NeroRevo2SimEnv", "NeroSimEnv",
    "NeroRevo2IK", "NeroIK", "UnreachablePose",
    "SimNeroRevo2Arm", "SimNeroGraspArm",
    "SimWristCamera", "SimSceneManager",
]
