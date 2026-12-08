"""Nero physics, base-frame kinematics and contact ground truth."""
from pathlib import Path
from threading import RLock
import time

import mujoco as mj
import mujoco.viewer
import numpy as np
from scipy.spatial.transform import Rotation

ASSETS = Path(__file__).resolve().parents[1] / "manipulator_grasp/assets"
BASE_SCENE = ASSETS / "scenes/scene_nero_base.xml"
HOME_Q = np.deg2rad([3.546, -.494, 4.357, 69.346, 2.379, -13.027, 75.])
SDK_TCP = np.array([.165, 0., -.025, 0., 0., 0.])
OPTICAL_FLIP = np.diag([1., -1., -1., 1.])
CAMERA = "orbbec_wrist_cam"


def transform(pos, rotation):
    T = np.eye(4)
    T[:3, 3] = pos
    T[:3, :3] = rotation.reshape(3, 3)
    return T


def as_transform(pose):
    a = np.asarray(pose, dtype=float)
    if not np.isfinite(a).all():
        raise ValueError("Pose must be finite")
    if a.shape == (6,):
        return transform(a[:3], Rotation.from_euler("xyz", a[3:]).as_matrix())
    if (a.shape != (4, 4) or not np.allclose(a[3], [0, 0, 0, 1])
            or not np.allclose(a[:3, :3].T @ a[:3, :3], np.eye(3), atol=1e-7)
            or not np.isclose(np.linalg.det(a[:3, :3]), 1.)):
        raise ValueError("Expected xyz/rpy or an SE(3) matrix")
    return a.copy()


class NeroSimEnv:
    def __init__(self, scene=BASE_SCENE, q_init=None, *, surface_seed=0, viewer=False, realtime=True):
        self.model = scene if isinstance(scene, mj.MjModel) else mj.MjModel.from_xml_path(str(Path(scene).resolve()))
        # One environment owns its model (actuator limits and the SDK TCP are mutable).
        self.lock = RLock()
        self.viewer = None
        self._realtime = bool(realtime)
        self._last_sync = 0.0
        self.object_names = tuple(self.model.body(int(b)).name for b in
                                  self.model.jnt_bodyid[self.model.jnt_type == mj.mjtJoint.mjJNT_FREE])
        self.data = mj.MjData(self.model)
        self._fk = mj.MjData(self.model)
        self.surface_seed = surface_seed
        joints = [self.model.joint(f"joint{i}") for i in range(1, 8)]
        self.q_indices = [j.qposadr.item() for j in joints]
        self.dof_indices = [j.dofadr.item() for j in joints]
        self.arm_controls = [self.model.actuator(f"nero_joint{i}").id for i in range(1, 8)]
        self.lower, self.upper = np.array([j.range for j in joints]).T
        self.finger_ids = {self.model.body(f"nero_gripper_link{i}").id for i in (1, 2)}
        self.T_link7_tcp = as_transform(SDK_TCP)
        q = self.validate_q(HOME_Q if q_init is None else q_init)
        self.data.qpos[self.q_indices] = q
        self.data.ctrl[self.arm_controls] = q
        self.data.joint("gripper_joint1").qpos[:] = .05
        self.data.joint("gripper_joint2").qpos[:] = -.05
        self.data.actuator("nero_gripper").ctrl[:] = .05
        mj.mj_forward(self.model, self.data)
        base = self.data.body("nero_base")
        self.T_world_base = transform(base.xpos, base.xmat)
        self.T_base_world = np.linalg.inv(self.T_world_base)
        table = self.data.geom("tabletop")
        normal = table.xmat.reshape(3, 3)[:, 2]
        surface = table.xpos + self.model.geom("tabletop").size[2] * normal
        self.table_plane_base = np.r_[self.T_base_world[:3, :3] @ normal, normal @ (base.xpos - surface)]
        if viewer:
            self.viewer = mj.viewer.launch_passive(self.model, self.data)
            self.viewer.cam.lookat[:] = [0.72, 0.62, 0.86]
            self.viewer.cam.azimuth = 135.0
            self.viewer.cam.elevation = -28.0
            self.viewer.cam.distance = 1.25
            self.viewer.sync()
            self._last_sync = time.perf_counter()

    def close(self):
        if self.viewer is not None:
            try:
                self.viewer.close()
                # MuJoCo's passive viewer closes on its daemon thread. Give it
                # time to destroy the window before GLFW's interpreter-exit hook.
                deadline = time.monotonic() + 2.
                while time.monotonic() < deadline:
                    try:
                        if self.viewer.m is None:
                            break
                    except mj.UnexpectedError:
                        break  # The native viewer has already been destroyed.
                    time.sleep(.01)
            finally:
                self.viewer = None

    def validate_q(self, q):
        q = np.asarray(q, dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all() or (q < self.lower).any() or (q > self.upper).any():
            raise ValueError("Expected seven joint angles inside Nero limits (rad)")
        return q

    def clamp_measured_q(self, q):
        """Project measured angles within 0.02 rad of MuJoCo's soft joint stops."""
        q = np.asarray(q, dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all():
            raise ValueError("Expected seven finite measured joint angles (rad)")
        tolerance = .02
        if np.any(q < self.lower - tolerance) or np.any(q > self.upper + tolerance):
            raise ValueError("Measured joints exceed limits")
        return np.clip(q, self.lower, self.upper)

    def _pose_data(self, q):
        if q is None:
            return self.data
        self._fk.qpos[self.q_indices] = self.validate_q(q)
        mj.mj_kinematics(self.model, self._fk)
        mj.mj_comPos(self.model, self._fk)
        mj.mj_camlight(self.model, self._fk)
        return self._fk

    def T_base_link7(self, q=None):
        with self.lock:
            b = self._pose_data(q).body("nero_link7")
            return self.T_base_world @ transform(b.xpos, b.xmat)

    def T_base_tcp(self, q=None):
        with self.lock:
            return self.T_base_link7(q) @ self.T_link7_tcp

    def T_base_camera_optical(self, q=None):
        with self.lock:
            c = self._pose_data(q).camera(CAMERA)
            return self.T_base_world @ transform(c.xpos, c.xmat) @ OPTICAL_FLIP

    def body_position_base(self, name):
        return self.T_base_world[:3, :3] @ self.data.body(name).xpos + self.T_base_world[:3, 3]

    def step(self, n=1, *, arm_target=None):
        if n < 1 or int(n) != n:
            raise ValueError("n must be a positive integer")
        with self.lock:
            if arm_target is not None:
                self.data.ctrl[self.arm_controls] = self.validate_q(arm_target)
            mj.mj_step(self.model, self.data, nstep=int(n))
            # mj_step integrates q after computing contacts and Cartesian poses.
            mj.mj_forward(self.model, self.data)
            if self.viewer is not None and self.viewer.is_running():
                sim_dt = int(n) * float(self.model.opt.timestep)
                now = time.perf_counter()
                if now - self._last_sync >= 1.0 / 60.0:
                    self.viewer.sync()
                    self._last_sync = now
                if self._realtime and sim_dt > 0:
                    time.sleep(min(sim_dt, 0.02))

    def advance(self, seconds):
        if not np.isfinite(seconds) or seconds < 0:
            raise ValueError("Duration must be finite and nonnegative")
        if seconds:
            self.step(int(np.ceil(seconds / self.model.opt.timestep)))

    def contact_partners(self, body_id):
        partners = set()
        wrench = np.empty(6)
        for i, c in enumerate(self.data.contact):
            a, b = self.model.geom_bodyid[c.geom]
            if body_id not in (a, b) or c.efc_address < 0:
                continue
            mj.mj_contactForce(self.model, self.data, i, wrench)
            if wrench[0] > 1e-6:
                partners.add(int(b if a == body_id else a))
        return partners

    def check_two_finger_contact(self, target_body_name):
        return self.finger_ids <= self.contact_partners(self.model.body(target_body_name).id)

    def check_lift_hold_success(self, target_body_name, initial_z_base, lift_dz_m=.05, hold_s=1., *, joint_goal=None,
                                joint_tolerance_rad=np.deg2rad(.5), report=None):
        if not np.isfinite([initial_z_base, lift_dz_m, hold_s]).all() or min(lift_dz_m, hold_s) <= 0:
            raise ValueError("Lift and hold thresholds must be positive and finite")
        target = self.model.body(target_body_name)
        if not target.jntnum.item() or self.model.jnt_type[target.jntadr.item()] != mj.mjtJoint.mjJNT_FREE:
            raise ValueError("Physical lift labels require a free target body")
        steps = int(np.ceil(hold_s / self.model.opt.timestep))
        goal = self.validate_q(joint_goal) if joint_goal is not None else None
        if goal is not None and (not np.isfinite(joint_tolerance_rad) or joint_tolerance_rad<=0):
            raise ValueError("Invalid hold joint tolerance")
        peak = 0.
        for i in range(steps + 1):
            error = 0. if goal is None else float(np.max(np.abs(self.data.qpos[self.q_indices]-goal)))
            peak = max(peak,error)
            if report is not None:
                report.update(samples=i+1,max_joint_error_deg=float(np.rad2deg(peak)) if goal is not None else None)
            if (self.body_position_base(target_body_name)[2] < initial_z_base + lift_dz_m
                    or self.contact_partners(target.id) != self.finger_ids or error > joint_tolerance_rad):
                return False
            if i < steps:
                self.step()
        return True

    def get_body_surface_points_base(self, body_name, n_points=2048):
        from .surface import sample_body

        with self.lock:
            return sample_body(self, body_name, n_points)
