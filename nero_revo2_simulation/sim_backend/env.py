"""Nero physics, base-frame kinematics and contact ground truth."""
from pathlib import Path
from threading import RLock
import time

import mujoco as mj
import mujoco.viewer
import numpy as np
from scipy.spatial.transform import Rotation

ASSETS = Path(__file__).resolve().parents[1] / "assets"
BASE_SCENE = ASSETS / "scenes/scene_nero_revo2_base.xml"
HOME_Q = np.deg2rad([3.546, -.494, 0., 69.346, 0., 0., 75.])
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


class NeroRevo2SimEnv:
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
        self.hand_controls = [i for i in range(self.model.nu) if i not in self.arm_controls]
        self.hand_indices = self.model.jnt_qposadr[self.model.actuator_trnid[self.hand_controls,0]]
        self.hand_parts = {i:self.model.body(i).name.split("_")[1] for i in range(self.model.nbody)
                           if self.model.body(i).name.startswith("right_")}
        self.finger_ids = set(self.hand_parts)
        def offset(name):
            site = self.model.site(name)
            return transform(site.pos, Rotation.from_quat(site.quat[[1,2,3,0]]).as_matrix())
        self.T_link7_genx = offset("genx")
        self.T_link7_tcp = offset("revo2_tcp")
        q = self.validate_q(HOME_Q if q_init is None else q_init)
        self.data.qpos[self.q_indices] = q
        self.data.ctrl[self.arm_controls] = q
        self.open_q, self.close_q = self._load_genx_hand_states()
        self.data.qpos[self.hand_indices] = self.open_q
        self.data.ctrl[self.hand_controls] = self.open_q
        self.sync_mimic(self.data)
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

    def sync_mimic(self, data):
        """Match each URDF follower to its driver before forward kinematics."""
        m = self.model
        for kind, slave, master, coeff in zip(m.eq_type, m.eq_obj1id, m.eq_obj2id, m.eq_data):
            if kind == mj.mjtEq.mjEQ_JOINT and master >= 0:
                value = data.qpos[m.jnt_qposadr[master]]
                data.qpos[m.jnt_qposadr[slave]] = coeff[0] + coeff[1] * value

    def _load_genx_hand_states(self):
        import json
        cfg_path = ASSETS / "x_grippers/revo2_right/config.json"
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text())
            names = [self.model.joint(int(self.model.actuator_trnid[c, 0])).name for c in self.hand_controls]
            open_q = np.array([float(cfg["open"][n]) for n in names], dtype=float)
            close_q = np.array([float(cfg["close"][n]) for n in names], dtype=float)
            return open_q, close_q
        return np.array([1.57, 0.0, 0.0, 0.0, 0.0, 0.0]), np.array([1.57, 1.03, 1.41, 1.41, 1.41, 1.41])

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

    def hand_forces(self, object_name=None):
        target = None if object_name is None else self.model.body(object_name).id
        forces = dict.fromkeys(("thumb","index","middle","ring","pinky","palm"),0.)
        wrench = np.empty(6)
        for i,c in enumerate(self.data.contact):
            a,b = self.model.geom_bodyid[c.geom]
            if a not in self.hand_parts:
                a,b = b,a
            if a not in self.hand_parts or (target is not None and b!=target) or c.efc_address<0:
                continue
            mj.mj_contactForce(self.model,self.data,i,wrench)
            part = self.hand_parts[a]
            forces["palm" if part=="hand" else part] += max(0.,float(wrench[0]))
        return forces

    def check_hand_contact(self, object_name):
        f = self.hand_forces(object_name)
        return f.pop("thumb") > .01 and max(f.values()) > .01

    def check_two_finger_contact(self, object_name):
        return self.check_hand_contact(object_name)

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
                    or not self.check_hand_contact(target_body_name)
                    or not self.contact_partners(target.id) <= self.finger_ids or error > joint_tolerance_rad):
                return False
            if i < steps:
                self.step()
        return True

    def get_body_surface_points_base(self, body_name, n_points=2048):
        from .surface import sample_body

        with self.lock:
            return sample_body(self, body_name, n_points)


NeroSimEnv = NeroRevo2SimEnv
