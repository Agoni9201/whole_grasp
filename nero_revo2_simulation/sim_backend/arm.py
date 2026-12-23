"""Synchronous Nero hardware proxy; motion and feedback use simulation time."""
from dataclasses import dataclass

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .continuous_motion import ContinuousJointCurve
from .env import as_transform


def _xyzrpy(T):
    return np.r_[T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_euler("xyz")]


@dataclass(frozen=True)
class HandFeedback:
    q6: np.ndarray
    forces: dict
    holding: bool

    @property
    def value(self):
        # Normalized equivalent opening in [0.0, 0.1] m for compatibility with 2-finger pipeline/executor.
        frac = float(np.clip(np.mean(self.q6[2:]) / 1.0, 0.0, 1.0))
        return float(0.1 * (1.0 - frac))

    @property
    def force(self):
        return float(sum(self.forces.values()))


class SimNeroRevo2Arm:
    def __init__(self, env, gripper_max_force=.75, preset="power"):
        self.env = env
        self.gripper_max_force = float(gripper_max_force)
        self.preset = str(preset)
        self.last_approach = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        pass

    def _read_joint_angles(self):
        with self.env.lock:
            return self.env.data.qpos[self.env.q_indices].copy()

    def get_joint_angles(self):
        try:
            return self.env.clamp_measured_q(self._read_joint_angles())
        except ValueError as error:
            raise RuntimeError(str(error)) from error

    def get_flange_pose(self):
        return _xyzrpy(self.env.T_base_link7())

    def set_tcp_offset(self, offset):
        T = as_transform(offset)
        with self.env.lock:
            self.env.T_link7_tcp = T
            site = self.env.model.site("revo2_tcp")
            site.pos[:] = T[:3, 3]
            site.quat[:] = Rotation.from_matrix(T[:3, :3]).as_quat()[[3, 0, 1, 2]]
            self.env.model.site_sameframe[site.id] = int(mj.mjtSameFrame.mjSAMEFRAME_NONE)
            mj.mj_forward(self.env.model, self.env.data)

    def get_tcp_pose(self):
        return _xyzrpy(self.env.T_base_tcp())

    def get_tcp2flange_pose(self, tcp_pose):
        return _xyzrpy(as_transform(tcp_pose) @ np.linalg.inv(self.env.T_link7_tcp))

    def move_j(self, joints):
        return self.move_joints(joints)

    def move_joints(self, joints, **kwargs):
        return self.move_joint_waypoints([joints], **kwargs)

    def _grasp_contacts(self, obstacle_ids, tabletop):
        env = self.env
        touches_table = False
        for index,c in enumerate(env.data.contact):
            if c.efc_address < 0:
                continue
            ids = [int(g) for g in c.geom]
            bodies = env.model.geom_bodyid[ids]
            robot = [env.model.body(int(b)).name.startswith(("nero_","right_")) for b in bodies]
            if not any(robot):
                continue
            for body in bodies:
                if body in obstacle_ids:
                    force = np.zeros(6)
                    mj.mj_contactForce(env.model,env.data,index,force)
                    travel = np.linalg.norm(env.data.xpos[body]-obstacle_ids[body])
                    if force[0]>2. or travel>.003:
                        pair = " / ".join(env.model.geom(g).name for g in ids)
                        raise RuntimeError(f"Obstacle contact {pair} ({force[0]:.2f} N, displacement {1000*travel:.2f} mm)")
            if tabletop in ids:
                finger = int(bodies[1-ids.index(tabletop)])
                if finger not in env.finger_ids:
                    raise RuntimeError("Non-finger robot link touched the table")
                touches_table = True
        return touches_table

    def move_joint_waypoints(self, waypoints, duration=.3, velocity=.65, acceleration=1.4,
                             *, allow_table_contact_settle=False):
        env = self.env
        targets = [env.validate_q(q) for q in waypoints]
        if not targets:
            raise ValueError("Expected at least one joint waypoint")
        current = self.get_joint_angles()
        curve = ContinuousJointCurve([current, *targets],
                                     env.lower, env.upper, duration, velocity, acceleration)
        dt = env.model.opt.timestep
        steps = int(np.ceil(curve.duration / dt))
        trajectory = curve.position(np.arange(1,steps+1)*dt)
        if allow_table_contact_settle:
            self.last_approach = None
            goal = env.T_base_tcp(targets[-1])
            obstacles = {env.model.body(n).id:env.data.body(n).xpos.copy() for n in env.object_names if n!="target"}
            tabletop = env.model.geom("tabletop").id
            settle_frames = int(np.ceil(.05/dt))
            for command in np.vstack((trajectory,np.tile(targets[-1],(int(np.ceil(.45/dt)),1)))):
                env.step(arm_target=np.clip(command,env.lower,env.upper))
                if not self._grasp_contacts(obstacles,tabletop):
                    continue
                # Freeze the contacting command, then require sustained tabletop support and low speed.
                stable = 0
                for _ in range(int(np.ceil(.45/dt))):
                    env.step()
                    touching = self._grasp_contacts(obstacles,tabletop)
                    speed = float(np.max(np.abs(env.data.qvel[env.dof_indices])))
                    stable = stable+1 if touching and speed <= .025 else 0
                    if stable >= settle_frames:
                        break
                actual = env.T_base_tcp()
                distance = float(np.linalg.norm(actual[:3,3]-goal[:3,3]))
                self.last_approach = dict(table_contact=True,stable_s=stable*dt,tcp_error_m=distance,
                                          joint_speed_rad_s=speed,measured_tcp=actual.tolist())
                if stable < settle_frames or distance > .020:
                    raise RuntimeError(f"Table contact outside grasp settling bounds (TCP error {distance:.4f} m)")
                # Relieve the position servo load on the rigid tabletop before sliding the jaws.
                measured = self._read_joint_angles()
                env.data.ctrl[env.arm_controls] = np.clip(measured,env.lower,env.upper)
                return measured
            self.last_approach = dict(table_contact=False,tcp_error_m=float(np.linalg.norm(env.T_base_tcp()[:3,3]-goal[:3,3])))
        else:
            for q in trajectory:
                env.step(arm_target=np.clip(q, env.lower, env.upper))
            env.step(int(np.ceil(.45 / dt)), arm_target=targets[-1])
        measured = self._read_joint_angles()
        if np.max(np.abs(measured - targets[-1])) > .01:
            raise RuntimeError("Arm could not track commanded waypoint")
        return measured

    def set_hand_joints(self,q6,duration=.45,settle_s=.2):
        env = self.env
        q = np.asarray(q6,float)
        lo,hi = env.model.actuator_ctrlrange[env.hand_controls].T
        if q.shape!=(6,) or not np.isfinite(q).all() or (q<lo).any() or (q>hi).any():
            raise ValueError("Expected six in-range hand angles")
        if not np.isfinite([duration,settle_s]).all() or min(duration,settle_s)<0:
            raise ValueError("Invalid hand duration")
        start = env.data.ctrl[env.hand_controls]
        steps = max(1,int(np.ceil(duration/env.model.opt.timestep)))
        for command in np.linspace(start,q,steps+1)[1:]:
            env.data.ctrl[env.hand_controls] = command
            env.step()
        env.advance(settle_s)
        return self.get_hand_feedback()

    def open_hand(self,**kwargs):
        return self.set_hand_joints(self.env.open_q,**kwargs)

    def closure_target(self, preset=None):
        preset = self.preset if preset is None else preset
        # Close thumb & 4 fingers into the opposing tip-to-tip / pad-to-pad grasp zone
        # (around z_H = 0.085..0.095 m) instead of over-curling into the empty palm.
        c = self.env.close_q
        power_q = np.array([c[0], 0.88, 0.80, 0.80, 0.80, 0.80])
        pinch_q = np.array([c[0], 0.85, 0.78, 0.75, 0.25, 0.25])
        poses = {"power": power_q, "pinch": pinch_q}
        if preset not in poses:
            raise ValueError("Expected power or pinch")
        return poses[preset]

    def close_hand(self,preset=None,**kwargs):
        return self.set_hand_joints(self.closure_target(preset), **kwargs)

    def get_hand_feedback(self,object_name=None):
        e = self.env
        names = e.object_names if object_name is None else [object_name]
        return HandFeedback(e.data.qpos[e.hand_indices].copy(),e.hand_forces(object_name),
                            any(e.check_hand_contact(n) for n in names))

    def open_gripper(self, width=.1, force=.5):
        frac = float(np.clip(1.0 - float(width) / 0.1, 0.0, 1.0))
        if frac <= 0.05:
            return self.open_hand()
        target = self.env.open_q + frac * (self.closure_target() - self.env.open_q)
        return self.set_hand_joints(target)

    def close_gripper(self, width=0., force=.75):
        return self.close_hand(preset=self.preset)

    def get_gripper_feedback(self):
        return self.get_hand_feedback()


SimNeroGraspArm = SimNeroRevo2Arm
