"""Synchronous Nero hardware proxy; motion and feedback use simulation time."""
from dataclasses import dataclass

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from manipulator_grasp.utils.continuous_motion import ContinuousJointCurve
from .env import as_transform


def _xyzrpy(T):
    return np.r_[T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_euler("xyz")]


@dataclass(frozen=True)
class GripperFeedback:
    value: float  # measured total jaw opening, m
    force: float  # closing effort conjugate to total jaw opening, N
    contact_detected: bool
    mode: str = "width"
    status_code: int = 1


class SimNeroGraspArm:
    def __init__(self, env, *, gripper_max_force=.50):
        self.env = env
        self.last_approach = None
        if not np.isfinite(gripper_max_force) or gripper_max_force <= 0:
            raise ValueError("Invalid gripper force limit")
        self.gripper_max_force = gripper_max_force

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
            site = self.env.model.site("tcp")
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
            robot = [env.model.body(int(b)).name.startswith("nero_") for b in bodies]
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

    def get_gripper_feedback(self):
        env = self.env
        left, right = (env.data.joint(f"gripper_joint{i}").qpos.item() for i in (1, 2))
        a, b = sorted(env.finger_ids)
        shared = env.contact_partners(a) & env.contact_partners(b)
        # Confirm an object held by both fingers, excluding the table and robot itself.
        grasped = any(env.model.body_jntnum[i] and
                      env.model.jnt_type[env.model.body_jntadr[i]] == mj.mjtJoint.mjJNT_FREE for i in shared)
        return GripperFeedback(float(np.clip(left-right, 0., .1)),
                               abs(env.data.actuator("nero_gripper").force.item()) / 2, grasped)

    print_gripper_status = get_gripper_feedback

    def _gripper_command(self, width, force):
        if not np.isfinite([width, force]).all() or width < 0 or force <= 0:
            raise ValueError("Invalid gripper width or force")
        limit = min(force, self.gripper_max_force)
        with self.env.lock:
            # The mirror equality makes width = 2*q_slide. Virtual work
            # F_width*dwidth = tau_slide*dq_slide fixes the factor of two.
            self.env.model.actuator("nero_gripper").forcerange[:] = [-2*limit, 2*limit]
            self.env.data.actuator("nero_gripper").ctrl[:] = min(width, .1)/2
        return limit

    def open_gripper(self, width, force, settle_s=.8):
        self._gripper_command(width, force)
        self.env.advance(settle_s)

    def close_gripper(self, width, force, settle_s=1.):
        if not np.isfinite(width) or width < 0 or not np.isfinite(settle_s) or settle_s < 0:
            raise ValueError("Invalid closing command")
        end = min(width, .1)
        start = self.get_gripper_feedback().value
        for command in np.linspace(start, end, max(1, int(np.ceil(abs(start-end)/.002))) + 1)[1:]:
            limit = self._gripper_command(command, force)
            self.env.advance(.05)
            feedback = self.get_gripper_feedback()
            if feedback.contact_detected and feedback.force >= .8*limit:
                self.env.advance(.10)
                confirmation = self.get_gripper_feedback()
                if confirmation.contact_detected and confirmation.force >= .8*limit:
                    # Keep the motor under the same force cap as the object settles during transport.
                    self._gripper_command(end, force)
                    break
        self.env.advance(settle_s)
        return self.get_gripper_feedback()
