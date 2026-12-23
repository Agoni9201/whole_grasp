"""Preflight, force-controlled pick, and grid placement for the Nero simulator."""

from dataclasses import dataclass, field
from functools import partial
import math

from sim_backend import NeroIK, SimNeroGraspArm, UnreachablePose
from sim_backend.env import transform
from sim_pipeline.common import HARDWARE
from sim_pipeline.revo_approach import pregrasp

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from manipulator_grasp.utils.continuous_motion import ContinuousJointCurve
from .contracts import FrameworkConfig, GraspCandidate

_OPEN = .100
_FORCE = .75
_HOLD_SPEED = (.45, .8)
_PLACE_SPEED = (.27, .65)


@dataclass
class ExecutionResult:
    body_name: str
    mode: str
    candidate_id: str
    success: bool = False
    preflight_passed: bool = False
    execution_started: bool = False
    failure_stage: str | None = None
    failure_reason: str | None = None
    physical_grasp_success: bool | None = None
    lift_dz_m: float = 0.
    tcp_lift_dz_m: float = 0.
    tcp_lift_dxy_m: float = 0.
    slot_xy_base: list[float] | None = None
    placed_position_base: list[float] | None = None
    max_other_body_displacement_m: float | None = None
    approach_settle: dict | None = None
    hold_trace: dict = field(default_factory=dict)

    @property
    def Y_phys(self):
        return self.physical_grasp_success


class _PickArm(SimNeroGraspArm):
    """Use the backend's touch settling with the selected body as the payload."""

    def _grasp_contacts(self, obstacle_ids, tabletop):
        return super()._grasp_contacts(self.approach_obstacles, tabletop)


@dataclass
class _Motion:
    stage: str
    waypoints: list[np.ndarray]
    velocity: float = .65
    acceleration: float = 1.4


def collision_blockers(env, failure_reason):
    _, _, bodies = (failure_reason or "").partition("collision:")
    return [int(env.model.body(name).id) for name in bodies.split("/", maxsplit=1) if name in env.object_names]


class UnifiedExecutor:
    def __init__(self, env, *, config=None, observation_q=None, archive=None):
        self.env = env
        self.config = FrameworkConfig() if config is None else config
        self.archive = archive
        self.arm = _PickArm(env, gripper_max_force=_FORCE)
        self.ik = NeroIK(env, global_seeds=4)
        self.observation_q = env.validate_q(self.arm.get_joint_angles() if observation_q is None else observation_q).copy()
        hardware = yaml.safe_load((HARDWARE / "config/pipeline_orbbec.yaml").read_text())
        self.hold_q = env.validate_q(np.deg2rad(hardware["grasp"]["post_grasp_hold_joints_deg"]))
        self._scratch = mj.MjData(env.model)
        self._table = env.model.body("table").id
        self._robot = {body for body in range(env.model.nbody)
                       if env.model.body(body).name.startswith(("nero_", "right_"))}

    @staticmethod
    def clear_slot_xy(clear_slot_index, *, side=1):
        """Six zero-based cells on either side of base-frame Y=0, in metres."""
        if (isinstance(clear_slot_index, (bool, np.bool_)) or not isinstance(clear_slot_index, (int, np.integer))
                or not 0 <= clear_slot_index < 6):
            raise ValueError("clear_slot_index must be an integer in [0, 5]")
        if side not in (-1, 1):
            raise ValueError("side must be -1 or 1")
        row, col = divmod(clear_slot_index, 3)
        return np.array([-.40 + .09*col, side*(.19 + .09*row)])

    def _choose_clear_slots_xy(self, clear_slot_index, body_name):
        """Return free clear slots ordered by target clearance and proximity."""
        env = self.env
        positions_xy = {name: env.body_position_base(name)[:2] for name in env.object_names}
        body_xy = positions_xy[body_name]
        target_xy = positions_xy.get("target")
        others_xy = [xy for name, xy in positions_xy.items() if name not in (body_name, "target")]
        table = env.data.geom("tabletop")
        table_size = env.model.geom("tabletop").size[:2]
        table_from_base = np.linalg.inv(transform(table.xpos, table.xmat)) @ env.T_world_base
        normal, d = env.table_plane_base[:3], env.table_plane_base[3]
        indices = [clear_slot_index, *(i for i in range(6) if i != clear_slot_index)]
        candidates = []
        for index in indices:
            for slot_side in (1, -1):
                slot = self.clear_slot_xy(index, side=slot_side)
                z = -(normal[:2] @ slot + d)/normal[2]
                table_xy = table_from_base[:2, :3] @ np.r_[slot, z] + table_from_base[:2, 3]
                if not np.all(np.abs(table_xy) < table_size):
                    continue
                target_distance = np.linalg.norm(slot - target_xy) if target_xy is not None else math.inf
                if target_distance >= .12 and all(np.linalg.norm(slot - xy) >= .11 for xy in others_xy):
                    candidates.append((target_distance < .15, np.linalg.norm(slot - body_xy), slot))
        candidates.sort(key=lambda candidate: candidate[:2])
        return [c[2] for c in candidates]

    def _choose_clear_slot_xy(self, clear_slot_index, body_name):
        slots = self._choose_clear_slots_xy(clear_slot_index, body_name)
        return slots[0] if slots else None

    def _body_pose(self, body_name):
        body = self.env.data.body(body_name)
        return self.env.T_base_world @ transform(body.xpos, body.xmat)

    def _line(self, start, end, q):
        steps = max(1, math.ceil(np.linalg.norm(end[:3, 3]-start[:3, 3])/.024))
        knots = []
        for fraction in np.linspace(1/steps, 1, steps):
            pose = end.copy()
            pose[:3, 3] = start[:3, 3] + fraction*(end[:3, 3]-start[:3, 3])
            next_q = self.ik.solve(pose, q, first_feasible=True)
            if np.max(np.abs(next_q-q)) > .95:
                raise RuntimeError("discontinuous_cartesian_ik")
            knots.append(next_q)
            q = next_q
        return knots

    def _approach_route(self, grasp, q):
        pre, _, _ = pregrasp(grasp, self.config.approach_mode)
        try:
            pre_q = self.ik.solve(pre, q, first_feasible=True)
        except UnreachablePose:
            pre_q = self.ik.solve(pre, self.observation_q, first_feasible=True)
        return [_Motion("pregrasp", [pre_q]), _Motion("grasp", self._line(pre, grasp, pre_q))]

    def _place_pose(self, tcp, relative_body, body_surface_local, slot):
        place = tcp.copy()
        place[:2, 3] = slot - (place[:3, :3] @ relative_body[:3, 3])[:2]
        body_pose = place @ relative_body
        normal, d = self.env.table_plane_base[:3], self.env.table_plane_base[3]
        lowest = (body_surface_local @ (body_pose[:3, :3].T @ normal)).min() + body_pose[:3, 3] @ normal + d
        place[2, 3] += (.025-lowest)/normal[2]
        return place

    def _placement_tcps(self, grasp):
        yield grasp
        up = self.env.table_plane_base[:3]
        approach = -up
        # Use the projected base +Y jaw direction as zero yaw, like the top-down generator.
        zero_jaw = np.array([0., 1., 0.]) - up[1]*up
        zero_jaw /= np.linalg.norm(zero_jaw)
        side_jaw = np.cross(up, zero_jaw)
        grasp_jaw = grasp[:3, 2]
        yaw_angles = list(np.deg2rad([0, 45, -45, 90, -90, 180]))
        jaw_x, jaw_y = grasp_jaw @ zero_jaw, grasp_jaw @ side_jaw
        if math.hypot(jaw_x, jaw_y) > 1e-8:
            yaw_angles.insert(0, math.atan2(jaw_y, jaw_x))
        for yaw in yaw_angles:
            jaw = math.cos(yaw)*zero_jaw + math.sin(yaw)*side_jaw
            tcp = grasp.copy()
            tcp[:3, :3] = np.column_stack((approach, np.cross(jaw, approach), jaw))
            yield tcp

    def _loaded_route(self, grasp, q, relative_body, body_surface_local, slot, *, audit=None):
        lift = grasp.copy()
        lift[2, 3] += .08 if slot is None else .10
        lift_qs = self._line(grasp, lift, q)
        loaded = [_Motion("lift", lift_qs)]
        if slot is None:
            loaded.append(_Motion("post_grasp_hold", [self.hold_q], *_HOLD_SPEED))
            route = loaded, [], None
            if audit is not None:
                audit(*route)
            return route

        for tcp in self._placement_tcps(grasp):
            place = self._place_pose(tcp, relative_body, body_surface_local, slot)
            min_above_z = place[2, 3]+.08
            above_heights = (lift[2, 3], min_above_z) if lift[2, 3] > min_above_z else (min_above_z,)
            for above_z in above_heights:
                above = place.copy()
                above[2, 3] = above_z
                try:
                    try:
                        above_q = self.ik.solve(above, lift_qs[-1], first_feasible=True)
                    except UnreachablePose:
                        above_q = self.ik.solve(above, self.observation_q, first_feasible=True)
                    lower = self._line(above, place, above_q)
                    retreat = self._line(place, above, lower[-1])
                    loaded_route = [*loaded, _Motion("transfer", [above_q]),
                                    _Motion("lower", lower, *_PLACE_SPEED)]
                    unloaded = [_Motion("retreat", retreat, *_PLACE_SPEED),
                                _Motion("return_observation", [self.observation_q])]
                    route = loaded_route, unloaded, place @ relative_body
                    if audit is not None:
                        audit(*route)
                    return route
                except (RuntimeError, UnreachablePose) as error:
                    last_error = error
        raise last_error

    def _contact_problem(self, q, hand_q, body, *, relative_body=None, parked_body=None,
                         stage, table_touch=False, initial_support=None):
        env, d = self.env, self._scratch
        model = env.model
        d.qpos[:] = env.data.qpos
        d.qpos[env.q_indices] = q
        # The scalar compatibility opening cannot represent an asymmetric six-axis hand.
        q_hand = np.asarray(hand_q, dtype=float)
        if q_hand.shape != (6,) or not np.isfinite(q_hand).all():
            raise ValueError("Expected six finite hand joint angles")
        d.qpos[env.hand_indices] = q_hand
        env.sync_mimic(d)
        payload_pose = env.T_base_tcp(q) @ relative_body if relative_body is not None else parked_body
        if payload_pose is not None:
            world = env.T_world_base @ payload_pose
            free = d.joint(body+"_free").qpos
            free[:3] = world[:3, 3]
            free[3:] = Rotation.from_matrix(world[:3, :3]).as_quat()[[3, 0, 1, 2]]
        mj.mj_kinematics(model, d)
        mj.mj_comPos(model, d)
        mj.mj_collision(model, d)
        picked = model.body(body).id
        for contact in d.contact:
            if contact.dist >= -.0005:
                continue
            a, b = (int(i) for i in model.geom_bodyid[contact.geom])
            if a in self._robot or b in self._robot:
                robot, other = (a, b) if a in self._robot else (b, a)
                if robot in env.finger_ids:
                    if other == picked:
                        if relative_body is not None or stage in ("close", "release"):
                            continue
                        if stage in ("grasp", "table_relief", "release", "retreat") and contact.dist >= -.006:
                            continue
                    if (other == self._table
                            and ((table_touch and stage in ("grasp", "table_relief", "close", "lift", "retreat"))
                                 or stage in ("lower", "release", "retreat"))
                            and contact.dist >= self.config.table_margin):
                        continue
                    if (initial_support and other in initial_support
                            and stage in ("grasp", "close", "lift")
                            and contact.dist >= self.config.table_margin):
                        continue
                return f"collision:{model.body(robot).name}/{model.body(other).name}"
            if relative_body is not None and picked in (a, b):
                other = b if a == picked else a
                if (stage == "lift" and other in initial_support
                        and payload_pose[2, 3] <= env.body_position_base(body)[2] + .006
                        and contact.dist >= initial_support[other]):
                    continue
                return f"payload_collision:{model.body(other).name}"
        return None

    def _initial_support(self, body_name):
        env = self.env
        picked = env.model.body(body_name).id
        up = env.data.geom("tabletop").xmat.reshape(3, 3)[:, 2]
        support = {}
        for contact in env.data.contact:
            a, b = (int(i) for i in env.model.geom_bodyid[contact.geom])
            if picked not in (a, b):
                continue
            other, normal = (a, contact.frame[:3]) if b == picked else (b, -contact.frame[:3])
            if other not in self._robot and normal @ up > .7:
                bound = max(-.002, contact.dist-.0005)
                support[other] = min(support.get(other, 0.), bound)
        return support

    def _audit_motion(self, moves, q, hand_q, body_name, **contact_options):
        for motion in moves:
            curve = ContinuousJointCurve([q, *motion.waypoints], self.env.lower, self.env.upper,
                                         .3, motion.velocity, motion.acceleration)
            samples = max(2, math.ceil(curve.duration*motion.velocity/.018)+1)
            for node in curve.position(np.linspace(0, curve.duration, samples)):
                problem = self._contact_problem(np.clip(node, self.env.lower, self.env.upper),
                                                hand_q, body_name, stage=motion.stage, **contact_options)
                if problem is not None:
                    raise RuntimeError(f"{motion.stage}: {problem}")
            q = motion.waypoints[-1]

    def _audit_hand(self, q, hand_states, body_name, **options):
        for hand_q in hand_states:
            problem = self._contact_problem(q, hand_q, body_name, **options)
            if problem is not None:
                raise RuntimeError(f"{options['stage']}: {problem}")

    def _audit_approach(self, approach, q, body_name, *, table_touch):
        self._audit_hand(q, np.linspace(self.arm.get_hand_feedback().q6, self.env.open_q, 12), body_name, stage="open")
        self._audit_motion(approach, q, self.env.open_q, body_name, table_touch=table_touch)

    def _audit_loaded(self, loaded, unloaded, parked, q, hand_q, body_name, relative_body, *, table_touch):
        self._audit_motion(loaded, q, hand_q, body_name, relative_body=relative_body,
                           initial_support=self._initial_support(body_name), table_touch=table_touch)
        if unloaded:
            place_q = loaded[-1].waypoints[-1]
            self._audit_hand(place_q, np.linspace(hand_q, self.env.open_q, 12), body_name,
                              parked_body=parked, stage="release")
            self._audit_motion(unloaded, place_q, self.env.open_q, body_name, parked_body=parked)

    def _move(self, motion, *, table_touch=False):
        return self.arm.move_joint_waypoints(motion.waypoints, velocity=motion.velocity,
                                             acceleration=motion.acceleration,
                                             allow_table_contact_settle=table_touch)

    def retract_to_observation(self, body_name):
        """Release the failed payload and recover the global camera pose."""
        env, arm = self.env, self.arm
        with env.lock:
            # Hold the measured pose while the force-limited gripper opens.
            env.step(arm_target=arm.get_joint_angles())
            try:
                arm.open_gripper(_OPEN, _FORCE)
            except RuntimeError:
                arm.open_gripper(_OPEN, _FORCE)

            normal, d = env.table_plane_base[:3], env.table_plane_base[3]
            for clearance in (.14, .10):
                start = env.T_base_tcp()
                height = normal @ start[:3, 3] + d
                if height >= clearance:
                    break
                end = start.copy()
                end[2, 3] += (clearance - height) / normal[2]
                q = arm.get_joint_angles()
                try:
                    lift = _Motion("retreat", self._line(start, end, q), *_PLACE_SPEED)
                    self._audit_motion([lift], q, self.env.open_q, body_name, table_touch=True)
                    self._move(lift)
                    break
                except (RuntimeError, UnreachablePose):
                    # Replan from the measured pose if a lift was blocked or interrupted.
                    continue

            # A collision-checked joint path also covers poses where vertical IK failed.
            for speed in ((.65, 1.4), _PLACE_SPEED):
                home = _Motion("return_observation", [self.observation_q], *speed)
                try:
                    self._audit_motion([home], arm.get_joint_angles(), self.env.open_q, body_name)
                    self._move(home)
                    env.advance(.3)
                    if np.max(np.abs(arm.get_joint_angles() - self.observation_q)) > np.deg2rad(.5):
                        raise RuntimeError("observation_pose_not_recovered")
                    return
                except RuntimeError as error:
                    last_error = error
            raise last_error

    def execute_pick(self, body_name, candidate, mode="target", clear_slot_index=0, *,
                     preflight_only=False, before_motion=None):
        """Audit the same route for L2 admission and execution, optionally stopping before motion."""
        if mode not in ("target", "clear_obstacle"):
            raise ValueError("mode must be target or clear_obstacle")
        if not isinstance(candidate, GraspCandidate) or body_name not in self.env.object_names:
            raise ValueError("Expected a GraspCandidate and a named free body")
        result = ExecutionResult(body_name, mode, candidate.candidate_id)
        with self.env.lock:
            slots = None
            if mode == "clear_obstacle":
                slots = self._choose_clear_slots_xy(clear_slot_index, body_name)
                if not slots:
                    result.failure_stage = "preflight"
                    result.failure_reason = "no_clear_placement_slot"
                    return result
                result.slot_xy_base = slots[0].tolist()
            try:
                if slots is None:
                    self._execute(result, candidate, None, preflight_only=preflight_only, before_motion=before_motion)
                else:
                    last_err = None
                    for slot in slots[:4]:
                        result.slot_xy_base = slot.tolist()
                        result.failure_stage = None
                        result.failure_reason = None
                        self._execute(result, candidate, slot, preflight_only=preflight_only, before_motion=before_motion)
                        if result.preflight_passed or result.execution_started:
                            break
                        last_err = (result.failure_stage, result.failure_reason)
                        if not (result.failure_reason and "No in-limit solution" in str(result.failure_reason)):
                            break
            finally:
                if slots is not None and result.execution_started and self.archive is not None:
                    self.archive.clear()
        return result

    def _execute(self, result, candidate, slot, *, preflight_only, before_motion):
        env, arm = self.env, self.arm
        name = result.body_name
        body_pose = self._body_pose(name)
        initial_height = body_pose[2, 3]
        body_surface = env.get_body_surface_points_base(name)
        body_surface_local = (body_surface-body_pose[:3, 3]) @ body_pose[:3, :3]
        table_touch = slot is None
        stage = "preflight"
        try:
            grasp = np.asarray(candidate.pose_base_tcp)
            q = arm.get_joint_angles()
            approach = self._approach_route(grasp, q)
            grasp_q = approach[-1].waypoints[-1]
            relative_body = np.linalg.inv(grasp) @ body_pose
            hand_q = arm.closure_target()
            support = self._initial_support(name)
            self._audit_approach(approach, q, name, table_touch=table_touch)
            self._audit_hand(grasp_q, np.linspace(env.open_q, hand_q, 12), name,
                              stage="close", table_touch=table_touch,
                              initial_support=support)
            audit = partial(self._audit_loaded, q=grasp_q, hand_q=hand_q, body_name=name,
                            relative_body=relative_body, table_touch=table_touch)
            self._loaded_route(grasp, grasp_q, relative_body, body_surface_local, slot, audit=audit)
            result.preflight_passed = True
            if preflight_only:
                return
            others = {n: self._body_pose(n) for n in env.object_names if n != name}
            arm.approach_obstacles = {env.model.body(n).id: env.data.body(n).xpos.copy() for n in others}
            if before_motion is not None:
                stage = "preview"
                before_motion(candidate)
            stage = "open"
            result.execution_started = True
            if slot is None:
                result.physical_grasp_success = False
            arm.open_gripper(_OPEN, _FORCE)
            for motion in approach:
                stage = motion.stage
                self._move(motion, table_touch=table_touch and stage == "grasp")
            result.approach_settle = arm.last_approach
            if not table_touch:
                result.approach_settle = dict(table_contact=False)
            elif arm.last_approach["table_contact"]:
                # Unload the fingertip pads before closing to avoid dragging
                # them across the tabletop while the jaws slide.
                stage = "table_relief"
                measured = env.T_base_tcp()
                relieved = measured.copy()
                relieved[2, 3] += .004
                q = arm.get_joint_angles()
                relief = _Motion(stage, self._line(measured, relieved, q), *_PLACE_SPEED)
                self._audit_motion([relief], q, self.env.open_q, name, table_touch=True)
                self._move(relief)
                result.approach_settle["relief_dz_m"] = float(env.T_base_tcp()[2, 3]-measured[2, 3])
            stage = "close"
            feedback = arm.close_gripper(0., _FORCE)
            if not env.check_two_finger_contact(name):
                raise RuntimeError("missing_payload_contact")

            # Replan from the measured contact pose and held-body transform.
            stage = "lift_preflight"
            grasp = env.T_base_tcp()
            q = arm.get_joint_angles()
            relative_body = np.linalg.inv(grasp) @ self._body_pose(name)
            audit = partial(self._audit_loaded, q=q, hand_q=feedback.q6, body_name=name,
                            relative_body=relative_body, table_touch=table_touch)
            loaded, unloaded, _ = self._loaded_route(grasp, q, relative_body, body_surface_local, slot, audit=audit)
            for motion in loaded:
                stage = motion.stage
                self._move(motion)
                if stage == "lift":
                    result.lift_dz_m = float(env.body_position_base(name)[2]-initial_height)
                    displacement = env.T_base_tcp()[:3, 3]-grasp[:3, 3]
                    result.tcp_lift_dz_m = float(displacement[2])
                    result.tcp_lift_dxy_m = float(np.linalg.norm(displacement[:2]))
                    if result.lift_dz_m < (.085 if slot is not None else .065) or not env.check_two_finger_contact(name):
                        raise RuntimeError("lost_payload_during_lift")
                elif slot is not None and not env.check_two_finger_contact(name):
                    raise RuntimeError("lost_payload_during_placement")

            if slot is None:
                stage = "hold"
                result.physical_grasp_success = env.check_lift_hold_success(
                    name, initial_height, lift_dz_m=.05, hold_s=1., joint_goal=self.hold_q, report=result.hold_trace)
                if not result.physical_grasp_success:
                    raise RuntimeError("unstable_hardware_hold")
            else:
                stage = "release"
                arm.open_gripper(_OPEN, _FORCE)
                stage = "retreat_preflight"
                self._audit_motion(unloaded, arm.get_joint_angles(), self.env.open_q, name)
                for motion in unloaded:
                    stage = motion.stage
                    self._move(motion)
                stage = "verify_placement"
                self._verify_placement(result, slot, others)
            result.success = True
        except (RuntimeError, ValueError) as error:
            result.failure_stage = stage
            result.failure_reason = str(error)

    def _verify_placement(self, result, slot, others):
        env = self.env
        name = result.body_name
        position = env.body_position_base(name)
        result.placed_position_base = position.tolist()
        result.max_other_body_displacement_m = max(
            (float(np.linalg.norm(env.body_position_base(n)-pose[:3, 3])) for n, pose in others.items()), default=0.)
        velocity = env.data.joint(name+"_free").qvel
        body = env.data.body(name)
        table = env.data.geom("tabletop")
        table_size = env.model.geom("tabletop").size
        center_in_table_frame = table.xmat.reshape(3, 3).T @ (body.xipos - table.xpos)
        target_is_clear = ("target" in env.object_names
                           and np.linalg.norm(position[:2]-env.body_position_base("target")[:2]) >= .14)
        near_slot = np.linalg.norm(position[:2]-slot) <= .09
        if (not (target_is_clear or near_slot)
                or not np.all(np.abs(center_in_table_frame[:2]) <= table_size[:2])
                or center_in_table_frame[2] < table_size[2]
                or self._table not in env.contact_partners(body.id)
                or np.linalg.norm(velocity[:3]) >= .01 or np.linalg.norm(velocity[3:]) >= .02):
            raise RuntimeError("payload_not_stable_in_clear_slot")
        if result.max_other_body_displacement_m > .003:
            raise RuntimeError("unselected_object_displaced")
        if np.max(np.abs(self.arm.get_joint_angles()-self.observation_q)) > np.deg2rad(.5):
            raise RuntimeError("observation_pose_not_recovered")
