"""Standalone Revo 2 lift/hold/release check, separate from the NBV benchmark."""
from time import sleep

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from sim_backend import SimSceneManager, SimWristCamera, UnreachablePose
from sim_framework.executor import UnifiedExecutor, _Motion
from .revo_approach import pregrasp
from .genx_bridge import generate, map_pose


def heuristic(points, plane):
    low, high = np.quantile(points, [.01, .99], axis=0)
    center = (low + high) / 2
    base_z = -(plane[3] + center[:2] @ plane[:2]) / plane[2]
    center[2] = (base_z + high[2]) / 2
    # Tilt towards the longer digits so that the open fingertips clear the support.
    for pitch in (50, 55, 60, 65):
        for yaw in (0, 15, -15, 90, -90, 180):
            rotation = Rotation.from_euler('xyz', [180, pitch, yaw], degrees=True).as_matrix()
            for lateral in (-.007, 0., .007):
                T = np.eye(4)
                T[:3, :3] = rotation
                T[:3, 3] = center - rotation @ [.004, lateral, .102]
                yield T


def plan(env, poses, *, preset="power"):
    executor = UnifiedExecutor(env)
    executor.arm.preset = preset
    q = executor.arm.get_joint_angles()
    for rank, pose in enumerate(poses):
        link, tcp = map_pose(env, pose)
        try:
            # The tilted palm can approach vertically without sweeping across a side blocker.
            pre, _, _ = pregrasp(tcp, "vertical")
            pre_q = executor.ik.solve(pre, q, first_feasible=True)
            approach = [_Motion("pregrasp", [pre_q]), _Motion("grasp", executor._line(pre, tcp, pre_q))]
            executor._audit_approach(approach, q, "target", table_touch=False)
            goal = approach[-1].waypoints[-1]
            closed = executor.arm.closure_target()
            executor._audit_hand(goal, np.linspace(env.open_q, closed, 12), "target", stage="close")
            lift = tcp.copy()
            lift[2, 3] += .08
            route = _Motion("lift", executor._line(tcp, lift, goal))
            executor._audit_motion([route], goal, closed, "target",
                                   relative_body=np.linalg.inv(tcp) @ executor._body_pose("target"),
                                   initial_support=executor._initial_support("target"))
        except (RuntimeError, UnreachablePose):
            continue
        return rank, link, tcp, executor.arm, approach, route
    return None


def run_trial(env, *, preset="power", mode="heuristic", seed=0, archive=None, on_hold=None):
    env.advance(1.)
    with SimWristCamera(env) as cam:
        frame = cam.read()
        mask = frame.seg_body_ids == env.model.body("target").id
        mask = cv2.erode(mask.astype("uint8"), np.ones((3, 3), "uint8")).astype(bool)
        points = cam.deproject_points_base(frame.depth_m, mask)
    return check_points(env, points, preset=preset, mode=mode, seed=seed,
                        archive=archive, camera=frame.T_base_camera, on_hold=on_hold)


def check_points(env, points, *, preset="power", mode="heuristic", seed=0, archive=None, camera=None, on_hold=None):
    """Evaluate one plan from an already observed, settled state."""
    result = dict(mode=mode, seed=seed, preset=preset, points=len(points), success=False,
                  contact=False,hold=False,released=False)
    if len(points) < 100:
        return dict(result, status="insufficient_visibility")
    if mode == "heuristic":
        poses = list(heuristic(points, env.table_plane_base))
        scores = [None] * len(poses)
    elif mode == "genx":
        rows, info = generate(points, np.empty((0, 3)), env.data.qpos[env.q_indices],
                              env.table_plane_base, camera, generator="E0",
                              count=128, seed=seed, topk=128)
        rows.sort(key=lambda r: -r["genx_score"])
        poses = [np.array(r["pose_base_asset"]) for r in rows]
        scores = [float(r["genx_score"]) for r in rows]
        result["checkpoint"] = info["checkpoints"]
        if archive:
            np.savez(archive, points=points, poses=poses, scores=scores, seed=seed,
                     T_link7_genx=env.T_link7_genx, T_base_camera=camera)
    else:
        raise ValueError(mode)
    result["candidates"] = len(poses)
    chosen = plan(env, poses, preset=preset)
    if chosen is None:
        return dict(result, status="no_feasible_path")
    rank, link, tcp, arm, approach, lift = chosen
    z = lambda: float(env.body_position_base("target")[2])
    initial = z()
    result.update(rank=rank, score=scores[rank], T_base_genx=poses[rank].tolist(),
                  T_base_link7=link.tolist(), T_base_tcp=tcp.tolist(), initial_z_m=initial)
    arm.open_hand()
    for motion in approach:
        arm.move_joint_waypoints(motion.waypoints)
    result["measured_T_base_genx"] = (env.T_base_link7() @ env.T_link7_genx).tolist()
    result["preclose_q7"] = arm.get_joint_angles().tolist()
    result["close_q6"] = arm.close_hand().q6.tolist()
    contact = env.check_hand_contact("target")
    result.update(contact=bool(contact), forces_N=env.hand_forces("target"))
    report = {}
    if contact:
        arm.move_joint_waypoints(lift.waypoints)
    hold = contact and env.check_lift_hold_success("target", initial, .075, 1.,
                                              joint_goal=lift.waypoints[-1], report=report)
    result.update(hold=bool(hold), hold_report=report, lift_m=z()-initial)
    if hold and on_hold is not None:
        on_hold(env)
    result["hold_q6"] = arm.get_hand_feedback().q6.tolist()
    arm.open_hand()
    env.advance(.8)
    partners = env.contact_partners(env.model.body("target").id)
    released = env.model.body("table").id in partners and not partners & env.finger_ids
    result.update(released=bool(released), release_z_m=z(), success=bool(hold and released),
                  status="completed")
    return result


def run(family, seed, mode, preset, archive, *, viewer=False, keep_open=False):
    env = SimSceneManager().build(family, seed, viewer=viewer)
    try:
        result = run_trial(env, mode=mode, preset=preset, seed=seed, archive=archive)
        if keep_open and env.viewer is not None:
            while env.viewer.is_running():
                env.viewer.sync()
                sleep(.05)
        return dict(result, family=family)
    finally:
        env.close()
