"""Grasp-first search for a collision-checked local approach."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial.transform import Rotation

from . import collision, ik_solver
from .graspgenx_integration import grasp_mesh_table_margin, open_gripper_vertices_tcp
from .motion_planning import _check_motion_joint_margin
from .planning_timing import measure
from .table_plane import TablePlane
from .types import PlannedJointStage, PlanNotExecutable, UnsafeMotionTarget


DEFAULT_DISTANCES = "0.045,0.030"
DEFAULT_Z_BLENDS = "0.0,0.4,1.0,-0.4"
DEFAULT_Y_OFFSETS = "-0.5,0.5"
_REJECTIONS = (PlanNotExecutable, UnsafeMotionTarget)


def reverse_pregrasp_parameters(args):
    """Parse the search grid from CLI strings or numeric configuration lists."""
    def numbers(name, default, valid):
        raw = getattr(args, name, default)
        try:
            values = tuple(float(x) for x in (raw.split(",") if isinstance(raw, str) else raw))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{name} must be a comma-separated list of numbers") from exc
        if not values or not all(np.isfinite(x) and valid(x) for x in values):
            raise ValueError(f"{name} contains values outside the supported range")
        return tuple(dict.fromkeys(values))

    return (
        numbers("reverse_pregrasp_distances", DEFAULT_DISTANCES, lambda x: x > 0.0),
        numbers("reverse_pregrasp_z_blends", DEFAULT_Z_BLENDS, lambda x: -1.0 <= x <= 1.0),
        numbers("reverse_pregrasp_y_offsets", DEFAULT_Y_OFFSETS, lambda x: x != 0.0),
    )


def _retreat_poses(grasp_tcp, args):
    distances, z_blends, y_offsets = reverse_pregrasp_parameters(args)
    axes = Rotation.from_euler("xyz", grasp_tcp[3:]).as_matrix()
    back, side = -axes[:, 0], axes[:, 1]
    up = np.array([0., 0., 1.])
    vertical = [(f"up_{a}", (1 - a) * back + a * up) for a in z_blends if a > 0]
    vertical.extend((f"down_{abs(a):g}", (1 - abs(a)) * back + a * up)
                    for a in z_blends if a < 0)
    lateral = [(f"side_{b:+g}", back + b * side) for b in y_offsets]

    seen = set()
    priority = 0
    for tier in ([("back", back)], vertical, lateral):
        for distance in distances:
            for index, (tag, vector) in enumerate(tier):
                length = np.linalg.norm(vector)
                if length <= 1e-9:
                    continue
                offset = distance * vector / length
                key = tuple(np.round(offset, 9))
                if key not in seen:
                    seen.add(key)
                    pose = grasp_tcp.copy()
                    pose[:3] += offset
                    yield pose, distance, tag, priority + index
        priority += len(tier)


@dataclass(frozen=True)
class ReversePregraspPair:
    pregrasp: PlannedJointStage
    grasp: PlannedJointStage
    distance_m: float
    direction_tag: str
    direction_priority: int


def _linear_stage(start, stage, context, args, validate_path):
    path_timing = "pregrasp_path" if stage.phase == "free_open" else None
    with measure(args, path_timing):
        metrics = validate_path(start, stage.joints, context, args, stage.label)
    return replace(stage, path_clearance_margin=float(metrics["margin"]))


def _async_stage(start, stage, context, args):
    """Tighten the linear margin with the asynchronous controller sweep."""
    path_timing = "pregrasp_path" if stage.phase == "free_open" else None
    with measure(args, path_timing):
        metrics = collision.validate_motion_joint_path(
            start, stage.joints, context, args, f"{stage.label}_async",
            path_model="nero_async",
        )
    return replace(stage, path_clearance_margin=min(stage.path_clearance_margin,
                                                    float(metrics["margin"])))


def search_reverse_pregrasp(
    arm, q_start, grasp_tcp, args, label, *, free_context, approach_context,
    validate_path, micro_lift,
):
    """Yield each validated pair immediately, resuming only on downstream rejection."""
    limit = getattr(args, "reverse_pregrasp_max_attempts", 12)
    if not isinstance(limit, (int, np.integer)) or limit < 1:
        raise ValueError("reverse_pregrasp_max_attempts must be a positive integer")
    plane = TablePlane.from_args(args)
    vertices = open_gripper_vertices_tcp(args)
    table_margin = max(grasp_mesh_table_margin(args), 0.0)

    def flange_for(tcp, stage_label):
        collision.assert_table_guard_target_tcp(tcp, args, stage_label)
        rotation = Rotation.from_euler("xyz", tcp[3:]).as_matrix()
        clearance = float(np.min(plane.signed_height(vertices @ rotation.T + tcp[:3])))
        if not np.isfinite(clearance) or clearance < table_margin:
            raise UnsafeMotionTarget(f"{stage_label} open CAD table clearance "
                                     f"{clearance * 1000:.1f}mm < {table_margin * 1000:.1f}mm")
        flange = np.asarray(arm.get_tcp2flange_pose(tcp), dtype=float).reshape(6)
        min_flange_z = getattr(args, "min_flange_z", None)
        if min_flange_z is not None and flange[2] < min_flange_z:
            raise UnsafeMotionTarget(f"{stage_label} flange z below --min-flange-z")
        return flange

    grasp_label = f"{label}_reverse_grasp"
    flange = flange_for(grasp_tcp, grasp_label)
    grasp_solutions = ik_solver._solve_ik_solutions_for_flange_pose(
        arm, flange, args, grasp_label, current_joints_override=q_start,
        seed_limit=getattr(args, "_planning_ik_seed_limit", None), quiet=True,
    )
    grasps = []
    failures = []
    for q_grasp in grasp_solutions:
        try:
            _check_motion_joint_margin(q_grasp, args, grasp_label)
            validate_path(q_grasp, q_grasp, approach_context, args, f"{grasp_label}_endpoint")
            micro_lift(q_grasp)
        except _REJECTIONS as exc:
            failures.append(str(exc))
            continue
        grasps.append(PlannedJointStage(
            grasp_label, grasp_tcp, flange, q_grasp, "target_approach",
        ))
    if not grasps:
        raise PlanNotExecutable(
            f"{grasp_label} no safe grasp IK branch: " + " | ".join(failures[-3:])
        )

    grasps.sort(key=lambda stage: np.linalg.norm(stage.joints - q_start))
    passed = False
    transit_failures = []
    failures.clear()
    attempts = 0
    move_j = getattr(args, "trajectory_executor", None) == "move_j"
    for grasp in grasps[:2]:
        if attempts >= limit:
            break
        for pre_tcp, distance, tag, priority in _retreat_poses(grasp_tcp, args):
            if attempts >= limit:
                break
            pre_label = f"{label}_reverse_pregrasp_{tag}_{distance * 1000:g}mm"
            try:
                pre_flange = flange_for(pre_tcp, pre_label)
                with measure(args, "pregrasp_ik"):
                    attempts += 1
                    pre_solutions = ik_solver._solve_ik_solutions_for_flange_pose(
                        arm, pre_flange, args, pre_label,
                        current_joints_override=grasp.joints, seed_limit=1, top_k=1, quiet=True,
                    )
                q_pre, = pre_solutions
                _check_motion_joint_margin(q_pre, args, pre_label)
                validate_path(q_pre, q_pre, approach_context, args, f"{pre_label}_endpoint")
                approach = _linear_stage(q_pre, grasp, approach_context, args, validate_path)
            except _REJECTIONS as exc:
                failures.append(str(exc))
                continue
            pre = PlannedJointStage(pre_label, pre_tcp, pre_flange, q_pre, "free_open")
            try:
                pre = _linear_stage(q_start, pre, free_context, args, validate_path)
                if move_j:
                    pre = _async_stage(q_start, pre, free_context, args)
            except _REJECTIONS as exc:
                transit_failures.append(str(exc))
                continue
            # A rejected transit cannot use the approach, so defer its second sweep.
            if move_j:
                try:
                    approach = _async_stage(q_pre, approach, approach_context, args)
                except _REJECTIONS as exc:
                    failures.append(str(exc))
                    continue
            passed = True
            yield ReversePregraspPair(pre, approach, distance, tag, priority)
    if not passed:
        reason = "transit" if transit_failures else "retreat/approach pair"
        if attempts >= limit:
            reason += f" (pregrasp IK budget exhausted: {attempts}/{limit})"
        raise PlanNotExecutable(
            f"{label}_reverse_pregrasp no safe {reason}: "
            + " | ".join((transit_failures or failures)[-3:])
        )
