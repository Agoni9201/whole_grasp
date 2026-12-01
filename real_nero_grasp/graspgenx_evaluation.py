"""Raw GenX table-only evaluation; motion guards still accept/reject poses."""
import numpy as np

from .types import PlanNotExecutable, UnsafeMotionTarget


def table_only(args):
    return bool(getattr(args, "graspgenx_table_only", False))


def adapter_collect(args):
    return bool(getattr(args, "genx_adapter_collect", False))


def use_raw_candidates(args):
    return (table_only(args) or bool(getattr(args, "graspgenx_manual_collect", False))
            or bool(getattr(args, "genx_residual_collect", False))
            or adapter_collect(args))


def configure_table_only(args):
    """Make the evaluation policy explicit, including when using safe wrappers."""
    if not use_raw_candidates(args):
        return
    manual = bool(getattr(args, "graspgenx_manual_collect", False))
    residual = bool(getattr(args, "genx_residual_collect", False))
    adapter = adapter_collect(args)
    option = "--graspgenx-manual-collect" if manual else "--graspgenx-table-only"
    if adapter:
        option = "--genx-adapter-collect"
        if (manual or residual or table_only(args)
                or args.phase != "grasp" or args.trajectory_executor != "move_j"
                or args.enable_clear_obstacle or args.enable_servo_delivery or args.grasp_contact_check_only
                or args.direct_pickup_contact_override or args.disable_gripper or args.place_xyz is not None
                or not args.table_guard_enable or not args.motion_path_require_scene
                or not args.motion_target_approach_finger_environment_guard
                or not args.motion_runtime_collision_guard or not args.motion_runtime_torque_guard
                or (args.execute and (args.yes or not args.preview_final_grasp))):
            raise ValueError(f'{option} requires guarded GenX move_j grasp with final preview, without other grasp review modes, clearing, placing or servo')
    if residual:
        option = "--genx-residual-collect"
        if (manual or table_only(args) or args.graspgenx_teach_before_close
                or args.phase != "grasp" or args.trajectory_executor != "move_j"
                or args.enable_clear_obstacle or args.enable_servo_delivery or args.grasp_contact_check_only
                or args.direct_pickup_contact_override or args.disable_gripper or args.place_xyz is not None
                or not args.table_guard_enable or not args.motion_path_require_scene
                or not args.motion_target_approach_finger_environment_guard
                or not args.motion_runtime_collision_guard or not args.motion_runtime_torque_guard
                or (args.execute and (args.yes or not args.preview_final_grasp))):
            raise ValueError(f'{option} requires guarded GenX move_j grasp with final preview, without other grasp review modes, clearing, placing or servo')
    if manual:
        if (table_only(args) or args.phase != "grasp" or args.trajectory_executor != "move_j"
                or args.enable_clear_obstacle or args.enable_servo_delivery or args.grasp_contact_check_only
                or args.direct_pickup_contact_override or args.disable_gripper
                or not args.motion_target_approach_finger_environment_guard
                or not args.motion_runtime_collision_guard or not args.motion_runtime_torque_guard
                or not args.motion_path_require_scene or not args.table_guard_enable):
            raise ValueError('--graspgenx-manual-collect requires guarded move_j in grasp phase, with clear, servo, contact-check and table-only modes disabled')
        if args.execute and (args.yes or not args.preview_final_grasp):
            raise ValueError('--graspgenx-manual-collect requires final pose review and explicit confirmation before the open-jaw approach')
    if (args.grasp_generator != "graspgenx" or args.phase == "servo"
            or args.motion_mode != "ik_joint" or not args.grasp_motion_path_guard
            or args.grasp_table_reference_z is None
            or not np.isfinite([args.grasp_table_reference_z, args.table_z]).all()):
        phase = "grasp" if manual else "grasp/all"
        raise ValueError(f'{option} requires graspgenx, a {phase} phase, finite table reference and guarded ik_joint planning')
    if (args.topdown_grasp or args.fixed_rpy is not None or args.use_current_rpy
            or args.use_graspnet_depth_advance or args.min_grasp_z is not None
            or args.grasp_contact_check_clearance is not None
            or args.active_grasp_feedback):
        raise ValueError(f'{option} conflicts with pose/depth/floor overrides, signed clearance trials or active grasp feedback')
    args.nero_grasp_refine = False
    args.graspgenx_contact_advance = 0.0
    args.grasp_roll_candidates_deg = [0.0]
    args.adaptive_pregrasp_offsets = False
    args.adaptive_lift_heights = False
    args.grasp_lift_feasible_region = False
    args.lift_orientation_relax = False
    args.transport_place_relax = False
    args.motion_neutral_pregrasp_fallback = False
    args.motion_neutral_transport_fallback = False
    if residual:
        args.record_pointcloud_stages = True
        args.post_grasp_hold_joints_deg = None
        args.grasp_lift_endpoint_precheck = False
        args.grasp_validation_mode = False
        args.grasp_validation_first = False
        args.select_grasp_candidate = False
        args.grasp_candidate_index = None
    elif adapter:
        args.record_pointcloud_stages = True
        args.graspgenx_teach_before_close = True
        args.select_grasp_candidate = False
        args.grasp_candidate_index = None
    else:
        args.grasp_target_valid_plans = 1
    args.genx_training_capture = manual or residual or adapter
    args.genx_training_log_mode = "compact" if args.genx_training_capture else "full"


def annotate_fixed_candidates(rows, T_base_camera, current_tcp_pose, args):
    """Check the unchanged TCP sequence against the existing table guard only.

    Contact geometry and endpoint IK are deliberately not labelled as passed;
    the complete guarded planner owns feasibility of the fixed pose.
    """
    from .collision import assert_table_guard_target_tcp
    from .grasp_geometry import grasp_to_tcp_poses
    open_only = bool(getattr(args, "genx_residual_collect", False))
    adapter = adapter_collect(args)
    annotated = []
    for source in rows:
        row = dict(source)
        row.update(contact_quality_status="not_evaluated_table_only",
                   adapter_training_eligible=(open_only or adapter), tcp_width_sign=1.0,
                   table_guard_ok=False)
        if open_only:
            row["_training_open_route_only"] = True
        try:
            poses = grasp_to_tcp_poses(row["grasp"], T_base_camera, args, current_tcp_pose)
            labels = ("pre", "grasp") if open_only else ("pre", "grasp", "lift")
            for label, pose in zip(labels, poses):
                assert_table_guard_target_tcp(pose, args, f"table_only_{row['idx']}_{label}")
            row["table_guard_ok"] = True
            row["table_guard_reason"] = "fixed TCP sequence passed table guard"
        except UnsafeMotionTarget as exc:
            row["table_guard_reason"] = str(exc)
        annotated.append(row)
    return sorted(annotated, key=lambda row: -float(row["generator_score"]))


def assert_original_pose(row, grasp_tcp, T_base_camera, args):
    """Fail closed if any downstream code changes the network contact pose."""
    from .graspgenx_integration import canonical_to_tcp
    from .transforms import _make_T_from_pose
    if row is None or "genx_pose_camera" not in row:
        raise PlanNotExecutable("table-only evaluation has no original GenX pose")
    expected = (np.asarray(T_base_camera) @ np.asarray(row["genx_pose_camera"])
                @ canonical_to_tcp(args))
    actual = _make_T_from_pose(grasp_tcp)
    if not np.allclose(actual, expected, atol=1e-6, rtol=0):
        raise PlanNotExecutable("table-only evaluation rejected a modified GenX contact pose")
    row["genx_original_pose_preserved"] = True
    row["genx_original_pose_translation_error_m"] = float(np.linalg.norm(actual[:3, 3] - expected[:3, 3]))
