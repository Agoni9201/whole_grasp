"""Collect human pose corrections over guarded, unchanged GenX proposals."""

from copy import copy, deepcopy
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from .grasp_geometry import _axis_vector, _rotation_from_axis_constraints, grasp_to_tcp_poses
from .graspgenx_evaluation import assert_original_pose
from .graspgenx_integration import selected_mesh_table_clearance
from .planning_timing import measure, planning_candidate
from .transforms import _as_pose_list, _make_T_from_pose
from .types import (
    GraspAttemptResult, GraspAttemptStatus, GraspMotionPlan, GraspNotDetected,
    MotionPreflightRejected, PlanNotExecutable, UnsafeMotionTarget,
    PlannedJointStage,
)


JOG_AXES = {
    "approach": ("接近", 2, "mm"),
    "width": ("开口方向", 4, "mm"),
    "cross": ("沿夹指宽面侧移", 4, "mm"),
    "height": ("基座高度", 2, "mm"),
    "x": ("绕 TCP X", 3, "°"),
    "y": ("绕 TCP Y", 3, "°"),
    "z": ("绕 TCP Z", 3, "°"),
}
OBJECT_LENGTH_JOG_MM = 4


def flip_pose_180_around_approach(tcp_pose, args):
    """Rotate a TCP pose 180 deg around its local tool approach axis."""
    pose = _make_T_from_pose(tcp_pose)
    rotvec = np.pi * _axis_vector(getattr(args, "tool_approach_axis", "x"))
    pose[:3, :3] = pose[:3, :3] @ Rotation.from_rotvec(rotvec).as_matrix()
    return _as_pose_list(pose)


def _pregrasp_from_grasp_tcp(grasp_tcp, args):
    pose = _make_T_from_pose(grasp_tcp)
    offset = float(getattr(args, "pregrasp_offset", 0.05))
    approach_world = pose[:3, :3] @ _axis_vector(getattr(args, "tool_approach_axis", "x"))
    pose[:3, 3] = pose[:3, 3] - offset * approach_world
    return _as_pose_list(pose)


def jog_pose(tcp_pose, axis, direction, args, *, object_axis_base=None):
    pose = _make_T_from_pose(tcp_pose)
    if axis == "object_length":
        pose[:3, 3] += direction * (OBJECT_LENGTH_JOG_MM / 1000.) * object_axis_base
        return _as_pose_list(pose)
    _, step, unit = JOG_AXES[axis]
    if unit == "mm":
        if axis == "height":
            vector = np.array([0., 0., 1.])
        else:
            approach = _axis_vector(args.tool_approach_axis)
            width = _axis_vector(args.tcp_gripper_width_axis)
            local_axis = {"approach": approach, "width": width, "cross": np.cross(approach, width)}[axis]
            vector = pose[:3, :3] @ local_axis
        pose[:3, 3] += direction * (step / 1000.) * vector
    else:
        rotvec = direction * np.deg2rad(step) * _axis_vector(axis)
        pose[:3, :3] = pose[:3, :3] @ Rotation.from_rotvec(rotvec).as_matrix()
    return _as_pose_list(pose)


class ManualCollection:
    def __init__(self, arm, args, rows, camera, safety_scene, recording, runtime):
        self.arm, self.args, self.camera = arm, args, camera
        self.rows = iter(sorted(rows, key=lambda row: -float(row["generator_score"])))
        self.scene, self.recording, self.runtime = safety_scene, recording, runtime
        self.free = runtime._motion_context(safety_scene, "free_open")
        self.approach = runtime._motion_context(safety_scene, "target_approach")
        self.open_width = min(args.gripper_open_width, args.gripper_hardware_max_width)
        self.tcp_to_asset = np.linalg.inv(recording.asset_tcp)
        self.motion_sent = False
        self.jogged = False
        self.trial = None
        self.object_axis_base = None
        self.summary = dict(
            ranking="original_genx_score", scene_state="frozen", visual_samples=0, closure_trials=0)

    def joints(self):
        q = np.array(self.arm.get_joint_angles(), dtype=float, copy=True)
        if q.shape != (7,) or not np.isfinite(q).all():
            raise RuntimeError("manual collection requires finite seven-axis joint feedback")
        return q

    def plan_stage(self, pose, q, context, label, fixed=None):
        return self.runtime._plan_tcp_motion_stage(
            self.arm, pose, q, context, self.args, label, fixed_joints=fixed)

    def reverse_stage(self, q, destination, context, label):
        pose = self.runtime._modeled_tcp_pose_for_joints(destination, self.args)
        return self.plan_stage(pose, q, context, label, fixed=destination)

    def next_plan(self):
        for row in self.rows:
            raw = self.recording.raw_for_row(row)
            try:
                q = self.joints()
                tcp = self.arm.get_tcp_pose()
            except Exception as exc:
                raw["manual_open_route"] = dict(status="error", stage="arm_feedback", reason=str(exc))
                raise
            stage = "raw_pose_review"
            try:
                pre, goal, _ = grasp_to_tcp_poses(row["grasp"], self.camera, self.args, tcp)
                assert_original_pose(row, goal, self.camera, self.args)
                stage = "open_mesh_table"
                try:
                    clearance = selected_mesh_table_clearance(pre, goal, self.args)
                except RuntimeError as exc:
                    if not hasattr(exc, "training_table_check"):
                        raise
                    raise UnsafeMotionTarget(str(exc)) from exc
                stage = "pregrasp"
                entry = self.plan_stage(pre, q, self.free, "manual_pregrasp")
                stage = "approach"
                contact = self.plan_stage(goal, entry.joints, self.approach, "manual_raw_grasp")
                stage = "return"
                withdraw = self.reverse_stage(contact.joints, entry.joints, self.approach, "manual_withdraw")
                observe = self.reverse_stage(entry.joints, q, self.free, "manual_return_to_observation")
            except (PlanNotExecutable, UnsafeMotionTarget, TimeoutError) as exc:
                timed_out = isinstance(exc, TimeoutError) or any(
                    word in str(exc).lower() for word in ("timed out", "timeout", "budget exhausted"))
                raw["manual_open_route"] = dict(status="timeout_or_budget" if timed_out else "fail",
                    stage=stage, reason=str(exc), initial_joints_rad=q.tolist())
                print(f"[genx-manual] candidate {raw['candidate_id']} skipped at {stage}: {exc}")
                continue
            except Exception as exc:
                raw["manual_open_route"] = dict(status="error", stage=stage, reason=str(exc))
                raise
            raw["manual_open_route"] = dict(status="pass", initial_joints_rad=q.tolist(),
                table_clearance_m=clearance, pregrasp_pose_base_tcp=_make_T_from_pose(pre).tolist(),
                pregrasp_pose_base_flange=_make_T_from_pose(entry.flange_pose).tolist(),
                requested_grasp_pose_base_tcp=_make_T_from_pose(goal).tolist())
            plan = GraspMotionPlan(q, (entry, contact), (), (), (withdraw, observe), self.scene)
            self.recording.flush()
            return row, raw, pre, goal, plan
        self.recording.flush()
        return None

    def require_open(self):
        if self.summary["scene_state"] == "recapture_required":
            raise GraspNotDetected("scene changed; recapture it before moving")
        if self.trial is not None:
            raise GraspNotDetected("open the gripper and verify the scene before moving")
        if not self.runtime.wait_until_gripper_open(self.arm, self.args):
            raise GraspNotDetected("manual collection could not confirm open jaw feedback")

    def execute(self, plan):
        from .grasp_workflow import _before_close_execution_stages
        self.require_open()
        try:
            stages = _before_close_execution_stages(plan, self.args)
        except (PlanNotExecutable, UnsafeMotionTarget) as exc:
            raise MotionPreflightRejected(str(exc), motion_sent=False) from exc
        self.motion_sent = True
        flange, _ = self.runtime.execute_prevalidated_stages(
            self.arm, stages,
            plan.start_joints, plan, self.args)
        self.runtime.wait_until_grasp_close_pose_ready(self.arm, flange, self.args)

    def arrive(self, candidate):
        self.row, self.raw, _, _, plan = candidate
        self.raw["manual_open_route"]["arrival"] = "started"
        self.recording.flush()
        try:
            self.execute(plan)
        except BaseException as exc:
            self.raw["manual_open_route"].update(arrival="interrupted", arrival_reason=str(exc))
            raise
        self.return_stages = plan.empty_recovery
        self.pregrasp_reference = {
            "pregrasp_pose_base_tcp": self.raw["manual_open_route"]["pregrasp_pose_base_tcp"],
            "pregrasp_pose_base_flange": self.raw["manual_open_route"]["pregrasp_pose_base_flange"],
            "pregrasp_source": "guarded arrival at original candidate",
        }
        self.raw["manual_open_route"].update(arrival="reached", arrival_joints_rad=self.joints().tolist(),
            arrival_pose_base_asset=(_make_T_from_pose(self.arm.get_tcp_pose()) @ self.tcp_to_asset).tolist())
        self.recording.flush()

    def retreat(self, *, route=None):
        self.require_open()
        # A verified direct edge to the pregrasp position avoids replaying a
        # long chain of small corrections near the object.
        if len(self.return_stages) > 2 and self.return_stages[-2].label == "manual_withdraw":
            q = self.joints()
            try:
                direct = self.reverse_stage(q, self.return_stages[-2].joints,
                    self.approach, "manual_withdraw_direct")
            except (PlanNotExecutable, UnsafeMotionTarget, TimeoutError) as exc:
                print(f"[genx-manual] direct retreat declined; check saved return waypoints: {exc}")
            else:
                try:
                    self.execute(GraspMotionPlan(q, (direct,), (), (), (), self.scene))
                except MotionPreflightRejected as exc:
                    if exc.motion_sent:
                        raise
                    print(f"[genx-manual] live check rejected the direct retreat: {exc}")
                else:
                    self.return_stages = self.return_stages[-1:]

        if route is None:
            route = self.raw["manual_open_route"]
        while self.return_stages:
            stage = self.return_stages[0]
            # Start each edge at a fresh measured joint state and finish it
            # at a settled endpoint before validating the next edge.
            plan = GraspMotionPlan(self.joints(), (stage,), (), (), (), self.scene)
            try:
                self.execute(plan)
            except MotionPreflightRejected as exc:
                if exc.motion_sent:
                    raise
                self.runtime.wait_until_grasp_close_pose_ready(
                    self.arm, self.arm.get_flange_pose(), self.args)
                route["latest_retreat"] = dict(status="blocked", stage=stage.label, reason=str(exc))
                self.recording.flush()
                print(f"[genx-manual] retreat blocked before sending {stage.label}: {exc}")
                return f"未切换候选，返回路线被拦下。{exc}"
            self.return_stages = self.return_stages[1:]
        route["latest_retreat"] = dict(status="reached_observation")
        self.recording.flush()
        return None

    def jog(self, axis, direction):
        # Scope the operator's authority to this individual open-jaw point
        # command, across planning, asynchronous checks and measured execution.
        # Do not carry the override into automatic arrival, close or lift.
        marker = object()
        previous = getattr(self.args, "_manual_supervised_jog", marker)
        previous_warned = getattr(self.args, "_manual_supervised_jog_warned", marker)
        self.args._manual_supervised_jog = True
        self.args._manual_supervised_jog_warned = False
        print("[genx-manual][supervised-jog] 人工点动：夹指与环境点云间距仅提示；桌面及其他保护保持启用")
        try:
            return self._supervised_jog(axis, direction)
        finally:
            for name, value in (("_manual_supervised_jog", previous),
                                ("_manual_supervised_jog_warned", previous_warned)):
                if value is marker:
                    vars(self.args).pop(name, None)
                else:
                    setattr(self.args, name, value)

    def _supervised_jog(self, axis, direction):
        self.require_open()
        q = self.joints()
        pose = jog_pose(self.arm.get_tcp_pose(), axis, direction, self.args,
                        object_axis_base=self.object_axis_base)
        try:
            forward = self.plan_stage(pose, q, self.approach, "manual_jog")
            reverse = self.reverse_stage(forward.joints, q, self.approach, "manual_undo_jog")
        except (PlanNotExecutable, UnsafeMotionTarget, TimeoutError) as exc:
            print(f"[genx-manual] jog rejected: {exc}")
            return f"点动未执行，{exc}"
        try:
            self.execute(GraspMotionPlan(q, (forward,), (), (), (), self.scene))
        except MotionPreflightRejected as exc:
            if exc.motion_sent:
                raise
            print(f"[genx-manual] jog rejected before motion: {exc}")
            return "本次点动未执行：路径检查未通过。可换方向、减小步长或撤销调整。"
        self.jogged = True
        if isinstance(reverse, PlannedJointStage):
            reverse = replace(reverse, supervised_finger_environment=True)
        self.return_stages = (reverse,) + self.return_stages
        return "已点动"

    def flip_180_via_retreat(self):
        """Safely retreat to high observation, flip 180 deg around approach, and re-enter."""
        self.require_open()
        current_tcp = self.arm.get_tcp_pose()
        flipped_tcp = flip_pose_180_around_approach(current_tcp, self.args)
        flipped_pre = _pregrasp_from_grasp_tcp(flipped_tcp, self.args)
        blocked = self.retreat(route=self.summary)
        if blocked is not None:
            return f"高空翻转取消：{blocked}"
        q_high = self.joints()
        try:
            selected_mesh_table_clearance(flipped_pre, flipped_tcp, self.args)
            entry = self.plan_stage(flipped_pre, q_high, self.free, "manual_flip180_pregrasp")
            contact = self.plan_stage(flipped_tcp, entry.joints, self.approach, "manual_flip180_grasp")
            withdraw = self.reverse_stage(contact.joints, entry.joints, self.approach, "manual_flip180_withdraw")
            observe = self.reverse_stage(entry.joints, q_high, self.free, "manual_flip180_return")
        except (PlanNotExecutable, UnsafeMotionTarget, RuntimeError, TimeoutError) as exc:
            print(f"[genx-manual][flip180] rejected at high pose: {exc}")
            self.pending_high_pose_recovery = (
                np.asarray(flipped_tcp, dtype=float).reshape(6),
                str(exc),
            )
            return "__high_pose_virtual_preoffset__"
        dq_deg = np.rad2deg(contact.joints - q_high)
        print(
            f"[genx-manual][flip180] re-entering flipped pose: "
            f"dJ7={dq_deg[6]:+.1f}deg max_wrist={max(abs(dq_deg[4]), abs(dq_deg[5]), abs(dq_deg[6])):.1f}deg"
        )
        flip_plan = GraspMotionPlan(q_high, (entry, contact), (), (), (withdraw, observe), self.scene)
        self.execute(flip_plan)
        self.jogged = True
        self.return_stages = (withdraw, observe)
        self.pregrasp_reference = {
            "pregrasp_pose_base_tcp": _make_T_from_pose(flipped_pre).tolist(),
            "pregrasp_pose_base_flange": _make_T_from_pose(entry.flange_pose).tolist(),
            "pregrasp_source": "guarded arrival after high-altitude flip180",
        }
        return "已完成高空翻转180°并安全重进"

    def sample(self, method):
        self.runtime.wait_until_grasp_close_pose_ready(self.arm, self.arm.get_flange_pose(), self.args)
        q = self.joints()
        actual = _make_T_from_pose(self.arm.get_tcp_pose())
        return self.recording.variant(self.row["generator_index"], dict(
            method=method, attempt_stage="manual_collection",
            pose_base_asset=(actual @ self.tcp_to_asset).tolist(), measured_pose_base_tcp=actual.tolist(),
            measured_joints_rad=q.tolist(), label_source="operator" if method == "manual_visual" else "gripper_feedback",
            operator_visual_usable=True if method == "manual_visual" else None,
            closure_only=method == "manual_close", contact_geometry="not_checked", ik="not_checked",
            collision="not_checked", full_path="not_checked", validation_status="not_validated",
            **self.pregrasp_reference), self.row)

    def save_visual(self):
        self.require_open()
        sample = self.sample("manual_visual")
        self.summary["visual_samples"] += 1
        self.recording.flush()
        return sample

    def taught_candidate(self, sample, pose):
        taught_pose = _make_T_from_pose(pose)
        camera_tcp = np.linalg.inv(self.camera) @ taught_pose
        grasp = deepcopy(self.row["grasp"])
        grasp.nero_tcp_pose_camera = camera_tcp
        grasp.nero_execution_advance_m = 0.0
        grasp.translation = camera_tcp[:3, 3]
        grasp.rotation_matrix = _rotation_from_axis_constraints(
            self.args.graspnet_approach_axis,
            camera_tcp[:3, :3] @ _axis_vector(self.args.tool_approach_axis),
            self.args.graspnet_width_axis,
            camera_tcp[:3, :3] @ _axis_vector(self.args.tcp_gripper_width_axis),
        )
        return dict(self.row, grasp=grasp, translation=camera_tcp[:3, 3].copy(),
                    manual_taught_pose_base_tcp=taught_pose.tolist(),
                    manual_teaching_variant_id=sample["variant_id"])

    def close_trial(self):
        if self.args.graspgenx_manual_collect or getattr(self.args, "genx_residual_collect", False):
            raise GraspNotDetected("raw GenX pose collection keeps the gripper open")
        self.require_open()
        q = self.joints()
        try:
            self.runtime.validate_motion_joint_path(q, q, self.approach, self.args, "manual_stationary_close")
        except (PlanNotExecutable, UnsafeMotionTarget) as exc:
            print(f"[genx-manual] close rejected before gripper command: {exc}")
            return f"试夹未执行，{exc}"
        self.trial = self.sample("manual_close")
        self.trial.update(close_command_attempted=True, close_trial_status="started", scene_unchanged_after_trial=None)
        self.summary["closure_trials"] += 1
        self.recording.flush()
        a = self.args
        self.motion_sent = True
        try:
            result = self.arm.close_gripper_slow(
                self.open_width, a.gripper_close_width, a.gripper_force, a.slow_close_step,
                a.slow_close_interval, a.gripper_settle, verbose=a.verbose_gripper_close,
                stop_force=a.gripper_stop_force, contact_confirm_samples=a.gripper_contact_confirm_samples,
                contact_confirm_interval_s=a.gripper_contact_confirm_interval,
                empty_width_threshold=a.empty_grasp_width_threshold,
                closed_width_tolerance=a.gripper_closed_width_tol,
                close_completion_timeout_s=a.gripper_close_completion_timeout,
                close_completion_poll_s=a.gripper_close_completion_poll)
        except BaseException as exc:
            self.trial.update(close_trial_status="interrupted", close_error=str(exc))
            raise
        self.trial.update(close_trial_status="feedback_returned", close_observed=dict(
            contact_detected=result.contact_detected, stop_reason=result.stop_reason,
            measured_width_m=result.contact_width, measured_force=result.contact_force))
        self.recording.flush()
        state = "检测到夹爪接触" if result.contact_detected else f"试夹结束，{result.stop_reason}"
        return f"{state}。请张开夹爪后核对场景。"

    def reopen(self):
        self.arm.open_gripper(self.open_width, self.args.gripper_force, self.args.gripper_settle)
        if not self.runtime.wait_until_gripper_open(self.arm, self.args):
            raise GraspNotDetected("manual trial ended without confirmed reopening")

    def confirm_scene(self, unchanged):
        self.trial["scene_unchanged_after_trial"] = unchanged
        self.trial = None
        if not unchanged:
            self.summary["scene_state"] = "recapture_required"
        self.recording.flush()


def run_manual_collection(arm, args, rows, target, motion_scene, camera, obstacles, environment_map, out_dir, hooks):
    from . import runtime

    recording = getattr(args, "_genx_training_scene", None)
    if recording is None or recording.asset_tcp is None or (args.execute and arm.gripper is None):
        return GraspAttemptResult(GraspAttemptStatus.CONFIGURATION_FAILED, detail="training recorder or gripper unavailable")
    scene = runtime.prepare_motion_safety_scene(
        target, motion_scene, camera, args, map_id="manual_genx_capture",
        motion_environment_cloud=obstacles, current_joints=arm.get_joint_angles(), environment_map=environment_map)
    recording.flush()
    if args.execute and not recording.meta["training_complete"]:
        return GraspAttemptResult(GraspAttemptStatus.CONFIGURATION_FAILED, detail="manual collection context is incomplete")
    session = ManualCollection(arm, args, rows, camera, scene, recording, runtime)
    recording.meta["manual_collection"] = session.summary
    candidate = session.next_plan()
    if candidate is None:
        return GraspAttemptResult(GraspAttemptStatus.PLANNING_FAILED, detail="no raw GenX candidate has a guarded open route")
    if not args.execute:
        return GraspAttemptResult(GraspAttemptStatus.PLANNED_ONLY, detail="manual collection open route verified")

    def preview(candidate):
        row, _, pre, goal, _ = candidate
        return hooks.preview_final_grasp_candidate(target, row["grasp"], row, camera,
            pre, goal, 1., 0., args, out_dir)

    return _teaching_window(session, candidate=candidate, preview=preview, confirm_motion=hooks.confirm_motion)


def review_grasp_before_close(arm, args, row, plan, target, camera, lift_rise, plan_label, hooks, *, has_next):
    from . import runtime
    from .grasp_workflow import _with_post_grasp_joint_hold

    recording = args._genx_training_scene
    session = ManualCollection(arm, args, (), camera, plan.safety_scene, recording, runtime)
    residual = getattr(args, "genx_residual_collect", False)
    if residual:
        from .active_view import _active_target_shape_profile

        profile = _active_target_shape_profile(plan.safety_scene.target_base)
        if profile["bilateral_confidence"] > 0:
            axis = profile["long_axis_base"]
            session.object_axis_base = axis * np.sign(axis[np.argmax(np.abs(axis))])
        session.summary["object_axis_base"] = (None if session.object_axis_base is None
                                               else session.object_axis_base.tolist())
    session.row = row
    session.return_stages = plan.empty_recovery
    pregrasp = plan.before_close[-2]
    dq_approach_deg = np.rad2deg(
        np.asarray(plan.before_close[-1].joints, dtype=float)
        - np.asarray(plan.start_joints, dtype=float)
    )
    print(
        f"[genx-collect][pose-review] candidate={row['generator_index']} "
        f"score={float(row['generator_score']):.3f} "
        f"dJ7_from_obs={dq_approach_deg[6]:+.1f}deg "
        f"max_wrist_from_obs={max(abs(dq_approach_deg[4]), abs(dq_approach_deg[5]), abs(dq_approach_deg[6])):.1f}deg"
    )
    session.pregrasp_reference = dict(
        pregrasp_pose_base_tcp=_make_T_from_pose(pregrasp.tcp_pose).tolist(),
        pregrasp_pose_base_flange=_make_T_from_pose(pregrasp.flange_pose).tolist(),
        pregrasp_source="guarded arrival at planned grasp pose")
    session.summary["ranking"] = "selected_by_grasp_workflow"
    session.summary["generator_index"] = row["generator_index"]
    recording.meta.setdefault("grasp_pose_reviews", []).append(session.summary)

    def approve():
        sample = session.save_visual()
        if not session.jogged:
            session.summary["accepted_visual_variant_id"] = sample["variant_id"]
            return row, plan

        contact = runtime._modeled_tcp_pose_for_joints(sample["measured_joints_rad"], args)
        taught = session.taught_candidate(sample, contact)
        adjusted, = hooks.annotate_grasp_candidate_physical_aperture([taught], target, camera, contact, args)
        if not adjusted["physical_aperture_ok"]:
            raise PlanNotExecutable(adjusted["physical_aperture_reason"])

        lift = np.asarray(contact).copy()
        lift[2] += args.grasp_validation_lift_height if plan.validation_only else lift_rise
        planning_args = copy(args)
        planning_args._planning_closed_gripper_width = plan.closed_gripper_width
        revised_plan = hooks.plan_up_and_over_grasp_sequence(
            arm, contact, contact, lift, None, target, None, camera, planning_args, f"{plan_label}_taught",
            validation_only=plan.validation_only, settled_grasp_plan=replace(plan, empty_recovery=session.return_stages))
        if args.post_grasp_hold_joints_deg is not None:
            revised_plan = _with_post_grasp_joint_hold(revised_plan, args, f"{plan_label}_taught")
        adjusted.update(_workflow_grasp_tcp=contact, _workflow_motion_plan=revised_plan,
                        workflow_preflight_mesh_table_clearance_m=None,
                        genx_selected_mesh_table_clearance_m=None, workflow_preflight_ok=True,
                        workflow_preflight_reason="taught pose and remaining route validated")
        recording.route(adjusted, "manual_taught_full_route", {
            **session.pregrasp_reference, "manual_teaching_variant_id": sample["variant_id"],
        })
        session.summary["accepted_visual_variant_id"] = sample["variant_id"]
        return adjusted, revised_plan

    def next_grasp():
        if not residual:
            jog_stages = len(session.return_stages) - len(plan.empty_recovery)
            back_to_pregrasp = session.return_stages[:jog_stages + len(plan.before_close) - 1]
            start_stage = session.reverse_stage(back_to_pregrasp[-1].joints, plan.start_joints,
                session.free, "manual_next_return_to_plan_start")
            session.return_stages = back_to_pregrasp + (start_stage,)
        blocked = session.retreat(route=session.summary)
        if blocked is not None:
            raise MotionPreflightRejected(blocked, motion_sent=session.motion_sent)

    return _teaching_window(session, approve=None if residual else approve,
                            next_grasp=next_grasp if has_next else None)


def _teaching_window(session, *, candidate=None, preview=None, confirm_motion=None, approve=None, next_grasp=None):
    import tkinter as tk
    from tkinter import messagebox

    residual = getattr(session.args, "genx_residual_collect", False)
    integrated = approve is not None or residual
    try:
        window = tk.Tk()
    except tk.TclError as exc:
        if integrated:
            raise PlanNotExecutable(f"manual grasp review window unavailable: {exc}") from exc
        return GraspAttemptResult(GraspAttemptStatus.CONFIGURATION_FAILED, detail=f"manual collection window unavailable: {exc}")
    window.withdraw()
    window.title("GraspGenX 人工示教采集")
    status = tk.StringVar(window)
    tk.Label(window, textvariable=status, wraplength=480, justify="left").pack(padx=16, pady=14)
    panel = tk.Frame(window)
    panel.pack(padx=16, pady=(0, 16), fill="x")

    action = None
    accepting = False

    def choose(*request):
        nonlocal action, accepting
        if accepting and (session.trial is None or request[0] in ("reopen", "finish")):
            accepting = False
            action = request
            window.quit()

    buttons = {}

    def button(label, row, column, *request):
        widget = tk.Button(panel, text=label, command=lambda: choose(*request))
        widget.grid(row=row, column=column, sticky="ew", padx=3, pady=3)
        buttons[widget] = request[0]

    for index, (axis, (label, step, unit)) in enumerate(JOG_AXES.items()):
        step_label = f"{step} mm" if unit == "mm" else f"{step}°"
        for column, direction in enumerate((-1, 1)):
            button(f"{label} {'+' if direction > 0 else '−'}{step_label}", index, column, "jog", axis, direction)
    controls_row = 7
    if session.object_axis_base is not None:
        button(f"沿物体向后 {OBJECT_LENGTH_JOG_MM} mm", 7, 0, "jog", "object_length", -1)
        button(f"沿物体向前 {OBJECT_LENGTH_JOG_MM} mm", 7, 1, "jog", "object_length", 1)
        controls_row += 1
    button("保存姿态（S）", controls_row, 0, "save")
    if approve is not None or residual:
        button("高空翻转180°重进", controls_row + 3, 0, "flip180")
    if not integrated or next_grasp is not None:
        button("下一条", controls_row + 1, 1, "next")
    if approve is not None:
        button("原地试夹（Y）", controls_row, 1, "close")
        button("张开夹爪", controls_row + 1, 0, "reopen")
        button("确认闭爪并继续", controls_row + 2, 0, "continue")
        window.bind("<KeyPress-y>", lambda _: choose("close"))
    button("结束", controls_row + 2, 1, "finish")
    window.bind("<KeyPress-s>", lambda _: choose("save"))
    window.protocol("WM_DELETE_WINDOW", lambda: choose("finish"))

    finish = "operator_finished"
    try:
        if not integrated:
            if not preview(candidate):
                return GraspAttemptResult(GraspAttemptStatus.PLANNING_FAILED, detail="manual collection final preview unavailable")
            if not confirm_motion("GRASP MANUAL: move to unchanged GenX grasp with jaws open"):
                return GraspAttemptResult(GraspAttemptStatus.DECLINED, detail="manual collection declined")
            session.arrive(candidate)
        window.deiconify()
        message = "已到达正式抓取位，夹爪张开" if integrated else "已到达原始抓姿，夹爪张开"
        if residual and session.object_axis_base is None:
            message += "。物体长轴不明显，可用普通平移按钮。"
        while True:
            samples = f"已保存姿态 {session.summary['visual_samples']}"
            if approve is not None:
                samples += f" · 试夹 {session.summary['closure_trials']}"
            status.set(f"候选 {session.row['generator_index']} · GenX {session.row['generator_score']:.3f}\n"
                f"{samples}\n{message}")
            for widget, name in buttons.items():
                enabled = name == "finish" or (name == "reopen") == (session.trial is not None)
                widget.configure(state="normal" if enabled else "disabled")
            action = None
            window.update()  # Discard clicks and key repeats generated during the last action.
            accepting = True
            window.mainloop()
            accepting = False
            if action is None or action[0] == "finish":
                break
            for widget in buttons:
                widget.configure(state="disabled")
            status.set("正在处理，请等当前操作结束")
            window.update_idletasks()
            name, *values = action
            if name == "jog":
                message = session.jog(*values)
            elif name == "flip180":
                session.pending_high_pose_recovery = None
                message = session.flip_180_via_retreat()
                if integrated and session.pending_high_pose_recovery is not None:
                    flipped_tcp, flip_reason = session.pending_high_pose_recovery
                    session.summary["finish_reason"] = "high_pose_virtual_preoffset"
                    return ("high_pose_virtual_preoffset", flipped_tcp, flip_reason)
            elif name == "save":
                session.save_visual()
                message = "已保存实测姿态和人工目测标签"
            elif name == "close":
                message = session.close_trial()
            elif name == "reopen":
                session.reopen()
                unchanged = messagebox.askyesno("核对场景", "目标和周围物体的位置都没有变化吗？", parent=window)
                session.confirm_scene(unchanged)
                if not unchanged:
                    finish = "scene_changed_recapture_required"
                    break
                message = "已重新张开夹爪"
            elif integrated and name in ("continue", "next"):
                unchanged = messagebox.askyesno(
                    "核对场景", "目标和周围物体的位置都没有变化吗？", parent=window)
                if not unchanged:
                    session.summary["scene_state"] = "recapture_required"
                    finish = "scene_changed_recapture_required"
                    break
                if name == "next":
                    next_grasp()
                    session.summary["finish_reason"] = "next_candidate_requested"
                    return "next"
                try:
                    approved = approve()
                except (PlanNotExecutable, UnsafeMotionTarget) as exc:
                    message = f"闭爪前检查未通过。{exc}"
                    continue
                session.summary["finish_reason"] = "close_confirmed"
                return approved
            elif name == "next":
                blocked = session.retreat()
                if blocked is not None:
                    message = blocked
                    continue
                candidate = session.next_plan()
                if candidate is None:
                    finish = "no_more_reachable_candidates"
                    break
                window.withdraw()
                if not preview(candidate):
                    return GraspAttemptResult(GraspAttemptStatus.PLANNING_FAILED, session.motion_sent,
                        "next manual candidate preview unavailable")
                if not confirm_motion("GRASP MANUAL: move to the next unchanged GenX grasp"):
                    finish = "next_candidate_declined"
                    break
                session.arrive(candidate)
                window.deiconify()
                message = "已到达下一条原始抓姿"
    except MotionPreflightRejected as exc:
        if integrated:
            raise
        return GraspAttemptResult(GraspAttemptStatus.EXECUTION_FAILED, session.motion_sent, str(exc))
    finally:
        window.destroy()
    session.summary["finish_reason"] = finish
    if integrated:
        return None
    return GraspAttemptResult(GraspAttemptStatus.MANUAL_COLLECTED, session.motion_sent, finish)


def prompt_physical_grasp_result(args, *, default_result=None):
    """Mandatory post-grasp physical outcome prompt for Adapter training datasets."""
    if not bool(getattr(args, "genx_adapter_collect", False)):
        return None
    try:
        return _read_physical_grasp_result(default_result=default_result)
    except KeyboardInterrupt:
        # A cancelled result prompt is intentional. After hardware cleanup,
        # persist unknown rather than asking the same question again.
        args._genx_physical_prompt_interrupted = True
        raise


def _read_physical_grasp_result(*, default_result=None):
    hint = f" [默认={default_result}]" if default_result else ""
    while True:
        source = "operator_post_grasp"
        try:
            raw = input(
                f"[genx-collect] 请确认本次真机物理抓取结果 (s=成功抓稳 / f=失败[抓空/滑脱/碰移] / u=未知){hint}: "
            ).strip().lower()
        except EOFError:
            raw = default_result or "u"
            source = "physical_result_input_eof"
        if not raw and default_result:
            raw = default_result
        mapping = {
            "s": "success", "success": "success", "y": "success", "yes": "success", "1": "success",
            "f": "failure", "fail": "failure", "failure": "failure", "n": "failure", "no": "failure", "0": "failure",
            "u": "unknown", "unknown": "unknown",
        }
        if raw in mapping:
            result = mapping[raw]
            reason = None
            if result == "failure":
                try:
                    reason = input(
                        "[genx-collect] 失败原因 (回车跳过，如 missed / slipped / collided / shifted): "
                    ).strip() or "operator_marked_failure"
                except EOFError:
                    reason = "operator_marked_failure"
            print(f"[genx-collect] recorded physical_grasp_success={result} reason={reason}")
            return dict(result=result, source=source, reason=reason)
        print("[genx-collect] 请输入 s / f / u")


def complete_pending_physical_results(args):
    """Fill missing closure outcomes only AFTER the arm context has exited.

    A returned execution failure and an exception both bypass the usual
    post-lift prompt. Keep their independent physical labels attached to the
    actual closed variants, even if selection/current-scene state has changed.
    Never query or command the disconnected arm here.
    """
    if (not bool(getattr(args, "genx_adapter_collect", False))
            or bool(getattr(args, "graspgenx_table_only", False))):
        return
    collection = getattr(args, "_genx_training_run", None)
    if collection is None:
        return
    cancelled = bool(getattr(args, "_genx_physical_prompt_interrupted", False))
    for scene in collection.scenes:
        for entry in scene.refined:
            # Approach motion alone is not a physical grasp attempt. An
            # explicit unknown observation also counts as already answered.
            if (not entry.get("executed")
                    or entry.get("physical_grasp_success") is not None
                    or entry.get("physical_observation")):
                continue
            print(
                f"[genx-collect][补确认] 退出清理已完成；"
                f"场景={scene.id} variant={entry['variant_id']} "
                "已执行闭爪，物理结果尚未记录，执行异常不会自动判为抓取失败。"
            )
            if not cancelled:
                try:
                    physical = prompt_physical_grasp_result(args)
                except KeyboardInterrupt:
                    cancelled = True
            if cancelled:
                physical = dict(result="unknown", source="post_shutdown_prompt_interrupted",
                                reason="operator_cancelled_result_prompt")
                print("[genx-collect][补确认] 已取消确认，保存为未知；保留原始执行结果。")
            elif physical is None:
                physical = dict(result="unknown", source="post_shutdown_prompt_unavailable")
            else:
                physical = dict(physical)
                if physical.get("source") == "operator_post_grasp":
                    physical["source"] = "operator_post_shutdown"
            scene.execution("physical_result", physical, variant_id=entry["variant_id"])


def virtual_preoffset_window(
    arm,
    args,
    candidate_rows,
    target_cloud,
    motion_scene_cloud,
    T_base_camera,
    current_tcp_pose,
    plan_label,
    hooks,
    *,
    place_xyz=None,
    motion_environment_cloud=None,
    motion_environment_map=None,
    initial_reason=None,
    out_dir=None,
    initial_tcp_override=None,
):
    """Pre-motion virtual jogger with live 3D Open3D sync and per-stage table/IK/route feedback."""
    import json
    import shutil
    import subprocess
    import sys
    import tempfile
    import tkinter as tk
    from pathlib import Path
    from .grasp_workflow import _with_post_grasp_joint_hold
    from .graspgenx_integration import canonical_to_tcp, open_gripper_mesh
    from .preoffset_feedback import capture_collision_highlights
    from . import runtime as _rt

    rows = [r for r in candidate_rows if r is not None]
    if not rows:
        return None
    try:
        window = tk.Tk()
    except tk.TclError as exc:
        print(f"[genx-collect][preoffset] Tkinter unavailable ({exc}); cannot open virtual pre-offset window")
        return None

    window.title("GraspGenX 下发前虚拟预偏移（机械臂静止 · 3D 实时同步）")
    window.geometry("700x740")
    window.resizable(False, False)
    header_frame = tk.Frame(window, height=64)
    header_frame.pack(padx=16, pady=(12, 6), fill="x")
    header_frame.pack_propagate(False)
    header_var = tk.StringVar(window)
    tk.Label(header_frame, textvariable=header_var, wraplength=660, justify="left", anchor="w").pack(
        fill="both", expand=True)
    check_frame = tk.Frame(window, height=144)
    check_frame.pack(padx=16, pady=(0, 10), fill="x")
    check_frame.grid_propagate(False)
    check_frame.columnconfigure(0, weight=1)
    check_vars = [tk.StringVar(window) for _ in range(4)]
    check_labels = []
    for number, var in enumerate(check_vars):
        check_frame.rowconfigure(number, weight=1, uniform="checks")
        lbl = tk.Label(check_frame, textvariable=var, wraplength=660, justify="left", anchor="w")
        lbl.grid(row=number, column=0, sticky="nsew", pady=1)
        check_labels.append(lbl)
    tk.Label(window, text="3D 紫色点云：当前路径检查中受阻的点云区域", fg="#a00086",
             anchor="w").pack(padx=16, pady=(0, 6), fill="x")
    panel = tk.Frame(window)
    panel.pack(padx=16, pady=(0, 14), fill="both", expand=True)
    for column in range(2):
        panel.columnconfigure(column, weight=1, uniform="controls")
    for row_number in range(11):
        panel.rowconfigure(row_number, minsize=36)

    idx = 0
    base_tcp = None
    virtual_tcp = None
    valid_plan = None
    check_states = [
        ("wait", "1. 桌面 CAD: [WAIT] 等待检查"),
        ("wait", "2. 预抓 IK: [WAIT] 等待检查"),
        ("wait", "3. 抓姿 IK: [WAIT] 等待检查"),
        ("wait", "4. 完整碰撞与路径: [WAIT] 等待检查"),
    ]
    action = None
    accepting = False
    viewer_proc = None
    viewer_tmpdir = None
    collision_highlights = np.empty((0, 3), dtype=float)
    T_tcp_to_asset = np.linalg.inv(canonical_to_tcp(args))

    def _start_live_viewer(init_tcp):
        nonlocal viewer_proc, viewer_tmpdir
        try:
            import open3d as o3d
            viewer_tmpdir = Path(tempfile.mkdtemp(prefix="genx_live_preoffset_"))
            scene_ply = None
            if motion_scene_cloud is not None:
                scene_base = _rt.transform_cloud(motion_scene_cloud, T_base_camera)
                scene_ply = str(viewer_tmpdir / "scene_base.ply")
                o3d.io.write_point_cloud(scene_ply, scene_base)
            target_ply = None
            center_xy = None
            if target_cloud is not None:
                target_base = _rt.transform_cloud(target_cloud, T_base_camera)
                pts = np.asarray(target_base.points, dtype=float)
                if pts.size:
                    center_xy = np.median(pts, axis=0)[:2].tolist()
                target_ply = str(viewer_tmpdir / "target_base.ply")
                o3d.io.write_point_cloud(target_ply, target_base)
            gripper_obj = str(viewer_tmpdir / "open_gripper.obj")
            mesh = open_gripper_mesh(args)
            o3d.io.write_triangle_mesh(gripper_obj, mesh)
            T_tcp = _make_T_from_pose(init_tcp)
            pre_tcp = np.asarray(_pregrasp_from_grasp_tcp(init_tcp, args), dtype=float).reshape(6)
            cfg_path = viewer_tmpdir / "viewer_cfg.json"
            cfg_path.write_text(json.dumps({
                "scene_ply": scene_ply,
                "target_ply": target_ply,
                "gripper_obj": gripper_obj,
                "table_z": getattr(args, "grasp_table_reference_z", getattr(args, "table_z", -0.008)),
                "center_xy": center_xy,
                "initial": {
                    "T_base_asset": (T_tcp @ T_tcp_to_asset).tolist(),
                    "T_base_tcp": T_tcp.tolist(),
                    "pre_xyz": pre_tcp[:3].tolist(),
                    "color": [0.9, 0.2, 0.2],
                    "collision_points_base": collision_highlights.tolist(),
                },
            }), encoding="utf-8")
            script = Path(__file__).resolve().parents[1] / "tools" / "live_preoffset_viewer.py"
            viewer_proc = subprocess.Popen(
                [sys.executable, str(script), str(cfg_path)],
                stdin=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        except Exception as exc:
            print(f"[genx-collect][preoffset][warn] live 3D viewer unavailable: {exc}")
            viewer_proc = None

    def _push_live_viewer(tcp_pose, color):
        nonlocal viewer_proc
        if viewer_proc is None or viewer_proc.poll() is not None or viewer_proc.stdin is None:
            _stop_live_viewer()
            _start_live_viewer(tcp_pose)
        if viewer_proc is None or viewer_proc.poll() is not None or viewer_proc.stdin is None:
            return
        try:
            T_tcp = _make_T_from_pose(tcp_pose)
            pre_tcp = np.asarray(_pregrasp_from_grasp_tcp(tcp_pose, args), dtype=float).reshape(6)
            payload = {
                "T_base_asset": (T_tcp @ T_tcp_to_asset).tolist(),
                "T_base_tcp": T_tcp.tolist(),
                "pre_xyz": pre_tcp[:3].tolist(),
                "color": color,
                "collision_points_base": collision_highlights.tolist(),
            }
            viewer_proc.stdin.write(json.dumps(payload) + "\n")
            viewer_proc.stdin.flush()
        except Exception:
            pass

    def _stop_live_viewer():
        nonlocal viewer_proc, viewer_tmpdir
        if viewer_proc is not None:
            try:
                if viewer_proc.poll() is None and viewer_proc.stdin is not None:
                    viewer_proc.stdin.write("QUIT\n")
                    viewer_proc.stdin.flush()
                viewer_proc.wait(timeout=1.5)
            except Exception:
                try:
                    viewer_proc.terminate()
                except Exception:
                    pass
            viewer_proc = None
        if viewer_tmpdir is not None:
            shutil.rmtree(viewer_tmpdir, ignore_errors=True)
            viewer_tmpdir = None

    def _fast_ik_check(tcp_pose, seed_joints, *, pregrasp_row=None):
        try:
            tcp_offset = getattr(args, "tcp_offset", [0.165, 0.0, -0.025, 0.0, 0.0, 0.0])
            flange_T = _make_T_from_pose(tcp_pose) @ np.linalg.inv(_make_T_from_pose(tcp_offset))
            flange_pose = _as_pose_list(flange_T)
            from .ik_solver import _solve_ik_solutions_for_flange_pose
            with measure(args, "pregrasp_ik" if pregrasp_row is not None else None,
                         rows=(pregrasp_row,)):
                sols = _solve_ik_solutions_for_flange_pose(
                    arm,
                    flange_pose,
                    args,
                    "virtual_preoffset_fast_ik",
                    current_joints_override=seed_joints,
                    quiet=True,
                    seed_limit=int(getattr(args, "grasp_fast_ik_seed_limit", 8)),
                    top_k=1,
                )
            if sols:
                return np.asarray(sols[0], dtype=float).reshape(7), None
            return None, "无有效关节解"
        except Exception as exc:
            return None, str(exc)

    def _preview_virtual_pose():
        """Fast (<5ms) visual + table CAD update only; full IK/path runs on explicit Verify click."""
        nonlocal valid_plan, check_states, collision_highlights
        valid_plan = None
        collision_highlights = np.empty((0, 3), dtype=float)
        pre_tcp = np.asarray(_pregrasp_from_grasp_tcp(virtual_tcp, args), dtype=float).reshape(6)
        table_ok = False
        try:
            clr = float(selected_mesh_table_clearance(pre_tcp, virtual_tcp, args))
            table_ok = True
            table_item = ("ok", f"1. 桌面 CAD: [OK] 通过 (余量 {clr * 1000:+.1f} mm)")
        except Exception as exc:
            table_item = ("fail", f"1. 桌面 CAD: [FAIL] 未通过 ({exc})")
        status4 = "4. 完整碰撞与路径: [WAIT] 待验证"
        check_states = [
            table_item,
            ("wait", "2. 预抓 IK: [WAIT] 调好后点下方【验证当前姿态】"),
            ("wait", "3. 抓姿 IK: [WAIT] 待验证"),
            ("wait", status4),
        ]
        _push_live_viewer(virtual_tcp, [0.95, 0.65, 0.10] if table_ok else [0.92, 0.22, 0.22])

    def _init_candidate(row_index):
        nonlocal base_tcp, virtual_tcp, valid_plan
        row = rows[row_index]
        if row_index == 0 and initial_tcp_override is not None:
            base_tcp = np.asarray(initial_tcp_override, dtype=float).reshape(6).copy()
        else:
            _, grasp_tcp, _ = grasp_to_tcp_poses(
                row["grasp"], T_base_camera, args, current_tcp_pose,
                width_sign=float(row.get("tcp_width_sign", 1.0)),
                width_shift=0.0,
            )
            base_tcp = np.asarray(grasp_tcp, dtype=float).reshape(6).copy()
        virtual_tcp = base_tcp.copy()
        valid_plan = None
        if viewer_proc is None:
            _start_live_viewer(virtual_tcp)
        _preview_virtual_pose()

    def _evaluate_virtual_pose():
        nonlocal valid_plan, check_states, collision_highlights
        row = rows[idx]
        valid_plan = None
        collision_highlights = np.empty((0, 3), dtype=float)
        for widget in buttons:
            widget.configure(state="disabled")
        check_vars[3].set("4. 完整碰撞与路径: [WAIT] 正在验证…")
        check_labels[3].configure(fg="#666666")
        window.update_idletasks()
        pre_tcp = np.asarray(_pregrasp_from_grasp_tcp(virtual_tcp, args), dtype=float).reshape(6)
        q_obs = np.asarray(arm.get_joint_angles(), dtype=float).reshape(7)

        # 1. Fast table CAD clearance check
        table_ok = False
        try:
            clr = float(selected_mesh_table_clearance(pre_tcp, virtual_tcp, args))
            table_ok = True
            table_item = ("ok", f"1. 桌面 CAD: [OK] 通过 (余量 {clr * 1000:+.1f} mm)")
        except Exception as exc:
            table_item = ("fail", f"1. 桌面 CAD: [FAIL] 未通过 ({exc})")

        # 2. Fast pregrasp IK check
        q_pre, pre_err = _fast_ik_check(pre_tcp, q_obs, pregrasp_row=row)
        pre_ik_ok = q_pre is not None
        pre_item = (
            ("ok", "2. 预抓 IK: [OK] 可解")
            if pre_ik_ok
            else ("fail", f"2. 预抓 IK: [FAIL] 无解 ({pre_err})")
        )

        # 3. Fast grasp IK check
        q_grasp, grasp_err = _fast_ik_check(virtual_tcp, q_pre if pre_ik_ok else q_obs)
        grasp_ik_ok = q_grasp is not None
        if grasp_ik_ok:
            dq = np.rad2deg(q_grasp - q_obs)
            grasp_item = (
                "ok",
                f"3. 抓姿 IK: [OK] 可解 "
                f"(dJ7={dq[6]:+.1f} deg, max_wrist={max(abs(dq[4]), abs(dq[5]), abs(dq[6])):.1f} deg)",
            )
        else:
            grasp_item = ("fail", f"3. 抓姿 IK: [FAIL] 无解 ({grasp_err})")

        if not (table_ok and pre_ik_ok and grasp_ik_ok):
            check_states = [
                table_item,
                pre_item,
                grasp_item,
                ("wait", "4. 完整碰撞与路径: [WAIT] 请先调到前 3 项全绿"),
            ]
            _push_live_viewer(virtual_tcp, [0.92, 0.22, 0.22])
            return

        # Push orange immediately while full route runs
        _push_live_viewer(virtual_tcp, [0.95, 0.65, 0.10])
        lift_tcp = virtual_tcp.copy()
        lift_rise = (
            float(getattr(args, "grasp_validation_lift_height", 0.07))
            if bool(getattr(args, "grasp_validation_mode", False))
            else float(getattr(args, "lift_height", 0.07))
        )
        lift_tcp[2] += lift_rise
        def _show_blocking_points(points):
            nonlocal collision_highlights
            collision_highlights = points
            _push_live_viewer(virtual_tcp, [0.95, 0.65, 0.10])

        try:
            with capture_collision_highlights(args, _show_blocking_points) as feedback:
                with planning_candidate(args, row, preflight=True):
                    plan = hooks.plan_up_and_over_grasp_sequence(
                        arm, pre_tcp, virtual_tcp, lift_tcp, place_xyz,
                        target_cloud, motion_scene_cloud, T_base_camera, args,
                        f"{plan_label}_preoffset_c{row['generator_index']}",
                        motion_environment_cloud=motion_environment_cloud,
                        motion_environment_map=motion_environment_map,
                        validation_only=bool(getattr(args, "grasp_validation_mode", False)),
                    )
                if getattr(args, "post_grasp_hold_joints_deg", None) is not None:
                    plan = _with_post_grasp_joint_hold(
                        plan, args, f"{plan_label}_preoffset_c{row['generator_index']}")
        except (PlanNotExecutable, UnsafeMotionTarget, RuntimeError, TimeoutError) as exc:
            valid_plan = None
            collision_highlights = feedback.points
            print(f"[genx-collect][preoffset] full route rejected: {exc}")
            check_states = [
                table_item,
                pre_item,
                grasp_item,
                ("fail", "4. 完整碰撞与路径: [FAIL] 未通过"),
            ]
            _push_live_viewer(virtual_tcp, [0.95, 0.55, 0.10])
        else:
            valid_plan = plan
            collision_highlights = np.empty((0, 3), dtype=float)
            dq_deg = np.rad2deg(
                np.asarray(plan.before_close[-1].joints, dtype=float)
                - np.asarray(plan.start_joints, dtype=float)
            )
            check_states = [
                table_item,
                pre_item,
                grasp_item,
                ("ok", f"4. 完整碰撞与路径: [OK] 全部通过，可点下方真机执行！(dJ7={dq_deg[6]:+.1f} deg)"),
            ]
            _push_live_viewer(virtual_tcp, [0.12, 0.82, 0.32])

    def _choose(*req):
        nonlocal action, accepting
        if accepting:
            accepting = False
            action = req
            window.quit()

    buttons = {}

    def _btn(text, r, c, *req):
        w = tk.Button(panel, text=text, command=lambda: _choose(*req))
        w.grid(row=r, column=c, sticky="ew", padx=3, pady=3)
        buttons[w] = req[0]

    for i, (axis, (label, step, unit)) in enumerate(JOG_AXES.items()):
        step_label = f"{step} mm" if unit == "mm" else f"{step}°"
        for col, direction in enumerate((-1, 1)):
            _btn(f"虚拟 {label} {'+' if direction > 0 else '−'}{step_label}", i, col, "vjog", axis, direction)
    _btn("虚拟绕approach翻180°", 7, 0, "vflip180")
    _btn("重置虚拟偏移", 7, 1, "reset")
    _btn("验证当前姿态（IK + 完整路径）", 8, 0, "verify")
    _btn("真机执行该姿态（4项全绿可用）", 8, 1, "enter")
    _btn("上一条候选（循环）", 9, 0, "prev")
    _btn("下一条候选（循环）", 9, 1, "next")
    _btn("重开 3D 预览", 10, 0, "reopen_3d")
    _btn("放弃本场", 10, 1, "cancel")
    window.protocol("WM_DELETE_WINDOW", lambda: _choose("cancel"))

    def _build_virtual_grasp_and_pre():
        row = rows[idx]
        pre_tcp = np.asarray(_pregrasp_from_grasp_tcp(virtual_tcp, args), dtype=float).reshape(6)
        taught_T = _make_T_from_pose(virtual_tcp)
        camera_tcp = np.linalg.inv(T_base_camera) @ taught_T
        grasp = deepcopy(row["grasp"])
        grasp.nero_tcp_pose_camera = camera_tcp
        grasp.nero_execution_advance_m = 0.0
        grasp.translation = camera_tcp[:3, 3]
        grasp.rotation_matrix = _rotation_from_axis_constraints(
            args.graspnet_approach_axis,
            camera_tcp[:3, :3] @ _axis_vector(args.tool_approach_axis),
            args.graspnet_width_axis,
            camera_tcp[:3, :3] @ _axis_vector(args.tcp_gripper_width_axis),
        )
        return row, grasp, pre_tcp, camera_tcp

    color_map = {"ok": "#0b7a2a", "fail": "#b02a2a", "wait": "#666666"}
    result_pair = None
    try:
        _init_candidate(idx)
        while True:
            row = rows[idx]
            dpos_mm = (virtual_tcp[:3] - base_tcp[:3]) * 1000.0
            header_var.set(
                f"候选 #{row['generator_index']} ({idx + 1}/{len(rows)}) | GenX {float(row['generator_score']):.3f} "
                f"| 当前偏移(mm): dx={dpos_mm[0]:+.1f}, dy={dpos_mm[1]:+.1f}, dz={dpos_mm[2]:+.1f}"
            )
            for (state, text), var, lbl in zip(check_states, check_vars, check_labels):
                var.set(text)
                lbl.configure(fg=color_map.get(state, "#333333"))
            for w, name in buttons.items():
                enabled = True if name != "enter" else (valid_plan is not None)
                w.configure(state="normal" if enabled else "disabled")
            action = None
            window.update()
            accepting = True
            window.mainloop()
            accepting = False
            if action is None or action[0] == "cancel":
                break
            name, *vals = action
            if name == "vjog":
                virtual_tcp = np.asarray(jog_pose(virtual_tcp, vals[0], vals[1], args), dtype=float).reshape(6)
                _preview_virtual_pose()
            elif name == "vflip180":
                virtual_tcp = np.asarray(flip_pose_180_around_approach(virtual_tcp, args), dtype=float).reshape(6)
                _preview_virtual_pose()
            elif name == "reset":
                virtual_tcp = base_tcp.copy()
                _preview_virtual_pose()
            elif name == "reopen_3d":
                _stop_live_viewer()
                _start_live_viewer(virtual_tcp)
                _push_live_viewer(
                    virtual_tcp,
                    [0.12, 0.82, 0.32] if valid_plan is not None else [0.95, 0.65, 0.10],
                )
            elif name == "verify":
                _evaluate_virtual_pose()
            elif name == "prev":
                idx = (idx - 1) % len(rows)
                _init_candidate(idx)
            elif name == "next":
                idx = (idx + 1) % len(rows)
                _init_candidate(idx)
            elif name == "enter" and valid_plan is not None:
                row, grasp, pre_tcp, camera_tcp = _build_virtual_grasp_and_pre()
                lift_tcp = virtual_tcp.copy()
                lift_tcp[2] += (
                    float(getattr(args, "grasp_validation_lift_height", 0.07))
                    if bool(getattr(args, "grasp_validation_mode", False))
                    else float(getattr(args, "lift_height", 0.07))
                )
                adjusted = dict(
                    row,
                    grasp=grasp,
                    translation=camera_tcp[:3, 3].copy(),
                    _workflow_pre_tcp=pre_tcp,
                    _workflow_grasp_tcp=virtual_tcp.copy(),
                    _workflow_lift_tcp=lift_tcp,
                    _workflow_motion_plan=valid_plan,
                    _virtual_preoffset_applied=True,
                    workflow_preflight_ok=True,
                    workflow_preflight_reason="virtual pre-offset passed full collision/table/IK preflight",
                )
                result_pair = (adjusted, valid_plan)
                break
    finally:
        _stop_live_viewer()
        window.destroy()
    return result_pair
