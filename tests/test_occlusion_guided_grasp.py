from contextlib import nullcontext
from dataclasses import fields
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from real_nero_grasp.clear_policy import clear_candidate_is_actionable, occlusion_band
from real_nero_grasp.types import ActiveCenterObservation, ActiveViewResult, GraspAttemptResult, GraspAttemptStatus
from real_nero_grasp.workflow import WorkflowHooks, record_workflow_motion, run_single_grasp, with_workflow_motion


@pytest.mark.parametrize("valid, ratio, expected", [
    (True, 0.249, "light"), (True, 0.25, "moderate"),
    (True, 0.699, "moderate"), (True, 0.70, "severe"),
    (False, 0.80, "unknown"), (True, float("nan"), "unknown"),
])
def test_occlusion_bands(valid, ratio, expected):
    args = SimpleNamespace(clear_amodal_occlusion_threshold=0.25, clear_largest_fallback_occlusion=0.70)
    assert occlusion_band({"valid": valid, "occlusion_ratio": ratio}, args) == expected


def test_known_target_requires_depth_and_blocker_evidence_for_clearing():
    args = SimpleNamespace(occlusion_guided_grasp=True, clear_score_threshold=0.35)
    row = {"geometry_score": 0.7, "is_front": True}
    assert not clear_candidate_is_actionable(row, args)
    row["corridor_count"] = 10
    row["overlap_pixels"] = 30
    assert clear_candidate_is_actionable(row, args)
    row["is_front"] = False
    assert not clear_candidate_is_actionable(row, args)


@pytest.mark.parametrize("band, first_status, allow_clear, expected", [
    ("light", GraspAttemptStatus.SUCCESS, False, ["initial", "single"]),
    ("light", GraspAttemptStatus.DECLINED, False, ["initial", "single"]),
    ("light", GraspAttemptStatus.PLANNING_FAILED, False, ["initial", "single", "side", "fused"]),
    ("moderate", GraspAttemptStatus.SUCCESS, False, ["initial", "side", "fused"]),
    ("moderate", GraspAttemptStatus.PLANNING_FAILED, True,
     ["initial", "side", "fused", "recapture", "clear", "initial", "single"]),
    ("severe", GraspAttemptStatus.SUCCESS, True, ["clear", "initial", "single"]),
])
def test_workflow_order(tmp_path, band, first_status, allow_clear, expected):
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    mask = np.ones((4, 4), dtype=bool)
    inst = {"label": "banana", "mask": mask}
    captured = (image, object(), object(), str(tmp_path), inst, object())
    updated = tuple(list(captured))
    center = ActiveCenterObservation(inst, mask)
    events = []
    plans = iter([first_status, GraspAttemptStatus.SUCCESS])

    def assess(_arm, args, capture, *, after_observation=False, **_kwargs):
        if allow_clear and args._occlusion_clears_done == 0 and (after_observation or band == "severe"):
            events.append("clear")
            args._occlusion_clears_done += 1
            return updated
        events.append("initial")
        args._occlusion_band = "light" if args._occlusion_clears_done else band
        return capture

    def observe(*_args, center_grasp=None):
        if center_grasp is not None:
            centered = ActiveViewResult(object(), object(), np.eye(4), reason="center_view_only", center_observation=center)
            if not center_grasp(centered):
                return centered
        events.append("side")
        return ActiveViewResult(object(), object(), np.eye(4), True, 2, "fused", center_observation=center)

    def plan(*_args, plan_label, **_kwargs):
        events.append("single" if plan_label.endswith("_single") else "fused")
        status = next(plans)
        return GraspAttemptResult(status, status is GraspAttemptStatus.SUCCESS)

    def recapture(_args, reference_mask, reference_inst):
        assert reference_mask is mask and reference_inst is inst
        events.append("recapture")
        return captured

    dependencies = {field.name: mock.Mock() for field in fields(WorkflowHooks)}
    dependencies.update(
        arm_factory=lambda *args, **kwargs: nullcontext(mock.Mock(get_joint_angles=lambda: np.zeros(7))),
        capture_target_cloud_with_retries=lambda args: captured,
        T_base_camera_from_flange=lambda *args: np.eye(4),
        maybe_clear_obstacles_before_active=assess,
        run_optional_active_view=observe,
        plan_and_maybe_execute_grasp=plan,
        record_workflow_motion=record_workflow_motion,
        with_workflow_motion=with_workflow_motion,
        recapture_original_target_after_clear=recapture,
        after_grasp_lifted=None,
    )
    args = SimpleNamespace(
        occlusion_guided_grasp=True, clear_max_rounds=1,
        nero_interface="can0", nero_channel="can0", nero_bitrate=1_000_000,
        nero_firmware="V111", nero_enable_timeout=1.0, nero_speed_percent=5,
        disable_gripper=False, gripper_hardware_max_width=0.10, gripper_hardware_max_force=0.5,
        tcp_offset=np.zeros(6), ik_test_current=False, gripper_test=None, _last_target_mask=mask,
    )
    result = run_single_grasp(args, hooks=WorkflowHooks(**dependencies))
    assert result.status is (GraspAttemptStatus.DECLINED if first_status is GraspAttemptStatus.DECLINED else GraspAttemptStatus.SUCCESS)
    assert events == expected
