"""A supervised jog stays reviewable when pre-execution checks reject it."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from real_nero_grasp import grasp_workflow, manual_genx_collection as manual
from real_nero_grasp.types import (
    ControlledMotionStopTriggered, GraspMotionPlan, MotionPreflightRejected,
    PlannedJointStage, UnsafeMotionTarget,
)


def session():
    q = np.zeros(7)
    target = q.copy()
    target[5] = np.deg2rad(3.69)
    stage = PlannedJointStage(label="manual_jog", tcp_pose=np.zeros(6),
                              flange_pose=np.zeros(6), joints=target, phase="target_approach")
    state = object.__new__(manual.ManualCollection)
    state.arm = SimpleNamespace(get_tcp_pose=lambda: np.zeros(6))
    state.args = SimpleNamespace()
    state.scene = object()
    state.approach = object()
    state.object_axis_base = None
    state.require_open = mock.Mock()
    state.joints = lambda: q.copy()
    state.plan_stage = mock.Mock(return_value=stage)
    state.reverse_stage = mock.Mock(return_value=replace(stage, joints=q))
    state.runtime = SimpleNamespace(execute_prevalidated_stages=mock.Mock(),
                                    wait_until_grasp_close_pose_ready=mock.Mock())
    state.motion_sent = False
    state.jogged = False
    state.return_stages = ()
    return state, stage


def test_failed_async_check_does_not_move_or_end_manual_review_and_next_jog_works():
    state, stage = session()
    with mock.patch.object(grasp_workflow, "_before_close_execution_stages",
                           side_effect=[UnsafeMotionTarget("no verified async path"), (stage,)]):
        status = state.jog("height", 1)
        assert "未执行" in status
        state.runtime.execute_prevalidated_stages.assert_not_called()
        assert not state.motion_sent and not state.jogged
        assert state.return_stages == ()
        assert not hasattr(state.args, "_manual_supervised_jog")
        state.runtime.execute_prevalidated_stages.return_value = (np.zeros(6), stage.joints)
        assert state.jog("height", -1) == "已点动"
    state.runtime.execute_prevalidated_stages.assert_called_once()
    assert state.motion_sent and state.jogged and len(state.return_stages) == 1
    assert state.return_stages[0].supervised_finger_environment


@pytest.mark.parametrize("error", [MotionPreflightRejected("later segment", motion_sent=True),
                                  ControlledMotionStopTriggered("runtime protection")])
def test_jog_does_not_swallow_stops_after_motion_has_started(error):
    state, _ = session()
    state.execute = mock.Mock(side_effect=error)
    with pytest.raises(type(error)):
        state.jog("height", 1)
    assert not hasattr(state.args, "_manual_supervised_jog")


def test_operator_authority_is_scoped_to_one_jog_and_shared_by_planning_and_execution():
    state, stage = session()
    seen = []
    def planned(*_a, **_kw):
        seen.append(state.args._manual_supervised_jog)
        return stage
    state.plan_stage.side_effect = planned
    state.reverse_stage.side_effect = planned
    def executed(*_a, **_kw):
        seen.append(state.args._manual_supervised_jog)
        return np.zeros(6), stage.joints
    state.runtime.execute_prevalidated_stages.side_effect = executed
    with mock.patch.object(grasp_workflow, "_before_close_execution_stages", return_value=(stage,)):
        assert state.jog("height", 1) == "已点动"
    assert seen == [True, True, True]
    assert not hasattr(state.args, "_manual_supervised_jog")


@pytest.mark.parametrize("delta", [.3, 1.84, 3.69])
def test_async_failure_never_falls_back_to_unverified_pieces_even_for_small_jogs(delta):
    state, stage = session()
    q1 = np.zeros(7)
    q1[5] = np.deg2rad(delta)
    stage = replace(stage, joints=q1)
    plan = GraspMotionPlan(np.zeros(7), (stage,), (), (), (), state.scene)
    with mock.patch("real_nero_grasp.execution._collision_context_for_planned_stage", return_value=object()), \
         mock.patch("real_nero_grasp.collision.validate_motion_joint_path",
                    side_effect=UnsafeMotionTarget("padded finger clearance -0.5mm")) as check, \
         mock.patch("real_nero_grasp.active_motion._subdivide_active_direct_stage",
                    return_value=(replace(stage, joints=q1 / 2), stage)):
        with pytest.raises(UnsafeMotionTarget, match="no verified asynchronous approach path"):
            grasp_workflow._subdivide_target_approach_for_nero_async(plan, stage, np.zeros(7), state.args)
    assert check.call_count >= 2
    assert all(call.kwargs["path_model"] == "nero_async" for call in check.call_args_list)


def test_verified_subdivision_can_still_execute():
    state, stage = session()
    plan = GraspMotionPlan(np.zeros(7), (stage,), (), (), (), state.scene)
    pieces = (replace(stage, joints=stage.joints / 2), stage)
    with mock.patch("real_nero_grasp.execution._collision_context_for_planned_stage", return_value=object()), \
         mock.patch("real_nero_grasp.collision.validate_motion_joint_path",
                    side_effect=[UnsafeMotionTarget("full edge failed"), {}, {}]), \
         mock.patch("real_nero_grasp.active_motion._subdivide_active_direct_stage", return_value=pieces):
        assert grasp_workflow._subdivide_target_approach_for_nero_async(plan, stage, np.zeros(7), state.args) == pieces
