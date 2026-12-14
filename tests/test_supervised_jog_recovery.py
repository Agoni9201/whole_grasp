"""Retrospective manual-jog validation must preserve its recorded policy."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from real_nero_grasp import grasp_planner
from real_nero_grasp.active_motion import _subdivide_active_direct_stage
from real_nero_grasp.execution import _collision_context_for_planned_stage
from real_nero_grasp.motion_planning import _motion_context
from real_nero_grasp.types import GraspMotionPlan, MotionSafetyScene, PlannedJointStage, UnsafeMotionTarget, PlanNotExecutable


@pytest.mark.parametrize('supervised', [False, True])
def test_close_approval_does_not_restore_strict_finger_margin_on_supervised_history(supervised):
    current = np.full(7, .01)
    pose = np.array([0., 0., .25, 0., 0., 0.])
    lift = pose + [0., 0., .08, 0., 0., 0.]
    reverse = PlannedJointStage('manual_undo_jog', pose, pose, np.zeros(7), 'target_approach',
                                supervised_finger_environment=supervised)
    scene = MotionSafetyScene(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((10, 3)))
    original = GraspMotionPlan(current, (), (), (), (reverse,), scene)
    checked = []
    stages_seen = []

    def beam(_arm, specs, start, *_a, **_kw):
        np.testing.assert_array_equal(start, current)
        stages_seen.extend(specs)
        assert [spec['context'].phase for spec in specs] == ['target_approach', 'pickup_lift']
        assert not any(spec['context'].supervised_finger_environment for spec in specs)
        stages = [PlannedJointStage(spec['label'], spec['tcp_pose'], spec['tcp_pose'], q,
                                    spec['context'].phase)
                  for spec,q in zip(specs, (current, current+.1))]
        return [(stages, 0.)]

    def validate(start, goal, context, _args, label):
        checked.append((context, label))
        if label == 'manual_undo_jog' and not context.supervised_finger_environment:
            raise UnsafeMotionTarget('manual_undo_jog finger clearance 0.6mm < required 1.0mm')

    arm = SimpleNamespace(get_joint_angles=lambda: current, get_tcp_pose=lambda: pose)
    args = SimpleNamespace(motion_mode='ik_joint', skip_initial_move=False)

    def plan():
        return grasp_planner.plan_up_and_over_grasp_sequence(
            arm, pose, pose, lift, None, None, None, np.eye(4), args, 'taught',
            settled_grasp_plan=original,
            prepare_motion_safety_scene_hook=mock.Mock(side_effect=AssertionError('must reuse scene')),
            assert_pickup_payload_table_start_hook=lambda *_: None,
            motion_context_hook=_motion_context,
            target_points_in_tcp_hook=lambda points,*_: points,
            build_initial_support_release_hook=lambda *_: None,
            plan_tcp_stage_sequence_beam_hook=beam, validate_motion_joint_path_hook=validate)

    if supervised:
        approved = plan()
        assert approved.empty_recovery == (reverse,)
        assert all(not stage.supervised_finger_environment for stage in approved.after_close)
        context = _collision_context_for_planned_stage(approved, reverse)
        assert context.supervised_finger_environment
        assert not _collision_context_for_planned_stage(approved, approved.after_close[0]).supervised_finger_environment
    else:
        with pytest.raises(PlanNotExecutable, match='0.6mm'):
            plan()
    assert checked and checked[-1][1] == 'manual_undo_jog'
    assert checked[-1][0].supervised_finger_environment == supervised


def test_reverse_policy_survives_microstep_subdivision():
    stage = PlannedJointStage('manual_undo_jog', np.zeros(6), np.zeros(6), np.full(7,.1),
                               'target_approach', supervised_finger_environment=True)
    args = SimpleNamespace(min_flange_z=None)
    pieces = _subdivide_active_direct_stage(
        np.zeros(7), stage, args, waypoint_count=3,
        urdf_chain_geometry_hook=lambda *_: (None, np.eye(4)),
        tcp_pose_for_flange_pose_hook=lambda pose,*_: pose)
    assert len(pieces) == 3
    assert all(piece.supervised_finger_environment for piece in pieces)
    assert not replace(stage, supervised_finger_environment=False).supervised_finger_environment
