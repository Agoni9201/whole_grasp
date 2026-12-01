"""Equivalent vertical Euler branches must pass; real plan mismatches must not."""
from types import SimpleNamespace as NS
from unittest import mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tools.real_nero_point_test import pose_error
from real_nero_grasp.arm_execution import move_flange_pose_ik_joint
from real_nero_grasp.types import PlanNotExecutable

# Saved FK and target from run 2026-11-12_11-02-50_102795_p191368.
GOAL=np.r_[[-.3855097413186006,.015428002102914427,.281900415639196],
           np.deg2rad([0,90,-37.4739284603085])]
FK_RPY=np.deg2rad([-179.99970829500165,89.99959823755432,142.5257937346959])


def test_saved_euler_branch_has_sub_millidegree_physical_error():
    fk=np.r_[GOAL[:3],FK_RPY]
    position,angle=pose_error(fk,GOAL)
    assert position==0
    assert .0006 < np.rad2deg(angle) < .0008
    raw=(FK_RPY-GOAL[3:]+np.pi)%(2*np.pi)-np.pi
    assert np.rad2deg(np.linalg.norm(raw))>254


def stage(fk_pose,send):
    rotation=Rotation.from_euler('xyz',fk_pose[3:]).as_quat()
    solver=mock.Mock()
    solver.solve_fk.return_value=np.r_[fk_pose[:3],rotation[3],rotation[:3]]
    arm=mock.Mock()
    arm.get_joint_angles.return_value=np.zeros(7)
    return move_flange_pose_ik_joint(arm,GOAL,NS(min_flange_z=None),'saved_stage',
        planned_joint_target=np.zeros(7),get_ik_solver_hook=lambda _:solver,
        clip_numerical_joint_limit_overshoot_hook=lambda q,_:q,
        send_joint_target_with_start_retry_hook=send)


def test_execution_accepts_equivalent_branch_before_sending_numerical_target():
    class NumericalSendReached(Exception):pass
    send=mock.Mock(side_effect=NumericalSendReached)
    with pytest.raises(NumericalSendReached):stage(np.r_[GOAL[:3],FK_RPY],send)
    send.assert_called_once()


@pytest.mark.filterwarnings("ignore:Gimbal lock detected:UserWarning")
@pytest.mark.parametrize('position_delta,angle_deg',[(.004,0),(0,1.2),(0,180)])
def test_real_pose_mismatch_is_rejected_before_any_command(position_delta,angle_deg):
    fk=GOAL.copy();fk[0]+=position_delta
    rotation=Rotation.from_rotvec([0,np.deg2rad(angle_deg),0])*Rotation.from_euler('xyz',GOAL[3:])
    fk[3:]=rotation.as_euler('xyz')
    send=mock.Mock()
    with pytest.raises(PlanNotExecutable,match='stored joint plan no longer matches'):stage(fk,send)
    send.assert_not_called()


def test_pose_distance_retains_position_units_and_wrap_invariance():
    pose=GOAL.copy();pose[0]+=.002;pose[5]+=2*np.pi
    pos,angle=pose_error(pose,GOAL)
    assert pos==pytest.approx(.002)
    assert angle<1e-12
