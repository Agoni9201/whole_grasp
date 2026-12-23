"""Revo-specific boundaries independent of CUDA, checkpoints and robotics hardware."""
import json
from pathlib import Path

import numpy as np
import pytest

from sim_backend import SimSceneManager, SimNeroRevo2Arm
from sim_framework.executor import UnifiedExecutor
from sim_pipeline.common import ASSET_TCP
from sim_pipeline.genx_bridge import generate
from sim_pipeline.revo_contact import order_routes


@pytest.mark.parametrize("preset", ["power", "pinch"])
def test_six_axis_audit_agrees_with_command(preset):
    e = SimSceneManager().build()
    ex = UnifiedExecutor(e)
    arm = SimNeroRevo2Arm(e, preset=preset)
    np.testing.assert_allclose(e.T_link7_genx @ ASSET_TCP,e.T_link7_tcp,atol=1e-12)
    q = arm.get_joint_angles()
    q6 = arm.closure_target()
    ex._contact_problem(q,q6,"target",stage="close")
    np.testing.assert_array_equal(ex._scratch.qpos[e.hand_indices], q6)
    np.testing.assert_array_equal(e.data.qpos[e.hand_indices], e.open_q)
    arm.close_hand()
    np.testing.assert_array_equal(e.data.ctrl[e.hand_controls], q6)
    with pytest.raises(ValueError):
        ex._contact_problem(q,.08,"target",stage="close")


def test_revo_contact_order_preserves_poses(tmp_path):
    rows = [dict(genx_score=score,pose_base_asset=np.eye(4)) for score in [.8,.6]]
    rows[0]["pose_base_asset"][0,3] = .02
    poses = [r["pose_base_asset"].copy() for r in rows]
    center = np.array([0.,0.,.1])
    plane = np.array([0.,0.,1.,0.])
    assert order_routes(rows,center,plane,None)[0] is rows[0]
    file = tmp_path/"contact.json"
    ref=dict(hand="revo2_right",preset="power",training_scenes=["train"],
             mean=[0.,0.,.1,0.,0.,.05],normal_scale_m=.05)
    file.write_text(json.dumps(ref))
    ranked=order_routes(rows,center,plane,file)
    assert ranked[0] is rows[1] and ranked[1] is rows[0]
    for pose,row in zip(poses,rows):
        np.testing.assert_array_equal(pose,row["pose_base_asset"])
    file.write_text(json.dumps(dict(ref,hand="nero_2f_100")))
    with pytest.raises(ValueError):
        order_routes(rows,center,plane,file)


def test_no_unguided_trace():
    with pytest.raises(ValueError,match="positive guidance"):
        generate(np.zeros((16,3)),np.zeros((0,3)),np.zeros(7),np.array([0,0,1,0]),np.eye(4),
                 generator="E0",guidance_scale=0.,state_buffer={})
