from types import SimpleNamespace

import numpy as np
import pytest

from sim_backend import SimNeroGraspArm, SimSceneManager
from sim_framework.active_bridge import ActivePerceptionBridge
from sim_pipeline.closed_loop import run_trial
from sim_pipeline.revo_opposition import PowerSweep
from sim_pipeline import revo_recovery as nbv


def test_recovery_is_opt_in_and_excludes_collector():
    for args in ({},dict(revo_opposition_gate=True,strategy="single_view"),
                 dict(revo_opposition_gate=True,state_buffer={})):
        with pytest.raises(ValueError,match="power gate"):
            run_trial(revo_recovery_view=True,**args)


def test_finger_paths_correspond_to_missing_side():
    env = SimSceneManager().build()
    try:
        sweep = PowerSweep(SimNeroGraspArm(env))
        for a,b,side in [(2,3,0),(3,2,1)]:
            pose = np.eye(4)
            pose[2,3] = .3
            patches = nbv.missing_pads(sweep, [(pose,dict(thumb=a,opposite=b))], np.array([0,0,1,0]))
            assert len(patches)==1 and len(patches[0])>0
            np.testing.assert_allclose(patches[0],np.asarray(sweep.pads[side])+pose[:3,3])
            assert not nbv.missing_pads(sweep, [(pose,dict(thumb=a,opposite=b))], np.array([0,0,1,-1]))
    finally:
        env.close()


def test_visibility_obeys_occlusion():
    probes = [np.array([[.04,0.,0.]])]
    views = np.array([[.3,0,0],[0,0,.3]])
    empty = np.empty((0,3))
    clear = nbv.visibility_scores(probes,np.zeros(3),empty,empty,views)
    blocked = nbv.visibility_scores(probes,np.zeros(3),empty,np.array([[.15,0,0]]),views)
    assert clear[0] > clear[1] > 0
    assert blocked[0] == 0 < blocked[1]


def test_three_layer_respects_ik_and_other_gain():
    bridge = SimpleNamespace(env=SimpleNamespace(table_plane_base=np.array([0,0,1,.3])),
                             power_sweep=SimpleNamespace(pads=[[[.04,0.,0.]],[]]))
    obs = SimpleNamespace(target_points_base=np.zeros((1,3)),environment_points_base=np.empty((0,3)))
    c = SimpleNamespace(pose_base_tcp=np.eye(4),pose_base_asset=np.eye(4),score=1.,
                        meta=dict(revo_opposition=dict(thumb=0,opposite=3,bilateral=False)))
    result = SimpleNamespace(rows=[SimpleNamespace(candidate=c,outcome="unknown")])
    opts = [dict(position=np.array([0,0,.3]),expected_entropy_drop_bits=1.),
            dict(position=np.array([.3,0,0]),expected_entropy_drop_bits=.9)]
    args = (obs,result,np.zeros(3),opts,np.zeros(7))
    bridge._endpoint_ik = lambda *args: None
    assert ActivePerceptionBridge._prioritize_missing_pads(bridge,*args) is opts
    bridge._endpoint_ik = lambda *args: np.zeros(7)
    ranked = ActivePerceptionBridge._prioritize_missing_pads(bridge,*args)
    assert ranked[0]["original_gain_bits"] == .9 and ranked[0]["pad_visibility"]==1.
    assert "pad_visibility" not in opts[0]


def test_recheck_requires_fresh_audit_and_preflight():
    proposal = dict(generator_index=7,genx_score=.8,retained_by_sampler_topk=True,
                    pose_base_asset=np.eye(4),full_path="pass",ik_stages="stale")
    scan = dict(thumb=3,opposite=4,bilateral=True)
    sweep = SimpleNamespace(evaluate=lambda pose,pts:scan)
    def audit(x):
        assert "ik_stages" not in x and "full_path" not in x
        return dict(x,full_path="pass",ik_stages="checked")
    plan = SimpleNamespace(object=np.zeros((5,3)),support_center=np.zeros(3),plane=np.zeros(4),audit=audit)
    report = {}
    assert nbv.recheck_previous(plan,sweep,[proposal],None,lambda row:False,report) is None
    assert not report["rechecked"][0]["passed"]
    selected = nbv.recheck_previous(plan,sweep,[proposal],None,lambda row:True,report)
    assert selected["ik_stages"]=="checked" and proposal["ik_stages"]=="stale"
    scan["bilateral"] = False
    assert nbv.recheck_previous(plan,sweep,[proposal],None,lambda row:True,report) is None
    assert not report["rechecked"]
