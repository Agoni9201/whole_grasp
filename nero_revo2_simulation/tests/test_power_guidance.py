"""CPU checks of Revo-only J15 support and pose-only demonstration selection."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sim_pipeline.common import REVO2_COLL_MESH, ASSET_TCP
from sim_pipeline.gpu_worker import with_revo_support
from sim_pipeline.revo_contact import power_support
from genx_adapter.energy_guidance import OnlineGraspEnergy, ONLINE_GUIDANCE
from scripts.train_revo_adapter import read_pair, pack, batches


def make_profile(tmp_path):
    file = tmp_path/"contact.json"
    file.write_text(json.dumps(dict(hand="revo2_right", preset="power", normal_scale_m=.05,
        training_scenes=["s"],mean=[.004,-.007,.102,-.038,0.,-.033])))
    return file


def test_power_energy_is_local_and_differentiable(tmp_path):
    points = np.array([[0.,0.,.04], [.005,.003,.05]])
    plane = np.array([0.,0.,1.,0.])
    original = OnlineGraspEnergy.from_scene(REVO2_COLL_MESH,points,np.eye(4),plane,
                                            ASSET_TCP,.085,.002,"cpu")
    center = np.array([.01,-.005,.04])
    profile = make_profile(tmp_path)
    spec = power_support(profile,center,"power")
    new = with_revo_support(original,spec,"revo2_right")
    assert new.settings is original.settings is ONLINE_GUIDANCE
    assert original.jaws.shape == (2,3) and original.settings.support_mode == "jaws"
    assert new.verts is original.verts and new.tcp_local is original.tcp_local
    def obstacle(v,m):
        return (v[...,0]+m).square().mean(1)
    pose = torch.eye(4).repeat(2,1,1)
    pose[1,:3,:3] = torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    pose[1,0,3] = .01
    pose.requires_grad_()
    before = original(pose, obstacle,return_terms=True)
    after = new(pose, obstacle,return_terms=True)
    for a,b in zip(before[:2],after[:2]):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        torch.testing.assert_close(torch.autograd.grad(a.sum(),pose,retain_graph=True)[0],
                                   torch.autograd.grad(b.sum(),pose,retain_graph=True)[0],rtol=0,atol=0)
    delta = pose[:,:3,:3] @ torch.tensor(spec["anchor_asset_m"]) + pose[:,:3,3] - torch.tensor(center).float()
    torch.testing.assert_close(after[2],delta.square().sum(1))
    torch.testing.assert_close(new(pose,obstacle),sum(after))
    grad = torch.autograd.grad(after[2].sum(),pose)[0]
    torch.testing.assert_close(grad[:,:3,3],2*delta)
    assert torch.isfinite(grad).all() and grad[:,:3,:3].abs().sum()>0
    for wrong in (dict(spec,hand="nero_2f_100"),dict(spec,preset="pinch"),
                  dict(spec,anchor_asset_m=[0.,0.,float("nan")])):
        with pytest.raises(ValueError):
            with_revo_support(original,wrong,"revo2_right")
    with pytest.raises(ValueError):
        with_revo_support(original,spec,"nero_2f_100")
    with pytest.raises(ValueError):
        power_support(profile,center,"pinch")


def test_failed_demo_skips_before_state_access(tmp_path):
    meta = dict(gripper_model="revo2_right",hand=dict(model="revo2_right",preset="power"),
                scene_id="s",parent_scene_id="p",pose_frame="base_link",units=dict(length="m",joints="rad"),
                object_points=dict(sha256="x"),data_domain="mujoco_sim")
    demo = dict(scene_id="s",parent_scene_id="p",preset="power",object_sha256="x",success=True,
                contact=True,hold=True,released=True,source="replayed_heuristic_lift_hold_release")
    file=tmp_path/"demo.json"
    (tmp_path/"scene_meta.json").write_text(json.dumps(meta))
    for k in ("contact","success","hold","released"):
        for flag in (False,None,"false"):
            file.write_text(json.dumps(dict(demo,**{k:flag})))
            assert read_pair(tmp_path,file) is None
    meta["hand"]["preset"]="pinch"
    (tmp_path/"scene_meta.json").write_text(json.dumps(meta))
    file.write_text(json.dumps(dict(demo,preset="pinch")))
    with pytest.raises(ValueError, match="power"):
        read_pair(tmp_path,file)


@pytest.mark.parametrize("sizes",[(5,5),(2,17)])
def test_rollouts_never_cross_scenes(sizes):
    def row(i,n):
        x = torch.full((1,6),float(i))
        return x,x,x,(x.expand(n,6),)*5
    data=pack([row(i,n) for i,n in enumerate(sizes)])
    g=SimpleNamespace(device="cpu",training_batch=lambda *args:args)
    clean,guided=batches(g,data,256,torch.Generator().manual_seed(123))
    assert clean[0].unique().numel()==2
    for field in guided:
        torch.testing.assert_close(clean[0],field)


def test_observation_guard_includes_unnamed_revo_digits_and_target():
    from sim_backend import SimSceneManager
    from sim_pipeline.fusion_nbv import view_guard
    e = SimSceneManager().build()
    try:
        q = e.data.qpos[e.q_indices].copy()
        outside = np.array([[2.,2.,2.]])
        guard = view_guard(e,outside,outside)
        assert guard._configuration(q) is None
        assert len(guard.hand_geoms) == 17
        gid = next(i for i in guard.hand_geoms
                   if e.model.geom_bodyid[i]==e.model.body("right_index_distal_link").id)
        assert not e.model.geom(gid).name
        world = guard.scratch.geom(gid).xpos
        point = (e.T_base_world[:3,:3] @ world + e.T_base_world[:3,3])[None]
        for target, obstacles in ((point,outside), (outside,point)):
            assert view_guard(e,target,obstacles)._configuration(q) == "robot_obstacle"
    finally:
        e.close()


def test_conflicting_support_overrides_fail_before_worker():
    from sim_pipeline.genx_bridge import generate
    for kw in (dict(guidance_scale=0.),dict(guidance_scale=3.,support_mode="belly")):
        with pytest.raises(ValueError,match="support"):
            generate(np.ones((10,3)),np.empty((0,3)),np.zeros(7),np.array([0.,0.,1.,0.]),
                     np.eye(4), revo_support={}, **kw)


def test_paired_revo_cli_routes_only_active_branches(tmp_path,monkeypatch):
    from scripts import run_sim_closed_loop as cli
    calls=[]
    def trial(**kwargs):
        calls.append(kwargs)
        return dict(scene_id=str(len(calls)),model={},trial_success=False,wall_s=0.)
    monkeypatch.setattr(cli,"run_trial",trial)
    monkeypatch.setattr("sys.argv",["run_sim_closed_loop.py","--paired","--output",str(tmp_path),
                    "--checkpoint","revo.pt","--revo-power-support","contact.json","--guidance-scale","3"])
    cli.main()
    assert len(calls)==12
    for opts in calls:
        assert bool(opts["checkpoint"]) == (opts["generator"]=="E2")
        assert bool(opts["revo_power_support"]) == (opts["guidance_scale"]>0)
