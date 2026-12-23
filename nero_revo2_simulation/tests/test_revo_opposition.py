import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sim_backend import SimSceneManager, SimNeroGraspArm
from sim_framework.contracts import FrameworkConfig
from sim_framework.executor import UnifiedExecutor
from sim_pipeline.closed_loop import audit_approach, run_trial
from sim_pipeline.common import ASSET_TCP, PRE
from sim_pipeline.revo_approach import pregrasp
from sim_pipeline.revo_opposition import PowerSweep, rank_opposition
from sim_pipeline.physical_check import heuristic, plan
from sim_pipeline.planner import Planner, swept_table_clearance, cad_vertices
from types import SimpleNamespace


def test_sweep_frame_and_independent_witnesses():
    e = SimSceneManager().build()
    try:
        q = e.data.qpos.copy()
        ctrl = e.data.ctrl.copy()
        sweep = PowerSweep(SimNeroGraspArm(e))
        assert len(sweep.steps)==13
        np.testing.assert_array_equal(q, e.data.qpos)
        np.testing.assert_array_equal(ctrl, e.data.ctrl)
        thumb = np.array([[.022,.009,.046],[.024,.009,.046],[.027,.009,.046],[.030,.009,.046]])
        other = np.array([[-.05,.005,.123],[-.05,.005,.126],[-.05,.005,.129],[-.05,.005,.132]])
        points = np.vstack([thumb,other])
        identity = np.eye(4)
        assert not sweep.evaluate(identity,thumb)["bilateral"]
        assert not sweep.evaluate(identity,other)["bilateral"]
        ref = sweep.evaluate(identity,points)
        assert ref["bilateral"] and ref["open_cells"] > 0
        assert not sweep.evaluate(identity,np.repeat(points[[0,-1]],100,axis=0))["bilateral"]
        t = np.eye(4)
        t[:3,:3] = Rotation.from_euler("xyz",[.23,.8,-.3]).as_matrix()
        t[:3,3] = [.21,-.03,.1]
        cloud = points @ t[:3,:3].T + t[:3,3]
        assert sweep.evaluate(t,cloud)==ref
        rows = [dict(pose_base_asset=identity,genx_score=.9),dict(pose_base_asset=t,genx_score=.4)]
        assert rank_opposition(rows,sweep,cloud)==[rows[1]]
        assert rows[1]["genx_score"]==.4
        with pytest.raises(ValueError):
            PowerSweep(SimNeroGraspArm(e,preset="pinch"))
    finally:
        e.close()


@pytest.mark.parametrize("mode",["legacy","axis_linear","vertical"])
def test_swept_table_matches_command(mode):
    tcp = np.eye(4)
    tcp[:3,:3] = Rotation.from_euler("y",-1.).as_matrix()
    asset = tcp @ np.linalg.inv(ASSET_TCP)
    saved = tcp.copy()
    pre,direction,distance = pregrasp(tcp,mode)
    np.testing.assert_array_equal(tcp,saved)
    assert distance == (PRE if mode=="legacy" else .1)
    np.testing.assert_allclose(pre[:3,3], [0,0,.1] if mode=="vertical" else -distance*tcp[:3,0])
    plane = np.array([0.,0.,1.,.2])
    heights = (cad_vertices() @ asset[:3,:3].T + asset[:3,3]) @ plane[:3] + plane[3]
    observed = min((heights-h*(direction@plane[:3])).min() for h in np.linspace(0,distance,12))
    assert swept_table_clearance(asset,tcp,plane,mode)==pytest.approx(observed)


def test_vertical_demonstration_and_execution_use_same_joint_knots():
    e = SimSceneManager().build()
    try:
        e.advance(1.)
        points = e.get_body_surface_points_base("target",512)
        poses = list(heuristic(points,e.table_plane_base))
        rank, _, tcp, arm, motions, _ = plan(e,poses)
        f = SimpleNamespace(target_points_base=points,environment_points_base=np.empty((0,3)))
        planner = Planner(e,f,approach_mode="vertical")
        row = planner.audit(dict(pose_base_asset=poses[rank],generator_index=rank,genx_score=.5))
        assert row["full_path"]=="pass"
        np.testing.assert_allclose(motions[0].waypoints[0],row["ik_stages"]["pregrasp"]["q"])
        np.testing.assert_allclose(motions[1].waypoints,row["grasp_waypoints_rad"])
        ex=UnifiedExecutor(e,config=FrameworkConfig(approach_mode="vertical"))
        route = ex._approach_route(tcp,arm.get_joint_angles())
        np.testing.assert_allclose(route[-1].waypoints,row["grasp_waypoints_rad"])
        audit_approach(ex,row,arm.get_joint_angles())
    finally:
        e.close()


def test_opposition_does_not_bypass_checks():
    with pytest.raises(ValueError):
        run_trial(revo_opposition=True,repair_budget=1)
    with pytest.raises(ValueError):
        run_trial(revo_opposition=True,revo_contact_profile="profile")
    with pytest.raises(ValueError):
        FrameworkConfig(generator="adapter",revo_opposition=True,revo_contact_profile="profile")
    with pytest.raises(ValueError):
        pregrasp(np.eye(4),"bogus")


def test_gate_only_preserves_priority_and_forbids_repairs():
    cfg = FrameworkConfig(generator="adapter",revo_contact_profile="p",revo_opposition_gate=True)
    assert cfg.revo_opposition_gate and not cfg.revo_opposition
    with pytest.raises(ValueError):
        run_trial(revo_opposition_gate=True,repair_budget=1)
    with pytest.raises(ValueError):
        run_trial(revo_opposition_gate=True,revo_opposition=True)
    def evaluate(pose,points):
        n = int(pose[0,3])
        return dict(thumb=n,opposite=n,first_step=[4,4],open_cells=0,bilateral=n>=3)
    rows=[]
    for count in [5,0,13]:
        pose=np.eye(4)
        pose[0,3]=count
        rows.append(dict(pose_base_asset=pose,genx_score=.5))
    sw=SimpleNamespace(evaluate=evaluate)
    assert rank_opposition(rows,sw,None,gate_only=True)==[rows[0],rows[2]]
    assert rank_opposition(rows,sw,None)==[rows[2],rows[0]]


def test_oblique_sweep_uses_a_common_time_for_all_axes():
    from sim_pipeline.revo_approach import swept_box_mask
    bounds = np.array([[-.01,-.01,-.01],[.01,.01,.01]])
    points = np.array([[0.,0.,0.],[.05,-.05,0.],[.10,-.10,0.],[0.,-.10,0.],[.05,-.05,.04]])
    result = swept_box_mask(points.T,bounds,np.array([.10,-.10,0.]))
    np.testing.assert_array_equal(result,[True,True,True,False,False])


def test_vertical_region_matches_axial_when_wrist_points_down():
    from sim_framework.active_bridge import _build_probabilistic_grasp_region
    class Grid:
        shape=(64,64,64)
        resolution=.005
        bounds_min=np.array([-.16,-.16,-.04])
        def world_to_grid(self,points):
            return np.floor((np.array(points)-self.bounds_min)/self.resolution).astype(int)
        def table_below_mask(self):
            return np.broadcast_to(np.arange(64)<8,self.shape)
    tcp=np.eye(4)
    tcp[:3,:3]=Rotation.from_euler("y",np.pi/2).as_matrix()
    tcp[2,3]=.061
    row=SimpleNamespace(candidate=SimpleNamespace(pose_base_tcp=tcp,score=.8),outcome="unknown")
    vertical=_build_probabilistic_grasp_region(Grid(),[row],"vertical")
    axis=_build_probabilistic_grasp_region(Grid(),[row],"axis_linear")
    assert vertical.mapped_candidate_count==1
    np.testing.assert_array_equal(vertical.approach_mask,axis.approach_mask)
    assert not vertical.grasp_roi_mask[:,:,:8].any()
