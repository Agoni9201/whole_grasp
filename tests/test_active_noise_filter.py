"""Regression coverage for the 17 November observation-scene ghost stops."""
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from real_nero_grasp.active_motion import _prepare_active_route_safety_scene
from real_nero_grasp.nbv_geometry import _active_motion_scene_points
from real_nero_grasp.planning_process import config_snapshot
from real_nero_grasp.pointcloud_fusion import filter_active_motion_noise, fuse_dynamic_environment_clouds


def patch(center, nx=7, ny=5):
    x,y=np.meshgrid(np.arange(nx)*.005,np.arange(ny)*.005)
    return np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]+center


def scene():
    x,y=np.meshgrid(np.arange(30)*.005-.15,np.arange(30)*.005-.15)
    table=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
    target=patch([-.08,-.08,.025],3,3)
    ghost=patch([.1,.05,.25])  # 35 voxels: exceeded the old size gate
    return table,target,ghost


def args(tmp_path,**extra):
    values=dict(motion_compact_noise_filter=True,save_dir=str(tmp_path),
        active_path_scene_voxel=.005,active_path_obstacle_cap=10000,
        motion_path_scene_voxel=0.,motion_path_obstacle_cap=20000,
        camera_self_mask=True,active_path_require_scene=True,
        motion_environment_map_voxel=.005,table_z=0.)
    values.update(extra);return NS(**values)


def test_nbv_and_direct_route_remove_35_voxel_island_before_frozen_guard(tmp_path):
    table,target,ghost=scene();raw=np.vstack([table,ghost]);before=raw.copy();a=args(tmp_path)
    union=_active_motion_scene_points(target,raw,a)
    assert union[:,2].max()<.1
    _,full,frozen=_prepare_active_route_safety_scene(np.zeros(7),raw,target,a,'direct',
        bounded_motion_points_hook=lambda points,_: np.asarray(points,dtype=np.float32))
    assert full[:,2].max()<.1
    np.testing.assert_array_equal(frozen.full_scene_base,full)
    np.testing.assert_array_equal(frozen.environment_base,full)
    for point in target:assert np.linalg.norm(full-point,axis=1).min()<1e-7
    np.testing.assert_array_equal(raw,before)
    report=json.loads((tmp_path/'environment_filter/direct_active_noise.json').read_text())
    assert report['removed_input_points']==len(ghost)
    assert any(c['points']==35 and c['decision']=='reject' for c in report['components'])


def test_raw_density_does_not_disguise_the_same_35_occupied_voxels(tmp_path):
    table,target,ghost=scene();a=args(tmp_path)
    dense=np.vstack([table,np.repeat(ghost,20,axis=0)])
    output=filter_active_motion_noise(dense,target,a,'dense')
    assert output[:,2].max()<.1
    assert len(output)==len(table)


def test_multiview_target_neighbour_thin_rim_and_large_obstacle_are_preserved(tmp_path):
    table,target,ghost=scene()
    supported=patch([.3,.05,.25])
    target_near=patch([-.08,-.08,.035],2,2)
    rim=np.c_[np.linspace(.5,.58,17),np.full(17,.05),np.full(17,.2)]
    large=patch([.7,.05,.2],20,20)
    a=args(tmp_path,active_motion_noise_views={'initial':np.vstack([supported,ghost]),'center':supported})
    copied=NS(**config_snapshot(a))
    raw=np.vstack([table,ghost,supported,target_near,rim,large])
    cleaned=filter_active_motion_noise(raw,target,copied,'protected')
    for cloud in [supported,target_near,rim,large]:
        for point in cloud:assert np.linalg.norm(cleaned-point,axis=1).min()<1e-6
    assert np.linalg.norm(cleaned-ghost.mean(0),axis=1).min()>.1
    # Repeating a capture's samples is not a second supporting view.
    a.active_motion_noise_views={'initial':np.repeat(ghost,30,axis=0)}
    assert filter_active_motion_noise(np.vstack([table,ghost]),target,a,'single')[:,2].max()<.1


def test_final_map_and_active_scene_share_envelope_and_thin_structure_protection(tmp_path):
    table,target,ghost=scene()
    rim=np.c_[np.linspace(.3,.38,17),np.zeros(17),np.full(17,.18)]
    a=args(tmp_path,motion_environment_map_radius_xy=2.)
    raw=np.vstack([table,ghost,rim])
    active=filter_active_motion_noise(raw,target,a,'active')
    mapped=fuse_dynamic_environment_clouds(['initial'],[raw],a,target_base=target)
    final=np.vstack([mapped.hard_environment_base,mapped.uncertain_environment_base])
    assert not np.any((active[:,2]>.23)&(active[:,0]<.2))
    assert not np.any((final[:,2]>.23)&(final[:,0]<.2))
    assert (active[:,0]>.29).sum()==len(rim)
    assert (final[:,0]>.29).sum()==len(rim)


def test_empty_scene_removal_is_refused_and_explicit_limits_are_respected(tmp_path):
    table,target,ghost=scene();a=args(tmp_path)
    np.testing.assert_array_equal(filter_active_motion_noise(ghost,[],a,'only'),ghost.astype(np.float32))
    a.motion_compact_noise_max_voxels=30
    out=filter_active_motion_noise(np.vstack([table,ghost]),target,a,'bounded')
    assert out[:,2].max()>.2
    a.motion_compact_noise_filter=False
    raw=np.vstack([table,ghost])
    np.testing.assert_array_equal(filter_active_motion_noise(raw,target,a),raw.astype(np.float32))


def test_new_capture_invalidates_cached_decision_and_each_stage_has_audit(tmp_path):
    table,target,ghost=scene();raw=np.vstack([table,ghost]);a=args(tmp_path)
    a.active_motion_noise_views={'initial':raw}
    assert filter_active_motion_noise(raw,target,a,'stage1')[:,2].max()<.1
    a.active_motion_noise_views['center']=ghost
    assert filter_active_motion_noise(raw,target,a,'stage1')[:,2].max()>.2
    out=filter_active_motion_noise(raw,target,a,'stage2')
    assert out[:,2].max()>.2
    assert (tmp_path/'environment_filter/stage2_active_noise.json').exists()
    # A caller modifying a returned array cannot corrupt the cache.
    out[:]=0
    assert filter_active_motion_noise(raw,target,a,'stage2')[:,2].max()>.2


def test_cell_centre_rounding_does_not_disconnect_measured_support(tmp_path):
    # The first part is a large support component. The last 19.1-mm measured
    # connection becomes 20.6 mm between synthetic voxel centres.
    table,target,_=scene()
    bridge=np.array([[.0049,.0049,.04],[.024,.006,.04]])
    support=patch([-.06,-.03,.04],12,15)
    raw=np.vstack([table,support,bridge])
    a=args(tmp_path)
    out=filter_active_motion_noise(raw,target,a,'measured')
    for p in bridge:assert np.linalg.norm(out-p,axis=1).min()<1e-7


@pytest.mark.parametrize('fixture', ['center_stop','side2_stop','side2_rejected'])
def test_recorded_stop_islands_are_removed_from_route_safety_scene(tmp_path,fixture):
    saved=json.loads((Path(__file__).parent/'fixtures/active_noise_20261117.json').read_text())
    data={key:np.asarray(value,dtype=float) for key,value in saved.items()}
    x,y=np.meshgrid(np.linspace(-.6,-.15,60),np.linspace(-.3,.25,60))
    table=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
    noise=data[fixture+'_points'];target=data['target']
    a=args(tmp_path);a.active_motion_noise_views={'initial':np.vstack([table,noise])}
    # Use real logged geometry with two fake duplicates to catch re-addition
    # of the unfiltered cloud at the direct-route choke point.
    raw=np.vstack([table,noise,noise])
    _,full,_=_prepare_active_route_safety_scene(np.zeros(7),raw,target,a,fixture,
        bounded_motion_points_hook=lambda points,_: np.asarray(points,dtype=np.float32))
    assert np.linalg.norm(full[:,None,:]-noise[None,:,:],axis=2).min()>.03
    if fixture+'_capsule_a' in data:
        def clearance(points):
            start,end=data[fixture+'_capsule_a'],data[fixture+'_capsule_b'];ab=end-start
            alpha=np.clip((points-start)@ab/np.dot(ab,ab),0,1)
            return (np.linalg.norm(points-start-alpha[:,None]*ab,axis=1)-.007).min()
        assert clearance(raw)<.003
        assert clearance(full)>.003
