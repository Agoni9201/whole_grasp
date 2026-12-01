import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from real_nero_grasp.pointcloud_fusion import small_isolated_component_keep_mask, fuse_dynamic_environment_clouds


def patch(center, count=12):
    x, y = np.meshgrid(np.arange(4)*.005, np.arange(3)*.005)
    return np.c_[x.ravel(), y.ravel(), np.zeros(12)][:count] + center


def test_all_heights_removed_but_extended_multiview_and_target_structure_retained():
    low = patch([0, 0, -.02])
    high = patch([.15, 0, .3])
    rod = np.c_[np.linspace(.3, .38, 9), np.zeros(9), np.full(9, .1)]
    supported = patch([.5, 0, .12])
    near_target = patch([.7, 0, .08])
    points = np.vstack([low, high, rod, supported, near_target])
    protected = np.zeros(len(points), bool);protected[24+9] = True
    before = points.copy()
    keep, info = small_isolated_component_keep_mask(points, max_component_size=30,
        max_extent=.05, protected_mask=protected,
        protected_points=[[.7, 0, .09]], return_details=True)
    assert not keep[:24].any()
    assert keep[24:].all()
    assert info['removed_points'] == 24
    assert {r['reason'] for r in info['components'] if r['decision']=='keep'} == {'extended_structure','multiple_view_support','near_target'}
    np.testing.assert_array_equal(points, before)


def test_map_refuses_empty_output_and_keeps_metadata_aligned(tmp_path):
    args = NS(motion_compact_noise_filter=True, save_dir=str(tmp_path),
              motion_environment_map_voxel=.005, motion_environment_map_radius_xy=1.,
              motion_environment_map_z_above_table=.6, table_z=0.)
    ghost = patch([.1, 0, .2])
    result = fuse_dynamic_environment_clouds(['center'], [ghost], args, map_id='only_ghost', generation=1)
    assert len(result.hard_environment_base) > 0  # no evidence of an entire free scene
    audit = json.loads((tmp_path/'environment_filter/only_ghost_g1.json').read_text())
    assert audit['all_removal_refused'] and audit['removed_points']==0
    table = np.c_[np.arange(50)*.005-.2, np.zeros(50), np.zeros(50)]
    mixed = fuse_dynamic_environment_clouds(['center'], [np.vstack([table,ghost])],args, map_id='mixed',generation=2)
    assert np.max(mixed.hard_environment_base[:,2]) < .01
    assert len(mixed.voxel_keys)==len(mixed.view_support)==len(mixed.confidence)
    assert not mixed.hard_environment_base.flags.writeable


def test_calibrated_branch_runs_edge_filter_without_erasing_nearby_surface(monkeypatch,tmp_path):
    from real_nero_grasp import camera_self_mask,perception
    mask=np.zeros((24,32),np.uint8);mask[:,:6]=255
    def calibrated(xyz,bgr,args,out_dir,*,return_mask=False):
        result=xyz.copy();result[mask>0]=np.nan
        return (result,mask) if return_mask else result
    monkeypatch.setattr(camera_self_mask,'apply_calibrated_self_mask',calibrated)
    xyz=np.full((24,32,3),np.nan,np.float32)
    xyz[4,6]=[0,0,.18]  # tiny edge island
    xyz[14:18,6:10]=[0,0,.18]  # continuous real close surface
    xyz[4,20]=[0,0,.18]  # outside edge band
    args=NS(camera_self_mask=True,camera_self_mask_calibration='validated.json')
    filtered=perception.apply_camera_self_occlusion_mask(xyz,np.zeros((24,32,3),np.uint8),args,str(tmp_path))
    assert np.isnan(filtered[4,6]).all()
    assert np.isfinite(filtered[14:18,6:10]).all()
    np.testing.assert_array_equal(filtered[4,20],xyz[4,20])
    assert np.isfinite(xyz[4,6]).all()
    report=json.loads((tmp_path/'camera_self_edge_island_report.json').read_text())
    assert report['removed_pixels']==1


@pytest.mark.parametrize('extent,margin',[(float('nan'),.01),(.05,-.01),(.0,.01)])
def test_invalid_removal_configuration_rejected(extent,margin):
    with pytest.raises(ValueError):
        small_isolated_component_keep_mask(patch([0,0,.1]),max_extent=extent,protection_radius=margin)


@pytest.mark.parametrize('options',[['--no-motion-environment-map'],['--motion-compact-noise-max-extent','nan']])
def test_requested_filter_cannot_silently_run_with_unusable_configuration(monkeypatch,options):
    from real_nero_grasp.cli import parse_args
    monkeypatch.setattr('sys.argv',['runner','--calib-json','unused.json','--motion-compact-noise-filter']+options)
    with pytest.raises(SystemExit) as exc:parse_args()
    assert exc.value.code==2


def test_registered_archive_filters_each_pose_and_returns_same_clean_display_map(monkeypatch,tmp_path):
    import hashlib
    import open3d as o3d
    from real_nero_grasp import collision
    from real_nero_grasp.table_reference import build_table_reference
    x,y=np.meshgrid(np.linspace(-.6,-.4,30),np.linspace(-.1,.1,30))
    table=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
    ghost=patch([-.45,.03,.25])
    target=patch([-.5,0,.025],count=6)
    originals={};calls=[]
    for i,name in enumerate(['initial','center']):
        folder=tmp_path/'multiview_raw'/name;folder.mkdir(parents=True)
        (folder/'metadata.json').write_text(json.dumps(dict(view_label=name,capture_joints=[i]*7)))
        view_ghost = ghost if i == 0 else ghost[:0]
        for kind,pts in [('scene',np.vstack([table,view_ghost,target])),('obstacle',np.vstack([table,view_ghost])),('target',target)]:
            cloud=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts));cloud.paint_uniform_color([.2,.4,.6])
            file=folder/f'{kind}_base.ply';o3d.io.write_point_cloud(str(file),cloud)
            originals[file]=hashlib.sha256(file.read_bytes()).hexdigest()
    def self_filter(points,q,args,label,*,return_keep_mask=False):
        assert return_keep_mask
        calls.append(q[0]);mask=np.ones(len(points),bool);mask[0]=False
        return mask
    monkeypatch.setattr(collision,'filter_motion_robot_self_points',self_filter)
    args=NS(active_view=True,active_side_view_count=0,grasp_table_reference_z=0.,table_z=0.,
        motion_self_filter=True,motion_compact_noise_filter=True,save_dir=str(tmp_path))
    output=tmp_path/'registered'
    report=build_table_reference(args,tmp_path,np.eye(4),output)
    assert calls==[0,0,1,1]
    with np.load(output/'registered_scene.npz') as d:
        occupancy=np.vstack([d['map_hard_environment_base'],d['map_uncertain_environment_base']])
        assert occupancy[:,2].max()<.01
        assert len(d['environment_points'])==len(occupancy)==len(d['environment_colors'])
        assert len(d['map_voxel_keys'])==len(d['map_view_support'])==len(d['map_confidence'])
    for file,sha in originals.items():assert hashlib.sha256(file.read_bytes()).hexdigest()==sha
    assert all(v['robot_self_filter_applied'] for v in json.loads(open(report).read())['views'])
