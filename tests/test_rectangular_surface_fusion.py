"""Adjacent rectangular faces may have no shared visible surface at all."""
import json
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from real_nero_grasp import pointcloud_fusion as fusion
from real_nero_grasp.surface_fusion import complementary_faces


def faces():
    x,y=np.meshgrid(np.linspace(-.1,.1,51), np.linspace(-.02,.02,15))
    top=np.column_stack((x.ravel(),y.ravel(),np.full(x.size,.10)))
    x,z=np.meshgrid(np.linspace(.025,.085,23),np.linspace(.025,.065,19))
    side=np.column_stack((x.ravel(),np.full(x.size,.02),z.ravel()))
    return top,side


def config():
    return SimpleNamespace(active_fusion_register=True, active_scene_table_registration=True,
        active_reg_apply_to_scene=True, active_fusion_translation_calib=True,
        active_fusion_rigid_icp=True, active_reg_voxel=.0025, active_reg_min_pairs=60,
        active_reg_max_median=.008, active_reg_max_p95=.020,
        active_reg_icp_overlap_thr=.018, active_reg_icp_min_overlap_ratio=.08,
        active_fusion_diagnostics=True, active_fusion_reject_delta=.015,
        active_fusion_warn_delta=.015, active_fusion_reject_bad_views=True,
        active_fusion_reject_axis_mismatch=True, active_fusion_reject_axis_deg=35.,
        active_fusion_overlap_max_median=.008, active_fusion_overlap_max_p95=.020)


@pytest.mark.parametrize('size', [30,100,400,1000])
def test_fusion_pair_support_scales_with_smaller_cloud_in_both_orders(size):
    args=config()
    a=fusion._active_fusion_pair_requirement(size,size*4,args)
    b=fusion._active_fusion_pair_requirement(size*4,size,args)
    assert a==b
    assert a[0]==min(60,max(12,int(np.ceil(.08*size))))
    assert a[1]


def test_partial_side_without_edge_points_passes_all_gates_without_target_transform(tmp_path):
    top,side=faces();args=config()
    assert fusion._mutual_overlap_stats(side,top,.018)['pairs']==0
    assert complementary_faces(top,side,args)['accepted']
    def stats(points):
        return dict(n=len(points), median=np.median(points,axis=0), extent=np.ptp(points,axis=0),
                    pca_axis=np.array([1.,0,0]) if len(points)==len(top) else np.array([0.,0,1.]))
    with mock.patch.object(fusion,'_round_table_plane_correction',return_value=(np.eye(4),dict(applied=True,reason='accepted'))), \
         mock.patch.object(fusion,'_small_translation_registration') as translation, \
         mock.patch.object(fusion,'_rigid_icp_registration') as icp:
        assert fusion._active_side_capture_overlap_ok(top,side,args,'partial_box',
            reference_scene_base_cloud=top,side_scene_base_cloud=side,
            points_from_cloud_hook=lambda c:c,downsample_points_hook=lambda p,v:p)
        targets,_,kept=fusion.register_active_fusion_views(['center','side'],[top,side],[top,side],
            np.eye(4),tmp_path,args,points_from_cloud_hook=lambda c:c,downsample_points_hook=lambda p,v:p,
            transform_cloud_hook=lambda p,T:fusion._apply_T_points(p,T),save_cloud_hook=lambda *_:None)
        assert kept==[True,True]
        assert fusion.diagnose_active_fusion(['center','side'],targets,np.eye(4),tmp_path,args,
            cloud_stats_hook=stats,points_from_cloud_hook=lambda c:c,downsample_points_hook=lambda p,v:p,
            save_cloud_hook=lambda *_:None,transform_cloud_hook=lambda p,T:p)==[True,True]
        shifted=targets[1]+[.3,0.,0.]
        assert fusion.diagnose_active_fusion(['center','side'],[targets[0],shifted],np.eye(4),tmp_path,args,
            cloud_stats_hook=stats,points_from_cloud_hook=lambda c:c,downsample_points_hook=lambda p,v:p,
            save_cloud_hook=lambda *_:None,transform_cloud_hook=lambda p,T:p)==[True,False]
        translation.assert_not_called();icp.assert_not_called()
    np.testing.assert_allclose(targets[1],side,atol=1e-8)
    report=json.loads((tmp_path/'active_fusion_registration.json').read_text())['views'][0]
    assert report['complementary_surface']['accepted']
    np.testing.assert_array_equal(report['target_transform'],np.eye(4))


@pytest.mark.parametrize('change', ['separated','interior','beyond_end','too_deep','crosses_face','parallel','line','scattered'])
def test_plane_evidence_rejects_incompatible_or_unsupported_surfaces(change):
    top,side=faces();rng=np.random.default_rng(10)
    if change=='separated':side[:,1]+=.035
    elif change=='interior':side[:,1]=0.
    elif change=='beyond_end':side[:,0]+=.15
    elif change=='too_deep':side[:,2]-=.4
    elif change=='crosses_face':side[:,2]=np.linspace(.05,.15,len(side))
    elif change=='parallel':side[:,1]=np.linspace(-.02,.02,len(side));side[:,2]=.04
    elif change=='line':side[:,2]=.04
    elif change=='scattered':side=rng.uniform(-.1,.1,(500,3))
    assert not complementary_faces(top,side,config())['accepted']


def test_geometry_requires_explicit_table_success_and_diagnostic_evidence(tmp_path):
    top,side=faces();args=config();args.active_fusion_translation_calib=False
    args.active_fusion_rigid_icp=False
    with mock.patch.object(fusion,'_round_table_plane_correction',return_value=(np.eye(4),dict(applied=False,reason='table_fit_failed'))):
        assert not fusion._active_side_capture_overlap_ok(top,side,args,'partial_box',
            reference_scene_base_cloud=top,side_scene_base_cloud=side,
            points_from_cloud_hook=lambda c:c,downsample_points_hook=lambda p,v:p)
        _,_,kept=fusion.register_active_fusion_views(['center','side'],[top,side],[top,side],np.eye(4),tmp_path,args,
            points_from_cloud_hook=lambda c:c,downsample_points_hook=lambda p,v:p,
            transform_cloud_hook=lambda p,T:p,save_cloud_hook=lambda *_:None)
        assert kept==[True,False]


def test_complementary_fusion_can_be_disabled():
    top,side=faces();args=config();args.active_fusion_complementary_faces=False
    assert complementary_faces(top,side,args)==dict(accepted=False,reason='disabled')


@pytest.mark.parametrize('angle', [0.,35.,110.])
def test_adjacent_face_evidence_is_pose_invariant_and_tolerates_depth_noise(angle):
    from scipy.spatial.transform import Rotation
    top,side=faces();rng=np.random.default_rng(17)
    R=Rotation.from_euler('xyz',[angle,23.,-19.],degrees=True).as_matrix()
    offset=np.array([-.4,.2,.05])
    top=(top+rng.normal(0,.0004,top.shape))@R.T+offset
    side=(side+rng.normal(0,.0004,side.shape))@R.T+offset
    assert complementary_faces(top,side,config())['accepted']
