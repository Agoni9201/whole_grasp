from types import SimpleNamespace as NS
from unittest import mock
import json

import numpy as np
import open3d as o3d


def cloud(points, colors):
    result = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(points, dtype=float)))
    result.colors = o3d.utility.Vector3dVector(np.asarray(colors, dtype=float))
    return result


def test_active_capture_keeps_matching_rgb_and_identical_legacy_xyz():
    from real_nero_grasp import runtime as r
    source = cloud([[0, 0, 0], [.1, 0, 0], [.2, 0, 0]],
                   [[.9, .1, .2], [.2, .7, .5], [.1, .3, .9]])
    transform = np.eye(4)
    transform[:3, 3] = [.3, 0, .1]
    args = NS(motion_self_filter=True, motion_self_filter_margin=0.)
    capsules = [(np.array([.4, 0, .1]), np.array([.4, 0, .1]), .02, 'test')]
    with mock.patch.object(r, '_motion_self_filter_capsules', return_value=capsules):
        legacy = r.filter_motion_robot_self_points(
            r._points_from_cloud(r.transform_cloud(source, transform)), np.zeros(7), args, 'legacy')
        result = r._active_motion_capture_base(source, transform, np.zeros(7), args, 'rgb')
    np.testing.assert_array_equal(result.points, legacy.astype(float))
    np.testing.assert_array_equal(result.colors, np.asarray(source.colors)[[0, 2]])
    np.testing.assert_array_equal(source.points, [[0, 0, 0], [.1, 0, 0], [.2, 0, 0]])


def test_fused_preview_preserves_both_colors_without_recoloring_inputs():
    from real_nero_grasp.pointcloud_fusion import preview_fused_cloud
    source = cloud([[0, 0, 0], [.1, 0, 0]], [[.2, .4, .6], [.9, .7, .1]])
    args = NS(preview_active_clouds=True, preview_cloud_frame=False)
    draw = mock.Mock()
    preview_fused_cloud(source, source, args, draw_open3d_preview_hook=draw)
    for geometry in draw.call_args.args[0]:
        np.testing.assert_array_equal(geometry.points, source.points)
        np.testing.assert_array_equal(geometry.colors, source.colors)


def test_fused_scene_noise_cleanup_selects_original_xyz_and_rgb(tmp_path):
    from real_nero_grasp.pointcloud_fusion import filter_active_scene_cloud
    from scipy.spatial.transform import Rotation
    x,y=np.meshgrid(np.arange(20)*.005,np.arange(20)*.005)
    table=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
    ghost=np.c_[x[:5,:7].ravel()+.2,y[:5,:7].ravel(),np.full(35,.25)]
    T=np.eye(4);T[:3,:3]=Rotation.from_euler('xyz',[.2,-.3,.1]).as_matrix();T[:3,3]=[.1,.2,.4]
    points=(np.vstack([table,ghost])-T[:3,3])@T[:3,:3]
    colors=np.random.default_rng(0).random(points.shape)
    original=cloud(points,colors)
    target=cloud((np.array([[.03,.03,.025]])-T[:3,3])@T[:3,:3],[[1,1,0]])
    args=NS(motion_compact_noise_filter=True,save_dir=str(tmp_path))
    cleaned=filter_active_scene_cloud(original,target,T,args,'display')
    np.testing.assert_array_equal(cleaned.points,points[:len(table)])
    np.testing.assert_array_equal(cleaned.colors,colors[:len(table)])
    np.testing.assert_array_equal(original.points,points)
    np.testing.assert_array_equal(original.colors,colors)


def test_table_display_keeps_target_rgb_and_existing_geometry(tmp_path):
    from real_nero_grasp.table_reference import build_table_reference
    x, y = np.meshgrid(np.linspace(-.6, -.3, 32), np.linspace(-.2, .2, 32))
    table = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    target = np.c_[np.linspace(-.48, -.42, 20), np.zeros(20), np.full(20, .04)]
    colors = np.c_[np.linspace(.2, .9, 20), np.full(20, .6), np.full(20, .15)]
    for name in ('initial', 'center'):
        folder = tmp_path / 'multiview_raw' / name
        folder.mkdir(parents=True)
        (folder / 'metadata.json').write_text(json.dumps(dict(view_label=name)))
        for kind, pts, rgb in (
            ('scene', np.vstack([table, target]), np.vstack([np.tile([.2, .4, .6], (len(table), 1)), colors])),
            ('obstacle', table, np.tile([.2, .4, .6], (len(table), 1))),
            ('target', target, colors),
        ):
            o3d.io.write_point_cloud(str(folder / f'{kind}_base.ply'), cloud(pts, rgb))
    args = NS(active_view=True, active_side_view_count=0, grasp_table_reference_z=0.,
              table_z=0., motion_compact_noise_filter=True, save_dir=str(tmp_path))
    build_table_reference(args, tmp_path, np.eye(4), tmp_path / 'registered')
    archived = o3d.io.read_point_cloud(str(tmp_path / 'multiview_raw/initial/target_base.ply'))
    with np.load(tmp_path / 'registered/registered_scene.npz') as data:
        np.testing.assert_allclose(data['scene_points'][-40:], np.vstack([target, target]), atol=1e-12)
        np.testing.assert_array_equal(data['scene_colors'][-40:], np.vstack([archived.colors, archived.colors]))
        assert len(data['environment_points']) == len(data['environment_colors'])
