import hashlib
import json
from types import SimpleNamespace as NS

import numpy as np
import open3d as o3d
import pytest
from scipy.spatial.transform import Rotation

from real_nero_grasp import table_workspace as workspace
from real_nero_grasp.types import UnsafeMotionTarget


def table():
    x, y = np.meshgrid(np.linspace(-.70, -.20, 40), np.linspace(-.25, .25, 40))
    return np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]


def target():
    return np.c_[np.linspace(-.48, -.42, 80), np.zeros(80), np.full(80, .035)]


def cloud(points):
    result = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    result.paint_uniform_color([.2, .4, .6])
    return result


def args(tmp_path):
    return NS(table_workspace_crop=True, table_workspace_margin=.02,
              save_dir=str(tmp_path), motion_environment_map_z_above_table=.6,
              active_path_scene_voxel=.005, active_path_obstacle_cap=50000,
              motion_path_scene_voxel=.005, motion_path_obstacle_cap=50000,
              motion_path_fail_on_obstacle_cap=True)


def test_connected_visible_table_excludes_disconnected_coplanar_background(tmp_path):
    config = args(tmp_path)
    furniture = table() + [1.5, 0, 0]
    workspace.initialize(np.vstack([table(), furniture]), target(), config)
    points = np.array([[-.45, 0, 0], [-.45, 0, .1], [1.05, 0, 0], [-.45, 0, -.5]])
    np.testing.assert_array_equal(workspace.keep_mask(points, config, registered=True), [True, True, False, False])
    assert config.table_workspace_state['physical_table_z_m'] == 0.
    assert config.table_workspace_state['support_points'] == len(table())


def test_camera_coordinates_colors_and_object_height_survive_crop(tmp_path):
    config = args(tmp_path)
    rotation = Rotation.from_euler('xyz', [.2, -.4, .7]).as_matrix()
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation, [.1, -.2, .5]
    scene_base = np.vstack([table(), target(), [[1., 0, .1], [-.45, 0, -.4]]])
    scene = cloud((scene_base - transform[:3, 3]) @ rotation)
    obj = cloud((target() - transform[:3, 3]) @ rotation)
    before = np.asarray(scene.points).copy()
    a, b, _ = workspace.crop_capture(obj, scene, scene, transform, config, 'initial')
    reconstructed = np.asarray(a.points) @ rotation.T + transform[:3, 3]
    np.testing.assert_allclose(reconstructed, target(), atol=1e-12)
    assert len(b.points) == len(table()) + len(target())
    np.testing.assert_array_equal(scene.points, before)
    assert len(b.colors) == len(b.points)
    assert np.allclose(b.colors, [.2, .4, .6])
    events = (tmp_path / 'table_workspace/crop_events.jsonl').read_text()
    assert json.loads(events)['counts']['scene']['removed'] == 2


def test_bad_plane_or_target_truncation_has_no_uncropped_fallback(tmp_path):
    config = args(tmp_path)
    with pytest.raises(UnsafeMotionTarget, match='plane is not verified'):
        workspace.initialize(np.zeros((10, 3)), target(), config)
    workspace.initialize(table(), target(), config)
    other = cloud(target() + [2, 0, 0])
    with pytest.raises(UnsafeMotionTarget, match='truncate'):
        workspace.crop_capture(other, cloud(table()), None, np.eye(4), config, 'bad_side')
    with pytest.raises(UnsafeMotionTarget, match='unavailable'):
        workspace.crop_points(table(), args(tmp_path))


def test_crop_precedes_both_obstacle_caps_and_crosses_worker_snapshot(tmp_path):
    from real_nero_grasp.nbv_geometry import _active_motion_scene_points
    from real_nero_grasp.collision import _bounded_motion_points
    from real_nero_grasp.planning_process import config_snapshot
    config = args(tmp_path)
    workspace.initialize(table(), target(), config)
    config.active_path_obstacle_cap = config.motion_path_obstacle_cap = 2000
    outside = np.c_[np.linspace(1, 2, 5000), np.zeros(5000), np.full(5000, .1)]
    points = np.vstack([table(), outside])
    copied = NS(**config_snapshot(config))
    for checked in (_active_motion_scene_points(target(), points, copied), _bounded_motion_points(points, copied)):
        assert len(checked) < 2000
        assert checked[:, 0].max() < 0


def test_inside_collision_and_zero_table_guard_remain_active(tmp_path):
    from real_nero_grasp.collision import _active_robot_path_metrics, assert_table_guard_target_tcp
    config = args(tmp_path)
    workspace.initialize(table(), target(), config)
    def capsule_at(position):
        return lambda *_: [(np.asarray(position), np.asarray(position), .01, 'finger')]
    inside = np.array([[-.45, 0, .1]])
    outside = np.array([[1., 0, .1]])
    metrics = _active_robot_path_metrics(np.zeros(7), np.zeros(7), inside, config,
                                         active_robot_capsules_hook=capsule_at(inside[0]))
    assert metrics['nearest_clearance'] < 0
    metrics = _active_robot_path_metrics(np.zeros(7), np.zeros(7), outside, config,
                                         active_robot_capsules_hook=capsule_at(outside[0]))
    assert metrics['nearest_clearance'] == float('inf')
    config.table_guard_enable = True
    config.table_z = config.table_tcp_clearance = config.table_tool_bottom_offset = 0.
    with pytest.raises(UnsafeMotionTarget, match='table guard'):
        assert_table_guard_target_tcp([-.45, 0, -.001, 0, 0, 0], config, 'test')


@pytest.mark.parametrize('extra', [[], ['--active-view'], ['--active-view', '--grasp-table-reference-z', '.1'], ['--active-view', '--grasp-table-reference-z', '0', '--no-active-center-first'],
    ['--active-view', '--grasp-table-reference-z', '-0.008', '--table-z', '0'],
    ['--active-view', '--grasp-table-reference-z', 'nan', '--table-z', 'nan']])
def test_cli_requires_matching_finite_table_and_active_view(monkeypatch, extra):
    from real_nero_grasp.cli import parse_args
    monkeypatch.setattr('sys.argv', ['runner', '--calib-json', 'unused', '--table-workspace-crop'] + extra)
    with pytest.raises(SystemExit):
        parse_args()


@pytest.mark.parametrize('reference_z', [0., -.008])
def test_registered_raw_archives_use_same_footprint_and_keep_compact_noise_filter(tmp_path, reference_z):
    from real_nero_grasp.table_reference import build_table_reference
    config = args(tmp_path)
    config.active_view, config.active_side_view_count = True, 1
    config.grasp_table_reference_z = config.table_z = reference_z
    config.motion_compact_noise_filter = True
    x, y = np.meshgrid(np.arange(4) * .005, np.arange(3) * .005)
    ghost = np.c_[x.ravel(), y.ravel(), np.full(12, .20)] + [-.60, .12, 0]
    outside = np.array([[.8, 0, .1], [-.45, 0, -.4]])
    original = {}
    for name in ('initial', 'center', 'side1'):
        folder = tmp_path / 'capture/multiview_raw' / name
        folder.mkdir(parents=True)
        (folder / 'metadata.json').write_text(json.dumps(dict(view_label=name)))
        environment = np.vstack([table(), outside, ghost if name == 'initial' else ghost[:0]])
        for kind, points in (('scene', np.vstack([environment, target()])), ('obstacle', environment), ('target', target())):
            path = folder / f'{kind}_base.ply'
            o3d.io.write_point_cloud(str(path), cloud(points))
            original[path] = hashlib.sha256(path.read_bytes()).hexdigest()
    report_path = build_table_reference(config, tmp_path / 'capture', np.eye(4), tmp_path / 'output')
    with np.load(tmp_path / 'output/registered_scene.npz') as data:
        for key in ('map_hard_environment_base', 'map_uncertain_environment_base', 'environment_points', 'scene_points'):
            assert workspace.keep_mask(data[key], config, registered=True).all()
        assert data['environment_points'][:, 2].max() < .01
        assert len(data['environment_points']) == len(data['environment_colors'])
    assert json.loads(open(report_path).read())['table_workspace_state']['physical_table_z_m'] == reference_z
    np.testing.assert_allclose(workspace.bounds(config)[:, 2], [reference_z-.020, reference_z+.60])
    for path, sha in original.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha


@pytest.mark.parametrize('reference_z', [0., -.008])
def test_workspace_state_returns_from_numerical_table_worker(tmp_path, monkeypatch, reference_z):
    from real_nero_grasp.cli import parse_args
    from real_nero_grasp.planning_process import close_planning_process
    from real_nero_grasp.table_reference import prepare_table_referenced_scene
    monkeypatch.setattr('sys.argv', ['runner', '--calib-json', 'unused', '--active-view',
                                     '--active-side-view-count', '0', '--grasp-table-reference-z', str(reference_z),
                                     '--table-z', str(reference_z),
                                     '--table-workspace-crop', '--motion-compact-noise-filter'])
    config = parse_args()
    config.save_dir = str(tmp_path)
    for name in ('initial', 'center'):
        folder = tmp_path / 'capture/multiview_raw' / name
        folder.mkdir(parents=True)
        (folder / 'metadata.json').write_text(json.dumps(dict(view_label=name)))
        for kind, points in (('scene', np.vstack([table(), target()])), ('obstacle', table()), ('target', target())):
            o3d.io.write_point_cloud(str(folder / f'{kind}_base.ply'), cloud(points))
    close_planning_process()
    try:
        result = prepare_table_referenced_scene(config, cloud(target()), cloud(table()), np.eye(4), tmp_path / 'capture')
        assert config.table_workspace_registered
        assert config.table_workspace_state['frame_id'] == 'base_link'
        assert config.table_workspace_state['physical_table_z_m'] == reference_z
        assert workspace.keep_mask(result[-1].hard_environment_base, config, registered=True).all()
        registered_target=np.asarray(result[0].points) @ result[2][:3, :3].T + result[2][:3, 3]
        np.testing.assert_allclose(registered_target[:, 2], target()[:, 2] + reference_z, atol=1e-6)
    finally:
        close_planning_process()


def test_registered_height_crop_and_bounds_follow_negative_table_reference(tmp_path):
    config=args(tmp_path)
    config.table_z=-.008
    shift=np.array([0.,0.,config.table_z])
    workspace.initialize(table()+shift, target()+shift, config)
    config.table_workspace_registered=True
    # Probe both vertical boundaries: an origin-based crop would keep/reject
    # different points even though all have the same XY inside the footprint.
    points=np.array([[-.45,0,z] for z in [-.029,-.027,-.008,.591,.593]])
    np.testing.assert_array_equal(workspace.keep_mask(points,config,registered=True),[False,True,True,True,False])
    np.testing.assert_allclose(workspace.bounds(config)[:,2],[-.028,.592])
