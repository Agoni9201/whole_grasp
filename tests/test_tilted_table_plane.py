"""Physical plane geometry and pipeline regressions; no hardware required."""
import json
import subprocess
import sys
from types import SimpleNamespace as NS
from unittest import mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from real_nero_grasp.table_plane import TablePlane, fit_plane_svd


def tilted():
    return TablePlane.from_plane([np.sin(np.deg2rad(3)), 0., np.cos(np.deg2rad(3)), .008])


def patch(plane):
    x, y = np.meshgrid(np.linspace(-.65, -.25, 40), np.linspace(-.2, .2, 40))
    xy = np.c_[x.ravel(), y.ravel()]
    return np.c_[xy, plane.z_at(xy)]


def transform(points, pose):
    return points @ pose[:3, :3].T + pose[:3, 3]


def test_horizontal_equivalence():
    points = np.random.default_rng(3).normal(size=(100, 3))
    for z in (0., -.008, .08):
        plane = TablePlane.from_table_z(z)
        np.testing.assert_allclose(plane.signed_height(points), points[:, 2] - z, atol=1e-12)
        np.testing.assert_allclose(plane.project(points), np.c_[points[:, :2], np.full(100, z)], atol=1e-12)
        np.testing.assert_allclose(transform(points, plane.T_table_from_base()), points - [0, 0, z], atol=1e-12)
        assert plane.is_horizontal()
        assert plane.signed_height(points[0]) == pytest.approx(points[0, 2] - z, abs=1e-12)
    assert TablePlane.from_args(NS(table_z=.1, grasp_table_reference_z=.2)).d == -.2


@pytest.mark.parametrize('coeffs', [[0, 0, 0, 1], [1, 0, 0, 0], [0, 0, 1, np.nan], [0, 1]])
def test_invalid_planes(coeffs):
    with pytest.raises(ValueError):
        TablePlane.from_plane(coeffs)


def test_registration_preserves_tilt_and_removes_drift():
    from real_nero_grasp.table_reference import fit_table_reference
    plane = tilted()
    points = patch(plane)
    center = np.array([-.45, 0.])
    correction, report = fit_table_reference(points, center, 0., reference_plane=plane)
    np.testing.assert_allclose(correction, np.eye(4), atol=1e-12)
    assert report['reference_plane'] == plane.to_list()
    drift = np.eye(4)
    drift[:3, :3] = Rotation.from_euler('y', 1., degrees=True).as_matrix()
    pivot = np.r_[center, plane.z_at(center)]
    drift[:3, 3] = pivot + [0., 0., .004] - drift[:3, :3] @ pivot
    moved = transform(points, drift)
    correction, report = fit_table_reference(moved, center, 0., reference_plane=plane)
    np.testing.assert_allclose(transform(moved, correction), points, atol=1e-10)
    assert report['tilt_deg'] == pytest.approx(1.)
    target = pivot + [.01, .02, .04]
    np.testing.assert_allclose(transform(transform(target, drift), correction), target, atol=1e-10)


def test_workspace_tilted_crop_bounds_and_snapshot():
    from real_nero_grasp import table_workspace as ws
    from real_nero_grasp.planning_process import config_snapshot
    plane = tilted()
    args = NS(table_plane=plane.to_list(), table_z=0., table_workspace_crop=True)
    target = patch(plane)[700:780] + [0., 0., .04]
    ws.initialize(patch(plane), target, args)
    args.table_workspace_registered = True
    center = np.array([-.45, 0., plane.z_at([-.45, 0.])])
    samples = center + np.array([-.021, -.019, .59, .61])[:, None] * plane.normal
    np.testing.assert_array_equal(ws.keep_mask(samples, args, registered=True), [False, True, True, False])
    limits = ws.bounds(args)
    heights = plane.z_at(args.table_workspace_state['polygon_xy'])
    np.testing.assert_allclose(limits[:, 2], [heights.min()-.02/plane.normal[2], heights.max()+.60/plane.normal[2]])
    assert config_snapshot(args)['table_plane'] == plane.to_list()


def test_collision_and_selected_mesh_clearance():
    import real_nero_single_grasp_runner as runner
    from real_nero_grasp.graspgenx_integration import selected_mesh_table_clearance
    from test_grasp_motion_collision_guard import motion_args, safety_scene
    from real_nero_grasp.collision import _payload_table_clearance
    plane = tilted()
    args = motion_args()
    args.table_plane = plane.to_list()
    args.table_z = args.grasp_table_reference_z = 0.
    args.graspgenx_table_margin = .005
    vertices = np.array([[.1, 0, 0], [-.1, 0, 0]])
    pose = np.eye(4)
    pose[:3, 3] = [-.45, 0., .05]
    world = transform(vertices, pose)
    expected = plane.signed_height(world).min()
    with mock.patch('real_nero_grasp.graspgenx_integration.open_gripper_vertices_tcp', return_value=vertices):
        tcp = [*pose[:3, 3], 0., 0., 0.]
        assert selected_mesh_table_clearance(tcp, tcp, args) == pytest.approx(expected)
        context = runner._motion_context(safety_scene([]), 'target_approach')
        with mock.patch.object(runner, '_motion_robot_capsules', return_value=[]), mock.patch.object(runner, '_tcp_transform_from_joints', return_value=pose):
            result = runner._motion_configuration_metrics(np.zeros(7), context, args)
        assert result['nearest_clearance'] == pytest.approx(expected)
        np.testing.assert_allclose(result['nearest_point_base'], plane.project(world[np.argmin(plane.signed_height(world))]))
    assert _payload_table_clearance(world, 10, args) == pytest.approx(np.percentile(plane.signed_height(world), 10))


@pytest.mark.parametrize('plane', [tilted(), TablePlane.from_table_z(0.)])
def test_worker_local_frame_round_trip(tmp_path, plane):
    from test_graspgenx_mainflow import _args
    from real_nero_grasp.graspgenx_integration import generate_graspgenx_candidates
    args = _args()
    args.table_plane = plane.to_list()
    camera = np.eye(4)
    camera[:3, :3] = Rotation.from_euler('xyz', [.1, .2, .3]).as_matrix()
    camera[:3, 3] = [.1, -.2, .3]
    points = np.tile([.02, .01, .4], (200, 1))
    original_pose = np.eye(4)
    original_pose[:3, 3] = [.02, .01, .25]
    def worker(command, **kwargs):
        request = json.loads((tmp_path / 'graspgenx/request.json').read_text())
        saved = np.load(request['input_npy'])
        if plane.is_horizontal():
            np.testing.assert_allclose(saved, points)
            np.testing.assert_allclose(request['T_base_camera'], camera)
            pose = original_pose
        else:
            table_camera = plane.T_table_from_base() @ camera
            np.testing.assert_allclose(saved, transform(points, table_camera), atol=1e-7)
            np.testing.assert_allclose(request['T_table_camera'], np.eye(4))
            assert request['table_z'] == 0.
            pose = table_camera @ original_pose
            np.testing.assert_allclose(np.asarray(request['T_base_camera']) @ pose, camera @ original_pose, atol=1e-12)
        result = dict(source=f"GraspGenX diffusion, {request['gripper_name']}", candidates=[dict(index=0, pose_camera=pose.tolist(), score=.8, table_safe=True, minimum_table_clearance_m=.02)])
        (tmp_path / 'graspgenx/candidates.json').write_text(json.dumps(result))
    result = generate_graspgenx_candidates(NS(points=points), camera, args, tmp_path, runner=worker, proposal_only=True)
    np.testing.assert_allclose(result['candidates'][0]['pose_camera'], original_pose, atol=1e-12)


def test_offline_calibration(tmp_path):
    plane = tilted()
    points = patch(plane)[[0, 39, 1560, 1599, 820]]
    fitted, rms, residuals = fit_plane_svd(points)
    np.testing.assert_allclose(fitted.to_list(), plane.to_list(), atol=1e-12)
    assert rms < 1e-12
    assert max(abs(residuals)) < 1e-12
    path = tmp_path / 'points.json'
    path.write_text(json.dumps(points.tolist()))
    result = subprocess.run([sys.executable, 'scripts/calibrate_table_plane.py', '--points-json', str(path)], check=True, capture_output=True, text=True)
    assert 'Tilt: 3.000000' in result.stdout
    assert 'table_plane:' in result.stdout
    with pytest.raises(ValueError, match='non-collinear'):
        fit_plane_svd([[0, 0, 0], [1, 0, 0], [2, 0, 0]])


def test_cli_yaml_and_override(tmp_path, monkeypatch):
    from real_nero_grasp.cli import parse_args
    plane = tilted()
    path = tmp_path / 'pipeline.yaml'
    path.write_text('grasp:\n  table_plane: ' + json.dumps(plane.to_list()) + '\n  table_z: -0.005\n')
    monkeypatch.setattr(sys, 'argv', ['runner', '--config', str(path), '--calib-json', 'unused', '--active-view', '--table-workspace-crop'])
    args = parse_args()
    np.testing.assert_allclose(args.table_plane, plane.to_list())
    assert args.table_z == -.005
    monkeypatch.setattr(sys, 'argv', ['runner', '--config', str(path), '--calib-json', 'unused', '--table-plane=0,0,2,.02'])
    assert parse_args().table_plane == [0., 0., 1., .01]


def test_live_calibration_reads_measured_joints_only(monkeypatch):
    from scripts.calibrate_table_plane import live_points
    robot = mock.Mock()
    robot.get_joint_angles.return_value = NS(msg=[.1] * 7)
    sdk = NS(AgxArmFactory=NS(create_arm=lambda _: robot), create_agx_arm_config=lambda **kw: kw)
    monkeypatch.setitem(sys.modules, 'pyAgxArm', sdk)
    monkeypatch.setattr('builtins.input', lambda _: '')
    pose = np.eye(4)
    pose[:3, 3] = [.1, .2, .3]
    args = NS(count=4, contact='tcp', channel='can0', interface='socketcan', firmware='v112')
    with mock.patch('real_nero_grasp.collision._tcp_transform_from_joints', return_value=pose) as fk:
        np.testing.assert_allclose(live_points(args), np.tile(pose[:3, 3], (4, 1)))
        np.testing.assert_allclose(fk.call_args.args[0], [.1] * 7)
    assert [call[0] for call in robot.method_calls] == ['connect', *(['get_joint_angles'] * 4), 'disconnect']


def test_registered_worker_report_keeps_physical_plane(tmp_path):
    import open3d as o3d
    from real_nero_grasp.table_reference import build_table_reference
    plane = tilted()
    points = patch(plane)
    target = points[700:780] + [0., 0., .04]
    args = NS(table_plane=plane.to_list(), table_z=-.005, grasp_table_reference_z=-.008,
              active_view=True, active_side_view_count=0, table_workspace_crop=True)
    for name in ('initial', 'center'):
        folder = tmp_path / 'capture/multiview_raw' / name
        folder.mkdir(parents=True)
        (folder / 'metadata.json').write_text(json.dumps(dict(view_label=name)))
        for kind, values in (('target', target), ('obstacle', points), ('scene', np.vstack([points, target]))):
            cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(values))
            o3d.io.write_point_cloud(str(folder / f'{kind}_base.ply'), cloud)
    report_path = build_table_reference(args, tmp_path / 'capture', np.eye(4), tmp_path / 'output')
    report = json.loads(open(report_path).read())
    np.testing.assert_allclose(report['physical_table_plane_base'], plane.to_list())
    for view in report['views']:
        np.testing.assert_allclose(view['T_registration'], np.eye(4), atol=1e-12)
    np.testing.assert_allclose(report['table_workspace_state']['physical_table_plane_base'], plane.to_list())


def test_tilted_adapter_uses_base_geometry(monkeypatch):
    from genx_adapter.data import scene_geometry
    from genx_adapter.obs_features import compute_z_obs
    from tools.genx_adapter_inference import DenoisingAdapter
    plane = tilted()
    worker = DenoisingAdapter.__new__(DenoisingAdapter)
    worker.camera = plane.T_base_from_table()
    worker.physical_camera = plane.T_base_from_table()
    worker.table_plane = np.asarray(plane.to_list(), dtype=float)
    worker.table_normal = plane.normal
    worker.table = (-plane.d, .005)
    worker.environment = patch(plane) + np.asarray(plane.normal) * .03
    worker.input_points = np.array([[0., 0., .04], [.01, 0., .04], [0., .01, .04]])
    worker.joints = np.zeros(7)
    worker.limits = np.tile([-1., 1.], (7, 1))
    worker.adapter = object()
    worker.needs_local_geo = False
    worker.online_guidance = False
    worker.scene_geometry = mock.Mock(wraps=scene_geometry)
    worker.compute_z_obs = compute_z_obs
    worker.report = dict(passes=[])
    worker.begin_pass([-.45, 0., .1])
    call = worker.scene_geometry.call_args.args
    np.testing.assert_allclose(call[1][:3, 3], transform(np.array([-.45, 0., .1]), worker.camera))
    np.testing.assert_allclose(call[2], plane.normal)
    assert call[3] == -plane.d
    assert worker.geometry.shape == (84,)
