"""Hardware-free checks for the VLM / observation / grasp handoff."""
import copy
import json
import time
from dataclasses import fields
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from real_nero_grasp.active_grasp_feedback import ActiveGraspFeedback, annotate_fast_feedback_probe
from real_nero_grasp.perception_evidence import build_instance_observation_from_archive, DepthEvidence
from test_active_grasp_feedback import config, contacts, row


def evidence(sufficient=False, x=0.):
    return dict(sufficient=sufficient, regions=[], sweep_unknown_fraction=0. if sufficient else 1.,
                target_points=np.array([[x, 0., 1.]]), target_normals=np.array([[0., 0., -1.]]),
                target_weights=np.ones(1), contact_points=np.array([[x, 0., 1.]]),
                contact_normals=np.array([[0., 0., -1.]]), contact_weights=np.ones(1))


@pytest.mark.parametrize('one_unknown', [False, True])
@pytest.mark.parametrize('after', ['executable_ready', 'occupied_blocked'])
def test_live_flowchart_zero_or_one_side(tmp_path, one_unknown, after):
    import test_active_view_control_flow as control
    args = control.active_args()
    feedback_args = config()
    feedback_args.feedback_min_sides = 0
    feedback_args.feedback_max_attempts = 1
    session = ActiveGraspFeedback(feedback_args)
    session.record_view_attempt = mock.Mock()
    args._active_feedback_session = session
    args.active_grasp_feedback = True
    args.active_side_max_capture_attempts = 1
    candidates = [row(i * .1, False) for i in range(5)]
    for i, candidate in enumerate(candidates):
        candidate.update(reachability_ok=True, feedback_fast_probe=True,
                         feedback_occupied_collision=not (one_unknown and i == 0))
    def update(*a, **kw):
        args.active_side_max_capture_attempts = 1
        session.valid_sides = len(a[5])
        if session.valid_sides:
            candidates[0]['feedback_occupied_collision'] = after == 'occupied_blocked'
            candidates[0]['workflow_preflight_ok'] = after == 'executable_ready'
        with mock.patch('real_nero_grasp.active_grasp_feedback.contact_evidence',
                        side_effect=[evidence(bool(session.valid_sides), i) for i in range(5)]):
            session.assess(candidates, np.eye(4), tmp_path)
        if not session.valid_sides:
            assert session.decision == ('unknown_blind_spot' if one_unknown else 'occupied_blocked')
            assert len(session.targets) == int(one_unknown)
            if one_unknown:
                np.testing.assert_array_equal(session.targets, [[0., 0., 1.]])
    with mock.patch.object(control, 'active_args', return_value=args), \
         mock.patch('real_nero_grasp.active_view._update_grasp_feedback', side_effect=update):
        result, arm, center, _, attempted, mocks = control.ActiveViewControlFlowTest()._run_late_side_rejection(accept_second=True)
    if not one_unknown:
        mocks['_build_active_view_candidates'].assert_not_called()
    assert session.attempts == int(one_unknown)
    assert sum('outbound' in label for label in attempted) == int(one_unknown)
    assert session.decision == (after if one_unknown else 'occupied_blocked')
    assert result.feedback_decision == session.decision
    np.testing.assert_array_equal(arm.q, center)
    session.write_summary(tmp_path)
    saved = json.loads((tmp_path/'feedback/summary.json').read_text())
    assert saved['decision'] == session.decision
    assert saved['occupied_blocked_count'] == (5 if session.decision == 'occupied_blocked' else 4)


def test_archive_switch_and_zero_view_probe(tmp_path):
    masks = {}
    for name, x in [('center', 0.), ('side1', .1)]:
        folder = tmp_path/'multiview_raw'/name
        folder.mkdir(parents=True)
        depth = np.ones((12, 12))
        depth[0, 0] = np.nan
        np.save(folder/'depth_m.npy', depth)
        pose = np.eye(4)
        pose[0, 3] = x
        (folder/'metadata.json').write_text(json.dumps(dict(T_base_camera=pose.tolist(),
            intrinsics=dict(fx=100., fy=100., cx=6., cy=6.))))
        mask = np.zeros(depth.shape, bool)
        mask[3:9, 3:9] = True
        masks[name] = mask
    target, scene, observations = build_instance_observation_from_archive(tmp_path, masks)
    assert len(target) == 72 and len(scene) > len(target)
    assert all(isinstance(v, DepthEvidence) for v in observations)
    assert [v.name for v in observations] == ['center', 'side1']
    args = config()
    args.feedback_min_sides = 0
    session = ActiveGraspFeedback(args)
    session.measured_base, session.observations = target, observations
    with mock.patch('real_nero_grasp.active_grasp_feedback.contact_evidence', return_value=evidence(True)):
        session.assess([row()], np.eye(4), tmp_path/'potato')
    assert session.ready and session.attempts == 0


@pytest.mark.parametrize('inside_finger', [False, True])
def test_local_collision_probe_speed_and_single_endpoint(inside_finger):
    args = config()
    arm = mock.Mock()
    arm.get_tcp2flange_pose.side_effect = lambda pose: pose
    cloud = SimpleNamespace(points=np.empty((0, 3)))
    # Opening is the inner gap, not the distance between finger centerlines.
    z = args.gripper_open_width / 2 + (args.motion_path_open_finger_radius if inside_finger else -.003)
    obstacle = SimpleNamespace(points=np.array([[-.02, 0., z]]))
    tcp = np.zeros(6)
    pre = tcp.copy()
    pre[0] = -.08
    with mock.patch('real_nero_grasp.grasp_geometry.grasp_to_tcp_poses', return_value=(pre, tcp, tcp)), \
         mock.patch('real_nero_grasp.ik_solver._solve_ik_for_flange_pose', return_value=np.zeros(7)) as ik:
        started = time.perf_counter()
        rows = annotate_fast_feedback_probe([row(i*.1) for i in range(12)], arm, args, cloud, obstacle,
                                            np.eye(4), tcp, motion_environment_cloud=obstacle)
        elapsed = time.perf_counter() - started
    assert elapsed < .2
    assert ik.call_count == 1  # Identical endpoint poses share one IK result.
    assert all(call.kwargs['seed_limit'] == 1 for call in ik.call_args_list)
    assert all(r['feedback_occupied_collision'] == inside_finger for r in rows)
    assert all(r['workflow_preflight_ok'] == (not inside_finger) for r in rows)
    assert all(r['feedback_occupied_clearance_m'] == pytest.approx(0. if inside_finger else .003) for r in rows)


@pytest.mark.parametrize('planning_only', [True, False])
def test_fast_probe_skips_full_route_but_final_planning_keeps_it(tmp_path, planning_only):
    import open3d as o3d
    from real_nero_grasp.cli import parse_args
    from real_nero_grasp.grasp_geometry import _axis_vector
    from real_nero_grasp.grasp_workflow import GraspWorkflowHooks, plan_and_maybe_execute_grasp
    with mock.patch('sys.argv', ['test', '--phase', 'grasp', '--calib-json', '/tmp/test.json', '--feedback-fast-probe']):
        args = parse_args()
    args.nero_grasp_refine = True
    target = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(contacts()))
    candidate = row()
    hooks = {f.name: mock.Mock() for f in fields(GraspWorkflowHooks)}
    preflight = mock.Mock(side_effect=lambda rows, *a, **kw: rows)
    hooks.update(axis_vector=_axis_vector,
        get_graspnet_helpers=lambda: (lambda *a, **kw: ({}, None), lambda *a, **kw: ([candidate['grasp']], [candidate])),
        annotate_grasp_candidate_physical_aperture=lambda rows, *a, **kw: rows,
        annotate_grasp_candidate_reachability=lambda rows, *a, **kw: rows,
        annotate_grasp_candidate_workflow_preflight=preflight)
    arm = mock.Mock()
    arm.get_tcp_pose.return_value = np.zeros(6)
    class EndOfPlanning(Exception):
        pass
    hooks['preview_graspnet_pointcloud'].side_effect = EndOfPlanning
    with mock.patch('real_nero_grasp.pointcloud_fusion.save_cloud'), \
         mock.patch('real_nero_grasp.active_grasp_feedback.annotate_fast_feedback_probe', side_effect=lambda rows, *a, **kw: rows) as fast, \
         mock.patch('real_nero_grasp.nero_refinement.refine_failed_candidates', side_effect=lambda rows, *a, **kw: rows) as refine:
        try:
            plan_and_maybe_execute_grasp(arm, args, target, target, np.eye(4), None, None,
                str(tmp_path), {}, planning_only=planning_only, hooks=GraspWorkflowHooks(**hooks))
        except EndOfPlanning:
            assert not planning_only
        assert fast.call_count == int(planning_only)
        assert preflight.call_count == int(not planning_only)
        assert refine.call_count == int(not planning_only)


def test_occupied_center_handoff_is_planning_failure_not_capture_crash(tmp_path):
    from real_nero_grasp.workflow import WorkflowHooks, run_single_grasp, record_workflow_motion, with_workflow_motion
    from real_nero_grasp.types import ActiveViewResult
    args = config()
    args.feedback_min_sides = 0
    arm = mock.MagicMock()
    arm.get_joint_angles.return_value = np.zeros(7)
    manager = mock.MagicMock()
    manager.__enter__.return_value = arm
    captured = (np.zeros((8, 8, 3), np.uint8), object(), object(), str(tmp_path), {'label': 'banana'}, {})
    def active(*a, **kw):
        args._active_feedback_session.decision = 'occupied_blocked'
        args._active_feedback_session.blocked_by_occupied = True
        return ActiveViewResult(captured[1], captured[2], np.eye(4), reason='center_view_only',
                                feedback_decision='occupied_blocked')
    hooks = {f.name: mock.Mock() for f in fields(WorkflowHooks)}
    hooks.update(arm_factory=mock.Mock(return_value=manager),
                 capture_target_cloud_with_retries=mock.Mock(return_value=captured),
                 maybe_clear_obstacles_before_active=mock.Mock(return_value=captured),
                 T_base_camera_from_flange=mock.Mock(return_value=np.eye(4)),
                 run_optional_active_view=active, record_workflow_motion=record_workflow_motion,
                 with_workflow_motion=with_workflow_motion)
    result = run_single_grasp(args, hooks=WorkflowHooks(**hooks))
    assert result.status.value == 'planning_failed'
    assert result.detail == 'occupied_blocked'
    hooks['plan_and_maybe_execute_grasp'].assert_not_called()


@pytest.mark.parametrize('reference', ['table_plane', 'grasp_table_reference_z', 'table_z'])
@pytest.mark.parametrize('height', [-.005, 0., .005, .025])
def test_probe_excludes_tabletop_noise_but_keeps_potato(reference, height):
    args = config()
    args.table_plane = args.grasp_table_reference_z = args.table_z = None
    setattr(args, reference, [0., 0., 1., 0.] if reference == 'table_plane' else 0.)
    arm = mock.Mock()
    arm.get_tcp2flange_pose.side_effect = lambda pose: pose
    cloud = SimpleNamespace(points=np.empty((0, 3)))
    obstacle = SimpleNamespace(points=np.array([[-.02, 0., height]]))
    tcp = np.zeros(6)
    # Put every test point inside a finger; only plane exclusion can clear it.
    tcp[2] = height - (args.gripper_open_width / 2 + args.motion_path_open_finger_radius)
    pre = tcp.copy()
    pre[0] = -.08
    with mock.patch('real_nero_grasp.grasp_geometry.grasp_to_tcp_poses', return_value=(pre, tcp, tcp)), \
         mock.patch('real_nero_grasp.ik_solver._solve_ik_for_flange_pose', return_value=np.zeros(7)):
        result = annotate_fast_feedback_probe([row()], arm, args, cloud, obstacle,
            np.eye(4), tcp, motion_environment_cloud=obstacle)[0]
    assert result['feedback_occupied_collision'] == (height == .025)


@pytest.mark.parametrize('feedback, min_sides', [(True, 0), (True, 1), (False, 0)])
def test_center_only_physical_table_reference(tmp_path, feedback, min_sides):
    import open3d as o3d
    from real_nero_grasp.table_reference import build_table_reference
    x, y = np.meshgrid(np.linspace(-.65, -.25, 40), np.linspace(-.2, .2, 40))
    table = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    target = table[700:780] + [0., 0., .04]
    args = SimpleNamespace(active_view=True, active_side_view_count=2,
        active_grasp_feedback=feedback, feedback_min_sides=min_sides,
        table_z=0., grasp_table_reference_z=0., table_workspace_crop=True)
    for name in ('initial', 'center'):
        folder = tmp_path / 'multiview_raw' / name
        folder.mkdir(parents=True)
        (folder / 'metadata.json').write_text(json.dumps(dict(view_label=name)))
        for kind, points in (('target', target), ('obstacle', table),
                             ('scene', np.vstack([table, target]))):
            cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
            o3d.io.write_point_cloud(str(folder / f'{kind}_base.ply'), cloud)
    if feedback and min_sides == 0:
        report_path = build_table_reference(args, tmp_path, np.eye(4), tmp_path / 'output')
        from pathlib import Path
        report = json.loads(Path(report_path).read_text())
        assert [view['view'] for view in report['views']] == ['initial', 'center']
        assert (tmp_path / 'output/registered_scene.npz').is_file()
    else:
        with pytest.raises(ValueError, match='needs archived side observations'):
            build_table_reference(args, tmp_path, np.eye(4), tmp_path / 'output')


@pytest.mark.parametrize('supported, inconsistent, conflicts, sufficient', [
    (27, 2, 0, True),
    (15, 14, 0, False),
    (28, 0, 1, False),
])
def test_contact_band_multiview_edge_jitter(supported, inconsistent, conflicts, sufficient):
    from real_nero_grasp.perception_evidence import contact_evidence, SUPPORTED, INCONSISTENT, CONFLICT
    band = np.array([[x, y] for x in np.linspace(-.06, -.018, 15)
                     for y in (-.003, .003)])[:29]
    measured = np.vstack([np.column_stack((band, np.full(29, z))) for z in (-.02, .02)])
    states = np.array([SUPPORTED] * supported + [INCONSISTENT] * inconsistent + [CONFLICT] * conflicts)
    def classify(points, *args):
        assert len(points) in (0, 29)
        return states[:len(points)], np.zeros(len(points)), np.zeros(len(points))
    with mock.patch('real_nero_grasp.perception_evidence.classify_prediction', side_effect=classify):
        result = contact_evidence(np.eye(4), measured, np.empty((0, 3)))
    assert result['sufficient'] == sufficient
    for region in result['regions']:
        assert region['points'] == 29
        assert region['supported_fraction'] == pytest.approx(supported / 29)
        assert region['conflict_points'] == conflicts
        assert region['inconsistent_points'] == inconsistent
        assert region['sufficient'] == sufficient


@pytest.mark.parametrize('novel_ratio, kept, accepted, expected', [
    (.64, True, True, [True, False]),
    (.15, True, True, [False, False]),
    (None, True, True, [False, False]),
    (.64, False, True, [False, False]),
    (.64, True, False, [False, False]),
])
def test_novel_side_regenerates_once(tmp_path, novel_ratio, kept, accepted, expected):
    from real_nero_grasp.active_grasp_feedback import FeedbackPlanningSnapshot
    session = ActiveGraspFeedback(config())
    session.measured_base = contacts()
    session.valid_sides = 1
    session.accepted_names = ['center', 'side1'] if accepted else ['center']
    session.assess([row()], np.eye(4), tmp_path)
    (tmp_path / 'multiview_raw').mkdir()
    directory = tmp_path / 'round'
    directory.mkdir()
    if novel_ratio is not None:
        (directory / 'active_fusion_registration.json').write_text(json.dumps(dict(views=[
            dict(name='side1', registration_keep=kept, overlap=dict(novel_source_ratio=novel_ratio))])))
    calls = []
    def probe(arm, args, *a, **kw):
        calls.append(args._feedback_generate)
        rows = session.reuse_rows(np.eye(4))
        if args._feedback_generate:
            rows = session.merge_rows(rows, [row(.1)], np.eye(4))
        for candidate in rows:
            candidate['workflow_preflight_ok'] = True
        return FeedbackPlanningSnapshot(rows, np.eye(4), None, str(directory))
    session.probe_runner = probe
    for _ in range(2):
        session.update(None, None, None, np.eye(4), None, None, {}, tmp_path, directory)
    assert calls == expected
    assert session.generation_calls == expected.count(True)
    assert session._regenerated_views == ({'side1'} if expected[0] else set())


def test_mandatory_side_targets_supported_contact_bands(tmp_path):
    from real_nero_grasp.active_view import _look_at_camera_pose
    from real_nero_grasp.perception_evidence import contact_evidence, SPACE_FREE
    args = config()
    args.feedback_min_sides = 1
    session = ActiveGraspFeedback(args)
    session.measured_base = contacts()
    # A measured, supported band with an already observed free sweep has no unknown targets.
    with mock.patch('real_nero_grasp.perception_evidence.classify_space',
                    side_effect=lambda points, *a: np.full(len(points), SPACE_FREE)):
        result = contact_evidence(np.eye(4), contacts(), np.empty((0, 3)))
        assert result['sufficient'] and len(result['target_points']) == 0
        assert result['contact_points'].shape == (64, 3)
        np.testing.assert_allclose(result['contact_weights'], np.full(64, 1 / 32))
        session.assess([row()], np.eye(4), tmp_path)
        assert not session.ready and len(session.targets) > 0
        assert session.unknown_blind_spot_count == 0
        for sign in (-1, 1):
            assert np.any(np.all(session.normals == [0., 0., sign], axis=1))
        # Nero approach is local +X; overhead is along -X and the wall faces +Z.
        choices = [dict(name=name, score=0., T_base_camera=_look_at_camera_pose(origin, [0., 0., 0.]))
                   for name, origin in [('overhead', [-1., 0., 0.]), ('side', [0., 0., 1.])]]
        ranked = session.rank_views(choices, np.empty((0, 3)))
        assert ranked[0]['name'] == 'side'
        assert ranked[0]['feedback_validation_gain'] > 0.
        session.valid_sides = 1
        session.assess([row()], np.eye(4), tmp_path)
        assert session.ready and len(session.targets) == 0
        session.valid_sides = 0
        blocked = row(passed=False)
        blocked['feedback_occupied_collision'] = True
        session.assess([blocked], np.eye(4), tmp_path)
        assert session.decision == 'occupied_blocked' and len(session.targets) == 0
