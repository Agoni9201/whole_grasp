from unittest import mock

import numpy as np
import pytest

from real_nero_grasp.active_grasp_feedback import ActiveGraspFeedback
from real_nero_grasp.perception_evidence import (
    SPACE_UNKNOWN, SPACE_FREE, SPACE_OCCUPIED, DepthEvidence,
    classify_space, contact_evidence, transform, visible_validation_gain,
)
from test_active_grasp_feedback import config, contacts, plane, row


EMPTY = np.empty((0, 3))


def test_classify_space_geometry_and_occupied_precedence():
    points = np.array([[0., 0., 1.], [0., 0., .9], [0., 0., 1.1], [10., 0., 1.], [0., 0., -1.]])
    expected = [SPACE_OCCUPIED, SPACE_FREE, SPACE_UNKNOWN, SPACE_UNKNOWN, SPACE_UNKNOWN]
    np.testing.assert_array_equal(classify_space(points, [plane(mask=False)]), expected)
    assert classify_space(points[:1], [plane(1.2), plane()])[0] == SPACE_OCCUPIED
    assert classify_space(points[:1], [plane(), plane(1.2)])[0] == SPACE_OCCUPIED
    assert np.all(classify_space(points, [plane(0.)]) == SPACE_UNKNOWN)
    pose = np.eye(4)
    pose[:3, 3] = [1., 2., 3.]
    view = plane()
    view.T_base_camera = pose
    np.testing.assert_array_equal(classify_space(transform(points, pose), [view]), expected)


def test_no_prediction_emits_contact_and_sweep_targets():
    evidence = contact_evidence(np.eye(4), EMPTY, EMPTY)
    assert not evidence['sufficient']
    assert evidence['sweep_unknown_fraction'] == 1.
    assert len(evidence['regions']) == 2
    normals = evidence['target_normals']
    assert np.any(np.all(normals == [0, 0, -1], axis=1))
    assert np.any(np.all(normals == [0, 0, 1], axis=1))
    assert np.any(normals[:, 0] < 0)  # Additional approach/closing corridor targets.
    assert np.all(evidence['target_weights'] > 0)


def test_sweep_gate_is_opt_in_and_free_corridor_needs_no_targets():
    tcp = np.eye(4)
    tcp[2, 3] = 1.
    measured = contacts() + tcp[:3, 3]
    legacy = contact_evidence(tcp, measured, EMPTY)
    assert legacy['sufficient'] and legacy['sweep_unknown_fraction'] == 1.
    assert not contact_evidence(tcp, measured, EMPTY, max_sweep_unknown_fraction=0.)['sufficient']
    free = contact_evidence(tcp, measured, EMPTY, [plane(1.5)])
    assert free['sweep_unknown_fraction'] == 0.


def test_intrinsics_and_self_mask_visibility():
    intrinsics = dict(fx=100., fy=100., cx=50., cy=30., width=100, height=60)
    points = np.array([[0., 0., 1.], [.55, 0., 1.]])
    normals = -points / np.linalg.norm(points, axis=1, keepdims=True)
    assert visible_validation_gain(np.eye(4), points, normals, [1., 1.], EMPTY) == pytest.approx(1.)
    assert visible_validation_gain(np.eye(4), points, normals, [1., 1.], EMPTY,
                                   intrinsics=intrinsics) == pytest.approx(.5)
    mask = np.zeros((60, 100), np.uint8)
    mask[30, 50] = 255
    assert visible_validation_gain(np.eye(4), points, normals, [1., 1.], EMPTY,
                                   intrinsics=intrinsics, self_mask=mask) == 0.
    assert visible_validation_gain(np.eye(4), points[:1], normals[:1], [1.], [[0., 0., .5]],
                                   intrinsics=intrinsics) == 0.


@pytest.mark.parametrize('reverse', [False, True])
def test_voxels_keep_max_quality_weight_and_its_normal(tmp_path, reverse):
    session = ActiveGraspFeedback(config())
    low, high = row(), row(.1)
    low['raw_score'] = .1
    high.pop('raw_score')
    high['generator_score'] = .9
    rows = [low, high]
    evidence = [dict(sufficient=False, regions=[], target_points=np.array([[.001, .001, .001]]),
                     target_normals=np.array([normal]), target_weights=np.array([1.]))
                for normal in ([1., 0., 0.], [0., 1., 0.])]
    if reverse:
        rows.reverse()
        evidence.reverse()
    with mock.patch('real_nero_grasp.active_grasp_feedback.contact_evidence', side_effect=evidence):
        session.assess(rows, np.eye(4), tmp_path)
    np.testing.assert_allclose(session.weights, [1.])
    np.testing.assert_array_equal(session.normals, [[0., 1., 0.]])


@pytest.mark.parametrize('min_sides', [0, 1, 2])
def test_adaptive_side_requirement(tmp_path, min_sides):
    args = config()
    args.feedback_min_sides = min_sides
    session = ActiveGraspFeedback(args)
    session.measured_base = contacts()
    for sides in range(3):
        session.valid_sides = sides
        session.assess([row()], np.eye(4), tmp_path)
        assert session.ready == (sides >= min_sides)
    session.assess([row(passed=False)], np.eye(4), tmp_path)
    assert not session.ready


@pytest.mark.parametrize('flags, expected', [([], 1), (['--grasp-required-view-count', '1'], 0),
    (['--feedback-min-sides', '0'], 0), (['--grasp-required-view-count', '3'], 2)])
def test_feedback_cli_without_mgpc(flags, expected):
    from real_nero_grasp.cli import parse_args
    with mock.patch('sys.argv', ['test', '--phase', 'grasp', '--calib-json', '/tmp/test.json',
            '--active-view', '--grasp-generator', 'graspgenx', '--grasp-table-reference-z', '0',
            '--active-grasp-feedback', *flags]):
        args = parse_args()
    assert not args.mgpc
    assert ActiveGraspFeedback(args).min_sides == expected
    assert args.grasp_required_view_count == expected + 1


def test_ranking_passes_observed_intrinsics():
    session = ActiveGraspFeedback(config())
    session.observations = [plane()]
    with mock.patch('real_nero_grasp.active_grasp_feedback.visible_validation_gain', return_value=0.) as gain:
        session.rank_views([dict(T_base_camera=np.eye(4))], EMPTY)
    assert gain.call_args.kwargs['intrinsics'] == dict(fx=50., fy=50., cx=32., cy=32., width=64, height=64)


@pytest.mark.parametrize('min_sides', [0, 1, 2])
def test_live_feedback_loop_respects_min_sides(min_sides):
    from types import SimpleNamespace
    import test_active_view_control_flow as control
    args = control.active_args()
    session = SimpleNamespace(ready=False, expired=False, valid_sides=0, min_sides=min_sides,
        attempts=0, targets=EMPTY, write_summary=lambda *_: None,
        record_view_attempt=lambda *_: None, rank_views=lambda candidates, *_: candidates)
    args._active_feedback_session = session
    args.active_grasp_feedback = True

    def update(*a, **kw):
        args.active_side_max_capture_attempts = 2
        session.valid_sides = len(a[5])
        session.ready = session.valid_sides >= min_sides

    with mock.patch.object(control, 'active_args', return_value=args), \
         mock.patch('real_nero_grasp.active_view._update_grasp_feedback', side_effect=update):
        result, arm, center_q, _, attempted, _ = control.ActiveViewControlFlowTest()._run_late_side_rejection(
            accept_second=True)
    assert session.attempts == min_sides
    assert sum('outbound' in label for label in attempted) == min_sides
    assert session.ready
    assert result.kept_view_count == min_sides + 1
    np.testing.assert_array_equal(arm.q, center_q)
