"""Only contradicted RGB-D observations are removed from planner obstacles."""
import numpy as np
import pytest

from real_nero_grasp.gripper_fringe import filter_views
from real_nero_grasp.multiview_residual import residual_keep_masks


def observation(name, shift, surface=.8):
    T = np.eye(4)
    T[0, 3] = shift
    depth = np.full((80, 120), surface, dtype=np.float32)
    return dict(name=name, transform=T, intrinsics=np.array([100., 100., 60., 40.]),
                depth=depth, low=depth.copy(), high=depth.copy(), stable=np.ones(depth.shape, bool),
                self_mask=np.zeros(depth.shape, bool), protected=np.zeros(depth.shape, bool),
                fringe_distance=np.full(depth.shape, 200., dtype=np.float32))


def inputs():
    obs = [observation('initial', 0., .45), observation('center', .08), observation('side1', -.08)]
    ghost = np.array([[0., 0., .45], [.003, 0., .45], [0., .003, .45]])
    table = np.array([[.1, .1, 0.]])
    points = np.vstack([ghost, table])
    return obs, points, np.array([[.2, .1, .45]])


def run(obs, points, target):
    return residual_keep_masks([points]+[np.empty((0, 3)) for _ in obs[1:]],
                               obs, target, [0., 0., 1., 0.])


def test_removes_residual_outside_finger_roi_and_near_depth_limit_before_fusion():
    obs, points, target = inputs()
    source = points.copy()
    legacy, _ = filter_views([points, np.empty((0, 3)), np.empty((0, 3))], obs, target,
                            table_plane=[0., 0., 1., 0.], multiview_residual=False)
    assert legacy[0].all()  # More than 100 px from fingers and deeper than .35 m.
    masks, report = filter_views([points, np.empty((0, 3)), np.empty((0, 3))], obs, target,
                                table_plane=[0., 0., 1., 0.])
    assert masks[0].tolist() == [False, False, False, True]
    assert report['source_views'][0]['residual_additional_removed_points'] == 3
    assert report['multiview_residual']['removed_points'] == 3
    np.testing.assert_array_equal(source, points)


@pytest.mark.parametrize('kind', ['occluded', 'depth_hole', 'self_mask', 'outside_image', 'repeated_pose', 'supported'])
def test_unknown_occluded_and_independently_supported_regions_stay(kind):
    obs, points, target = inputs()
    if kind == 'occluded':
        obs[1]['low'][:] = obs[1]['high'][:] = .30
    elif kind == 'depth_hole':
        obs[1]['stable'][:] = False
    elif kind == 'self_mask':
        # Stable support is constructed by load_observation excluding self mask.
        obs[1]['stable'][:] = False
        obs[1]['self_mask'][:] = True
    elif kind == 'outside_image':
        obs[1]['transform'][0, 3] = 10.
    elif kind == 'repeated_pose':
        obs[2]['transform'] = obs[1]['transform'].copy()
    else:
        obs[1]['low'][:] = obs[1]['high'][:] = .45
        obs.append(observation('side2', .16))
    masks, _ = run(obs, points, target)
    assert masks[0].all()


def test_keeps_target_table_and_long_thin_structure():
    obs, points, target = inputs()
    masks, _ = run(obs, points, points[:3])
    assert masks[0].all()
    wire = np.c_[np.linspace(-.05, .05, 21), np.zeros(21), np.full(21, .45)]
    masks, _ = run(obs, np.vstack([wire, points[-1:]]), target)
    assert masks[0].all()


def test_repeated_rows_get_same_decision_and_complete_source_is_never_emptied():
    obs, points, target = inputs()
    masks, _ = run(obs, np.repeat(points, 2, axis=0), target)
    assert masks[0].tolist() == [False]*6 + [True]*2
    masks, audit = run(obs, points[:3], target)
    assert masks[0].all() and audit['source_views'][0]['all_removal_refused']


def test_missing_source_observation_is_not_evidence():
    obs, points, target = inputs()
    obs[0] = None
    masks, _ = run(obs, points, target)
    assert masks[0].all()


def test_old_raw_target_union_cannot_protect_a_contradicted_obstacle_from_cleanup():
    obs, points, current_target = inputs()
    views = [points, np.empty((0, 3)), np.empty((0, 3))]
    old_union = np.vstack([current_target, points[:3]])
    old_masks, _ = filter_views(views, obs, old_union, table_plane=[0., 0., 1., 0.])
    assert old_masks[0].all()
    current_masks, audit = filter_views(views, obs, old_union, table_plane=[0., 0., 1., 0.],
                                       residual_target_base=current_target)
    assert current_masks[0].tolist() == [False, False, False, True]
    assert audit['source_views'][0]['residual_additional_removed_points'] == 3


def test_cli_can_disable_residual_pass_without_disabling_other_filtering(monkeypatch):
    from real_nero_grasp.cli import parse_args
    monkeypatch.setattr('sys.argv', ['runner', '--calib-json', 'unused.json'])
    assert parse_args().motion_multiview_residual_filter
    monkeypatch.setattr('sys.argv', ['runner', '--calib-json', 'unused.json', '--no-motion-multiview-residual-filter'])
    assert not parse_args().motion_multiview_residual_filter
