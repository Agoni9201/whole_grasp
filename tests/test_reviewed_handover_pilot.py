"""Held-out grasp separation and honest temporal action scoring."""
import pytest

from tools.evaluate_reviewed_handover import check_separation,classification,action_episodes,is_primary


def test_same_physical_grasp_cannot_be_called_an_independent_test():
    train=[dict(split='train',physical_grasp_group='same',source_sha256='a')]
    test=dict(split='test_candidate',physical_grasp_group='same',source_sha256='b')
    with pytest.raises(ValueError,match='different physical grasps'):
        check_separation(train,test)
    test['physical_grasp_group']='new'
    check_separation(train,test)
    test['source_sha256']='a'
    with pytest.raises(ValueError,match='Copied'):
        check_separation(train,test)


def test_pose_fault_and_hold_windows_do_not_enter_primary_binary_metrics():
    rows=[dict(use='primary_action',evaluation_stratum='primary_offline_action',binary_target=1),
          dict(use='primary_action',evaluation_stratum='pose_fault_diagnostic',binary_target=0),
          dict(use='hold_no_pull_separate',evaluation_stratum='primary_offline_action',binary_target='')]
    primary=[row for row in rows if is_primary(row)]
    assert len(primary)==1
    result=classification(primary,[.9],.8)
    assert result['true_positive']==1 and result['false_positive']==0
    assert result['false_positive_rate'] is None


def test_unassessed_short_action_is_not_counted_as_success():
    annotation=dict(intervals=[dict(label='BUMP_PUSH',start_monotonic=10.)])
    result=action_episodes(annotation,[],[],.8,.3)[0]
    assert result['eligible_windows']==0 and result['any_high'] is None
    assert result['sustained_high'] is None


def test_short_spike_or_missing_history_does_not_become_sustained_confirmation():
    annotation=dict(intervals=[dict(label='TAKE_PULL',start_monotonic=10.)])
    rows=[dict(annotation_interval=1,monotonic=t) for t in [11.2,11.3,11.8,11.9]]
    result=action_episodes(annotation,rows,[.9]*4,.8,.3)[0]
    assert result['any_high'] is True and result['sustained_high'] is False
    rows=[dict(annotation_interval=1,monotonic=t) for t in [11.2,11.35,11.5,11.65]]
    result=action_episodes(annotation,rows,[.9]*4,.8,.3)[0]
    assert result['sustained_high'] is True
    assert result['confirmation_latency_seconds']==pytest.approx(1.5)
