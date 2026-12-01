"""Receiving-region qualification must not depend on left/right classification."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from handoff.fusion_observer import visual_evidence
from handoff.local_model_trial import LocalTrialPolicy,NAMES


def hand(side='Right',score=.99,center=.5):
    points=np.zeros((21,3));points[:,:2]=[center,.5]
    points[5,0]=center-.06;points[17,0]=center+.06
    points[4,:2]=[center-.02,.48];points[8,:2]=[center+.02,.48]
    return NS(handedness=side,handedness_score=score,landmarks_normalized=points,
              landmarks_pixel=np.rint(points[:,:2]*[1279,719]).astype(int))


@pytest.mark.parametrize('side,score',[('Left',.78),('Right',.95),('Right',.67),('Unknown',float('nan'))])
def test_roi_accepts_valid_hand_independent_of_side_and_classification_confidence(side,score):
    v=visual_evidence([hand(side,score)],(720,1280),[.4,.35,.6,.65],'Any')
    assert v['visible'] and v['in_roi'] and not v['clear']
    assert v['receiver_side']=='Any' and v['region_candidate_count']==1 and not v['rejected']


def test_outside_hand_never_competes_but_two_hands_touching_roi_are_ambiguous():
    v=visual_evidence([hand('Left',.6),hand('Left',.98,.85)],(720,1280),[.4,.35,.6,.65])
    assert v['visible'] and v['in_roi'] and v['region_candidate_count']==1
    for second in (hand('Left',.99,.55),hand('Right',.99,.65)):
        v=visual_evidence([hand(),second],(720,1280),[.4,.35,.6,.65])
        assert not v['visible'] and not v['in_roi'] and v['region_ambiguous'] and not v['clear']


@pytest.mark.parametrize('fault',['tiny_palm','offscreen','bad_shape','nonfinite'])
def test_ignoring_side_keeps_landmark_geometry_quality_and_ambiguous_region_guards(fault):
    bad=hand('Left',.3)
    if fault=='tiny_palm':bad.landmarks_normalized[5,:2]=bad.landmarks_normalized[17,:2]
    if fault=='offscreen':bad.landmarks_normalized[8,0]=1.1
    if fault=='bad_shape':bad.landmarks_normalized=bad.landmarks_normalized[:2]
    if fault=='nonfinite':bad.landmarks_normalized[0,0]=np.nan
    v=visual_evidence([hand(),bad],(720,1280),[.4,.35,.6,.65])
    assert v['region_ambiguous'] and not v['visible'] and not v['clear'] and v['rejected']


def test_only_finger_candidate_in_roi_qualifies_empty_roi_remains_clear():
    for observations in ([],[hand(center=.85)]):
        v=visual_evidence(observations,(720,1280),[.4,.35,.6,.65])
        assert not v['in_roi'] and not v['visible'] and v['clear']
    v=visual_evidence([hand()],(720,1280),None)
    assert not v['in_roi'] and not v['clear']
    o=hand();o.landmarks_normalized[:,:2]=[.8,.5]
    o.landmarks_normalized[5,0]=.74;o.landmarks_normalized[17,0]=.86
    o.landmarks_normalized[0,:2]=[.5,.5]  # Only wrist enters; not a receiving finger candidate.
    v=visual_evidence([o],(720,1280),[.4,.35,.6,.65])
    assert not v['in_roi'] and not v['clear']


@pytest.mark.parametrize('selected',NAMES)
def test_side_flips_and_low_side_scores_no_longer_reset_real_new_pull_confirmation(selected):
    policy=LocalTrialPolicy(selected,execute=False)
    for i in range(65):
        now=10.+i*.1
        snapshot=dict(feedback_error=None,read_monotonic=now,read_wall_time=100.+now,
            status_wall_timestamp=100.+now,status=dict(ctrl_mode=1,mode_feedback=1,arm_status=0,err_code=0),
            sample=dict(q=np.zeros(7),dq_raw=np.zeros(7),tau=np.zeros(7),
                motor_timestamps=np.full(7,100.+now),position_timestamps=np.full(7,100.+now)))
        grip=dict(width=.04,force=.1,wall_timestamp=100.+now)
        o=hand('Left' if i%2 else 'Right',.55 if i%3 else .95)
        v=visual_evidence([o] if i>=20 else [],(720,1280),[.4,.35,.6,.65])
        v.update(received_monotonic=now,roi_confirmed=True,roi_revision=1)
        events=[dict(action='arm_trial',at=now,roi_revision=1)] if i==15 else []
        scores={name:.95 if i>=26 else .1 for name in NAMES}
        policy.tick(snapshot,grip,v,scores,now,events,now)
        if policy.terminal:break
    assert policy.phase=='LOCAL_WOULD_RELEASE' and i==29


def test_explicit_old_side_filtering_remains_available_for_legacy_workflows():
    assert not visual_evidence([hand('Left')],(720,1280),[.4,.35,.6,.65],'Right')['visible']
    assert not visual_evidence([hand('Right',.67)],(720,1280),[.4,.35,.6,.65],'Right')['visible']
