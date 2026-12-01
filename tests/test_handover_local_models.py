"""Offline pilot: causal features, weak provenance, grouping and model isolation."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from handoff.local_pull_features import local_features,FEATURE_VERSION
from tools import train_handover_local_models as pilot


def write_rows(path,rows):
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows))


def test_local_features_cancel_constant_offsets_and_keep_signed_new_load():
    t=np.arange(101)*.02
    tau=np.zeros((len(t),7));tau[t>1.,1]=2.
    f=local_features(t,tau)
    assert f.shape==(28,)
    assert f[1]==pytest.approx(2.) and f[8]==pytest.approx(2.)
    assert f[15]==pytest.approx(0.) and f[22]==pytest.approx(0.)
    np.testing.assert_allclose(local_features(t,tau+np.arange(7)*100),f,atol=1e-10)


def test_linear_drift_is_retained_but_has_zero_slope_change_not_falsely_zeroed():
    t=np.arange(101)*.02;x=t[:,None]*np.arange(1,8)[None,:]
    f=local_features(t,x)
    assert np.all(f[:7]>0) and np.all(f[7:14]>0)
    np.testing.assert_allclose(f[21:],0.,atol=1e-12)


@pytest.mark.parametrize('times',[np.array([0.,.5,1.,1.5,2.]),np.r_[np.arange(30)*.02,1.8,2.],
    np.repeat(.01,101),np.arange(101)*.1])
def test_incomplete_stalled_or_reversed_feature_history_is_rejected(times):
    with pytest.raises(ValueError):local_features(times,np.zeros((len(times),7)))


def test_keyboard_cancellation_ends_hint_and_starts_new_cycle():
    observations=[dict(events=[dict(action='label',label='TAKE_PULL',at=3.)]),
        dict(events=[dict(action='label',label='TAKE_PULL',at=3.1)]),
        dict(events=[dict(action='cancel',at=5.)]),
        dict(events=[dict(action='label',label='POST_RELEASE',at=7.)])]
    intervals,cuts=pilot.coarse_intervals(observations,0.,10.)
    assert cuts==[5.] and [(a['start'],a['end'],a['cycle']) for a in intervals]==[(3.,5.,0),(7.,10.,1)]
    assert all(a['label_provenance']=='keyboard_weak_not_ground_truth' for a in intervals)


@pytest.fixture
def source(tmp_path):
    d=tmp_path/'source';(d/'global').mkdir(parents=True)
    pilot.write_json(d/'metadata.json',dict(dry_run=False,mode='shadow',control_mode='observed_static_hold',
        collection=dict(group='one_grasp',split='train')))
    rows=[]
    for t in np.arange(801)*.02+10.:
        tau=[0.]*7;tau[1]=float(.4*np.sin(t))
        rows.append(dict(monotonic=float(t),wall_time=float(t+100),feedback_error=None,
            feedback=dict(q=[0.]*7,dq_raw=[0.]*7,tau=tau,motor_timestamps=[float(t+99.995)]*7,
                position_timestamps=[float(t+99.995)]*7,sampled_wall_time=float(t+100)),
            device_status=dict(ctrl_mode=1,mode_feedback=1,arm_status=0,err_code=0),
            device_status_wall_timestamp=float(t+99.995),policy=dict(phase='FUSION_WAIT_BASELINE',reference_id=1)))
    write_rows(d/'samples.jsonl',rows)
    observations=[dict(events=[dict(action='label',label=label,at=at)])
        for at,label in [(11.,'NO_CONTACT'),(15.,'TAKE_PULL'),(20.,'POST_RELEASE')]]
    write_rows(d/'global/observations.jsonl',observations)
    entry=dict(source=str(d),physical_grasp_group='one_grasp',role='development',label_source='keyboard_weak')
    def save():
        write_rows(d/'samples.jsonl',rows)
        entry['source_sha256']={name:pilot.digest(d/name) for name in
            ('metadata.json','samples.jsonl','global/observations.jsonl')}
        return entry
    save()
    return d,rows,entry,save


def test_weak_labels_require_explicit_pilot_flag_and_never_gain_verified_status(source):
    _,_,entry,_=source
    with pytest.raises(ValueError,match='allow-weak'):pilot.source_windows(entry)
    windows,report=pilot.source_windows(entry,allow_weak=True)
    assert windows and report['no_baseline_fabricated']
    assert all(w['label_provenance']=='keyboard_weak_not_ground_truth' for w in windows)
    assert all(len(w['features'])==28 for w in windows)


def test_known_mixed_H_excludes_its_entire_causal_history_without_relabeling(source):
    d,_,entry,save=source
    notes=d/'notes.json'
    pilot.write_json(notes,dict(source=str(d),source_sha256=entry['source_sha256']['samples.jsonl'],
        mixed_action=dict(start_elapsed=5.,end_elapsed=7.)))
    entry.update(operator_notes=str(notes),operator_notes_sha256=pilot.digest(notes))
    windows,report=pilot.source_windows(entry,allow_weak=True)
    assert report['exclusions']['known_mixed_H_history']>0
    assert all(not(w['window_start']<17. and w['monotonic']>=15.) for w in windows)


def test_clock_step_excludes_following_rows_even_if_raw_timestamps_resume(source):
    _,rows,entry,save=source
    for r in rows:
        if r['monotonic']>=18.:
            r['wall_time']+=.45
    windows,report=pilot.source_windows(save(),allow_weak=True)
    assert report['exclusions']['clock_step_and_following']>0
    assert windows and max(w['monotonic'] for w in windows)<18.


def test_appending_future_data_does_not_change_earlier_features(source):
    _,rows,entry,save=source
    original,_=pilot.source_windows(entry,allow_weak=True)
    for row in rows:
        if row['monotonic']>22.:row['feedback']['tau']=[999.]*7
    modified,_=pilot.source_windows(save(),allow_weak=True)
    before={r['monotonic']:r['features'] for r in original if r['monotonic']<21.}
    after={r['monotonic']:r['features'] for r in modified if r['monotonic']<21.}
    assert before and before==after


def test_bad_mode_or_source_hash_never_enters_new_pilot(source):
    d,_,entry,_=source
    (d/'samples.jsonl').write_text('changed')
    with pytest.raises(ValueError,match='hash mismatch'):pilot.source_windows(entry,allow_weak=True)


def test_confirmed_negative_requires_explicit_operator_evidence(source):
    d,_,entry,save=source
    entry['label_source']='operator_confirmed_no_contact'
    with pytest.raises(ValueError,match='operator-confirmed'):pilot.source_windows(entry)
    notes=d/'notes.json'
    pilot.write_json(notes,dict(source=str(d),source_sha256=entry['source_sha256']['samples.jsonl'],
        actual_no_contact_confirmed=True,evidence='explicit operator confirmation'))
    entry.update(operator_notes=str(notes),operator_notes_sha256=pilot.digest(notes))
    windows,_=pilot.source_windows(entry)
    assert windows and all(w['label']=='NO_CONTACT' for w in windows)
    assert all(w['label_provenance']=='operator_confirmed_whole_record_no_contact' for w in windows)


def test_episode_weighting_does_not_give_long_noise_interval_extra_total_weight():
    rows=[dict(target=1,episode_id='p1') for _ in range(10)]
    rows += [dict(target=1,episode_id='p2') for _ in range(2)]
    rows += [dict(target=0,episode_id='noise') for _ in range(100)]
    rows += [dict(target=0,episode_id='bump') for _ in range(3)]
    w=pilot.episode_weights(rows)
    assert w[:10].sum()==pytest.approx(w[10:12].sum())
    assert w[12:112].sum()==pytest.approx(w[112:].sum())
    assert w[:12].sum()==pytest.approx(w[12:].sum())


def test_both_estimators_fit_same_features_and_use_only_fit_normalization():
    rng=np.random.default_rng(53)
    rows=[]
    for group in range(4):
        for target in (0,1):
            for _ in range(20):
                x=rng.normal(0,.1,28);x[0]+=2*target
                rows.append(dict(features=x.tolist(),target=target,episode_id=f'{group}_{target}'))
    pair=pilot.fit_pair(rows)
    scores=pilot.predict(pair,rows)
    assert set(scores)=={'logistic_regression','random_forest'}
    assert all(len(v)==len(rows) for v in scores.values())
    assert pair['random_forest'][1].max_depth==3
    assert pair['logistic_regression'][1].penalty=='l2'
    w=pilot.episode_weights(rows)
    np.testing.assert_allclose(pair['logistic_regression'][0].mean_,np.average([r['features'] for r in rows],axis=0,weights=w))
    previous=pair['logistic_regression'][0].mean_.copy()
    pilot.predict(pair,[dict(features=[1000.]*28)])
    np.testing.assert_array_equal(pair['logistic_regression'][0].mean_,previous)


def test_old_release_model_cannot_load_new_feature_version():
    from handoff.fusion_handover import LinearPullModel
    with pytest.raises(ValueError,match='unsupported'):
        LinearPullModel(dict(version=2,feature_version=FEATURE_VERSION))


def test_sustained_high_runs_do_not_cross_unknown_gaps_or_action_boundaries():
    rows=[dict(source='s',episode_id='a',label='NO_CONTACT',monotonic=t) for t in [0.,.1,.2,.3,2.,2.1]]
    runs=pilot.high_runs(rows,[.9]*len(rows))
    assert len(runs)==1 and runs[0]['start']==0. and runs[0]['end']==.3


def test_complete_pilot_saves_both_models_and_keeps_noise_challenge_out_of_fit(source,tmp_path,monkeypatch):
    import shutil
    d,original,_,_=source
    entries=[]
    for i in range(3):
        dest=tmp_path/f'record_{i}'
        shutil.copytree(d,dest)
        offset=i*50.
        rows=json.loads(json.dumps(original))
        for row in rows:
            row['monotonic']+=offset;row['wall_time']+=offset
            row['device_status_wall_timestamp']+=offset
            for field in ('motor_timestamps','position_timestamps'):
                row['feedback'][field]=[x+offset for x in row['feedback'][field]]
            row['feedback']['sampled_wall_time']+=offset
        write_rows(dest/'samples.jsonl',rows)
        obs=pilot.read_rows(dest/'global/observations.jsonl')
        for row in obs:
            for event in row['events']:event['at']+=offset
        write_rows(dest/'global/observations.jsonl',obs)
        entry=dict(source=str(dest),physical_grasp_group='one_grasp',
            role='development' if i<2 else 'negative_challenge',
            label_source='keyboard_weak' if i<2 else 'operator_confirmed_no_contact',
            source_sha256={name:pilot.digest(dest/name) for name in
                ('samples.jsonl','metadata.json','global/observations.jsonl')})
        if i==2:
            notes=tmp_path/'confirmed.json'
            pilot.write_json(notes,dict(source=str(dest),source_sha256=entry['source_sha256']['samples.jsonl'],
                actual_no_contact_confirmed=True,evidence='operator test fixture'))
            entry.update(operator_notes=str(notes),operator_notes_sha256=pilot.digest(notes))
        entries.append(entry)
    manifest=tmp_path/'manifest.json';pilot.write_json(manifest,dict(entries=entries))
    monkeypatch.setattr(pilot,'plot_scores',lambda *args:None)
    out=tmp_path/'pilot'
    with pytest.raises(ValueError,match='allow-weak'):pilot.train(manifest,out)
    assert not out.exists()
    report=pilot.train(manifest,out,allow_weak=True)
    assert set(report['models'])=={'logistic_regression','random_forest'}
    assert report['independent_grasp_test'] is False and report['weak_labels_are_ground_truth'] is False
    assert all((out/'models'/f'{name}.joblib').is_file() for name in report['models'])
    assert (out/'models/logistic_regression.json').is_file()
    protocol=json.loads((out/'protocol.json').read_text())
    folds=json.loads((out/'development_folds.json').read_text())
    assert protocol['frozen_before_fitting'] is True
    assert all('record_2' not in fold['held_block'] for fold in folds)
    assert all(all('record_2' not in block for block in fold['fit_blocks']) for fold in folds)
    verify=json.loads((out/'verification.json').read_text())
    assert verify['sources_unchanged'] and verify['model_serialization_roundtrip']
    assert verify['negative_challenge_not_used_for_fit'] and verify['validated_for_release'] is False
    with pytest.raises(ValueError,match='overwrite'):pilot.train(manifest,out,allow_weak=True)
