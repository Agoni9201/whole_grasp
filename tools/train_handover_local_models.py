#!/usr/bin/env python3
"""Offline LR/RF pilot from explicit weak labels and confirmed untouched data.

All action labels remain weak unless independently reviewed. This tool cannot
authorize release, cannot load a camera/CAN/arm, and never modifies source logs.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from handoff.local_pull_features import FEATURE_VERSION, FEATURE_NAMES, local_features

TARGETS = {'NO_CONTACT': 0, 'HOLD_NO_PULL': 0, 'TAKE_PULL': 1,
           'BUMP_PUSH': 0, 'POST_RELEASE': 0}
PROTOCOL = dict(version=1, feature_version=FEATURE_VERSION, window_seconds=2.,
    export_stride_seconds=.1, weak_boundary_margin_seconds=1.,
    confirmed_boundary_margin_seconds=.2, feedback_max_age_seconds=.05,
    status_max_age_seconds=.5, feedback_max_skew_seconds=.05,
    max_gap_seconds=.1, max_q_range_rad=.003, max_abs_dq_rad_s=.02,
    max_clock_step_seconds=.05, threshold=.8, score_run_seconds=.3,
    models=dict(logistic_regression=dict(C=1., penalty='l2', solver='lbfgs', max_iter=2000),
        random_forest=dict(n_estimators=200, max_depth=3, min_samples_leaf=10,
                           max_features='sqrt', random_state=20261112, n_jobs=2)),
    normalization='training fold only; LR standard scaler, RF raw features',
    sample_weight='equal total weight per class and per labeled interval within class',
    evaluation='leave one complete action-cycle/source block out; one physical grasp, development only',
    weak_labels_are_ground_truth=False, candidate_only=True, validated_for_release=False)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def verify_entry(entry):
    source = Path(entry['source']).resolve()
    for name, value in entry['source_sha256'].items():
        if digest(source/name) != value:
            raise ValueError(f'source hash mismatch: {source/name}')
    meta = json.loads((source/'metadata.json').read_text())
    if (meta.get('dry_run') is not False or meta.get('mode') != 'shadow'
            or meta.get('control_mode') not in ('observed_static_hold', 'observed_raw_feedback')
            or (meta.get('collection') or {}).get('group') != entry['physical_grasp_group']
            or (meta.get('collection') or {}).get('split') != 'train'):
        raise ValueError('pilot requires declared real, same-mode development sources')
    notes = None
    if entry.get('operator_notes'):
        path = Path(entry['operator_notes'])
        if digest(path) != entry['operator_notes_sha256']:
            raise ValueError('operator notes changed')
        notes = json.loads(path.read_text())
        if Path(notes['source']).resolve() != source:
            raise ValueError('operator notes belong to another recording')
        declared_hash = notes['source_sha256']
        if isinstance(declared_hash, dict):
            declared_hash = declared_hash['samples.jsonl']
        if declared_hash != entry['source_sha256']['samples.jsonl']:
            raise ValueError('operator notes/raw source mismatch')
    if entry['label_source'] == 'operator_confirmed_no_contact':
        confirmed = notes and (notes.get('actual_no_contact_confirmed') is True
            or (notes.get('operator_confirmed_untouched') or {}).get('scope') == 'whole recording')
        if not confirmed:
            raise ValueError('no explicit operator-confirmed untouched evidence')
    return source, meta, notes


def coarse_intervals(observations, begin, end):
    """Only explicit label keys count; C terminates a hint rather than extending it."""
    intervals, cancellations = [], []
    current = None
    cycle = 0
    for row in observations:
        for event in row.get('events', []):
            action, at = event.get('action'), float(event['at'])
            if action not in ('label', 'cancel', 'quit'):
                continue
            if action == 'label' and current is not None and event['label'] == current['label']:
                continue
            if current is not None:
                current['end'] = min(at, end)
                if current['end'] > current['start']:
                    intervals.append(current)
                current = None
            if action == 'cancel':
                cancellations.append(at)
                cycle += 1
            elif action == 'label' and event.get('label') in TARGETS:
                current = dict(start=max(at, begin), label=event['label'], cycle=cycle,
                               label_provenance='keyboard_weak_not_ground_truth')
    if current is not None:
        current['end'] = end
        if current['end'] > current['start']:
            intervals.append(current)
    return intervals, cancellations


def source_windows(entry, *, allow_weak=False):
    source, meta, notes = verify_entry(entry)
    rows = read_rows(source/'samples.jsonl')
    if not rows:
        raise ValueError('empty raw recording')
    begin, end = float(rows[0]['monotonic']), float(rows[-1]['monotonic'])
    exclusions = []
    if entry['label_source'] == 'keyboard_weak':
        if not allow_weak:
            raise ValueError('weak label pilot requires --allow-weak-label-pilot')
        observations = read_rows(source/'global/observations.jsonl')
        intervals, cancellations = coarse_intervals(observations, begin, end)
        if notes and notes.get('mixed_action'):
            mixed = notes['mixed_action']
            exclusions.append((begin+mixed['start_elapsed'], begin+mixed['end_elapsed']))
    elif entry['label_source'] == 'operator_confirmed_no_contact':
        intervals = [dict(start=begin, end=end, label='NO_CONTACT', cycle=0,
                          label_provenance='operator_confirmed_whole_record_no_contact')]
        cancellations = []
    else:
        raise ValueError('unsupported label source')
    for i, interval in enumerate(intervals):
        interval['episode_id'] = f'{source.name}:{i}'
        interval['block_id'] = f"{source.name}:cycle{interval['cycle']}"
    output, counts = [], Counter()
    history = deque()
    last_motor = last_position = None
    previous_offset = previous_now = None
    last_export = None
    reference_id = object()
    dead_clock = False
    for row in rows:
        now = float(row['monotonic'])
        if previous_now is not None and now <= previous_now:
            raise ValueError('raw monotonic timestamps must strictly increase')
        previous_now = now
        offset = float(row['wall_time'])-now
        if previous_offset is not None and abs(offset-previous_offset) > PROTOCOL['max_clock_step_seconds']:
            dead_clock = True
        previous_offset = offset
        if dead_clock:
            history.clear(); counts['clock_step_and_following'] += 1; continue
        f, policy = row.get('feedback') or {}, row.get('policy') or {}
        try:
            q, dq, tau, motor, position = [np.asarray(f[key],float) for key in
                ('q','dq_raw','tau','motor_timestamps','position_timestamps')]
            if any(v.shape != (7,) or not np.isfinite(v).all() for v in (q,dq,tau,motor,position)):
                raise ValueError('bad vectors')
            ages = float(f['sampled_wall_time'])-np.r_[motor,position]
        except (KeyError,TypeError,ValueError):
            history.clear(); counts['missing_feedback'] += 1; continue
        state = row.get('device_status')
        status_stamp = row.get('device_status_wall_timestamp')
        healthy = (state == dict(ctrl_mode=1, mode_feedback=1, arm_status=0, err_code=0)
            and isinstance(status_stamp,(int,float))
            and 0 <= float(f['sampled_wall_time'])-status_stamp <= PROTOCOL['status_max_age_seconds']
            and not row.get('feedback_error')
            and np.min(ages)>=-.05 and np.max(ages)<=PROTOCOL['feedback_max_age_seconds']
            and np.ptp(motor)<=PROTOCOL['feedback_max_skew_seconds']
            and np.ptp(position)<=PROTOCOL['feedback_max_skew_seconds']
            and np.max(np.abs(dq))<=PROTOCOL['max_abs_dq_rad_s']
            and policy.get('phase') != 'FUSION_FAULT')
        if not healthy:
            history.clear(); counts['unhealthy_or_moving'] += 1; continue
        if last_motor is not None and (np.any(motor<last_motor) or np.any(position<last_position)):
            history.clear(); counts['timestamp_reversed'] += 1; continue
        if last_motor is not None and not np.all(motor>last_motor):
            counts['partly_duplicate'] += 1; continue
        last_motor,last_position = motor.copy(),position.copy()
        current_reference = policy.get('reference_id')
        if current_reference != reference_id:
            history.clear(); reference_id = current_reference
        if history and now-history[-1][0]>PROTOCOL['max_gap_seconds']:
            history.clear(); counts['history_gap'] += 1
        history.append((now,tau.copy(),q.copy()))
        while history and now-history[0][0]>2.+1e-9:
            history.popleft()
        if len(history)<20 or now-history[0][0]<1.8:
            counts['incomplete_history'] += 1; continue
        if np.max(np.ptp([h[2] for h in history],axis=0))>PROTOCOL['max_q_range_rad']:
            counts['pose_range'] += 1; continue
        window_start = history[0][0]
        if any(window_start<hi and now>=lo for lo,hi in exclusions):
            counts['known_mixed_H_history'] += 1; continue
        if any(window_start<cut<=now for cut in cancellations):
            counts['cycle_boundary'] += 1; continue
        interval = next((a for a in intervals if a['start']<=now<a['end']),None)
        if interval is None:
            counts['unlabeled_endpoint'] += 1; continue
        margin = (PROTOCOL['weak_boundary_margin_seconds'] if entry['label_source']=='keyboard_weak'
                  else PROTOCOL['confirmed_boundary_margin_seconds'])
        if not interval['start']+margin<=now<interval['end']-margin:
            counts['boundary_margin'] += 1; continue
        if last_export is not None and now-last_export<PROTOCOL['export_stride_seconds']-1e-9:
            continue
        features = local_features([h[0] for h in history],[h[1] for h in history])
        last_export = now
        output.append(dict(source=source.name, physical_grasp_group=entry['physical_grasp_group'],
            role=entry['role'], label=interval['label'], target=TARGETS[interval['label']],
            label_provenance=interval['label_provenance'], episode_id=interval['episode_id'],
            block_id=interval['block_id'], monotonic=now, elapsed_seconds=now-begin,
            window_start=window_start,window_end=now, features=features.tolist()))
    report=dict(source=str(source),role=entry['role'],raw_rows=len(rows),windows=len(output),
        windows_by_label=dict(Counter(r['label'] for r in output)), exclusions=dict(counts),
        intervals=intervals, excluded_mixed_ranges=[dict(start=a,end=b) for a,b in exclusions],
        no_baseline_fabricated=True)
    return output,report


def episode_weights(rows):
    counts = Counter((r['target'],r['episode_id']) for r in rows)
    episodes = {y:sum(k[0]==y for k in counts) for y in (0,1)}
    if not all(episodes.values()):
        raise ValueError('training fold needs both classes')
    return np.array([len(rows)/(2*episodes[r['target']]*counts[(r['target'],r['episode_id'])]) for r in rows])


def fit_pair(rows):
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    x=np.array([r['features'] for r in rows]); y=np.array([r['target'] for r in rows])
    weights=episode_weights(rows)
    scaler=StandardScaler().fit(x,sample_weight=weights)
    lr=LogisticRegression(**PROTOCOL['models']['logistic_regression'])
    lr.fit(scaler.transform(x),y,sample_weight=weights)
    rf=RandomForestClassifier(**PROTOCOL['models']['random_forest'])
    rf.fit(x,y,sample_weight=weights)
    return dict(logistic_regression=(scaler,lr),random_forest=(None,rf))


def predict(pair, rows):
    x=np.array([r['features'] for r in rows])
    if not len(rows): return {name:np.array([]) for name in pair}
    return {name:model.predict_proba(scaler.transform(x) if scaler is not None else x)[:,1]
            for name,(scaler,model) in pair.items()}


def metrics(rows,scores):
    y=np.array([r['target'] for r in rows]);pred=np.asarray(scores)>=PROTOCOL['threshold']
    tp,fn=int(np.sum(pred&(y==1))),int(np.sum(~pred&(y==1)))
    fp,tn=int(np.sum(pred&(y==0))),int(np.sum(~pred&(y==0)))
    by_label={}
    for label in TARGETS:
        mask=np.array([r['label']==label for r in rows])
        if mask.any():by_label[label]=dict(windows=int(mask.sum()),high_score_windows=int(pred[mask].sum()))
    return dict(windows=len(rows),true_positive=tp,false_negative=fn,false_positive=fp,true_negative=tn,
        recall=None if tp+fn==0 else tp/(tp+fn),precision=None if tp+fp==0 else tp/(tp+fp),
        by_label=by_label,unit='correlated_windows_against_declared_labels_not_handover_success')


def high_runs(rows,scores):
    runs=[];current=[];previous=None
    for row,score in zip(rows,scores):
        group=(row['source'],row['episode_id'])
        contiguous=previous is not None and group==previous[0] and row['monotonic']-previous[1]<=.25
        if not contiguous or score<PROTOCOL['threshold']:
            if current:runs.append(current)
            current=[]
        if score>=PROTOCOL['threshold']:current.append(row)
        previous=(group,row['monotonic'])
    if current:runs.append(current)
    return [dict(source=r[0]['source'],episode_id=r[0]['episode_id'],label=r[0]['label'],
        start=r[0]['monotonic'],end=r[-1]['monotonic'],duration_seconds=r[-1]['monotonic']-r[0]['monotonic'],
        samples=len(r)) for r in runs if r[-1]['monotonic']-r[0]['monotonic']>=PROTOCOL['score_run_seconds']]


def train(manifest_path,out,*,allow_weak=False):
    import sklearn
    import joblib
    manifest_path=Path(manifest_path).resolve();out=Path(out).resolve()
    manifest=json.loads(manifest_path.read_text())
    if out.exists():raise ValueError('refuse to overwrite an existing pilot directory')
    if any(e['label_source']=='keyboard_weak' for e in manifest['entries']) and not allow_weak:
        raise ValueError('weak label pilot requires --allow-weak-label-pilot')
    seen=set()
    for entry in manifest['entries']:
        verify_entry(entry)
        sha=entry['source_sha256']['samples.jsonl']
        if sha in seen:raise ValueError('duplicated raw source')
        seen.add(sha)
    out.mkdir(parents=True)
    protocol=dict(PROTOCOL,manifest_sha256=digest(manifest_path),manifest=manifest,
        frozen_before_fitting=True,created_utc=datetime.now(timezone.utc).isoformat(),
        sklearn_version=sklearn.__version__,allow_weak_label_pilot=allow_weak,
        independent_grasp_test_available=False,
        natural_noise_challenge_previously_inspected=True,
        implementation_sha256={name:digest(ROOT/name) for name in (
            'tools/train_handover_local_models.py','handoff/local_pull_features.py')})
    write_json(out/'protocol.json',protocol)
    protocol_hash=digest(out/'protocol.json')
    all_rows=[];reports=[]
    for entry in manifest['entries']:
        windows,report=source_windows(entry,allow_weak=allow_weak)
        all_rows.extend(windows);reports.append(report)
    write_json(out/'prepared_sources.json',reports)
    development=[r for r in all_rows if r['role']=='development']
    challenge=[r for r in all_rows if r['role']=='negative_challenge']
    if set(r['target'] for r in development)!={0,1}:raise ValueError('need development positives and negatives')
    blocks=sorted(set(r['block_id'] for r in development))
    if len(blocks)<2:raise ValueError('need separate development blocks')
    oof={name:np.full(len(development),np.nan) for name in PROTOCOL['models']}
    fold_manifest=[]
    for block in blocks:
        held=[i for i,r in enumerate(development) if r['block_id']==block]
        fitted=[i for i,r in enumerate(development) if r['block_id']!=block]
        left=[development[i] for i in fitted];right=[development[i] for i in held]
        # Even within a single physical grasp, no causal raw sample may cross
        # train/validation block boundaries.
        for a in left:
            if any(a['source']==b['source'] and max(a['window_start'],b['window_start'])<=min(a['window_end'],b['window_end'])
                   for b in right):
                raise ValueError('overlapping causal histories across development blocks')
        pair=fit_pair(left);scores=predict(pair,right)
        for name in oof:oof[name][held]=scores[name]
        fold_manifest.append(dict(held_block=block,fit_windows=len(left),held_windows=len(right),
            fit_blocks=sorted(set(r['block_id'] for r in left)),
            normalization_fitted_only_on_fit_rows=True,causal_history_overlap=False))
    if any(not np.isfinite(v).all() for v in oof.values()):raise ValueError('missing development OOF scores')
    write_json(out/'development_folds.json',fold_manifest)
    pair=fit_pair(development)
    model_manifest={}
    for name,(scaler,model) in pair.items():
        path=out/'models'/f'{name}.joblib';path.parent.mkdir(exist_ok=True)
        payload=dict(version=2,feature_version=FEATURE_VERSION,feature_names=FEATURE_NAMES,
            model_type=name,scaler=scaler,estimator=model,
            candidate_only=True,validated_for_release=False,weak_action_labels=True,
            control_mode='device_joint_position',protocol_sha256=protocol_hash)
        joblib.dump(payload,path)
        # Score only locally produced models; no untrusted pickle inputs.
        loaded=joblib.load(path)
        original=predict({name:(scaler,model)},development)[name]
        restored=predict({name:(loaded['scaler'],loaded['estimator'])},development)[name]
        if not np.allclose(original,restored,atol=1e-12):raise ValueError('model serialization mismatch')
        if name=='logistic_regression':
            write_json(out/'models/logistic_regression.json',dict(version=2,feature_version=FEATURE_VERSION,
                feature_names=FEATURE_NAMES,mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),
                weights=model.coef_[0].tolist(),intercept=float(model.intercept_[0]),
                candidate_only=True,validated_for_release=False,weak_action_labels=True,
                control_mode='device_joint_position',protocol_sha256=protocol_hash))
        model_manifest[name]=dict(path=str(path),sha256=digest(path),serialization_roundtrip_verified=True)
    write_json(out/'frozen_models.json',dict(models=model_manifest,threshold=PROTOCOL['threshold'],
        models_frozen_before_noise_challenge_scoring=True,protocol_sha256=protocol_hash))
    challenge_scores=predict(pair,challenge)
    report=dict(protocol_sha256=protocol_hash,models=model_manifest,
        physical_grasp_groups=sorted(set(r['physical_grasp_group'] for r in all_rows)),
        development_windows=len(development),development_by_label=dict(Counter(r['label'] for r in development)),
        development_label_provenance=dict(Counter(r['label_provenance'] for r in development)),
        weak_positive_episodes=len(set(r['episode_id'] for r in development if r['target']==1)),
        negative_challenge_windows=len(challenge),results={},
        scope='Exploratory weak-label pilot within one physical grasp; no verified action accuracy or release validation',
        independent_grasp_test=False,weak_labels_are_ground_truth=False,
        threshold_tuned=False,model_winner_selected=False,validated_for_release=False)
    for name in pair:
        runs=high_runs(challenge,challenge_scores[name])
        observed=sum(max(0.,r['monotonic']-p['monotonic']) for p,r in zip(challenge,challenge[1:])
                     if p['source']==r['source'] and r['monotonic']-p['monotonic']<=.25)
        report['results'][name]=dict(development_oof_against_weak_hints=metrics(development,oof[name]),
            development_sustained_high_runs=high_runs(development,oof[name]),
            confirmed_no_contact_challenge=metrics(challenge,challenge_scores[name]),
            confirmed_no_contact_high_runs=runs,
            observed_challenge_seconds=observed,
            sustained_false_runs_per_minute=None if observed==0 else len(runs)/(observed/60.))
    write_json(out/'report.json',report)
    with (out/'scores.jsonl').open('w') as stream:
        for dataset,rows,scores in (('development_oof',development,oof),('confirmed_no_contact_challenge',challenge,challenge_scores)):
            for i,row in enumerate(rows):
                item={k:v for k,v in row.items() if k!='features'}
                item.update(dataset=dataset,**{name:float(v[i]) for name,v in scores.items()})
                stream.write(json.dumps(item,allow_nan=False)+'\n')
    for entry in manifest['entries']:verify_entry(entry)
    if digest(manifest_path)!=protocol['manifest_sha256']:raise ValueError('manifest changed during fit')
    write_json(out/'verification.json',dict(sources_unchanged=True,
        no_camera_or_CAN_or_robot=True,protocol_frozen_before_fit=True,
        model_serialization_roundtrip=True,weak_labels_explicit=True,
        causal_histories_disjoint_across_development_folds=True,
        negative_challenge_not_used_for_fit=True,negative_challenge_previously_viewed=True,
        no_model_or_threshold_selection=True,validated_for_release=False))
    plot_scores(out,development,oof,challenge,challenge_scores)
    return report


def plot_scores(out,development,oof,challenge,challenge_scores):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sources=list(dict.fromkeys(r['source'] for r in development if r['label_provenance'].startswith('keyboard')))
    fig,axes=plt.subplots(len(sources)+1,1,figsize=(13,3.5*(len(sources)+1)),layout='constrained')
    for ax,source in zip(axes,sources):
        mask=np.array([r['source']==source for r in development]);x=np.array([r['elapsed_seconds'] for r in development])[mask]
        for name,v in oof.items():ax.plot(x,v[mask],'.',markersize=2,label=name)
        ax.set_title(source+' | development OOF against WEAK keyboard hints')
        ax.set_ylabel('Action score');ax.set_ylim(-.03,1.03);ax.axhline(PROTOCOL['threshold'],ls='--',color='gray');ax.legend();ax.grid(alpha=.2)
    for name,v in challenge_scores.items():axes[-1].plot([r['elapsed_seconds'] for r in challenge],v,label=name)
    axes[-1].set_title('Previously inspected, operator-confirmed NO CONTACT | development noise challenge')
    axes[-1].set_ylabel('Action score');axes[-1].set_xlabel('Elapsed within source [s]')
    axes[-1].set_ylim(-.03,1.03);axes[-1].axhline(PROTOCOL['threshold'],ls='--',color='gray');axes[-1].legend();axes[-1].grid(alpha=.2)
    fig.savefig(out/'comparison.png',dpi=150);fig.savefig(out/'comparison.pdf');plt.close(fig)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--allow-weak-label-pilot',action='store_true')
    args=p.parse_args(argv)
    report=train(args.manifest,args.out,allow_weak=args.allow_weak_label_pilot)
    print(json.dumps({k:report[k] for k in ('development_windows','development_by_label','weak_positive_episodes','negative_challenge_windows','results')},ensure_ascii=False,indent=2))
    return 0


if __name__=='__main__':raise SystemExit(main())
