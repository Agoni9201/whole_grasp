#!/usr/bin/env python3
"""Fit frozen pilot models using reviewed training actions; score a new grasp.

This command never imports an actuator backend. Original faults and the lack
of online R/B remain visible. Scores describe light-pull actions, not support.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from handoff.fusion_handover import LinearPullModel, FEATURE_VERSION
from tools.prepare_handover_reviewed_windows import prepare
from tools.train_handover_pull import fit_binary


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked_input(entry):
    path=Path(entry['path'])
    if not path.is_absolute():path=PROJECT/path
    if digest(path)!=entry['sha256']:
        raise ValueError('Frozen protocol input changed: '+str(path))
    return path


def write_json(path,data):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def write_rows(path,rows):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    with Path(path).open('w',newline='') as stream:
        if rows:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader();writer.writerows(rows)


def check_separation(training_reports,test_report):
    if not training_reports or any(r['split']!='train' for r in training_reports):
        raise ValueError('Fit only explicitly reviewed train sources')
    if test_report['split'] not in ('test','test_candidate'):
        raise ValueError('Require an explicitly reserved held-out test source')
    if test_report['physical_grasp_group'] in {r['physical_grasp_group'] for r in training_reports}:
        raise ValueError('Train and test must be different physical grasps')
    if test_report['source_sha256'] in {r['source_sha256'] for r in training_reports}:
        raise ValueError('Copied train/test data are forbidden')


def matrix(rows):
    return np.asarray([[r[f'feature_{i}'] for i in range(28)] for r in rows],float)


def is_primary(row):
    return (row['use']=='primary_action'
        and row['evaluation_stratum'] in ('primary_online_action','primary_offline_action'))


def classification(rows,scores,threshold):
    binary=[(r,float(s)) for r,s in zip(rows,scores) if r['binary_target'] in (0,1)]
    tp=sum(r['binary_target']==1 and s>=threshold for r,s in binary)
    fp=sum(r['binary_target']==0 and s>=threshold for r,s in binary)
    tn=sum(r['binary_target']==0 and s<threshold for r,s in binary)
    fn=sum(r['binary_target']==1 and s<threshold for r,s in binary)
    return dict(windows=len(binary),true_positive=tp,false_positive=fp,true_negative=tn,false_negative=fn,
        recall=None if tp+fn==0 else tp/(tp+fn),
        precision=None if tp+fp==0 else tp/(tp+fp),
        false_positive_rate=None if fp+tn==0 else fp/(fp+tn),
        threshold=threshold,unit='overlapping_causal_windows_not_independent_trials')


def action_episodes(annotation,rows,scores,threshold,confirmation):
    result=[]
    for index,interval in enumerate(annotation['intervals'],1):
        selected=[(r,float(score)) for r,score in zip(rows,scores) if r['annotation_interval']==index]
        selected.sort(key=lambda pair:pair[0]['monotonic'])
        high_since=previous=None;first_high=first_confirm=None
        for row,score in selected:
            now=row['monotonic']
            if previous is None or now-previous>.25 or score<threshold:high_since=None
            if score>=threshold:
                if first_high is None:first_high=now
                if high_since is None:high_since=now
                if now-high_since>=confirmation and first_confirm is None:first_confirm=now
            previous=now
        result.append(dict(interval=index,label=interval['label'],eligible_windows=len(selected),
            originally_crosses_pose_fault=interval.get('policy_fault_present',False),
            maximum_score=max((score for _,score in selected),default=None),
            any_high=None if not selected else first_high is not None,
            sustained_high=None if not selected else first_confirm is not None,
            first_high_latency_seconds=None if first_high is None else first_high-interval['start_monotonic'],
            confirmation_latency_seconds=None if first_confirm is None else first_confirm-interval['start_monotonic'],
            meaning='classifier high run only; not fusion or physical handover success'))
    return result


def evaluate(protocol_path,out):
    protocol_path=Path(protocol_path).resolve();out=Path(out).resolve()
    protocol=json.loads(protocol_path.read_text());protocol_sha=digest(protocol_path)
    if protocol['feature_version']!=FEATURE_VERSION:
        raise ValueError('Frozen feature version differs from implementation')
    train_paths=[checked_input(entry) for entry in protocol['training_annotations']]
    test_path=checked_input(protocol['test_annotation'])
    reference=checked_input(protocol['offline_reference'])
    train_reports=[];training=[]
    for path in train_paths:
        report,rows=prepare(path,margin=protocol['boundary_margin_seconds'],stride=protocol['export_stride_seconds'])
        if report.get('control_mode') != 'mit_cartesian_hold':
            raise ValueError('Legacy MIT pilot cannot train on passive hold data; define a separate same-mode protocol')
        train_reports.append(report);training.extend(rows)
        directory=out/'prepared'/Path(report['source']).name
        write_json(directory/'report.json',report);write_rows(directory/'windows.csv',rows)
    test_report,test=prepare(test_path,margin=protocol['boundary_margin_seconds'],stride=protocol['export_stride_seconds'],
        offline_reference=reference,include_fault_diagnostics=True)
    check_separation(train_reports,test_report)
    if any(r['window_seconds']!=protocol['window_seconds'] for r in [*train_reports,test_report]):
        raise ValueError('Frozen window duration mismatch')
    write_json(out/'test_prepared/report.json',test_report)
    write_rows(out/'test_prepared/reviewed_windows.csv',test)
    fit_rows=[row for row in training if is_primary(row)]
    x=matrix(fit_rows);y=np.asarray([row['binary_target'] for row in fit_rows],int)
    if set(y)!={0,1}:raise ValueError('Reviewed fit needs both binary classes')
    # All fits and their hashes are completed before any held-out score exists.
    models={};model_files={}
    for name,joints in protocol['models'].items():
        path=out/'models'/f'{name}.json'
        if path.exists():
            data=json.loads(path.read_text())
            if data.get('protocol_sha256')!=protocol_sha:
                raise ValueError('Refuse to overwrite a model from a different frozen protocol')
        else:
            data=fit_binary(x,y,joints=tuple(joints),regularization=protocol['regularization'])
            data.update(window_seconds=protocol['window_seconds'],control_mode='mit_cartesian_hold',
                protocol_sha256=protocol_sha,training_sources=[dict(source=r['source'],
                source_sha256=r['source_sha256'],annotation_sha256=r['annotation_sha256'],
                physical_grasp_group=r['physical_grasp_group']) for r in train_reports],
                fit_windows=len(fit_rows),fit_positive=int(y.sum()),fit_negative=int((y==0).sum()),
                candidate_only=True,support_verified=None,validated_for_release=False,
                validation_scope='Frozen offline action pilot; not calibrated support probability or release authorization')
            write_json(path,data)
        if not np.allclose(np.asarray(data['mean']),x.mean(axis=0),rtol=1e-10,atol=1e-10):
            raise ValueError('Model normalization is not training-only')
        models[name]=LinearPullModel(data);model_files[name]=dict(path=str(path),sha256=digest(path))
    write_json(out/'frozen_models.json',dict(protocol_sha256=protocol_sha,models=model_files,
        heldout_scores_not_used_for_fitting=True))

    primary=[row for row in test if is_primary(row)]
    diagnostic=[row for row in test if row['evaluation_stratum']=='pose_fault_diagnostic']
    annotation=json.loads(test_path.read_text());threshold=protocol['threshold']
    scored=[];results={}
    for row in test:
        item={key:row[key] for key in ('session','annotation_interval','label','monotonic','window_start',
            'window_end','evaluation_stratum','original_policy_fault','outside_original_pose_limit',
            'original_online_baseline_present','baseline_origin','visual_candidate','release_permission_restored')}
        item.update({name+'_score':model.score([row[f'feature_{i}'] for i in range(28)]) for name,model in models.items()})
        scored.append(item)
    for name,model in models.items():
        ps=[model.score([row[f'feature_{i}'] for i in range(28)]) for row in primary]
        ds=[model.score([row[f'feature_{i}'] for i in range(28)]) for row in diagnostic]
        by_action={}
        for label in sorted({row['label'] for row in test}):
            values=[item[name+'_score'] for item in scored if item['label']==label]
            by_action[label]=dict(windows=len(values),minimum=min(values),median=float(np.median(values)),maximum=max(values),
                                 above_threshold=sum(v>=threshold for v in values))
        h=[row for row in training if row['label']=='HOLD_NO_PULL']
        hs=[model.score([row[f'feature_{i}'] for i in range(28)]) for row in h]
        results[name]=dict(model=model_files[name],primary_action_metrics=classification(primary,ps,threshold),
            primary_action_episodes=action_episodes(annotation,primary,ps,threshold,protocol['confirmation_seconds']),
            diagnostic_action_metrics=classification(diagnostic,ds,threshold),
            diagnostic_action_episodes=action_episodes(annotation,diagnostic,ds,threshold,protocol['confirmation_seconds']),
            all_test_scores_by_action=by_action,
            training_hold_not_fitted=dict(windows=len(hs),above_threshold=sum(v>=threshold for v in hs),
                maximum_score=max(hs,default=None),independent_test=False))
    write_rows(out/'test_scores.csv',scored)
    report=dict(protocol_sha256=protocol_sha,models=results,
        training=dict(physical_grasp_groups=sorted({r['physical_grasp_group'] for r in train_reports}),
            reviewed_windows=len(training),fit_windows=len(fit_rows),positive=int(y.sum()),negative=int((y==0).sum()),
            hold_no_pull_separate=len(training)-len(fit_rows)),
        test=dict(physical_grasp_group=test_report['physical_grasp_group'],source=test_report['source'],
            annotation_sha256=test_report['annotation_sha256'],reviewed_intervals=len(annotation['intervals']),
            reviewed_actions=dict(Counter(a['label'] for a in annotation['intervals'])),
            primary_windows=len(primary),primary_actions=dict(Counter(row['label'] for row in primary)),
            diagnostic_windows=len(diagnostic),diagnostic_actions=dict(Counter(row['label'] for row in diagnostic)),
            first_original_fault=test_report['first_original_fault'],offline_reference=test_report['offline_reference'],
            recorded_visual_candidates=sum(row['visual_candidate'] for row in primary),
            online_roi_and_baseline_completed=False),
        threshold=threshold,regularization=protocol['regularization'],model_selected_from_test=False,
        release_authorized=False,support_validated=False,
        fusion_evaluation_status='No original ROI/B completion; action test is not valid closed-loop visual-torque release validation',
        limitations=['One physical training grasp and one new test grasp.',
            'Overlapping windows are not independent handover trials.',
            'Short test actions with no eligible complete window are unassessed, not successes.',
            'Fault-stratum scores are diagnostic and cannot restore release eligibility.',
            'No hyperparameter, joint subset or threshold is selected from the held-out scores.'])
    write_json(out/'report.json',report)
    # Detect edits made while preparing/fitting, before presenting a result.
    for entry in [*protocol['training_annotations'],protocol['test_annotation'],protocol['offline_reference']]:
        checked_input(entry)
    if digest(protocol_path)!=protocol_sha:raise ValueError('Protocol changed during evaluation')
    return report,scored,annotation


def plot_result(out,report,scored,annotation):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from tools.review_handover_labels import read_jsonl
    start=read_jsonl(Path(report['test']['source'])/'global/observations.jsonl')[0]['received_monotonic']
    labels={'NO_CONTACT':0,'POST_RELEASE':1,'BUMP_PUSH':2,'HOLD_NO_PULL':3,'TAKE_PULL':4,'ARM_DISTURBANCE':5,'UNKNOWN':6}
    colors=['#9ac7e2','#d7dadd','#e39d78','#ddc773','#8abc92','#b492c6','#eeeeee']
    fig,axes=plt.subplots(2,1,figsize=(12,6),sharex=True,gridspec_kw={'height_ratios':[1,3]})
    for item in annotation['intervals']:
        a,b=item['start_monotonic']-start,item['end_monotonic']-start
        axes[0].broken_barh([(a,b-a)],(labels[item['label']]-.35,.7),facecolors=colors[labels[item['label']]])
    axes[0].set_yticks(range(7),['N','U','T','H','P','A','X']);axes[0].set_ylim(-.7,6.7)
    for name in report['models']:
        times=[];values=[];previous=None
        for row in scored:
            now=row['monotonic']-start
            if previous is not None and now-previous>.3:times.append(np.nan);values.append(np.nan)
            times.append(now);values.append(row[name+'_score']);previous=now
        axes[1].plot(times,values,label=name,linewidth=1.2)
    fault=report['test']['first_original_fault']-start
    end=annotation['intervals'][-1]['end_monotonic']-start
    axes[1].axvspan(fault,end,color='#cccccc',alpha=.28,label='Original pose fault: diagnostic only')
    axes[1].axhline(report['threshold'],color='#777777',linestyle='--',linewidth=1,label='Fixed threshold 0.8')
    axes[1].set(xlabel='Recorded elapsed time (s)',ylabel='Light-pull action score',ylim=(-.03,1.03))
    axes[1].grid(alpha=.2);axes[1].legend(loc='upper right',fontsize=8)
    fig.suptitle('New-grasp offline action pilot — no online ROI/B, no release validation')
    fig.tight_layout();fig.savefig(Path(out)/'test_action_scores.png',dpi=160);fig.savefig(Path(out)/'test_action_scores.pdf');plt.close(fig)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args(argv)
    report,scored,annotation=evaluate(args.protocol,args.out)
    plot_result(args.out,report,scored,annotation)
    print(json.dumps({name:r['primary_action_metrics'] for name,r in report['models'].items()},indent=2))
    print('Offline action pilot only; no hardware or release permission. Artifacts: '+str(args.out))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
