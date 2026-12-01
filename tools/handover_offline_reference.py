"""Validate a previously fixed, operator-confirmed reference for offline tests."""
import hashlib
import json
from pathlib import Path

import numpy as np


def validate_reference(path, source, rows, annotations, config):
    path,source=Path(path).resolve(),Path(source).resolve()
    content=path.read_bytes()
    data=json.loads(content)
    project=Path(__file__).resolve().parents[1]
    declared=Path(data['source'])
    if not declared.is_absolute():declared=project/declared
    if declared.resolve()!=source:
        raise ValueError('Offline reference belongs to another source')
    if (data.get('reference_origin')!='offline_operator_confirmed_untouched'
            or data.get('online_B_baseline_completed') is not False
            or data.get('restores_online_release_permission') is not False):
        raise ValueError('Require an explicit offline reference without online release permission')
    for name in ('metadata.json','samples.jsonl'):
        if hashlib.sha256((source/name).read_bytes()).hexdigest()!=data['source_sha256'][name]:
            raise ValueError('Offline reference/source hash mismatch')
    lo,hi=map(float,data['sampled_wall_bounds'])
    selected=[];previous=None
    for row in rows:
        if not lo<=float(row['wall_time'])<=hi:continue
        feedback=row.get('feedback') or {}
        stamps=np.asarray(feedback.get('motor_timestamps',[]),float)
        if stamps.shape!=(7,) or not np.isfinite(stamps).all():
            raise ValueError('Invalid reference motor timestamps')
        if previous is not None:
            if np.any(stamps<previous):raise ValueError('Reference motor clock reversed')
            if not np.all(stamps>previous):continue
        previous=stamps
        positions=np.asarray(feedback.get('position_timestamps',[]),float)
        if positions.shape!=(7,) or not np.isfinite(positions).all():
            raise ValueError('Invalid reference position timestamps')
        ages=float(feedback['sampled_wall_time'])-np.r_[stamps,positions]
        if np.any(ages<-.05) or np.any(ages>.05):
            raise ValueError('Reference feedback is stale')
        if row.get('device_status')!=dict(ctrl_mode=1,mode_feedback=6,arm_status=0,err_code=0):
            raise ValueError('Reference device status is unhealthy')
        selected.append(row)
    if len(selected)!=data['samples'] or len(selected)<config['min_window_samples']:
        raise ValueError('Offline reference sample count mismatch')
    begin,end=selected[0]['monotonic'],selected[-1]['monotonic']
    if end-begin<config['baseline_seconds'] or not np.isclose(end-begin,data['duration_seconds']):
        raise ValueError('Offline reference duration mismatch')
    if not any(a['label']=='NO_CONTACT' and a['start_monotonic']<=begin
               and a['end_monotonic']>end for a in annotations['intervals']):
        raise ValueError('Frozen reference is not covered by operator NO_CONTACT review')
    tau,q,dq=[np.asarray([r['feedback'][key] for r in selected],float)
              for key in ('tau','q','dq_raw')]
    if any(value.shape!=(len(selected),7) or not np.isfinite(value).all() for value in (tau,q,dq)):
        raise ValueError('Invalid offline reference vectors')
    baseline=np.median(tau,axis=0)
    sigma=np.std(tau,axis=0)
    change=np.median(tau[len(tau)//2:],axis=0)-np.median(tau[:len(tau)//2],axis=0)
    if (np.max(sigma)>config['baseline_max_std_nm']
            or np.max(np.abs(change))>config['baseline_max_change_nm']
            or np.max(np.ptp(q,axis=0))>config['still_q_rad']
            or np.max(np.abs(dq))>config['still_dq_rad_s']):
        raise ValueError('Offline reference fails original stability limits')
    if not np.allclose(baseline,np.asarray(data['baseline_nm']),rtol=1e-8,atol=1e-8):
        raise ValueError('Frozen reference torque does not match its raw samples')
    return dict(path=str(path),sha256=hashlib.sha256(content).hexdigest(),
                baseline_nm=baseline.tolist(),start_monotonic=begin,end_monotonic=end,
                samples=len(selected),origin=data['reference_origin'],
                online_baseline_completed=False,restores_online_release_permission=False)
