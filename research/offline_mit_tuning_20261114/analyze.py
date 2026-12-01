"""File-only MIT retrospective: candidate arithmetic, retiming, inverse dynamics.

No driver is imported/constructed and no active configuration is written.
Frozen-signal arithmetic is deliberately not called a closed-loop prediction.
"""
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
import csv
import gzip
import hashlib
import json
import math
import os
import re
import sys

import numpy as np
from scipy import signal

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
TZ = timezone(timedelta(hours=8))
START = datetime(2026, 11, 10, tzinfo=TZ).timestamp()
END = datetime(2026, 11, 15, tzinfo=TZ).timestamp()
RUNTIME_FILES = [
    'real_nero_grasp/cli.py', 'real_nero_grasp/mit_trajectory_executor.py',
    'real_nero_grasp/trajectory_time_param.py', 'real_nero_grasp/runtime_safety.py',
    'control_backends/force_ctrl/mit_loop.py', 'control_backends/force_ctrl/normal_shutdown.py',
    'control_backends/force_ctrl/gravity_comp.py', 'control_backends/force_ctrl/impedance_profile.py',
    'scripts/run_grasp_safe.sh', 'scripts/run_grasp_mit_diagnostic.sh',
    'config/pipeline.yaml', 'config/pipeline_orbbec.yaml', 'models/nero_with_gripper.urdf',
]
GAIN_GRID = [(30., 2.), (25., 2.), (20., 2.), (15., 2.), (10., 2.),
             (20., 1.5), (20., 2.5), (20., 3.)]


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def stats(a):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    if not len(a): return None
    return {'n': int(len(a)), 'min': float(a.min()), 'max': float(a.max()),
            'mean': float(a.mean()), 'std': float(a.std()),
            'rms': float(np.sqrt(np.mean(a * a))), 'p95_abs': float(np.percentile(abs(a), 95))}


def session_date(path):
    matches = re.findall(r'(2026-11-\d\d)[_T]\d\d[-:]\d\d[-:]\d\d', str(path))
    if matches: return matches[-1]
    matches = re.findall(r'(202611\d\d)_\d{6}', str(path))
    if matches: return matches[-1][:4] + '-' + matches[-1][4:6] + '-' + matches[-1][6:]
    matches = re.findall(r'2026-11-\d\d|202611\d\d', str(path))
    if matches:
        value=matches[-1]
        return value if '-' in value else value[:4]+'-'+value[4:6]+'-'+value[6:]
    return None


def kind(path):
    name = path.name
    if name in ('mit_control_cycles.jsonl', 'mit_control_cycles.jsonl.gz', 'control_cycles.jsonl', 'control_cycles.jsonl.gz'): return 'cycles'
    if name.startswith('mit_trajectory_') and name.endswith('.jsonl'): return 'trajectory'
    if name == 'can_raw.jsonl': return 'passive_can'
    if name == 'sdk_can_trace.jsonl': return 'sdk_trace'
    return None


def read_rows(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt') as f:
        for number, line in enumerate(f, 1):
            try: yield number, json.loads(line)
            except json.JSONDecodeError:
                yield number, {'type': '_invalid_json'}


def signature(row):
    phase = row.get('phase', 'unknown')
    fixed = 'hold' in phase
    return (phase, row.get('control_path', 'unknown'), tuple(row['kp']), tuple(row['kd']),
            tuple(row['q_command']) if fixed else None)


def spectrum(t, y):
    keep = np.r_[True, np.diff(t) > 0]
    t, y = np.asarray(t)[keep], np.asarray(y)[keep]
    if len(t) < 40: return None
    dt = float(np.median(np.diff(t)))
    if not 0 < dt < .05: return None
    if np.max(np.diff(t)) > .1: return {'excluded': 'gap_over_100ms'}
    uniform = np.arange(t[0], t[-1], dt)
    values = np.interp(uniform, t, y)
    f, p = signal.welch(values, fs=1/dt, nperseg=min(512, len(values)))
    band = (f >= 5) & (f <= min(55, .45/dt))
    if not band.any(): return None
    return {'sample_rate_hz': 1/dt, 'sampled_peak_hz': float(f[band][np.argmax(p[band])]),
            'max_gap_ms': float(np.max(np.diff(t))*1000),
            'limitation': 'Sampled peak; not an identified firmware/physical mode, may alias.'}


def process_cycles(path, record):
    data = defaultdict(list); segments = []; group = []; previous = None
    counters = Counter(); events = []; gains = Counter(); invalid = 0; ndate = 0
    for _, r in read_rows(path):
        counters[r.get('type', 'unknown')] += 1
        if r.get('type') != 'cycle':
            if r.get('type') in ('fault', 'hold_recovery'):
                events.append({k: r.get(k) for k in ('type', 'reason', 'phase', 'wall_time')})
            continue
        wall = r.get('wall_time')
        if wall is None or not START <= wall < END: continue
        ndate += 1
        required = ['q_actual', 'q_command', 'dq_command', 'kp', 'kd', 'tau_feedback', 'tau_ff_sent']
        if any(len(r.get(key, [])) != 7 or not np.isfinite(r[key]).all() for key in required):
            invalid += 1; continue
        key = signature(r)
        if key != previous:
            if group: segments.append(group)
            group = []; previous = key
        index = len(data['wall']); group.append(index)
        for dest, src in [('q', 'q_actual'), ('qd', 'q_command'), ('vd', 'dq_command'),
                          ('kp', 'kp'), ('kd', 'kd'), ('tau', 'tau_feedback'), ('ff', 'tau_ff_sent')]:
            data[dest].append(r[src])
        data['wall'].append(wall); data['mono'].append(r.get('monotonic_time', wall))
        data['pt'].append(r.get('position_feedback_timestamps', [r.get('position_feedback_timestamp', wall)] * 7))
        data['mt'].append(r.get('torque_feedback_timestamps', [wall] * 7))
        data['velocity_host'].append(r.get('dq_actual', [0.] * 7))
        data['phase'].append(r.get('phase', 'unknown')); data['control_path'].append(r.get('control_path', 'unknown'))
        gains[str((tuple(r['kp']), tuple(r['kd'])))] += 1
    if group: segments.append(group)
    arrays = {k: np.asarray(v) for k, v in data.items()}
    record.update(rows_by_type=dict(counters), cycles_in_date_window=ndate,
                  usable_cycles=len(data['wall']), invalid_cycle_vectors=invalid,
                  observed_gains=dict(gains), fault_events=events)
    if not len(data['wall']): return None, []
    cache = OUT / 'arrays' / (hashlib.sha256(str(path).encode()).hexdigest()[:12] + '.npz')
    np.savez_compressed(cache, **arrays)
    record['numeric_cache'] = str(cache.relative_to(OUT))
    report_segments = []
    for ids in segments:
        ids = np.asarray(ids)
        duration = float(arrays['mono'][ids[-1]] - arrays['mono'][ids[0]])
        phase = str(arrays['phase'][ids[0]])
        fixed = 'hold' in phase
        item = {'source': record['path'], 'phase': phase, 'control_path': str(arrays['control_path'][ids[0]]),
                'cycles': len(ids), 'duration_s': duration, 'start_wall': float(arrays['wall'][ids[0]]),
                'end_wall': float(arrays['wall'][ids[-1]]), 'fixed_command': fixed,
                'kp_j1': float(arrays['kp'][ids[0], 0]), 'kd_j1': float(arrays['kd'][ids[0], 0]),
                'j1_ff_nm': stats(arrays['ff'][ids, 0]), 'j1_error_deg': stats(np.rad2deg(arrays['qd'][ids, 0] - arrays['q'][ids, 0])),
                'j1_torque_nm': stats(arrays['tau'][ids, 0]), 'j1_angle_ptp_deg': float(np.rad2deg(np.ptp(arrays['q'][ids, 0]))),
                'q_representative': np.median(arrays['q'][ids], axis=0).tolist(),
                'clock_offset_range_ms': float(np.ptp(arrays['wall'][ids] - arrays['mono'][ids])*1000)}
        item['candidate_arithmetic'] = []
        # Host velocity is not the unobserved firmware-internal velocity signal.
        error = arrays['qd'][ids, 0] - arrays['q'][ids, 0]
        verr = arrays['vd'][ids, 0] - arrays['velocity_host'][ids, 0]
        for kp, kd in GAIN_GRID:
            item['candidate_arithmetic'].append({'kp': kp, 'kd': kd,
                'nominal_pd_fixed_signals_nm': stats(kp*error + kd*verr),
                'semantics': 'Frozen measured signals and host velocity proxy; not changed-gain closed-loop current.'})
        if fixed and duration >= .5:
            take = ids[arrays['wall'][ids] >= arrays['wall'][ids[0]] + min(.25, duration*.1)]
            tt = arrays['pt'][take, 0]
            ix = np.r_[True, np.diff(tt) > 0]
            item['position_spectrum'] = spectrum(tt[ix], arrays['q'][take[ix], 0])
        report_segments.append(item)
    return arrays, report_segments


def process_wire(path, record, raw_store):
    counts = Counter(); ids = Counter(); errors = 0; first = last = None
    selected = defaultdict(list); metadata = None; clocks = []
    for _, r in read_rows(path):
        typ = r.get('type', 'unknown'); counts[typ] += 1
        if typ == 'metadata': metadata = r
        wall = r.get('wall_time', r.get('received_wall_s'))
        if wall is not None:
            if first is None: first = wall
            last = wall
        if typ == 'host_sample': clocks.append(r['wall_time'] - r['monotonic_time'])
        if typ in ('frame', 'sdk_tx', 'sdk_rx_dispatch'):
            ids[hex(r['id'])] += 1
            errors += bool(r.get('error') or r.get('is_error_frame'))
        if typ == 'frame':
            b = bytes.fromhex(r['data_hex'])
            if r['id'] == 0x251:
                selected['motor'].append([r['can_timestamp_s'], int.from_bytes(b[2:4], 'big', signed=True)*.001,
                                          int.from_bytes(b[:2], 'big', signed=True)*.001])
            elif r['id'] == 0x2a5:
                selected['position'].append([r['can_timestamp_s'], np.deg2rad(int.from_bytes(b[:4], 'big', signed=True)*.001)])
    record.update(rows_by_type=dict(counts), ids=dict(ids), error_records=int(errors),
                  first_observed_wall=first, last_observed_wall=last,
                  heartbeat_clock_offset_range_ms=float(np.ptp(clocks)*1000) if clocks else None)
    if selected:
        raw_store[str(path.parent)] = {k: np.asarray(v) for k, v in selected.items()}
    # Keep only the provenance fields, never copy arbitrary environment/command data.
    if metadata:
        record['metadata_fields'] = {k: metadata.get(k) for k in ('schema_version', 'capture_program_transmits', 'driver', 'sdk_version')}


def poly(order, u):
    if order == 5:
        return 10*u**3-15*u**4+6*u**5, 30*u**2-60*u**3+30*u**4, 60*u-180*u**2+120*u**3, 60-360*u+360*u**2
    return (35*u**4-84*u**5+70*u**6-20*u**7,
            140*u**3-420*u**4+420*u**5-140*u**6,
            420*u**2-1680*u**3+2100*u**4-840*u**5,
            840*u-5040*u**2+8400*u**3-4200*u**4)


U = np.linspace(0, 1, 10001)
CONSTANTS = {order: [float(np.max(abs(x))) for x in poly(order, U)[1:]] for order in (5, 7)}


def time_scale(q0, q1, order, velocity=np.deg2rad(8), acceleration=np.deg2rad(8)):
    extent = float(np.max(abs(q1-q0)))
    v, a, j = CONSTANTS[order]
    duration = max(.001, extent*v/velocity, math.sqrt(extent*a/acceleration))
    return duration, extent*v/duration, extent*a/duration**2, extent*j/duration**3


def dynamic_addition(grav, q, v, a):
    """Inverse dynamics minus static gravity, using planned derivatives only."""
    import mujoco
    model, data = grav._model, grav._data
    data.qpos[:] = 0; data.qpos[:7] = q
    data.qvel[:] = 0; data.qacc[:] = 0
    mujoco.mj_inverse(model, data)
    g = data.qfrc_inverse[:7].copy()
    data.qvel[:7] = v; data.qacc[:7] = a
    mujoco.mj_inverse(model, data)
    return g, data.qfrc_inverse[:7].copy()-g


def corners(q):
    """Compress recorded collinear pieces; retain corners and recorded prefix endpoint."""
    nonzero = np.r_[True, np.max(abs(np.diff(q, axis=0)), axis=1) > 1e-9]
    q = q[nonzero]
    if len(q) < 3: return q
    edges = np.diff(q, axis=0)
    unit = edges / np.linalg.norm(edges, axis=1)[:, None]
    out = [q[0]]; direction = unit[0]
    for k in range(1, len(unit)):
        if np.linalg.norm(unit[k]-direction) > 1e-4:
            out.append(q[k]); direction = unit[k]
    out.append(q[-1])
    return np.asarray(out)


def process_trajectory(path, record, grav, dynamic_rows):
    q, times, actual, all_v, all_torque = [], [], [], [], []
    count = 0; invalid = 0
    for _, r in read_rows(path):
        count += 1
        if len(r.get('q_des', [])) != 7 or not np.isfinite(r['q_des']).all(): invalid += 1; continue
        q.append(r['q_des']); times.append(r['t'])
        actual.append(r.get('q_actual', r['q_des']))
        all_v.append(r.get('dq_des', [0]*7)); all_torque.append(r.get('torque', [float('nan')]*7))
    record.update(rows=count, usable_rows=len(q), invalid_rows=invalid)
    if len(q) < 2: return None
    q = np.asarray(q); waypoints = corners(q)
    profile_rows = []
    for order in (5, 7):
        edges = []; max_tau_add = np.zeros(7); max_total_ff = np.zeros(7)
        for q0, q1 in zip(waypoints[:-1], waypoints[1:]):
            duration, velocity, acceleration, jerk = time_scale(q0, q1, order)
            edges.append({'duration_s': duration, 'velocity_peak_deg_s': float(np.rad2deg(velocity)),
                          'acceleration_peak_deg_s2': float(np.rad2deg(acceleration)),
                          'jerk_peak_deg_s3': float(np.rad2deg(jerk))})
            # Include endpoints and enough samples to cover the smooth time scaling.
            u = np.linspace(0, 1, max(21, min(301, int(duration*20)+1)))
            s, ds, dds, _ = poly(order, u)
            for k in range(len(u)):
                qq = q0 + (q1-q0)*s[k]
                vv = (q1-q0)*ds[k]/duration
                aa = (q1-q0)*dds[k]/duration**2
                g, addition = dynamic_addition(grav, qq, vv, aa)
                existing = g*np.asarray([1,1.25,1,1.25,1,1,1.5])
                max_tau_add = np.maximum(max_tau_add, abs(addition))
                max_total_ff = np.maximum(max_total_ff, abs(existing+addition))
        item = {'order': order, 'duration_s': sum(e['duration_s'] for e in edges), 'edges': edges,
                'max_abs_model_dynamic_addition_nm': max_tau_add.tolist(),
                'max_abs_existing_gravity_plus_dynamic_nm': max_total_ff.tolist(),
                'end_velocity_zero': True, 'end_acceleration_zero': True,
                'end_jerk_zero': order == 7}
        profile_rows.append(item)
        dynamic_rows.append({'source': record['path'], **item})
    # Verify every recorded point is on a retained polyline, not just a new direct shortcut.
    maximum_distance = 0.
    for point in q:
        distances = []
        for a, b in zip(waypoints[:-1], waypoints[1:]):
            edge = b-a; alpha = np.clip(np.dot(point-a, edge)/np.dot(edge, edge), 0, 1)
            distances.append(np.linalg.norm(point-a-alpha*edge))
        if distances: maximum_distance = max(maximum_distance, min(distances))
    assert maximum_distance < 1e-5, (path, maximum_distance)
    assert all(e['velocity_peak_deg_s'] <= 8.00001 and e['acceleration_peak_deg_s2'] <= 8.00001
               for item in profile_rows for e in item['edges'])
    return {'source': record['path'], 'recorded_duration_s': float(max(times)-min(times)),
            'recorded_points': len(q), 'retained_waypoints': len(waypoints),
            'max_polyline_error_rad': maximum_distance, 'profiles': profile_rows,
            'scope': 'Recorded reference path/prefix only; no unexecuted route validation, no actual-arm prediction.'}


def raw_model_checks(segments, raw_store):
    results = []
    for seg in segments:
        if not seg['fixed_command'] or seg['duration_s'] < .6 or seg['j1_torque_nm']['std'] < 1: continue
        parent = ROOT / seg['source']
        raw = next((value for directory, value in raw_store.items() if str(parent).startswith(directory+'/')), None)
        if raw is None or 'position' not in raw or 'motor' not in raw: continue
        low = seg['start_wall']+min(.25, seg['duration_s']*.1)
        high = min(seg['end_wall'], low+20)
        p = raw['position']; m = raw['motor']
        p = p[(p[:,0]>=low)&(p[:,0]<=high)]; m = m[(m[:,0]>=low)&(m[:,0]<=high)]
        if len(p)<40 or len(m)<40: continue
        if np.max(np.diff(p[:,0])) > .05: continue
        dt = float(np.median(np.diff(p[:,0])))
        t = np.arange(max(p[0,0],m[0,0]), min(p[-1,0],m[-1,0]), dt)
        q = np.interp(t,p[:,0],p[:,1]); tau=np.interp(t,m[:,0],m[:,1])*4.72570956
        # q_ref is constant; its mean offset is irrelevant to the AC comparison.
        error = -(q-q.mean()); sensitivity=[]
        for window in (5,7,9):
            v=signal.savgol_filter(q,window,3,deriv=1,delta=dt)
            nominal=seg['kp_j1']*error-seg['kd_j1']*v
            sensitivity.append({'derivative_window_samples':window,
                'observed_ac_torque_rms_nm':float(tau.std()), 'nominal_ac_pd_rms_nm':float(nominal.std()),
                'observed_over_nominal_ac_ratio':float(tau.std()/max(nominal.std(),1e-12))})
        f, pq=signal.welch(q,fs=1/dt,nperseg=min(512,len(q)))
        _, pt=signal.welch(tau,fs=1/dt,nperseg=min(512,len(q)))
        band=(f>=10)&(f<=min(55,.45/dt)); k=np.where(band)[0][np.argmax(pt[band])]
        ratio=float(np.sqrt(pt[k]/max(pq[k],1e-30)))
        expected=float(np.hypot(seg['kp_j1'],2*np.pi*f[k]*seg['kd_j1']))
        results.append({'source':seg['source'],'phase':seg['phase'],'duration_s':float(t[-1]-t[0]),
            'sampled_peak_hz':float(f[k]),'spectral_effort_angle_ratio_nm_rad':ratio,
            'nominal_pd_magnitude_at_peak':expected,'spectral_ratio_over_nominal':ratio/expected,
            'derivative_sensitivity':sensitivity,
            'interpretation':'Consistency diagnostic with external position-derived velocity; firmware velocity is unobserved. Not an identified gain conversion.'})
    return results


def logged_reference_dynamics(manifest, grav):
    """Evaluate every eligible saved command; never differentiate measured oscillation."""
    output=[]
    for record in manifest:
        if record['kind']!='cycles' or not record.get('numeric_cache'): continue
        print('logged-reference inverse dynamics: '+record['path'],flush=True)
        a=dict(np.load(OUT/record['numeric_cache']))
        n=len(a['wall']); acceleration=np.zeros((n,7)); boundary=np.zeros(n,dtype=bool)
        start=0
        for end in range(1,n+1):
            if end<n and a['phase'][end]==a['phase'][start]: continue
            dt=np.diff(a['mono'][start:end])
            if end-start>=3 and np.all(dt>0):
                acceleration[start:end]=np.gradient(a['vd'][start:end],a['mono'][start:end],axis=0)
            boundary[start]=True;boundary[end-1]=True;start=end
        rows=[]; stationary=[]; tested=0; excluded=Counter(); limit_counts=Counter()
        for k in range(n):
            if 'impedance' in a['control_path'][k]: excluded['cartesian_impedance_not_joint_trajectory']+=1;continue
            if boundary[k]: excluded['phase_boundary_derivative_not_identifiable']+=1;continue
            if not np.isfinite(acceleration[k]).all(): excluded['invalid_derivative']+=1;continue
            g, add=dynamic_addition(grav,a['qd'][k],a['vd'][k],acceleration[k])
            rows.append(add);tested+=1
            if 'hold' in a['phase'][k] and np.max(abs(a['vd'][k]))<1e-12 and np.max(abs(acceleration[k]))<1e-12:
                stationary.append(float(np.max(abs(add))))
            existing=g*np.array([1,1.25,1,1.25,1,1,1.5])
            for alpha in (0.,.25,.5,1.):
                if np.max(abs(existing+alpha*add))>14:limit_counts[str(alpha)]+=1
        add=np.asarray(rows)
        output.append({'source':record['path'],'saved_cycles':n,'evaluated_cycles':tested,
            'excluded_cycles':dict(excluded),
            'per_joint_dynamic_addition_nm':[stats(add[:,j]) for j in range(7)] if len(add) else [],
            'static_addition_max_abs_nm':max(stationary) if stationary else None,
            'stationary_samples':len(stationary),'hypothetical_ff_over_14nm_samples':dict(limit_counts),
            'semantics':'Exact saved planned references + within-phase numerical derivative; not measured acceleration and not changed-controller feedback prediction.'})
    return output


def main():
    OUT.mkdir(exist_ok=True); (OUT/'arrays').mkdir(exist_ok=True)
    before={p:sha(ROOT/p) for p in RUNTIME_FILES}
    before_path=OUT/'runtime_hashes_before.json'
    if not before_path.exists(): dump(before_path,before)
    roots=[ROOT/'logs',Path('/home/yx/yx/panda_ws/src/real-nero-grasp-main/logs')]
    inputs=[]; excluded=Counter()
    for root in roots:
        for path in sorted(root.rglob('*.jsonl*')):
            typ=kind(path)
            if typ is None: continue
            day=session_date(path)
            if day is None or not '2026-11-10' <= day <= '2026-11-14':
                excluded['outside_session_date_or_no_date']+=1; continue
            inputs.append((path,typ,day))
    sys.path.insert(0,str(ROOT))
    from control_backends.force_ctrl.gravity_comp import NeroGravityCompensator
    import mujoco
    grav=NeroGravityCompensator()
    manifest=[]; segments=[]; trajectories=[]; dynamics=[]; raw_store={}; moment=[]
    for index,(path,typ,day) in enumerate(inputs,1):
        rel=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
        record={'path':rel,'kind':typ,'session_date':day,'bytes':path.stat().st_size,'sha256':sha(path)}
        print(f'[{index}/{len(inputs)}] {typ} {rel}',flush=True)
        if typ=='cycles':
            arrays, ss=process_cycles(path,record); segments.extend(ss)
            for seg in ss:
                grav.compute(np.array(seg['q_representative']))
                matrix=np.zeros((grav._model.nv,grav._model.nv))
                mujoco.mj_fullM(grav._model,grav._data,matrix)
                seg['model_j1_inertia_kg_m2']=float(matrix[0,0]); moment.append(float(matrix[0,0]))
        elif typ=='trajectory':
            result=process_trajectory(path,record,grav,dynamics)
            if result: trajectories.append(result)
        else: process_wire(path,record,raw_store)
        record['status']='processed';manifest.append(record)
        dump(OUT/'manifest.partial.json',manifest)
    checks=raw_model_checks(segments,raw_store)
    logged_dynamics=logged_reference_dynamics(manifest,grav)
    gain_sets=Counter()
    for record in manifest:
        gain_sets.update(record.get('observed_gains',{}))
    all_dates=sorted(set(r['session_date'] for r in manifest))
    candidate_rows=[]
    inertia=np.asarray(moment)
    for kp,kd in GAIN_GRID:
        candidate_rows.append({'kp_j1':kp,'kd_j1':kd,
            'stiffness_ratio_to_recorded_30':kp/30,
            'ideal_rigid_joint_damping_ratio_range':[float(np.min(kd/(2*np.sqrt(kp*inertia)))),float(np.max(kd/(2*np.sqrt(kp*inertia))))],
            'ideal_rigid_joint_natural_frequency_hz_range':[float(np.min(np.sqrt(kp/inertia)/(2*np.pi))),float(np.max(np.sqrt(kp/inertia)/(2*np.pi)))],
            'validated_closed_loop_current_prediction':False})
    after={p:sha(ROOT/p) for p in RUNTIME_FILES}
    assert before==after,'Active runtime files changed during this offline run'
    dump(OUT/'runtime_hashes_after.json',after)
    report={'schema_version':1,'hardware_accessed':False,'active_runtime_modified':False,
            'date_window_local':['2026-11-10T00:00:00+08:00','2026-11-15T00:00:00+08:00'],
            'coverage':{'files':len(manifest),'by_kind':dict(Counter(r['kind'] for r in manifest)),
                'dates':all_dates,'usable_cycles':sum(r.get('usable_cycles',0) for r in manifest),
                'segments':len(segments),'fixed_segments':sum(s['fixed_command'] for s in segments),
                'trajectory_files_retimed':len(trajectories),'excluded':dict(excluded)},
            'observed_gain_sets':dict(gain_sets),'candidate_gain_grid':candidate_rows,
            'raw_nominal_model_checks':checks,'segments':segments,'trajectory_tests':trajectories,
            'model_dynamic_feedforward':dynamics,
            'saved_reference_dynamics':logged_dynamics,
            'model_qualification':{'qualified_for_closed_loop_gain_optimization':False,
                'reason':'All recorded gains are identical; hidden drive velocity/units and higher-order dynamics are unobserved; nominal PD consistency fails in independent raw oscillation windows.',
                'hypothetical_current_reduction_percent':None},
            'selection':{'deployment_allowed':False,'validated_optimum_available':False,
                'first_single_factor_probe':{'kp':[20,30,30,15,10,5,5],'kd':[2,2,2,1,.5,.3,.3],
                    'basis':'Design choice: one-third lower J1 stiffness, unchanged damping; not an empirically optimized or certified safe gain.',
                    'prerequisites':'Protected fixed-target validation, verified drive units/sign/output limits, continuous hold supervision and verified stop handling.'},
                'trajectory_proposal':'Seventh-order C3 scalar retiming on the same polyline, keep 8deg/s and 8deg/s2 bounds.',
                'dynamic_feedforward_proposal':'Compute inverse-dynamics addition M*desired_acceleration + velocity terms, add to existing gravity once; offline only until model/drive validation.'},
            'limitations':['No new-gain physical observations: frozen-signal replay cannot predict changed-gain feedback or fault rate.',
                'URDF lacks validated payload/camera/cable and reflected actuator dynamics; scalar rigid model does not identify flexible/internal drive modes.',
                'Retiming tests preserve recorded path/prefix only; stopped runs do not validate missing/unexecuted path portions.',
                'Passive and SDK traces are coverage/provenance and consistency checks, not independent additional controlled trials.',
                'Only dated MIT telemetry under the two scanned log roots is included; no full videos or unrelated ordinary-mode handover data are inferred to be MIT.']}
    dump(OUT/'manifest.json',manifest);dump(OUT/'results.json',report)
    with (OUT/'segments.csv').open('w',newline='') as f:
        fields=['source','phase','duration_s','fixed_command','kp_j1','kd_j1','j1_angle_ptp_deg','clock_offset_range_ms','model_j1_inertia_kg_m2']
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(segments)
    dump(OUT/'candidate_parameters_OFFLINE_ONLY.json',report['selection'])
    print(json.dumps({'coverage':report['coverage'],'gain_set_count':len(gain_sets),'raw_model_checks':len(checks),'runtime_unchanged':before==after}),flush=True)


if __name__=='__main__': main()
