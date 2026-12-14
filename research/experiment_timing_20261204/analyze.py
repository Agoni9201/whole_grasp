from pathlib import Path
from collections import Counter
from datetime import datetime
import csv
import json
import re
import statistics

ROOT = Path('/home/yx/yx/panda_ws/src/whole-grasp')
RUN_IDS = {
    '2026-12-04_18-38-45_958085_p282658', '2026-12-04_18-33-17_068222_p261008',
    '2026-12-04_18-24-45_194299_p252086', '2026-12-04_16-53-52_918580_p240964',
    '2026-12-04_16-45-02_764640_p223043', '2026-12-04_16-38-35_800359_p202959',
    '2026-12-04_16-30-57_263802_p192765', '2026-12-04_16-15-03_086190_p180528',
    '2026-12-04_16-06-50_090073_p170764', '2026-12-04_15-50-03_686219_p148777',
}
records = {}
for index in (ROOT / 'logs').rglob('experiment_results.jsonl'):
    for line in index.read_text(errors='replace').splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if record.get('run_id') in RUN_IDS:
            records[record['run_id']] = (index, record)
assert len(records) == 10
rows, candidates, details = [], [], []
for rid, (index, record) in sorted(records.items()):
    run = ROOT / record['artifacts']['run_dir']
    terminal = index.parent.parent / 'terminal.log'
    text = terminal.read_text(errors='replace')
    scenes = [json.loads(p.read_text()) for p in run.glob('scene_*/scene_meta.json')]
    gen_seconds = sum(s['genx_model']['generation_seconds'] for s in scenes)
    generation_interval = sum(s['q_planning_start']['read_started_monotonic']
                              - s['generation_request_monotonic'] for s in scenes)
    startup_interval = sum(s['q_generation_start']['read_started_monotonic']
                           - s['generation_request_monotonic'] for s in scenes)
    events = record['stage_events']
    start = next(datetime.fromisoformat(e['timestamp']) for e in events if e['stage'] == 'active_view')
    end = next(datetime.fromisoformat(e['timestamp']) for e in events if e['stage'] == 'grasp_planning')
    first_motion = next(datetime.fromisoformat(e['timestamp']) for e in events
                        if e['stage'].startswith('motion:free_open:active_center'))
    stats, batch, pending, local_candidates = [], 0, {}, []
    for line in text.splitlines():
        reject = re.search(r'\[grasp\]\[workflow\]\[reject\].*?candidate=(\d+).*?/stage=([^/]+)/', line)
        if reject:
            pending.setdefault(int(reject[1]), {}).update(stage=reject[2], reason=line)
        timer = re.search(r'\[grasp\]\[planning-stats\]\[candidate\] idx=(\d+) seconds=([\d.]+) ok=(True|False)', line)
        if timer:
            item = pending.setdefault(int(timer[1]), {})
            item.update(run_id=rid, batch=batch, candidate_index=int(timer[1]),
                        seconds=float(timer[2]), passed=timer[3] == 'True')
            reason = item.get('reason', '')
            if item['passed']:
                item.update(stage='passed', failure_kind=None)
            elif 'flange z=' in reason and '--min-flange-z' in reason:
                item['failure_kind'] = 'flange_height_limit'
            elif 'support_release_non_monotonic' in reason:
                item['failure_kind'] = 'support_release_non_monotonic'
            elif 'gets within' in reason:
                item['failure_kind'] = 'path_clearance'
            elif 'no valid joint solution' in reason or 'IK failed' in reason:
                item['failure_kind'] = 'ik_no_solution'
            elif 'joint-limit margin' in reason or 'joint margin' in reason:
                item['failure_kind'] = 'joint_limit_margin'
            else:
                item['failure_kind'] = 'other'
            local_candidates.append(item.copy())
        if '[grasp][planning-stats] input=' in line:
            values = {k: float(v) if '.' in v else int(v)
                      for k, v in re.findall(r'(\w+)=([\d.]+)', line)}
            values['source_line'] = line
            stats.append(values)
            batch += 1
            pending = {}
    assert stats, rid
    total = lambda name: sum(s.get(name, 0) for s in stats)
    failed_pre = [c for c in local_candidates if not c['passed'] and c.get('stage') == 'pregrasp']
    row = dict(
        run_id=rid, time=record['started_at'][11:19],
        target=record['target']['requested_class'],
        genx_generation_seconds=gen_seconds,
        genx_request_to_planning_seconds=generation_interval,
        genx_request_to_worker_ready_seconds=startup_interval,
        active_view_phase_seconds=(end-start).total_seconds(),
        active_to_first_motion_seconds_including_confirmation=(first_motion-start).total_seconds(),
        active_view_selection_compute_seconds=None, active_view_ik_seconds=None,
        grasp_ik_solver_seconds=None,
        automatic_ik_and_path_seconds=total('total_seconds'),
        checked_candidates=total('full_preflight'), valid_candidates=total('valid'),
        ik_calls=total('ik_calls'), ik_seed_trials=total('ik_seed_trials'),
        per_seed_ik_timeout_seconds=scenes[0]['configuration']['ik_timeout'],
        collision_configurations=total('collision_configs'),
        pregrasp_failures=total('pregrasp'), grasp_failures=total('grasp'),
        support_release_failures=total('support_release'), lift_failures=total('lift'),
        pregrasp_failed_candidate_seconds=sum(c['seconds'] for c in failed_pre),
        pregrasp_ik_no_solution=sum(c['failure_kind']=='ik_no_solution' for c in failed_pre),
        pregrasp_path_clearance=sum(c['failure_kind']=='path_clearance' for c in failed_pre),
        pregrasp_joint_limit=sum(c['failure_kind']=='joint_limit_margin' for c in failed_pre),
        pregrasp_flange_height=sum(c['failure_kind']=='flange_height_limit' for c in failed_pre),
        pregrasp_other=sum(c['failure_kind']=='other' for c in failed_pre),
        teacher_route_calls=sum(len(s.get('teacher_contexts', [])) for s in scenes),
        automatic_candidate_records=len(local_candidates),
        total_experiment_seconds=record['total_time_s'], terminal_log=str(terminal.relative_to(ROOT)),
    )
    assert len(local_candidates)==row['checked_candidates'], (rid, row)
    assert len(failed_pre)==row['pregrasp_failures'], (rid, row)
    rows.append(row)
    candidates.extend(local_candidates)
    details.append(dict(run_id=rid, planning_summaries=stats,
                        configuration={k:v for k,v in scenes[0]['configuration'].items()
                            if k.startswith(('ik_', 'grasp_fast_', 'active_side_roll_'))},
                        teacher_contexts=scenes[0].get('teacher_contexts', [])))

def summary(key):
    values=[r[key] for r in rows if r[key] is not None]
    return dict(sum=sum(values), mean=statistics.mean(values), median=statistics.median(values),
                minimum=min(values), maximum=max(values))

aggregate={key:summary(key) for key in ('genx_generation_seconds', 'genx_request_to_planning_seconds',
           'active_view_phase_seconds', 'automatic_ik_and_path_seconds', 'pregrasp_failed_candidate_seconds')}
aggregate['counts']={key:sum(r[key] for r in rows) for key in (
    'checked_candidates','valid_candidates','ik_calls','ik_seed_trials','collision_configurations',
    'pregrasp_failures','grasp_failures','support_release_failures','lift_failures',
    'pregrasp_ik_no_solution','pregrasp_path_clearance','pregrasp_joint_limit','pregrasp_flange_height','pregrasp_other')}
out=ROOT/'research/experiment_timing_20261204'
out.mkdir(parents=True,exist_ok=True)
with (out/'recent10_summary.csv').open('w',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
with (out/'candidate_costs.csv').open('w',newline='') as stream:
    fields=['run_id','batch','candidate_index','seconds','passed','stage','failure_kind','reason']
    writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(candidates)
report=dict(scope='Latest 10 completed runs present when analysis began; previously deleted runs excluded',
            definitions={
                'genx_generation_seconds':'Recorded generator/discriminator planning call; excludes worker startup and model loading',
                'genx_request_to_planning_seconds':'Parent monotonic times from generation request to joint feedback read before candidate planning; includes startup/load/IPC/output handling',
                'active_view_phase_seconds':'Wall time from active_view stage to grasp_planning; includes motion, capture, reconstruction and operator confirmation/preview waits, NOT pure selection inference',
                'automatic_ik_and_path_seconds':'Recorded automatic candidate preflight total; includes IK, joint checks and collision/path checks, excludes subsequent virtual editor verifications',
                'pregrasp_failed_candidate_seconds':'Total wall time spent on automatic candidates ultimately rejected at the pregrasp stage',
                'missing_separate_ik_times':'No per-IK start/end duration or active selection compute duration exists in these retained logs; null means unavailable, never zero',
            },aggregate=aggregate,runs=rows,candidate_costs=candidates,evidence=details)
(out/'recent10_timing.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(aggregate,ensure_ascii=False,indent=2))
for row in rows:
    print(row['time'],row['target'], 'gen',round(row['genx_generation_seconds'],3),
          'gen-all',round(row['genx_request_to_planning_seconds'],2),
          'active-wall',round(row['active_view_phase_seconds'],1),
          'plan',row['automatic_ik_and_path_seconds'],
          'pre-fail',str(row['pregrasp_failures'])+'/'+str(row['checked_candidates']),
          'pre-fail-seconds',round(row['pregrasp_failed_candidate_seconds'],3),
          'pre-types',row['pregrasp_ik_no_solution'],row['pregrasp_path_clearance'],row['pregrasp_other'])
print('longest_candidate_records',json.dumps(sorted(candidates,key=lambda c:c['seconds'],reverse=True)[:5],ensure_ascii=False))
print('saved',out)
