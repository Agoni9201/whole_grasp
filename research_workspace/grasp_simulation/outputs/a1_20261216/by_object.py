"""Inspect the saved A1 split and sensitivity of paired outcomes to banana exclusion."""
from pathlib import Path
from collections import Counter, defaultdict
import csv, json, sys
here=Path(__file__).resolve().parent
project=here.parents[2]
sys.path.insert(0,str(project))
from genx_adapter.dataset_1201 import load_scene
from genx_adapter.scripts.audit_compact import read_pose, error_norms
import numpy as np

def read(p):
    return json.loads(p.read_text())

def records(p):
    with p.open() as f:
        return list(csv.DictReader(f))

manifest=read(project/'genx_adapter/outputs/stage1_1207_reg_a1_20261216/split_manifest.json')
assert manifest==read(project/'genx_adapter/outputs/stage1_1207_reg/split_manifest.json')
data=defaultdict(Counter)
ids=set()
for p in sorted((project/'data/train1207').rglob('scene_meta.json')):
    m=read(p)
    if m['scene_id'] not in manifest['splits']['train']:
        continue
    s=load_scene(p,project/'whole-grasp',use_recorded_table_plane=True)
    assert s.scene_id not in ids
    ids.add(s.scene_id)
    group=data[s.object_id]
    group['scenes']+=1
    labels={r['variant_id']:r for r in read(p.parent/'refined_grasps.json')}
    originals={r['candidate_id']:read_pose(r['pose_base_asset']) for r in read(p.parent/'raw_grasps.json')}
    pairs=iter(s.b_pairs)
    n=0
    for t in s.a_targets:
        r=labels[t.variant_id]
        status={None:'unknown',True:'success',False:'failed'}[r['physical_grasp_success']]
        group['A']+=1
        group[status]+=1
        if status=='failed':
            assert r['validation_status']=='pass' and r['executed']
        if t.candidate_id not in originals:
            continue
        dist,angle=error_norms(originals[t.candidate_id],read_pose(r['pose_base_asset']))
        if dist*1000>.5 or np.degrees(angle)>.5:
            b=next(pairs)
            assert b.pose_good_centered.equal(t.pose_good_centered) and b.method==t.method
            assert b.weight==t.weight and np.isclose(b.trans_mm,dist*1000) and np.isclose(b.rot_deg,np.degrees(angle))
            group['B']+=1
            group['B_'+status]+=1
            n+=1
    assert n==len(s.b_pairs)
assert ids==set(manifest['splits']['train'])
print('category scenes A success failed unknown B B_success B_failed B_unknown')
for label,c in [*sorted(data.items()),('total',sum(data.values(),Counter()))]:
    print(label,*[c[k] for k in 'scenes A success failed unknown B B_success B_failed B_unknown'.split()])
prior=here.parent/'real_replay_20261216'
labels={r['source']:r['label'] for r in records(prior/'inventory.csv') if r['use']=='legacy_rebuild'}
by_arm={'B1':{r['source']:r for r in records(prior/'per_scene.csv') if r['arm']=='B1' and r['source'] in labels}}
for arm in ['A0','A1']:
    by_arm[arm]={r['source']:r for r in records(here/'real_by_scene.csv') if r['arm']==arm and r['task']=='Ours_05' and r['source'] in labels}
assert all(set(rows)==set(labels) for rows in by_arm.values())
print('legacy category scenes N passes(B1 A0 A1) J7_le100_and_pass(B1 A0 A1)')
for name in sorted(set(labels.values()))+['non-banana']:
    keys=[k for k,v in labels.items() if v==name or (name=='non-banana' and v!='banana')]
    assert all(int(rows[k]['n'])==32 for rows in by_arm.values() for k in keys)
    print(name,len(keys),len(keys)*32,*[sum(int(rows[k][metric]) for k in keys)
          for metric in ('passed','j7_le100') for rows in by_arm.values()])
