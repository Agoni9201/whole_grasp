"""Validate the fixed development slice and produce a row-level audit."""
from pathlib import Path
from hashlib import sha256
import json,csv
from collections import Counter
import numpy as np

F=Path(__file__).resolve().parent
D=F.parent/'revo_opposition_20261221'
B=F.parent/'revo_review_20261221'
A=F.parent/'revo_power_20261221'
def read(path):
    return json.loads(path.read_text())

def verify_case(c,r):
    rec=r['recovery']
    first=rec['first_model']
    source=read(D/f"{c['scene']}_{c['model']}.json")
    assert source['scene_seed']==r['scene_seed'] and source['target_object']==r['target_object']
    assert c['approach']==r['approach_mode'] and r['hand']['preset']=='power'
    assert rec['first_q']==source['q_generation_start']
    ck=B/'pilot/best.pt' if c['model']=='pilot' else A/'expanded/best.pt'
    assert first['checkpoint_sha256']==sha256(ck.read_bytes()).hexdigest()
    for k in ['model_centered_points_sha256','initial_noise_sha256','checkpoint_sha256']:
        assert first[k]==source['model'][k],k
    assert rec['shots'] in (0,1) and rec['rejected'] and r['repair_budget']==0
    assert all(not item['scan']['bilateral'] for item in rec['rejected'])
    rescan=[item['rescanned'] for item in rec['rejected'] if 'rescanned' in item]
    if rec['status'] in ('plan_recovered','exhausted','previous_recovered'):
        assert rec['shots']==1 and len(rescan)==len(rec['rejected'])
        assert r['views'][-1]['view']=='recovery' and rec['novelty_deg']>=13
        assert rec['requested']['roundtrip_clear']
        for key in ('initial_noise_sha256','checkpoint_sha256','strength','count','passes','topk','guidance_scale','residual_s_min'):
            assert r['model'][key]==first[key]
        np.testing.assert_allclose(r['q_generation_start'],rec['restored_q'],rtol=0,atol=1.e-8)
        assert first['model_centered_points_sha256']!=r['model']['model_centered_points_sha256']
    selected=r['refined_grasps']
    assert len(selected)==int(rec['status'] in ('plan_recovered','previous_recovered'))
    assert sum(bool(x['executed']) for x in r['raw_grasps'])<=1
    row=selected[0] if selected else {}
    if selected:
        assert row['revo_opposition']['bilateral'] and row['full_path']=='pass'
        assert row['method']==('revalidated_previous' if rec['status']=='previous_recovered' else 'validated_original')
    assert bool(row.get('physical_grasp_success'))==r['trial_success']
    return dict(scene=c['scene'],object=r['target_object'],scene_seed=r['scene_seed'],model=c['model'],
        approach=c['approach'],shots=rec['shots'],status=rec['status'],before=rec.get('before_n'),after=rec.get('after_n'),
        rejected=len(rec['rejected']),rescanned=len(rescan),newly_bilateral=sum(x['bilateral'] for x in rescan),
        plan=int(bool(selected)),candidate=row.get('generator_index'),executed=int(r['executed']),
        result=('held' if r['trial_success'] else row.get('failure_category','no_plan')),held=int(r['trial_success']))

cases=[r for r in csv.DictReader((D/'results.csv').open()) if r['ranking']=='intersect' and r['group']=='new']
assert len(cases)==32 and Counter(c['status'] for c in cases)['no_plan']==6
losses=list(csv.DictReader((F/'losses.csv').open()))
assert len(losses)==6
for c in cases:
    if c['status']=='lost_payload':
        stats=read(F/'telemetry'/c['file'])['stats']
        assert str(stats['idx'])==c['selected'] and not stats['neighbor_contact']
        assert {k:str(v) for k,v in stats.items()} in losses
print('old:',dict(Counter(c['status'] for c in cases)))
print('lift peaks mm:',sorted(float(x['lift_peak_mm']) for x in losses))
cli=read(F/'cli.json')
rows=[]
for c in cases:
    if c['status']!='no_plan':continue
    key='_'.join(c[k] for k in ('scene','model','approach'))
    r=read(F/(key+'.json'))
    row=verify_case(c,r)
    if row["status"] in ("exhausted","previous_recovered"):
        repeated=read(F/("previous_"+key+".json"))
        assert repeated["requested"]==r["recovery"]["requested"]
        checks=repeated["rechecked"]
        assert len(checks)==row["newly_bilateral"]
        picked=repeated["selected"]
        if picked:
            idx=picked['generator_index']
            assert any(x['index']==idx and x['passed'] for x in checks)
            assert picked['revo_opposition']['bilateral'] and picked['full_path']=='pass'
            pose=read(D/f"{c['scene']}_{c['model']}.json")["raw_grasps"][idx]["pose_base_asset"]
            np.testing.assert_array_equal(picked['pose_base_asset'],pose)
            row.update(status="previous_recovered",plan=1,candidate=idx,
                       executed=int(picked["executed"]),held=int(repeated["held"]),
                       result="held" if repeated["held"] else picked["failure_category"])
    rows.append(row)
    if key=='new5_pilot_vertical' and (F/'vertical_cli.json').exists():
        vertical=read(F/'vertical_cli.json')
        print("vertical CLI vs stored",verify_case(c,vertical)==row,vertical["recovery"]["status"],vertical["trial_success"])
    if key=='new5_pilot_legacy':
        assert row==verify_case(c,cli)
        for k in ('initial_noise_sha256','model_centered_points_sha256'):
            assert cli['model'][k]==r['model'][k]
        assert cli['q_generation_start']==r['q_generation_start']
        delta=[float(np.max(np.abs(np.array(a['pose_base_asset'])-b['pose_base_asset'])))
               for a,b in zip(r['raw_grasps'],cli['raw_grasps'])]
        from scipy.spatial.transform import Rotation
        a,b=[np.array([x['pose_base_asset'] for x in record['raw_grasps']]) for record in [cli,r]]
        angles=np.degrees(Rotation.from_matrix(a[:,:3,:3]@b[:,:3,:3].transpose(0,2,1)).magnitude())
        mm=np.linalg.norm(a[:,:3,3]-b[:,:3,3],axis=1)*1000
        print("CLI vs replay: over 1 mm or 1 deg",sum((angles>1)|(mm>1)), angles.max(),mm.max())
        print('CLI vs replay: pose matrix absolute delta selected/max, count above 1e-4',
              delta[row['candidate']],max(delta),sum(x>1e-4 for x in delta))
three=read(F/'three.json')['episodes'][0]
assert three['vlm_api_calls']==0 and three['total_side_views']==1
print('three-layer:',three['status'],three['success'])
with (F/'recovery.csv').open('w') as f:
    out=csv.DictWriter(f,fieldnames=list(rows[0]))
    out.writeheader()
    out.writerows(rows)
print('paired:',len(rows),'parents:',len(set(r['scene'] for r in rows)))
for field in ('shots','rejected','rescanned','newly_bilateral','plan','executed','held'):
    print(field,sum(row[field] for row in rows))
print('rows gaining evidence:',sum(row['newly_bilateral']>0 for row in rows))
print('outcomes:',dict(Counter(row['result'] for row in rows)))
