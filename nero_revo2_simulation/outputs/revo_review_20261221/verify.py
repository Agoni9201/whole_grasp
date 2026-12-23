"""Run from nero_revo2_simulation with PYTHONPATH=. and the simulator Python."""
import json, csv
from hashlib import sha256
from pathlib import Path
import numpy as np
from scripts.train_revo_adapter import read_pair,contact_profile,load_adapter
from tools.verify_genx_training_data import verify_scene

d=Path(__file__).resolve().parent
def read(p):
    return json.loads(p.read_text())
def digest(p):
    return sha256(p.read_bytes()).hexdigest()
examples=[]
groups={}
count=0
for row in read(d/'split.json'):
    path=d/row["scene"]
    verify_scene(path)
    m,demo,states,obj,env=pair=read_pair(path,d/row["demo"])
    if row["split"]=="train":
        examples.append(pair)
    assert groups.setdefault(m["parent_scene_id"],row["split"])==row["split"]
    assert m['hand']['model']=='revo2_right'
    assert demo["hold_report"]["samples"]==501 and demo["forces_N"]["thumb"]>.01
    raw=read(path/'raw_grasps.json')
    for i,r in enumerate(raw):
        assert i == r["generator_index"] == r["sampler_pass"]*m["genx_model"]["count"]+r["sample_index"]
    count+=len(raw)
    mask=(states["steps"]<5)|(states["steps"]>16)
    assert np.array_equal(states["eps_applied"][mask],states["eps_base"][mask])
    assert np.any(states["eps_applied"][~mask]!=states["eps_base"][~mask])
profile=read(d/'pilot/contact.json')
assert set(profile['training_scenes'])==set(contact_profile(examples)['training_scenes'])
np.testing.assert_allclose(profile['mean'],contact_profile(examples)['mean'])
_,meta=load_adapter(d/'pilot/best.pt',expected_genx=examples[0][0]['genx_model']['identity'])
assert meta["split_sha256"]==digest(d/'split.json')
print('verified demos, candidates, steps, selected epoch:',len(groups),count,20*count,meta["epoch"])
rows=[]
for stage,objs,methods in [('comparison',['box','apple','bottle'],['revo','j15','transfer']),
                           ('fresh',['box','apple','bottle','tomato'],['revo','j15'])]:
    for obj in objs:
        inputs=set()
        for name in methods:
            fn=f'{obj}_{name}.json'
            r=read(d/stage/fn);model=r['model']
            assert r['parent_scene_id'] not in groups
            inputs.add((model['initial_noise_sha256'],model['model_centered_points_sha256'],tuple(r['q_generation_start'])))
            if stage=='fresh':
                assert model['revo_contact_profile_sha256']==digest(d/'pilot/contact.json')
            if name=='revo':
                assert digest(d/'pilot/best.pt')==model['checkpoint_sha256']
            if r["trial_success"]:
                assert r["refined_grasps"][0]["hold_trace"]["samples"]==501
            rows.append((stage,obj,name,int(r["trial_success"])))
            if stage=="comparison":
                x=read(d/'geometry_rank'/fn)
                assert x['scene_id']==r['scene_id']
                assert x['selected']['generator_index'] in {v['generator_index'] for v in r['raw_grasps'] if v['full_path']=='pass' and v['retained_by_sampler_topk']}
                rows.append(('geometry_rank',obj,name,int(bool(x['selected']['physical_grasp_success']))))
        assert len(inputs)==1
with (d/'results.csv').open('w') as f:
    writer=csv.writer(f)
    writer.writerow(['stage','object','method','held'])
    writer.writerows(rows)
for key in sorted(set((r[0],r[2]) for r in rows)):
    flags=[r[3] for r in rows if (r[0],r[2])==key]
    print(*key,sum(flags),'/',len(flags))
print("side",read(d/'side.json')['trial_success'])
