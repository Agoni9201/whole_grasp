"""Reuse the measured integration states and original generations only for round zero."""
from pathlib import Path
import csv,sys
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import mujoco as mj

F=Path(__file__).resolve().parent
sys.path.insert(0,str(F.parent/'revo_opposition_20261221'))
from replay import read, D, B, A, validate, STATE, dump
from sim_pipeline import closed_loop as cl

def trial(case):
    name,model,mode = (case[k] for k in ('scene','model','approach'))
    prior = read(D/f'{name}_{model}.json')
    assert read(D/'trials'/case['file'])['selected'] is None
    old=prior['model']
    def prefix(env,*args,**kwargs):
        with np.load(D/'prefix'/f'{name}.npz') as z:
            mj.mj_setState(env.model,env.data,z['state'],STATE)
            mj.mj_forward(env.model,env.data)
            mj.mj_setState(env.model,env.data,z['state'],STATE)
            f=SimpleNamespace(target_points_base=z['pts'],environment_points_base=z['obs'],
                views=prior['views'],T_base_camera=np.array(old['T_base_camera']),metrics=[])
        validate(prior,env,f.target_points_base)
        return f
    generate=cl.generate
    first=True
    def sampler(*args,**kwargs):
        nonlocal first
        if first:
            first=False
            return prior['raw_grasps'],old
        rows,m=generate(*args,**kwargs)
        for key in ('initial_noise_sha256','checkpoint_sha256','strength','count','passes','topk','guidance_scale','residual_s_min'):
            assert m[key]==old[key],key
        return rows,m
    with patch.object(cl,'fuse',prefix),patch.object(cl,'generate',sampler):
        result=cl.run_trial(prior['scene_family'],prior['scene_seed'],target_object=prior['target_object'],
            q_init=prior['q_init'],seed=old['seed'],generator='E2',guidance_scale=3,
            checkpoint=B/'pilot/best.pt' if model=='pilot' else A/'expanded/best.pt',
            count=32,passes=2,topk=16,strength=.5,revo_opposition_gate=True,
            revo_contact_profile=B/'pilot/contact.json',approach_mode=mode,revo_recovery_view=True)
    rec=result['recovery']
    assert rec['status']!='initial_plan'
    if rec['status'] in ('exhausted','plan_recovered'):
        np.testing.assert_allclose(rec['restored_q'],result['q_generation_start'],atol=1e-8,rtol=0)
    path=F/f'{name}_{model}_{mode}.json'
    dump(path,result)
    print(path.name,rec['status'],rec['shots'],result['trial_success'],flush=True)

if __name__=='__main__':
    cases=[c for c in csv.DictReader((D/'results.csv').open()) if
           c['group']=='new' and c['ranking']=='intersect' and c['status']=='no_plan']
    assert len(cases)==6
    for i,c in enumerate(cases):
        if len(sys.argv)>1 and i%2!=int(sys.argv[1]):continue
        trial(c)
