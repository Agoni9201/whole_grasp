from pathlib import Path
import json, hashlib, numpy as np
from sim_pipeline.closed_loop import run_trial
from sim_pipeline.common import dump
d=Path(__file__).parent
dest=d/'comparison'
dest.mkdir(exist_ok=True)
for obj in ['box','apple','bottle']:
    seen=set()
    for name,w in [('revo',d/'pilot/best.pt'),('j15',None),('transfer',Path('../genx_adapter/outputs/stage1_1207_reg/best.pt'))]:
        out=dest/f'{obj}_{name}.json'
        if not out.exists():
            result=run_trial(scene_seed=2,target_object=obj,generator='E2' if w else 'E0',
                guidance_scale=3.,checkpoint=w,strength=.5,residual_s_min=0,
                seed=101,count=32,passes=2,topk=16)
            dump(out,result)
        r=json.loads(out.read_text());m=r['model']
        assert m['identity']['gripper']=='revo2_right'
        assert m['adapter_trained_gripper']=={'revo':'revo2_right','j15':None,'transfer':'nero_2f_100'}[name]
        if w:assert hashlib.sha256(w.read_bytes()).hexdigest()==m['checkpoint_sha256']
        seen.add((m['initial_noise_sha256'],m['model_centered_points_sha256'],tuple(r['q_generation_start'])))
        print('RESULT',obj,name,r['executed'],r['trial_success'],r['refined_grasps'][0]['failure_category'] if r['refined_grasps'] else 'no_plan',flush=True)
    assert len(seen)==1
