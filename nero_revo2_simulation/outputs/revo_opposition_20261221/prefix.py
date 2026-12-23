import json, sys, hashlib
from pathlib import Path
import numpy as np
import mujoco as mj
from sim_backend import SimSceneManager
from sim_pipeline.fusion_nbv import fuse
from genx_adapter.scripts.audit_compact import centered_points

D=Path(__file__).parent
A=D.parent/'revo_power_20261221'
B=D.parent/'revo_review_20261221'
STATE=mj.mjtState.mjSTATE_INTEGRATION
def read(p):return json.loads(p.read_text())
def cases():
    for obj in ['box','apple','bottle','tomato']:
        yield obj,B/'fresh'/f'{obj}_revo.json', A/f'single_clear_{obj}_3_expanded.json'
    for obj in ['potato','cup']:
        for seed in [5,6]:
            f=f'single_side_occluded_{obj}_{seed}_'
            yield obj+str(seed),A/(f+'pilot.json'),A/(f+'expanded.json')
def environment(r):
    return SimSceneManager().build(r['scene_family'],r['scene_seed'],table=r['table'],q_init=r['q_init'],target_object=r['target_object'])
def validate(r,e,pts):
    m=r["model"]
    digest=hashlib.sha256(centered_points(pts.astype(np.float32),np.array(m["T_base_genx_centered_camera"])).tobytes()).hexdigest()
    assert digest==m['model_centered_points_sha256']
    np.testing.assert_allclose(e.data.qpos[e.q_indices],r['q_generation_start'],atol=1e-8,rtol=0)
    np.testing.assert_allclose(e.table_plane_base,r['table_plane_base'],atol=1e-10,rtol=0)
    assert r['hand']['model']=='revo2_right' and r['hand']['preset']=='power'
def capture(name,old,new):
    r=read(old)
    e=environment(r)
    try:
        e.advance(1.)
        f=fuse(e,r['strategy'],noise_seed=r['model']['seed'])
        for p in (old,new):validate(read(p),e,f.target_points_base)
        state=np.empty(mj.mj_stateSize(e.model,STATE))
        mj.mj_getState(e.model,e.data,state,STATE)
        np.savez_compressed(D/'prefix'/(name+'.npz'),state=state,pts=f.target_points_base,obs=f.environment_points_base)
        print('saved',name,len(f.target_points_base),flush=True)
    finally:e.close()
if __name__=='__main__':
    for i,row in enumerate(cases()):
        if i%2==int(sys.argv[1]):capture(*row)
