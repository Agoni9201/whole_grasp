"""Re-evaluate on the exact inputs of the historical 7-layout comparison."""
from paired import root, here, a0, a1, genx_bridge, run, cache, check_model, file_sha256
from types import SimpleNamespace
from pathlib import Path
import json
import numpy as np
from diag_guidance import load_layout, capture_inputs, OpenGripperCollision, measure_contact
from sim_pipeline.common import ASSET_TCP
from sim_backend import NeroIK

def runner(cmd, **kwargs):
    run(Path(cmd[-1]),cache)
    return SimpleNamespace(returncode=0)

def evaluate(layout, old, out):
    env=load_layout(root/'layouts'/(layout+'.yaml'),scene_seed=0)
    try:
        inputs=capture_inputs(env)
        checker=OpenGripperCollision(env)
        ik=NeroIK(env,global_seeds=0)
        for seed in (42,43,44):
            ref=old[layout,seed]
            for tag,ck in [('A0',a0),('A1',a1)]:
                rows,info=genx_bridge.generate(*inputs,generator='E2',checkpoint=ck,strength=.5,
                    guidance_scale=3.,residual_s_min=5,count=32,passes=1,topk=32,seed=seed,worker_runner=runner)
                hashes=[info[k] for k in ('initial_noise_sha256','model_centered_points_sha256')]
                assert ref['hashes']==hashes and info['checkpoint_sha256']==file_sha256(ck)
                assert info['residual_timesteps']==ref['residual'] and len(info['guidance_gradient_norms'])==12
                assert ref['config']==info['guidance_parameters'] and ref['energy']==info['guidance_energy']
                assert ref['step']==info['guidance_step']
                result=[]
                for r in rows:
                    m=measure_contact(r,checker)
                    target=env.T_world_base@np.asarray(r['pose_base_asset'])@ASSET_TCP@np.linalg.inv(env.T_link7_tcp)
                    q=ik._dls(target,np.array(inputs[2]))
                    if q is not None: env.validate_q(q)
                    result.append(dict(**m,ik_reachable=q is not None,sample_index=r['sample_index'],
                                       pose_base_asset=r['pose_base_asset'],score=r['genx_score']))
                if tag=='A0':
                    assert ref['checkpoint']==file_sha256(a0)
                    for r,c in zip(result,ref['candidates'],strict=True):
                        np.testing.assert_allclose(r['pose_base_asset'],c['pose_base_asset'],atol=1e-5,rtol=0)
                        assert all(r[k]==c[k] for k in ('effective','ik_reachable','sample_index'))
                print(json.dumps(dict(layout=layout,seed=seed,arm=tag,hashes=hashes,
                    checkpoint=info['checkpoint_sha256'],candidates=result),default=lambda x:x.item(),allow_nan=False),
                    file=out,flush=True)
        print(layout,'complete',flush=True)
    finally:
        env.close()

if __name__=='__main__':
    check_model()
    baseline=here.parent/'ours_smin5_20261215/cpu.jsonl'
    old={(r['layout'],r['seed']):r for r in map(json.loads,baseline.read_text().splitlines()) if r['arm']=='Ours'}
    assert len(old)==21
    with (here/'simulation.jsonl').open('w') as out:
        for layout in sorted({k[0] for k in old}):
            evaluate(layout,old,out)
