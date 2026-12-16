"""Paired CPU verification on the seven diagnostic layouts. Redirect only the simulation worker's device and CUDA timer calls."""
from pathlib import Path
from types import SimpleNamespace, FunctionType
import sys, json, builtins
import torch
import numpy as np

here = Path(__file__).resolve().parent
root = here.parents[1]
sys.path[:0] = [str(root/'scripts'), str(root), str(root.parent)]
from diag_stage2_head_to_head import LAYOUTS, SEEDS
from diag_guidance import load_layout, capture_inputs, OpenGripperCollision, measure_contact
from sim_pipeline import genx_bridge, gpu_worker
from sim_pipeline.config_loader import load_grasp_config, guided_residual_s_min
from sim_pipeline.common import ASSET_TCP
from sim_backend import NeroIK

class TorchCPU:
    cuda = SimpleNamespace(synchronize=lambda *a: None, get_device_name=lambda *a:'CPU smoke test',
                           Event=lambda **kwargs:SimpleNamespace(record=lambda:None, elapsed_time=lambda end:0.))
    @staticmethod
    def device(device):
        assert device=='cuda:0'
        return torch.device('cpu')
    def __getattr__(self,k):
        return getattr(torch,k)

def cpu_import(name, *args, **kwargs):
    return TorchCPU() if name=='torch' else builtins.__import__(name, *args, **kwargs)

run = FunctionType(gpu_worker.run.__code__, dict(vars(gpu_worker), __builtins__=dict(vars(builtins), __import__=cpu_import)))
cache = {}
def runner(cmd, **kwargs):
    run(Path(cmd[-1]), cache)
    return SimpleNamespace(returncode=0)

cfg = load_grasp_config()
model = cfg['resolved_model']
ck = model['adapter_ckpt']
scale = model['guidance_scale']
cut = guided_residual_s_min(cfg,ck,scale)
assert cut == 5 and model['residual_strength']==.5 and scale==3
def evaluate(layout, out):
    env = load_layout(root/'layouts'/(layout+'.yaml'), scene_seed=0)
    try:
        inputs = capture_inputs(env)
        checker = OpenGripperCollision(env)
        ik = NeroIK(env, global_seeds=0)
        for seed in SEEDS:
            previous = None
            for arm, smin in [('Ours',cut),('full',0),('B1',0)]:
                rows, info = genx_bridge.generate(*inputs, generator='E0' if arm=='B1' else 'E2',
                    checkpoint=ck if arm!='B1' else None, strength=.5, guidance_scale=scale, residual_s_min=smin,
                    count=32, passes=1, topk=32, seed=seed, worker_runner=runner)
                assert len(info['guidance_gradient_norms'])==12
                assert info['residual_timesteps']==([] if arm=='B1' else list(range(19,smin-1,-1)))
                pairing = [info[k] for k in ('initial_noise_sha256','model_centered_points_sha256')]
                assert previous is None or previous==pairing
                previous = pairing
                flags = [measure_contact(r,checker) for r in rows]
                for c, r in zip(flags,rows,strict=True):
                    q = ik._dls(env.T_world_base @ np.asarray(r['pose_base_asset']) @ ASSET_TCP @
                                np.linalg.inv(env.T_link7_tcp), np.array(inputs[2]))
                    if q is not None:
                        env.validate_q(q)
                    c.update(ik_reachable=q is not None, sample_index=r['sample_index'],
                             pose_base_asset=r['pose_base_asset'], score=r['genx_score'])
                record = dict(arm=arm,layout=layout,seed=seed,hashes=pairing,residual=info['residual_timesteps'],
                    guidance=len(info['guidance_gradient_norms']), config=info['guidance_parameters'],
                    energy=info['guidance_energy'], step=info['guidance_step'],strength=info['strength'],
                    effective=sum(int(c['effective']) for c in flags),
                    eff_ik=sum(int(c['effective'] and c['ik_reachable']) for c in flags),
                    n=len(rows), checkpoint=info['checkpoint_sha256'])
                print(layout,seed,arm,record['effective'],record['eff_ik'],flush=True)
                print(json.dumps(dict(record,candidates=flags),allow_nan=False,default=lambda n:n.item()),file=out,flush=True)
    finally:
        env.close()

with (here/'cpu.jsonl').open('w') as out:
    for group in LAYOUTS.values():
        for layout in group:
            evaluate(layout,out)
