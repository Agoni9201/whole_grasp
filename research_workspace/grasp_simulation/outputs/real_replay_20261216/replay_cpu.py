"""Offline only. Use historical per-capture geometry, not simulation defaults."""
from pathlib import Path
from types import SimpleNamespace, FunctionType
import sys, json, builtins
import torch
import numpy as np

here = Path(__file__).resolve().parent
root = here.parents[1]
sys.path[:0] = [str(root/'scripts'), str(root), str(root.parent)]
from sim_pipeline import genx_bridge, gpu_worker
from sim_pipeline.config_loader import load_grasp_config, guided_residual_s_min
from sim_pipeline.common import ASSET_TCP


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
from inputs import load, read, compact, legacy, project, ck
from genx_adapter.model import load_adapter
from genx_adapter.frozen_genx import file_sha256

def runner(cmd, **kwargs):
    folder=Path(cmd[-1])
    path=folder/'request.json'
    req=read(path)
    req.update(T_base_genx_centered_camera=centered.tolist(), model_input_origin_camera_m=origin.tolist(),
               required_table_clearance_m=margin, pregrasp_offset_m=.05)
    path.write_text(json.dumps(req))
    run(folder,cache)
    return SimpleNamespace(returncode=0)

_, metadata=load_adapter(ck)
used=set().union(*metadata['splits'].values())
paths=[p for p in sorted(compact.rglob('scene_meta.json')) if read(p)['training_complete'] and read(p)['plan_label']=='target']
paths.extend(p.parent/'request.json' for p in sorted(legacy.rglob('generation_state.json')))
modes=[('B0',0.,0.,0), ('B2_1',1.,0.,0), ('B1',0.,3.,0), ('full_05',.5,3.,0),
       ('Ours_05',.5,3.,5), ('Ours_1',1.,3.,5)]
seed=42
for i,p in enumerate(paths):
    source=str(p.relative_to(project))
    assert read(p).get('scene_id',p.parents[2].name+'/scene_0001') not in used
    obj,env,q,plane,camera,centered,origin,margin=load(p)
    print(i,source,flush=True)
    outfile=here/'runs'/(str(i).zfill(2)+'.json')
    if outfile.exists():
        assert read(outfile)['source']==source
        continue
    blocks=[]
    for arm,strength,scale,cutoff in modes:
        rows,info=genx_bridge.generate(obj,env,q,plane,camera,generator='E2' if strength else 'E0',
            checkpoint=ck if strength else None,strength=strength,guidance_scale=scale,
            residual_s_min=cutoff,count=32,passes=1,topk=32,seed=seed,worker_runner=runner)
        pair=[info[k] for k in ('initial_noise_sha256','model_centered_points_sha256')]
        assert not blocks or blocks[0]['hashes']==pair
        assert len(rows)==32 and info['denoising_steps']==20 and len(info['guidance_gradient_norms'])==(12 if scale else 0)
        if scale: assert info['residual_timesteps']==(list(range(19,cutoff-1,-1)) if strength else [])
        if strength: assert file_sha256(ck)==info['checkpoint_sha256']
        blocks.append(dict(arm=arm,strength=strength,scale=scale,cutoff=cutoff,hashes=pair,
            checkpoint=info['checkpoint_sha256'],rows=rows,mode=info['obstacle_mode']))
    temp=outfile.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(source=source,q=q.tolist(),plane=plane.tolist(),margin=margin,
                         offset=.05,seed=seed,blocks=blocks),allow_nan=False))
    temp.replace(outfile)
