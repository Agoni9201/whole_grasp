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
def runner(cmd, **kwargs):
    folder = Path(cmd[-1])
    path = folder/'request.json'
    req = json.loads(path.read_text())
    req['T_base_genx_centered_camera'] = meta['T_base_genx_centered_camera']
    req['model_input_origin_camera_m'] = meta['genx_model']['model_input_origin_camera_m']
    req['required_table_clearance_m'] = meta['required_table_clearance_m']
    req['pregrasp_offset_m'] = meta['pregrasp_offset_m']
    req['asset_tcp'] = meta['T_genx_asset_tcp']
    path.write_text(json.dumps(req))
    run(folder, cache)
    return SimpleNamespace(returncode=0)

from genx_adapter.model import load_adapter
from genx_adapter.data import scene_inputs
from genx_adapter.scripts.audit_compact import read_pose
from genx_adapter.frozen_genx import file_sha256

ck = root.parent/'genx_adapter/outputs/stage1_1207_reg/best.pt'
_, metadata = load_adapter(ck)
paths = sorted((root.parent/'data/test1207').glob('*/workflow/*/scene_0001/scene_meta.json'))
assert {json.loads(p.read_text())['scene_id'] for p in paths}==set(metadata['splits']['test'])
assert len(paths)==19
modes=[('B0',0.,0.,0),('B2_1',1.,0.,0),('B2_05',.5,0.,0),('B1',0.,3.,0),
       ('full_05',.5,3.,0),('Ours_05',.5,3.,5),('full_1',1.,3.,0),('Ours_1',1.,3.,5)]
seed=42
with (here/'poses.jsonl').open('w') as out:
    for path in paths:
        meta, clouds, _, _ = scene_inputs({k:(path.parent/k).read_bytes() for k in
            ('scene_meta.json','object_points.npy','environment_points.npy')},root.parent/'whole-grasp')
        assert meta['genx_adapter']['model']=='E0'
        key=None
        print(path.parents[3].name,flush=True)
        for arm, strength, scale, cutoff in modes:
            rows, info=genx_bridge.generate(clouds['object_points'],clouds['environment_points'],
                np.asarray(meta['q_generation_start']['value_rad']),np.array([0,0,1,-meta['table_height_m']]),
                read_pose(meta['T_base_camera']),generator='E2' if strength else 'E0',
                checkpoint=ck if strength else None,strength=strength,guidance_scale=scale,
                residual_s_min=cutoff,count=64,passes=2,topk=20,seed=seed,worker_runner=runner)
            hashes=[info[k] for k in ('initial_noise_sha256','model_centered_points_sha256')]
            assert key is None or hashes==key
            key=hashes
            assert len(rows)==128 and info['denoising_steps']==40 and len(info['guidance_gradient_norms'])==(24 if scale else 0)
            if scale:
                assert info['residual_timesteps']==(list(range(19,cutoff-1,-1))*2 if strength else [])
            print(json.dumps(dict(arm=arm, seed=seed,strength=strength,scale=scale,cutoff=cutoff,
                scene=meta['scene_id'], capture=path.parents[3].name,
                hashes=hashes, checkpoint=info['checkpoint_sha256'],
                rows=[r for r in rows if r['retained_by_sampler_topk']]),allow_nan=False),file=out,flush=True)
            print(arm,flush=True)
