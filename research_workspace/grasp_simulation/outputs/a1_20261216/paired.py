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
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from genx_adapter.model import load_adapter
from genx_adapter.frozen_genx import file_sha256
from genx_adapter.scripts.audit_compact import centered_points
prior=here.parent/'real_replay_20261216'
sys.path.insert(0,str(prior))
from inputs import load,read,project,ck as a0,digest
from motion import measure
a1=project/'genx_adapter/outputs/stage1_1207_reg_a1_20261216/best.pt'

def runner(cmd, **kwargs):
    folder=Path(cmd[-1])
    path=folder/'request.json'
    req=read(path)
    req.update(T_base_genx_centered_camera=centered.tolist(), model_input_origin_camera_m=origin.tolist(),
               required_table_clearance_m=margin, pregrasp_offset_m=.05)
    path.write_text(json.dumps(req))
    run(folder,cache)
    return SimpleNamespace(returncode=0)

def solve(out,params,rows,q,plane):
    checks=[measure(c,q,plane,params['margin'],.05) for c in rows]
    tmp=out.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(**params,rows=rows,checks=checks),allow_nan=False))
    tmp.replace(out)
    return out.stem

def check_model():
    m0=load_adapter(a0)[1]
    m1=load_adapter(a1)[1]
    assert read(a1.parent/'summary.json')['frozen_unchanged']
    assert m0['splits']==m1['splits'] and m0['genx']==m1['genx']
    assert dict(m0['features'],use_recorded_table_plane=True)==m1['features']
    assert dict(m0['training'],use_recorded_table_plane=True)==m1['training']

if __name__=='__main__':
    check_model()
    (here/'real').mkdir(exist_ok=True)
    paths=sorted((prior/'runs').glob('*.json'))
    assert len(paths)==47
    tasks=[]
    with ProcessPoolExecutor(6,mp_context=get_context('spawn')) as pool:
        for p in paths:
            record=read(p)
            old=read(prior/'checks'/p.name)
            assert record['source']==old['source'] and digest(p.read_bytes())==old['sha256']
            obj,env,q,plane,camera,centered,origin,margin=load(project/record['source'])
            assert record['q']==q.tolist() and record['plane']==plane.tolist() and record['margin']==margin
            assert record['offset']==.05 and record['seed']==42
            for b in record['blocks']:
                if b['arm'] not in ('B2_1','Ours_05'):
                    continue
                assert b['checkpoint']==file_sha256(a0)
                out=here/'real'/f"{p.stem}_{b['arm']}.json"
                params=dict(source=record['source'],arm=b['arm'],hashes=b['hashes'],ck=file_sha256(a1),
                            prior_sha=old['sha256'],margin=margin)
                if out.is_file():
                    saved=read(out)
                    assert all(saved[k]==v for k,v in params.items())
                    continue
                for ck in ([a0,a1] if p.stem in ('00','21') else [a1]):
                    rows,info=genx_bridge.generate(obj,env,q,plane,camera,generator='E2',checkpoint=ck,
                        strength=b['strength'],guidance_scale=b['scale'],residual_s_min=b['cutoff'],
                        count=32,passes=1,topk=32,seed=42,worker_runner=runner)
                    assert [info[k] for k in ('initial_noise_sha256','model_centered_points_sha256')]==b['hashes']
                    assert info['obstacle_mode']==b['mode'] and info['checkpoint_sha256']==file_sha256(ck)
                    assert len(info['guidance_gradient_norms'])==(12 if b['scale'] else 0)
                    if b['scale']: assert info['residual_timesteps']==list(range(19,4,-1))
                    if ck==a0:
                        np.testing.assert_allclose([r['pose_base_asset'] for r in rows],
                                                   [r['pose_base_asset'] for r in b['rows']],atol=1e-5,rtol=0)
                        print('A0 control matched',p.stem,b['arm'],flush=True)
                tasks.append(pool.submit(solve,out,params,rows,q,plane))
            print('generated',p.stem,flush=True)
            for task in tasks:
                if task.done(): task.result()
        for task in tasks: print('checked',task.result(),flush=True)
