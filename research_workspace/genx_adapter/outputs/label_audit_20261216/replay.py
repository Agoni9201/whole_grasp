"""Paired offline replay of archived non-banana observations only."""
from pathlib import Path
import sys,csv
here=Path(__file__).resolve().parent
old=here.parents[2]/'grasp_simulation/outputs/a1_20261216'
sys.path.insert(0,str(old))
import paired as p
from paired import project,read,load,prior,file_sha256,genx_bridge,solve,ProcessPoolExecutor,get_context,np

def main(tag):
    name={'P1':'stage1_1207_p1_20261216','D10':'stage1_1207_p1_drop10_20261216'}[tag]
    ck=here.parent/name/'best.pt'
    assert read(ck.parent/'summary.json')['frozen_unchanged']
    with (prior/'inventory.csv').open() as f:
        cases={r['source']:r['label'] for r in csv.DictReader(f) if r['use']=='legacy_rebuild' and r['label']!='banana'}
    assert len(cases)==22
    tasks=[]
    (here/tag).mkdir(exist_ok=True)
    seen=set()
    with ProcessPoolExecutor(6,mp_context=get_context('spawn')) as pool:
        for path in sorted((prior/'runs').glob('*.json')):
            rec=read(path)
            src=rec['source']
            if src not in cases: continue
            seen.add(src)
            ref=read(old/'real'/f'{path.stem}_Ours_05.json')
            assert ref['prior_sha']==p.digest(path.read_bytes()) and ref['source']==src and ref['ck']==file_sha256(p.a1)
            b=next(x for x in rec['blocks'] if x['arm']=='Ours_05')
            assert (b['strength'],b['scale'],b['cutoff'],rec['seed'],rec['offset'])==(.5,3.,5,42,.05)
            obj,env,q,plane,camera,p.centered,p.origin,p.margin=load(project/src)
            assert rec['q']==q.tolist() and rec['plane']==plane.tolist() and rec['margin']==p.margin
            out=here/tag/path.name
            params=dict(source=src,arm=tag,hashes=b['hashes'],ck=file_sha256(ck),prior_sha=ref['prior_sha'],margin=p.margin,label=cases[src])
            if out.exists():
                saved=read(out)
                assert all(saved[k]==v for k,v in params.items()) and len(saved['checks'])==32
                continue
            for model in ([p.a1,ck] if path.stem=='21' else [ck]):
                rows,info=genx_bridge.generate(obj,env,q,plane,camera,generator='E2',checkpoint=model,
                    strength=.5,guidance_scale=3.,residual_s_min=5,count=32,passes=1,topk=32,seed=42,worker_runner=p.runner)
                assert [info[k] for k in ('initial_noise_sha256','model_centered_points_sha256')]==ref['hashes']==b['hashes']
                assert info['obstacle_mode']==b['mode'] and info['checkpoint_sha256']==file_sha256(model)
                assert len(info['guidance_gradient_norms'])==12 and info['residual_timesteps']==list(range(19,4,-1))
                if model==p.a1:
                    np.testing.assert_allclose([r['pose_base_asset'] for r in rows],[r['pose_base_asset'] for r in ref['rows']],atol=1e-5,rtol=0)
                    print('A1 matched',flush=True)
            tasks.append(pool.submit(solve,out,params,rows,q,plane))
            print('generated',path.stem,flush=True)
            for task in tasks:
                if task.done(): task.result()
        for task in tasks: print('checked',task.result(),flush=True)
    assert seen==set(cases)
if __name__=='__main__':main(sys.argv[1])
