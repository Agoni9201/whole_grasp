"""Test sensitivity of the P1 vs D10 comparison to two more generation seeds."""
from replay import here,p,read,project,load,genx_bridge,prior,ProcessPoolExecutor,get_context,file_sha256,solve

def main():
    tags={'P1':here.parent/'stage1_1207_p1_20261216/best.pt',
          'D10':here.parent/'stage1_1207_p1_drop10_20261216/best.pt'}
    tasks=[]
    with ProcessPoolExecutor(8,mp_context=get_context('spawn')) as pool:
        for seed in (43,44):
            for path in sorted((here/'P1').glob('*.json')):
                ref=read(path)
                src=ref['source']
                orig=prior/'runs'/path.name
                rec=read(orig)
                assert ref['prior_sha']==p.digest(orig.read_bytes()) and src==rec['source']
                obj,env,q,plane,camera,p.centered,p.origin,p.margin=load(project/src)
                assert rec['q']==q.tolist() and rec['plane']==plane.tolist() and rec['margin']==p.margin
                hashes=[]
                for tag,model in tags.items():
                    out=here/f'{tag}_{seed}'/path.name
                    out.parent.mkdir(exist_ok=True)
                    params=dict(source=src,arm=tag,seed=seed,ck=file_sha256(model),prior_sha=ref['prior_sha'],margin=p.margin,label=ref['label'])
                    if out.exists():
                        saved=read(out)
                        assert all(saved[k]==v for k,v in params.items()) and len(saved['checks'])==32
                        hashes.append(saved['hashes'])
                        continue
                    rows,info=genx_bridge.generate(obj,env,q,plane,camera,generator='E2',checkpoint=model,
                        strength=.5,guidance_scale=3.,residual_s_min=5,count=32,passes=1,topk=32,seed=seed,worker_runner=p.runner)
                    assert info['checkpoint_sha256']==file_sha256(model) and len(rows)==32
                    assert len(info['guidance_gradient_norms'])==12 and info['residual_timesteps']==list(range(19,4,-1))
                    h=[info[k] for k in ('initial_noise_sha256','model_centered_points_sha256')]
                    hashes.append(h)
                    tasks.append(pool.submit(solve,out,dict(**params,hashes=h),rows,q,plane))
                assert hashes[0]==hashes[1] and hashes[0][1]==ref['hashes'][1] and hashes[0][0]!=ref['hashes'][0]
                print('generated',seed,path.stem,flush=True)
                for task in tasks:
                    if task.done():task.result()
        for task in tasks:task.result()
    print('finished',len(tasks))
if __name__=='__main__':main()
