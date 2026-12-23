from compare import compare
from replay import *
from sim_pipeline.genx_bridge import generate
from sim_pipeline.common import dump

def scenes():
    for i,obj in enumerate(('box','apple','bottle','tomato','cucumber','cup','potato','box')):
        yield 'new'+str(i),('single_clear' if i<5 else 'single_side_occluded'),obj,i+11,211+i

def rollout(name,fam,obj,scene,seed):
    e=SimSceneManager().build(fam,scene,target_object=obj)
    try:
        q0=e.data.qpos[e.q_indices].copy()
        e.advance(1.)
        f=fuse(e,'evidence_nbv',noise_seed=seed)
        state=np.empty(mj.mj_stateSize(e.model,STATE))
        mj.mj_getState(e.model,e.data,state,STATE)
        np.savez_compressed(D/'prefix'/(name+'.npz'),state=state,pts=f.target_points_base,obs=f.environment_points_base)
        q=e.data.qpos[e.q_indices].copy()
        noise=set()
        for model,ck in [('pilot',B/'pilot/best.pt'),('expanded',A/'expanded/best.pt')]:
            rows,m=generate(f.target_points_base,f.environment_points_base,q,e.table_plane_base,
                 f.T_base_camera,generator='E2',guidance_scale=3,checkpoint=ck,seed=seed,
                 count=32,passes=2,topk=16,strength=.5)
            assert m['adapter_trained_gripper']=='revo2_right' and m['checkpoint_sha256']==hashlib.sha256(ck.read_bytes()).hexdigest()
            noise.add(m['initial_noise_sha256'])
            r=dict(scene_family=fam,scene_seed=scene,target_object=obj,table='tilted',q_init=q0,
                q_generation_start=q,table_plane_base=e.table_plane_base,views=f.views,
                hand=dict(model='revo2_right',preset='power'),model=m,raw_grasps=rows)
            validate(r,e,f.target_points_base)
            dump(D/f'{name}_{model}.json',r)
        assert len(noise)==1
        print('NEW',name,fam,obj,flush=True)
    finally:e.close()

if __name__=='__main__':
    for i,args in enumerate(scenes()):
        if i%2 != int(sys.argv[1]):continue
        name=args[0]
        if not (D/f'{name}_expanded.json').exists():rollout(*args)
        for model in ('pilot','expanded'):
            r=read(D/f'{name}_{model}.json')
            for mode in ('legacy','vertical'):
                for policy in ('profile','opposition'):
                    if not (D/'trials'/f'{name}_{model}_{mode}_{policy}.json').exists():
                        compare(name,r,model,mode,policy)
