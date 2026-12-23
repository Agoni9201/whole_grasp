from prefix import *
from types import SimpleNamespace
from sim_pipeline.planner import Planner
from sim_pipeline.closed_loop import audit_approach
from sim_framework.executor import UnifiedExecutor
from sim_pipeline.common import dump

def restore(name,r):
    e=environment(r)
    with np.load(D/'prefix'/(name+'.npz')) as z:
        mj.mj_setState(e.model,e.data,z['state'],STATE)
        mj.mj_forward(e.model,e.data)
        mj.mj_setState(e.model,e.data,z['state'],STATE)
        f=SimpleNamespace(target_points_base=z['pts'],environment_points_base=z['obs'])
    validate(r,e,f.target_points_base)
    return e,f

def audit(plan,ex,candidate):
    row=plan.audit({k:candidate[k] for k in ('pose_base_asset','generator_index','genx_score','retained_by_sampler_topk')})
    if row['full_path']=='pass':
        try:audit_approach(ex,row,plan.arm.get_joint_angles())
        except (RuntimeError,ValueError) as err:
            row.update(failure_category='preflight',reason=str(err),full_path='fail')
    return row

def execute(name,r,mode,ordering):
    e,f=restore(name,r)
    try:
        plan=Planner(e,f,approach_mode=mode)
        ex=UnifiedExecutor(e)
        pool=[c for c in r['raw_grasps'] if c['retained_by_sampler_topk']]
        results=ordering(plan,pool)
        history=[]
        for c in results:
            row=audit(plan,ex,c)
            if row['full_path']!='pass':
                history.append([row['generator_index'],row['failure_category']])
                continue
            plan.execute(row)
            return dict(history=history,selected=row,held=bool(row['physical_grasp_success']))
        return dict(history=history,selected=None,held=False)
    finally:e.close()

def fixed(name,r,mode):
    prior=(r['refined_grasps'] or [None])[0]
    if not prior:return dict(history=[],selected=None,held=False)
    x=execute(name,r,mode,lambda plan,pool:[c for c in pool if c['generator_index']==prior['generator_index']])
    if mode=='legacy':
        assert x['held']==r['trial_success'] and x['selected']['failure_category']==prior['failure_category']
        np.testing.assert_allclose(x['selected']['measured_pose_base_tcp'],prior['measured_pose_base_tcp'],atol=1e-7,rtol=0)
    return x

def save(name,model,mode,policy,x):
    path=D/'trials'/f'{name}_{model}_{mode}_{policy}.json'
    path.parent.mkdir(exist_ok=True)
    dump(path,dict(name=name,model=model,mode=mode,policy=policy,**x))
    r=x['selected'] or {}
    print("RESULT",name,model,mode,policy,r.get('generator_index'),x['held'],r.get('failure_category'),x['history'][-1:],flush=True)

if __name__=='__main__':
    for i,(name,old,new) in enumerate(cases()):
        if i%2!=int(sys.argv[1]):continue
        for model,path in [('pilot',old),('expanded',new)]:
            r=read(path)
            for mode in ('legacy','axis_linear','vertical'):
                save(name,model,mode,'fixed',fixed(name,r,mode))
