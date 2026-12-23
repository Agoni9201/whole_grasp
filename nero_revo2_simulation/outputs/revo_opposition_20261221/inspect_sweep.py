from replay import *
from sim_pipeline.revo_opposition import PowerSweep
out=[]
for name,old,new in cases():
    for model,path in [('pilot',old),('expanded',new)]:
        r=read(path)
        e,f=restore(name,r)
        sweep=PowerSweep(Planner(e,f).arm)
        sel=(r['refined_grasps'] or [{}])[0].get('generator_index')
        for c in r['raw_grasps']:
            if not c['retained_by_sampler_topk']:continue
            v=sweep.evaluate(c['pose_base_asset'],f.target_points_base)
            out.append(dict(name=name,model=model,index=c['generator_index'],score=c['genx_score'],**v))
            if sel==c['generator_index']:print(name,model,r['trial_success'],v,flush=True)
        e.close()
dump(D/'sweep.json',out)
