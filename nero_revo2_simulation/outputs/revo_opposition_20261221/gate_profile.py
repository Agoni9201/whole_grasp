"""Isolate gating at unchanged profile priority. Reuse exactly matching physical executions."""
from new import *
from sim_pipeline.revo_contact import order_routes
from sim_pipeline.revo_opposition import PowerSweep,rank_opposition
from sim_backend import SimNeroGraspArm
import time

def intersect(plan,pool):
    priority=order_routes(pool,plan.support_center,plan.plane,B/'pilot/contact.json')
    sw=PowerSweep(plan.arm)
    return [c for c in priority if sw.evaluate(c['pose_base_asset'],plan.object)['bilateral']]

def check(name,model,r,mode,sw):
    policy = 'fixed' if mode=='legacy' and not name.startswith('new') else 'profile'
    prev=D/'trials'/f'{name}_{model}_{mode}_{policy}.json'
    dest=D/'trials'/f'{name}_{model}_{mode}_intersect.json'
    if dest.exists() or not prev.exists():return
    x=read(prev)
    row=x['selected']
    with np.load(D/'prefix'/(name+'.npz')) as f:
        scan=sw.evaluate(row['pose_base_asset'],f['pts']) if row else None
    if not row or scan['bilateral']:
        x.update(reuse=prev.name,policy='intersect',profile_scan=scan)
        dump(dest,x)
    else:
        y=execute(name,r,mode,intersect)
        save(name,model,mode,'intersect',dict(y,profile_scan=scan))
if __name__=='__main__':
    e=SimSceneManager().build()
    sw=PowerSweep(SimNeroGraspArm(e))
    e.close()
    for name,a,b in [*cases(),*((k,D/(k+'_pilot.json'),D/(k+'_expanded.json')) for k,*_ in scenes())]:
        for model,path in [('pilot',a),('expanded',b)]:
            if not path.exists():continue
            for mode in ('legacy','vertical'):
                check(name,model,read(path),mode,sw)
