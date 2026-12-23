"""Replay just the optional old-pose branch after exhaustion of a fresh pool."""
from pathlib import Path
import sys
import numpy as np
F=Path(__file__).resolve().parent
sys.path.insert(0,str(F.parent/'revo_opposition_20261221'))
from replay import read,D,B,restore,Planner,UnifiedExecutor,audit_approach,validate,dump
from sim_pipeline.revo_opposition import PowerSweep
from sim_pipeline.revo_recovery import recover,recheck_previous


def repeat(path):
    r=read(path)
    rec=r['recovery']
    if rec['status'] not in ('exhausted','previous_recovered'):
        return
    scene,model,mode=path.stem.split('_')
    source=read(D/f'{scene}_{model}.json')
    env,f=restore(scene,source)
    try:
        f.views=source['views']
        rejected=[dict(source['raw_grasps'][x['index']],revo_opposition=x['scan']) for x in rec['rejected']]
        sweep=PowerSweep(Planner(env,f,approach_mode=mode).arm)
        report=dict(source=path.name)
        assert recover(env,f,sweep,rejected,report,'clean',source['model']['seed'],None)
        validate(r,env,f.target_points_base)
        assert report['requested']==rec['requested']
        for original,x in zip(rejected,rec['rejected']):
            assert sweep.evaluate(original['pose_base_asset'],f.target_points_base)==x['rescanned']
        planner=Planner(env,f,approach_mode=mode)
        ex=UnifiedExecutor(env)
        def preflight(row):
            try:
                audit_approach(ex,row,planner.arm.get_joint_angles())
                return True
            except (RuntimeError,ValueError) as exc:
                row['approach_preflight_failure']=str(exc)
                return False
        selected=recheck_previous(planner,sweep,rejected,B/'pilot/contact.json',preflight,report)
        if selected is not None:
            planner.execute(selected)
        report.update(selected=selected,held=bool(selected and selected['physical_grasp_success']))
        dump(F/('previous_'+path.name),report)
        print('RECHECK',path.name,report['rechecked'],report['held'],flush=True)
    finally:
        env.close()

if __name__=='__main__':
    for path in sorted(F.glob('new*_*.json')):
        repeat(path)
