"""Replay the six lost-payload conditions with read-only MuJoCo telemetry."""
from pathlib import Path
import csv,sys
import numpy as np
from scipy.spatial.transform import Rotation

F=Path(__file__).resolve().parent
sys.path.insert(0,str(F.parent/'revo_opposition_20261221'))
from replay import read, D, restore, Planner, audit, UnifiedExecutor, dump

def replay_loss(case):
    prior=read(D/'trials'/case['file'])['selected']
    r=read(D/f"{case['scene']}_{case['model']}.json")
    env,f=restore(case['scene'],r)
    trace=[]
    try:
        p=Planner(env,f,approach_mode=case['approach'])
        row=audit(p,UnifiedExecutor(env),r['raw_grasps'][int(case['selected'])])
        assert row['full_path']=='pass'
        target=env.model.body('target').id
        base=env.T_base_world
        step=env.step
        def sample(*args,**kwargs):
            result=step(*args,**kwargs)
            stage=row["execution_events"][-1]["stage"]
            if stage in ('grasp','close','lift'):
                tcp=env.T_base_tcp()
                b=env.data.body(target)
                com=base[:3,:3]@b.xipos+base[:3,3]
                rel=tcp[:3,:3].T@(com-tcp[:3,3])
                rot=tcp[:3,:3].T@base[:3,:3]@b.xmat.reshape(3,3)
                forces=env.hand_forces('target')
                external=[env.model.body(i).name for i in env.contact_partners(target)-env.finger_ids]
                trace.append(dict(t=env.data.time,stage=stage,offset=rel,rot=rot,com_z=com[2],
                    body_z=env.body_position_base('target')[2],tcp_z=tcp[2,3],external=sorted(external),**forces))
            return result
        env.step=sample
        p.execute(row)
        assert row['failure_category']==prior['failure_category']=='lost_payload'
        assert row['failure_stage']==prior['failure_stage']=='lift'
        np.testing.assert_allclose(row['measured_pose_base_tcp'],prior['measured_pose_base_tcp'],atol=1e-8,rtol=0)
        np.testing.assert_allclose(row['release_lift_dz_m'],prior['release_lift_dz_m'],atol=1e-8,rtol=0)
        def phase(name):return [x for x in trace if x['stage']==name]
        start=phase('grasp')[-1]
        closing=phase('close')
        zero=closing[-1]
        lift=phase('lift')
        def contact(x):return x['thumb']>.01 and max(x[k] for k in ('index','middle','ring','pinky','palm'))>.01
        def last(key):return next((x for x in reversed(lift) if key(x)),zero)
        cutoff=last(contact)
        def ms(x):return round((x['t']-zero['t'])*1000,2)
        def mm(x):return round(float(x)*1000,2)
        def angle(x,y):return round(np.degrees(Rotation.from_matrix(x['rot']@y['rot'].T).magnitude()),2)
        peak=max(lift,key=lambda x:x['body_z'])
        released=[x for x in lift if not x['external'] and contact(x)]
        dt=env.model.opt.timestep
        out=dict(scene=case['parent'].split(':')[2],model=case['model'],mode=case['approach'],idx=case['selected'],
                 shift_close_mm=mm(np.linalg.norm(zero['offset']-start['offset'])),rotation_close_deg=angle(zero,start),
                 thumb_N=round(zero['thumb'],3),thumb_end_ms=ms(last(lambda x:x['thumb']>.01)),
                 opposite_end_ms=ms(last(lambda x:max(x[k] for k in ('index','middle','ring','pinky','palm'))>.01)),
                 last_opposed_ms=ms(cutoff),tcp_at_loss_mm=mm(cutoff['tcp_z']-zero['tcp_z']),
                 relative_shift_mm=mm(np.linalg.norm(cutoff['offset']-zero['offset'])),rotation_deg=angle(cutoff,zero),
                 lift_peak_mm=mm(peak['body_z']-start['body_z']),free_opposed_ms=round(len(released)*dt*1000,2),
                 lift_end_mm=mm(row['release_lift_dz_m']),tcp_end_mm=mm(row['release_tcp_dz_m']),
                 neighbor_contact=any(set(x['external'])-{'table'} for x in closing+lift))
        dump(F/'telemetry'/case['file'],dict(source=case['file'],stats=out,trace=trace))
        return out
    finally:env.close()

if __name__=='__main__':
    (F/'telemetry').mkdir(exist_ok=True)
    records=[r for r in csv.DictReader((D/'results.csv').open()) if r['group']=='new' and r['ranking']=='intersect' and r['status']=='lost_payload']
    assert len(records)==6
    out=[replay_loss(c) for c in records]
    with (F/'losses.csv').open('w') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
