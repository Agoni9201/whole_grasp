"""Check offline replay identities, unchanged candidate poses, outcomes, and compare within each set."""
import csv
from collections import defaultdict,Counter
from new import *
from sim_pipeline.revo_approach import pregrasp
from sim_pipeline.revo_opposition import PowerSweep,rank_opposition
from sim_backend import SimNeroGraspArm
from tools.verify_genx_training_data import verify_scene

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
rows=[]
scans={}
e=SimSceneManager().build()
sweep=PowerSweep(SimNeroGraspArm(e))
e.close()
parents={read(A/r['scene']/'scene_meta.json')['parent_scene_id'] for r in read(A/'split.json')}
trials=D/'trials'
assert len(read(D/'sweep.json'))==512
assert len(read(D/'positive.json'))==44
def trial(name,model,mode,policy):
    item=read(trials/f'{name}_{model}_{mode}_{policy}.json')
    assert (item['name'],item['model'],item['mode'],item['policy'])==(name,model,mode,policy)
    return item

def record(name,old,new,group):
    ref=None
    with np.load(D/'prefix'/(name+'.npz')) as src:
        points=src['pts']
    for model,path,ck in [('pilot',old,B/'pilot/best.pt'),('expanded',new,A/'expanded/best.pt')]:
        r=read(path)
        m=r['model']
        parent=f"mujoco:{r['scene_family']}:{r['target_object']}:{r['table']}:{r['scene_seed']}"
        assert parent not in parents
        e,_=restore(name,r)
        e.close()
        assert m['checkpoint_sha256']==sha(ck)
        assert m['identity']['gripper']==m['adapter_trained_gripper']=='revo2_right'
        assert (m['topk'],m['passes'],m['count'],m['strength'],m['guidance_scale'])==(16,2,32,.5,3)
        key=(parent,m['model_centered_points_sha256'],m['initial_noise_sha256'],m['seed'],r['q_generation_start'])
        if ref is not None:assert key==ref
        ref=key
        pool={c['generator_index']:c for c in r['raw_grasps'] if c['retained_by_sampler_topk']}
        assert len(pool)==32
        order=rank_opposition(list(pool.values()),sweep,points)
        for candidate in pool.values():
            scans[name,model,candidate["generator_index"]] = candidate["revo_opposition"]
        combos=[(k,p) for k in ('legacy','vertical') for p in ('profile','opposition','intersect')]
        if group=='dev':
            combos.remove(('legacy','profile'))
            combos.extend((k,'fixed') for k in ('legacy','axis_linear','vertical'))
            combos.append(('legacy','gate'))
        for mode,policy in combos:
            t=trial(name,model,mode,policy)
            sel=t['selected'] or {}
            index=sel.get('generator_index')
            if policy=='fixed':
                prior=(r['refined_grasps'] or [{}])[0]
                if mode=='legacy':
                    assert index==prior.get('generator_index') and t['held']==r['trial_success']
                if sel:assert index==prior['generator_index']
            scan={}
            if policy in ("opposition","gate"):
                priority=order if policy=="opposition" else sorted(order,key=lambda c:-c["genx_score"])
                ids=[c["generator_index"] for c in priority]
                tested=[h[0] for h in t["history"]]+([index] if sel else [])
                assert tested==(ids[:len(tested)] if sel else ids)
            if sel:
                assert sel['pose_base_asset']==pool[index]['pose_base_asset']
                assert sel['approach_mode']==mode
                np.testing.assert_allclose(pregrasp(np.array(sel['pose_base_tcp']),mode)[0],sel['pregrasp_pose_base_tcp'])
                if mode!='legacy':
                    assert len(sel['grasp_waypoints_rad'])==5
                    assert sel['ik_stages']['grasp']['q']==sel['grasp_waypoints_rad'][-1]
                scan=scans[name,model,index]
                if policy in ('gate','intersect','opposition'):assert scan['bilateral']
            assert t['held']==bool(sel.get('physical_grasp_success'))
            if t['held']:
                assert sel['hold_trace']['samples']==501 and sel['close_feedback']['target_forces_N']['thumb']>.01
            status='held' if t['held'] else sel.get('failure_category','no_plan')
            shift=sel.get('target_shift_before_close_m')
            rows.append(dict(group=group,scene=name,parent=parent,model=model,approach=mode,
                ranking='profile' if policy=='fixed' and mode=='legacy' else policy,
                selected=index,status=status,held=int(t['held']),bilateral=scan.get('bilateral'),
                thumb_cells=scan.get('thumb'),other_cells=scan.get('opposite'),
                force_thumb_N=sel.get('close_feedback',{}).get('target_forces_N',{}).get('thumb'),
                preclose_shift_mm=round(np.linalg.norm(shift)*1000,4) if shift is not None else None,
                reused=t.get("reuse",""),file=f'{name}_{model}_{mode}_{policy}.json'))
for args in cases():record(*args,'dev')
for name,*_ in scenes():record(name,D/f'{name}_pilot.json',D/f'{name}_expanded.json','new')
assert len(rows)==240
with (D/'results.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for group in ('dev','new'):
    print(group)
    for mode,policy in sorted(set((r['approach'],r['ranking']) for r in rows if r['group']==group)):
        print(mode,policy,end=' ')
        for model in ('pilot','expanded'):
            chosen=[r for r in rows if (r['group'],r['approach'],r['ranking'],r['model'])==(group,mode,policy,model)]
            assert len(chosen)==8
            print(model,sum(r['held'] for r in chosen),Counter(r["status"] for r in chosen if not r["held"]),end=' ')
        print()
for group in ('dev','new'):
    profile=[r for r in rows if r['ranking']=='profile' and r['group']==group and r['selected'] is not None]
    print('scan in original selections (held,bilateral)',group,Counter((r['held'],r['bilateral']) for r in profile))
cli=read(D/'cli.json')
assert cli['refined_grasps'][0]['measured_pose_base_tcp']==trial('box','expanded','vertical','opposition')['selected']['measured_pose_base_tcp']
assert read(D/'three.json')['overall']['vlm_api_calls']==0
folder,=(D/'smoke').glob('sim-*')
verify_scene(folder)
m=read(folder/'scene_meta.json')
assert m['configuration']['execution_pregrasp_offset_m']==.10 and m['genx_model']['pregrasp_offset_m']==.085
print('Verified unchanged selected poses, trajectories, matched inputs, lift-hold records and CLI smoke.')
assert read(D/'cli_gate.json')['refined_grasps'][0]['measured_pose_base_tcp']==trial('new4','expanded','legacy','intersect')['selected']['measured_pose_base_tcp']
assert read(D/'three_gate.json')['overall']['vlm_api_calls']==0
for group in ('dev','new'):
    for policy in ('profile','intersect','opposition'):
        flags=Counter(r['status'] for r in rows if r['group']==group and r['ranking']==policy)
        assert sum(flags.values())==32
        print(group,policy,flags)
