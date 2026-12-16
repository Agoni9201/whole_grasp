"""Build an input manifest without copying sensitive configuration or any labels into training."""
from inputs import *
import csv
from collections import Counter,defaultdict
from tools.verify_genx_training_data import verify_scene
from genx_adapter.model import load_adapter

def dump(name,rows):
    with (here/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)

def audit():
    _,meta=load_adapter(ck)
    refs={s:k for k,ids in meta['splits'].items() for s in ids}
    previous=set()
    matched=Counter()
    for directory in ('train1207','test1207'):
        for p in (project/'data'/directory).rglob('scene_meta.json'):
            m=read(p)
            if m['scene_id'] in refs:
                matched[m['scene_id']]+=1
                for field in ('object_points','environment_points'):
                    value=digest(np.load(p.parent/(field+'.npy'),allow_pickle=False).tobytes())
                    assert value==m[field]['sha256']
                    previous.add(value)
    assert matched==Counter(refs.keys())
    records=[]
    details=[]
    for p in sorted(compact.rglob('scene_meta.json')):
        m=read(p)
        stats=verify_scene(p.parent)
        model=m.get('genx_adapter',{})
        r=dict(source=str(p.relative_to(project)),run=p.parents[1].name,task=m['plan_label'],
               label=m['object_id'],model=model.get('model','unknown'),checkpoint=model.get('checkpoint_sha256',''),
               use='incomplete',raw=stats['raw_candidates'],refined=stats['refined_attempts'],
               executed=stats['executed'],physical_unknown=stats['physical_unknown'],
               physical_success=stats['physical_success'],planned=stats['refined_planning_pass'])
        records.append(r)
        if not m['training_complete']:
            assert not r['raw'] and not m['object_points']['available']
            continue
        assert m['scene_id']==str(p.parent.relative_to(p.parents[2]))
        assert m['genx_model']['same_input_all_passes'] and not m['recording_errors']
        raw=read(p.parent/'raw_grasps.json')
        assert all(row['generation_scene_id']==m['scene_id'] and np.isfinite(row['genx_score']) for row in raw)
        assert len(raw)==128 and {(row['sampler_pass'],row['sample_index']) for row in raw}=={(a,b) for a in range(2) for b in range(64)}
        assert len({row['generator_index'] for row in raw})==128
        for i in (0,1):
            assert sum(row['retained_by_sampler_topk'] and row['sampler_pass']==i for row in raw)==20
        refined=read(p.parent/'refined_grasps.json')
        assert all(row['physical_grasp_success'] is None for row in raw+refined)
        r.update(use='nbv_target' if m['plan_label']=='target' else 'clear_only',
                 retained=sum(row['retained_by_sampler_topk'] for row in raw),
                 sampler_offset=m['pregrasp_offset_m'],software_success=sum(row.get('software_grasp_success') is True for row in refined),
                 table_unchecked=sum(row['table']=='not_checked' for row in raw),
                 id_overlap=m['scene_id'] in refs,uncertain=m['environment_map']['uncertain_count'])
        details.append((r,p))
    for p in sorted(legacy.rglob('request.json')):
        req=read(p)
        result=read(p.parents[2]/'experiment_result.json')
        out=read(p.parent/'candidates.json')
        label=result['target']['selected_label']
        a=out.get('adapter',{})
        model=a.get('model','no_adapter')
        assert model==req.get('adapter',{}).get('model','no_adapter')
        cand=out['candidates']
        assert len(cand)==out['candidate_count']==40 and len({c['index'] for c in cand})==40
        for c in cand:
            read_pose(c['pose_camera'])
            assert np.isfinite(c['score'])
        check_cloud(np.load(p.parent/'proposal_camera.npy',allow_pickle=False))
        read_pose(req['T_base_camera'])
        has_q=(p.parent/'generation_state.json').exists()
        has_env=(p.parent/'adapter_environment_base.npy').exists()
        assert has_q==has_env
        r=dict(source=str(p.relative_to(project)),run=p.parents[2].name,task='target',label=label,
               model=model,checkpoint=a.get('checkpoint_sha256',''),use='legacy_rebuild' if has_q else 'missing_q_env',
               retained=len(cand),folder=p.parts[-6],plan=(p.parents[1]/'whole_workflow_motion_plan.json').exists(),
               sampler_offset=req['pregrasp_offset'],id_overlap=any(k.startswith(p.parents[2].name+'/') for k in refs))
        records.append(r)
        if has_q:details.append((r,p))
    for r,p in details:
        obj,env,q,plane,camera,centered,origin,margin=load(p)
        r.update(n_obj=len(obj),n_env=len(env),margin=margin,object_sha=digest(obj.tobytes()),
                 env_sha=digest(env.tobytes()),q_sha=digest(q.tobytes()),input_meta_sha=digest(p.read_bytes()))
        r['exact_cloud_overlap']=r['object_sha'] in previous or r['env_sha'] in previous
    dup=Counter(r['object_sha'] for r,p in details)
    for r,p in details:r['same_object_cloud_count']=dup[r['object_sha']]
    dump('inventory.csv',records)
    print('checkpoint',digest(ck.read_bytes()),'known splits',Counter(refs.values()))
    for key in ('nbv_target','clear_only','incomplete','legacy_rebuild','missing_q_env'):
        rows=[r for r in records if r['use']==key]
        print(key,len(rows),'runs',len({r['run'] for r in rows}),Counter(r['label'] for r in rows),Counter(r['model'] for r in rows))
        print({k:sum(r[k] for r in rows) for k in ('raw','retained','table_unchecked','refined','planned','executed','physical_unknown','software_success','plan','id_overlap','exact_cloud_overlap') if all(k in r for r in rows)})
    target_runs={r['run'] for r in records if r['use']=='nbv_target'}
    clear_runs={r['run'] for r in records if r['use']=='clear_only'}
    print('NBV target and clearing shared runs',len(target_runs & clear_runs))
    print('repeated exact object clouds',sum(n>1 for n in dup.values()))
    print('legacy results',len(list(legacy.rglob('experiment_result.json'))),'NBV results',len(list(compact.rglob('experiment_result.json'))))
    print('legacy folder conflicts',Counter((r['folder'][:2],r['model']) for r in records if 'folder' in r))
    print('historical models',Counter((r['model'],r['checkpoint'][:10]) for r in records))
    assert len(records)==76 and len(details)==56
if __name__=='__main__':
    audit()
