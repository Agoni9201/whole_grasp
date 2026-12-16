"""All generated outputs, plus conditional motion among those passing a fixed proxy."""
from inventory import dump, read, digest, here, project, load, np, csv, json, ck
from collections import Counter,defaultdict
from genx_adapter.scripts.audit_compact import centered_points

groups=defaultdict(list)
arms=['B0','B2_1','B1','full_05','Ours_05','Ours_1']
with (here/'inventory.csv').open() as f:
    selected={r['source']:r for r in csv.DictReader(f) if r['use'] in {'nbv_target','legacy_rebuild'}}
assert len(selected)==47
seen=set()
detail=[]
sha=digest(ck.read_bytes())
for p in sorted((here/'runs').glob('*.json')):
    rec=read(p)
    src=rec['source']
    assert src not in seen and src in selected
    seen.add(src)
    m=selected[src]
    assert m['id_overlap']==m['exact_cloud_overlap']=='False' and m['same_object_cloud_count']=='1'
    obj,env,q,plane,cam,T,origin,margin=load(project/src)
    assert m['input_meta_sha']==digest((project/src).read_bytes()) and m['object_sha']==digest(obj.tobytes())
    assert m['env_sha']==digest(env.tobytes()) and m['q_sha']==digest(q.tobytes())
    np.testing.assert_array_equal(rec['plane'],plane)
    assert rec['margin']==margin and rec['offset']==.05 and rec['seed']==42
    assert [b['arm'] for b in rec['blocks']]==arms
    assert len({tuple(b['hashes']) for b in rec['blocks']})==1
    assert rec['blocks'][0]['hashes'][1]==digest(centered_points(obj,T).tobytes())
    check=read(here/'checks'/p.name)
    assert check['source']==src and check['sha256']==digest(p.read_bytes())
    for b in rec['blocks']:
        a=b['arm']
        assert b['checkpoint']==(sha if b['strength'] else None)
        cs=check['checks'][a]
        assert [c['index'] for c in cs]==[r['generator_index'] for r in b['rows']]==list(range(32))
        status=Counter(c['status'] for c in cs)
        assert set(status)<={'pass','pre_ik','grasp_ik','table'}
        valid=[c for c in cs if c['status']=='pass']
        for c in valid:
            degrees=np.abs(np.degrees(np.diff([q,c['pre_rad'],c['grasp_rad']],axis=0))).sum(axis=0)
            np.testing.assert_allclose(c['degrees'],degrees)
            assert c['max_joint']==float(max(degrees)) and c['j7']==float(degrees[-1])
        row=dict(group=m['use'],source=src,label=m['label'],arm=a,n=32,table_reject=status['table'],
                 pre_fail=status['pre_ik'],grasp_fail=status['grasp_ik'],passed=len(valid),
                 j7_le100=sum(c['j7']<=100 for c in valid),all_le100=sum(c['max_joint']<=100 for c in valid))
        for k in ['j7','max_joint']:
            row[k+'_median']=float(np.median([c[k] for c in valid])) if valid else None
        detail.append(row)
        groups[(m['use'],a)].append((row,valid))
assert seen==set(selected)
dump('per_scene.csv',detail)
table=[]
for g in ['nbv_target','legacy_rebuild']:
    print(g)
    for a in arms:
        data=groups[(g,a)]
        valid=[c for row,passed in data for c in passed]
        row=dict(group=g,arm=a,scenes=len(data),with_pass=sum(bool(v) for _,v in data))
        for key in ('n','table_reject','pre_fail','grasp_fail','passed','j7_le100','all_le100'):
            row[key]=sum(r[key] for r,_ in data)
        for k in ['j7','max_joint']:
            if valid:
                row[k+'_median'],row[k+'_p90']=np.round(np.percentile([c[k] for c in valid],[50,90]),2).tolist()
        table.append(row)
        print(*list(row.values())[1:])
    for ref,a in [('B0','B2_1'),('B1','Ours_05'),('B1','Ours_1'),('full_05','Ours_05')]:
        print(ref,'->',a,end=' ')
        for k in ['passed','j7_le100','all_le100','j7_median']:
            delta=[]
            for (x,_),(y,_) in zip(groups[(g,ref)],groups[(g,a)],strict=True):
                assert x['source']==y['source']
                if None not in (x[k],y[k]):
                    delta.append(y[k]-x[k])
            print(k, 'higher/tie/lower',sum(d>0 for d in delta),delta.count(0),sum(d<0 for d in delta),end=' ')
        print()
dump('summary.csv',table)
print('Verified',len(seen),'paired inputs and',len(detail)*32,'generated candidates.')
