"""Scene-level summaries. 90 degrees is a descriptive threshold only."""
from pathlib import Path
from collections import defaultdict,Counter
import csv,json
import numpy as np
here=Path(__file__).resolve().parent
arms=['B0','B2_05','B2_1','B1','full_05','Ours_05','full_1','Ours_1']
records=defaultdict(dict)
for line in (here/'joints.jsonl').read_text().splitlines():
    a=json.loads(line)
    assert a['arm'] not in records[a['scene']]
    assert len(a['checks'])==40 and len(set(c['index'] for c in a['checks']))==40
    records[a['scene']][a['arm']]=a
assert len(records)==19 and all(set(block)==set(arms) for block in records.values())
fields=['j7_end','wrist_end','j7','wrist','max_joint','max_step','route_l2']
selected={a:{} for a in arms}
labels=[]
for scene,block in records.items():
    assert len({tuple(m['hashes']) for m in block.values()})==1
    assert len({tuple(m['start_rad']) for m in block.values()})==1
    for arm,m in block.items():
        good=[c for c in m['checks'] if c['status']=='pass']
        for c in good:
            delta=np.abs(np.rad2deg(np.subtract(c['grasp_rad'],m['start_rad'])))
            c.update(j7_end=float(delta[6]),wrist_end=float(max(delta[4:])))
            assert c['j7_end'] <= c['j7']+1e-7
        row=dict(capture=m['capture'],arm=arm,n=len(good),first_rank=good[0]['rank'] if good else None,
                 any_low_j7=int(any(c['j7']<=90 for c in good)),
                 any_low_all=int(any(c['max_joint']<=90 for c in good)))
        if good:
            first=good[0]
            row.update({f: first[f] for f in fields})
            row.update({'pool_median_'+f:float(np.median([c[f] for c in good])) for f in fields})
            row['pool_j7_over90_fraction']=sum(c['j7']>90 for c in good)/len(good)
            row['joint_of_max_travel']=int(np.argmax(first['travel_deg']))+1
            selected[arm][scene]=row
        labels.append(row)
with (here/'per_scene.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in labels for k in r)))
    w.writeheader()
    w.writerows(labels)
def q(values):
    return np.round(np.percentile(values,[50,90]),2).tolist()
result={'arms':{},'paired':{}}
for a in arms:
    rows=list(selected[a].values())
    vals={k:q([r[k] for r in rows]) for k in fields}
    desc=dict(covered=len(rows),first_median_p90=vals,
              pool_medians={k:round(float(np.median([r['pool_median_'+k] for r in rows])),2) for k in fields},
              first_over90={k:sum(r[k]>90 for r in rows) for k in ('j7','j7_end','wrist_end','max_joint')},
              any_low_j7=sum(r['any_low_j7'] for r in rows),any_low_all=sum(r['any_low_all'] for r in rows),
              first_low_all=sum(r['max_joint']<=90 for r in rows), first_low_j7=sum(r['j7']<=90 for r in rows),
              counts=dict(Counter(c['status'] for m in records.values() for c in m[a]['checks'])))
    result['arms'][a]=desc
    print(a,len(rows),'j7_end',vals['j7_end'],'j7',vals['j7'],'over90',desc['first_over90'],'route',vals['route_l2'],'low_any/first',desc['any_low_all'],desc['first_low_all'])
pairs=[('B0','B2_1'),('B0','B2_05'),('B0','B1'),('B0','Ours_1'),('B0','Ours_05'),
       ('B1','Ours_05'),('B1','Ours_1'),('full_05','Ours_05'),('full_1','Ours_1'),
       ('B2_1','Ours_1'),('B2_05','Ours_05')]
for a,b in pairs:
    common=sorted(set(selected[a]) & set(selected[b]))
    desc={'n':len(common)}
    for k in fields+['pool_median_j7','pool_median_route_l2']:
        x,y=np.array([[selected[method][s][k] for s in common] for method in (a,b)])
        diff=y-x
        desc[k]=dict(medians=np.round([np.median(x),np.median(y)],2).tolist(),median_delta=round(float(np.median(diff)),2),
                     decrease=int(sum(diff<0)),increase=int(sum(diff>0)),ties=int(sum(diff==0)))
    result['paired'][a+' -> '+b]=desc
    print(a,b,len(common),*(f"{k} {desc[k]['medians']} delta={desc[k]['median_delta']} decreased={desc[k]['decrease']}" for k in ('j7','route_l2','pool_median_j7')))
(here/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
