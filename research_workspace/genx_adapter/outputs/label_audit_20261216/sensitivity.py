"""Pair seeds within captures, then resample captures, never treating 2112 candidates as independent."""
from pathlib import Path
import numpy as np
import json,csv,hashlib
from collections import Counter
here=Path(__file__).resolve().parent
def read(p): return json.loads(p.read_text())
keys=('passed','j7_le100','max_le100','table','pre_ik','grasp_ik')
paths=sorted((here/'P1').glob('*.json'))
assert len(paths)==22
arms=('P1','D10')
seeds=(42,43,44)
scores=np.zeros((2,3,len(paths),len(keys)),dtype=int)
rows=[]
for i,p in enumerate(paths):
    ref=read(p)
    noise=set()
    for k,seed in enumerate(seeds):
        for a,tag in enumerate(arms):
            r=read(here/(tag if seed==42 else f'{tag}_{seed}')/p.name)
            assert r['source']==ref['source'] and r['margin']==ref['margin'] and r['prior_sha']==ref['prior_sha']
            assert r['hashes'][1]==ref['hashes'][1] and r['arm']==tag and r.get('seed',42)==seed
            assert r['ck']==read(here/tag/p.name)['ck']
            if a==0:
                h=r['hashes'][0]
                assert h not in noise
                noise.add(h)
            else:
                assert h==r['hashes'][0]
            cs=r['checks']
            assert len(cs)==32 and len({c['index'] for c in cs})==32
            passed=[c for c in cs if c['status']=='pass']
            count=Counter(c['status'] for c in cs)
            scores[a,k,i]=[len(passed),sum(c['j7']<=100 for c in passed),sum(c['max_joint']<=100 for c in passed),count['table'],count['pre_ik'],count['grasp_ik']]
            assert scores[a,k,i,[0,3,4,5]].sum()==32
            rows.append(dict(id=p.stem,label=r['label'],seed=seed,arm=tag,**dict(zip(keys,scores[a,k,i]))))
with (here/'sensitivity.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print('metrics',keys)
for a,tag in enumerate(arms):
    for k,seed in enumerate(seeds):
        print(tag,seed,*scores[a,k].sum(0))
    print(tag,'all',*scores[a].sum((0,1)))
delta=(scores[1]-scores[0]).sum(0)
for label in sorted({r['label'] for r in rows}):
    ids=[i for i,p in enumerate(paths) if read(p)['label']==label]
    print(label,'D10-P1',*delta[ids].sum(0))
sample=np.random.default_rng(42).integers(0,len(paths),(20000,len(paths)))
rates=delta[sample].mean(1)*100/(32*len(seeds))
for i,key in enumerate(keys[:3]):
    diff=delta[:,i]
    print(key,'D10-P1 (pp)',round(diff.mean()*100/96,3),'capture bootstrap 95%',np.percentile(rates[:,i],[2.5,97.5]).round(3),'wins/ties/losses',sum(diff>0),sum(diff==0),sum(diff<0))
