"""Exploratory coverage and rotation at fixed ranks, no changes to runtime ranking."""
from pathlib import Path
import json
import numpy as np
here=Path(__file__).resolve().parent
records=[json.loads(l) for l in (here/'joints.jsonl').read_text().splitlines()]
assert len(records)==8*19
for arm in sorted(set(r['arm'] for r in records)):
    runs=[r for r in records if r['arm']==arm]
    assert len(runs)==19
    good=[[c for c in r['checks'] if c['status']=='pass'] for r in runs]
    print(arm)
    for k in (5,10,40):
        feasible=[[c for c in cs if c['rank']<=k] for cs in good]
        print('top',k,'any solution',sum(bool(cs) for cs in feasible),
              'any J7<=90',sum(any(c['j7']<=90 for c in cs) for cs in feasible),
              'any all joints<=90',sum(any(c['max_joint']<=90 for c in cs) for cs in feasible))
    for k in ('j7','max_joint'):
        valid=[cs for cs in good if cs]
        fraction=np.mean([np.mean([c[k]>90 for c in cs]) for cs in valid])
        high=[cs for cs in valid if cs[0][k]>90]
        print(k,'mean per-scene fraction >90 =',round(fraction,3),'first >90',len(high),
              'with a <=90 alternative',sum(any(c[k]<=90 for c in cs) for cs in high))
