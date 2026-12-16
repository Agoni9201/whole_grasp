from pathlib import Path
from collections import Counter
import json

rows = [json.loads(x) for x in Path(__file__).with_name('cpu.jsonl').read_text().splitlines()]
assert len(rows) == 63
for layout in set(r['layout'] for r in rows):
    for seed in (42,43,44):
        block = [r for r in rows if r['layout']==layout and r['seed']==seed]
        assert len({tuple(r['hashes']) for r in block}) == 1
        assert {r['arm'] for r in block} == {'B1','full','Ours'}
        for r in block:
            assert r['residual'] == {'B1':[], 'full':list(range(19,-1,-1)), 'Ours':list(range(19,4,-1))}[r['arm']]
            assert r['guidance']==12 and len(r['candidates'])==32
for arm in ('B1','full','Ours'):
    counts = Counter()
    by_seed = Counter()
    for r in rows:
        if r['arm'] != arm:
            continue
        for c in r['candidates']:
            flags = {n if n in ('table','target') else 'obstacle' for n,v in c['collision_depth_mm'].items() if v>.5}
            counts.update(flags)
            eff = not flags and c['both_jaws_contact']
            joint = int(eff and c['ik_reachable'])
            counts.update(n=1, collision=int(bool(flags)),both=int(c['both_jaws_contact']),effective=int(eff),
                          ik=int(c['ik_reachable']),eff_ik=joint)
            by_seed[r['seed']] += joint
    print(arm, dict(counts))
    print({k:round(100*v/counts['n'],2) for k,v in counts.items() if k!='n'},dict(by_seed))

def indexed(arm):
    return {(r['layout'],r['seed'],c['sample_index']): c for r in rows if r['arm']==arm for c in r['candidates']}

old, new = indexed('full'), indexed('Ours')
assert old.keys()==new.keys() and len(old)==672
for label,passed in [('effective',lambda c:c['effective']),('eff_ik',lambda c:c['effective'] and c['ik_reachable'])]:
    print(label,'(full, Ours)',Counter((passed(old[k]),passed(new[k])) for k in old))
