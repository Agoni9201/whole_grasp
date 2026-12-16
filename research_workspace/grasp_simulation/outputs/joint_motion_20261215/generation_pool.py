"""Audit unranked simulation outputs. Read only the saved candidates and endpoint IK checks."""
from pathlib import Path
import json
from statistics import median

here = Path(__file__).resolve().parent
raw = (here.parent / 'ours_smin5_20261215/cpu.jsonl').read_text().splitlines()
records = [json.loads(line) for line in raw]
arms = ('B1', 'full', 'Ours')
batches = {}
hashes = {}
for r in records:
    batch = r['layout'], r['seed']
    key = (*batch, r['arm'])
    assert key not in batches and r['arm'] in arms
    assert hashes.setdefault(batch, r['hashes']) == r['hashes']
    assert len(r['candidates']) == r['n'] == 32
    assert {c['sample_index'] for c in r['candidates']} == set(range(32))
    batches[key] = {c['sample_index'] for c in r['candidates'] if c['effective'] and c['ik_reachable']}
    assert len(batches[key]) == r['eff_ik']
assert len(hashes) == 21 and len(batches) == 63
pool = {a: {} for a in arms}
seen = set()
for r in json.loads((here / 'sim.json').read_text()):
    a = r['arm']
    key = r['layout'], r['seed'], a
    assert key not in seen and len(r['checks']) == len(batches[key])
    assert {c['index'] for c in r['checks']} == batches[key]
    seen.add(key)
    for c in r['checks']:
        pool[a][r['layout'], r['seed'], c['index']] = c
assert seen == set(batches)
for a, candidates in pool.items():
    print(a, 'Eff.+IK', len(candidates), 'of', 32 * len(hashes))
    for metric in ('j7', 'max_joint'):
        values = [c[metric] for c in candidates.values()]
        print(metric, 'median', round(median(values), 2))
        for threshold in (90, 100):
            n = sum(x <= threshold for x in values)
            print(' <=', threshold, n, 'of 672;', len(values)-n, 'above among', len(values))
    if a != 'B1':
        other = pool['B1']
        shared = sorted(candidates.keys() & other.keys())
        print('shared Eff.+IK indices with B1', len(shared))
        for metric in ('j7', 'max_joint'):
            delta = [candidates[i][metric] - other[i][metric] for i in shared]
            print(metric, 'smaller', sum(d < 0 for d in delta), 'median delta', round(median(delta), 2))
        for layout in sorted({layout for layout, seed in hashes}):
            print(layout, 'Eff.+IK and J7 <= 100 (B1, variant)',
                  [sum(c['j7'] <= 100 for i,c in method.items() if i[0] == layout)
                   for method in (other, candidates)])
