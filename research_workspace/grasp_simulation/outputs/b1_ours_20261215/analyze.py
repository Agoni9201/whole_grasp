"""Recompute historical counts. Use grasp_simulation/.venv/bin/python."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from scipy.spatial.distance import pdist

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from sim_pipeline.common import ASSET_TCP


def read(name):
    return json.loads((HERE.parent / ('diag_' + name + '.json')).read_text())


main = read('b0_b1_b2_b3_ours_complete')
phase = read('phase4_stage2_1207_reg_j15')
teacher = phase['settings']['models']['teacher']
assert hashlib.sha256((ROOT / teacher['checkpoint']).read_bytes()).hexdigest() == teacher['checkpoint_sha256']
assert phase['settings']['residual_strength'] == .5
arms = {'B0_genx':'B0_genx', 'B1_genx_j15':'B1_genx_j15', 'B2_stage1':'stage1',
        'B3_stage2A':'stage2A', 'B3_stage2B1':'stage2B1', 'Ours_j15':'teacher'}


def index(j):
    return {(r['layout'], r['split'], r['seed']): r for r in j['runs']}


base, other = index(main), index(phase)
assert base.keys() == other.keys() and len(base) == len(other) == 21
assert {k[2] for k in base} == {42, 43, 44}
groups = {'7 场景总计': list(base), 'Dev 4': [k for k in base if k[1]=='dev'],
          'Held-out 3': [k for k in base if k[1]=='held_out']}
groups.update({l: [k for k in base if k[0]==l] for l in main['per_layout']})
groups.update({str(s): [k for k in base if k[2]==s] for s in [42,43,44]})


def summarize(arm, keys):
    src = base if arm in ('B0_genx','B1_genx_j15') else other
    total, objects, exclusive = Counter(), Counter(), Counter()
    heights, spread, times, centers = [], [], [], []
    for k in keys:
        m = src[k]['methods'][arms[arm]]
        rows = m['candidates']
        assert sorted(c['sample_index'] for c in rows) == list(range(32))
        times.append(m['metrics']['inference_s'])
        plane = np.asarray(other[k]['table_plane_base'])
        assert np.isclose(np.linalg.norm(plane[:3]),1)
        tcp = np.array([c['pose_base_asset'] for c in rows]) @ ASSET_TCP
        heights.extend(1000 * (tcp[:,:,3] @ plane))
        spread.append(1000 * pdist(tcp[:,:3,3]).mean())
        for c in rows:
            names = {n for n,v in c['collision_depth_mm'].items() if v > .5}
            objects.update(names)
            tags = {n if n in ('table','target') else 'obs' for n in names}
            exclusive['+'.join(sorted(tags)) or 'clear'] += 1
            both = c['w_left'] is not None and c['w_right'] is not None
            eff = both and not tags
            ik = c['ik_reachable']
            assert (both, bool(tags), eff, 'target' in tags, ik) == (
                c['both_jaws_contact'], c['collides'], c['effective'],
                c['initial_target_collision'], c['ik_solution_q'] is not None)
            if both:
                centers.append(abs(c['w_left'] - c['w_right']))
            total.update(n=1, both=int(both), ik=int(ik), effective=int(eff), eff_ik=int(eff and ik),
                         obs=int('obs' in tags), tbl=int('table' in tags), tgt=int('target' in tags),
                         collision=int(bool(tags)), collision_both=int(bool(tags) and both),
                         clear_miss=int(not tags and not both), effective_no_ik=int(eff and not ik))
        for n in (1,5,32):
            top = sorted(rows, key=lambda r: -r['score'])[:n]
            total['hit_at_'+str(n)] += int(any(c['effective'] and c['ik_reachable'] for c in top))
    assert sum(total[t] for t in ('collision','clear_miss','effective_no_ik','eff_ik')) == total['n']
    metrics = {k:total[k]*100/total['n'] for k in ('effective','eff_ik','obs','tbl','tgt','both')}
    metrics.update(n=total['n'], center_med=float(np.median(centers)) if centers else None,
                   s_mean=float(np.mean(times)), s_std=float(np.std(times)))
    return dict(counts=dict(total), flags_exclusive=dict(exclusive), by_body=dict(objects),
                tcp_height_median_mm=float(np.median(heights)), tcp_pairwise_mean_mm=float(np.mean(spread)),
                metrics=metrics)


out = {}
for g, keys in groups.items():
    refs = main['summary'].get(g) or main['per_layout'].get(g)
    out[g] = {}
    for arm in arms:
        r = summarize(arm,keys)
        out[g][arm] = r
        if refs:
            for name, value in refs[arm].items():
                got = r['metrics'][name]
                assert value == got or np.isclose(value,got,atol=1e-9,rtol=0), (g,arm,name,value,got)
for g, group in out.items():
    print(g, end=' ')
    for name in ('B1_genx_j15','Ours_j15'):
        r = group[name]
        print(name, [r['counts'][k] for k in ['collision','clear_miss','effective','eff_ik']],
              round(r['tcp_height_median_mm'],2),round(r['tcp_pairwise_mean_mm'],2),end=' ')
    print()
(HERE/'counts.json').write_text(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False)+'\n')

# Check the replay independently against the historical per-layout counts.
records = [json.loads(line) for line in (HERE/'replay.log').read_text().splitlines()]
offsets = (-10,0,5,10)
summary = {}
for label, arm in [('B1','B1_genx_j15'),('Ours','Ours_j15')]:
    summary[label] = {}
    for offset in offsets:
        subset = [r for r in records if r['arm']==label and r['offset_mm']==offset]
        assert len(subset)==7 and {r['layout'] for r in subset}==set(main['per_layout'])
        counts = Counter()
        for r in subset:
            counts.update(r['counts'])
            if not offset:
                assert not any(r['changed_flags'].values())
                expected = out[r['layout']][arm]['counts']
                for new, old in [('target','tgt'),('table','tbl'),('obs','obs'),('eff_ik','eff_ik')]:
                    assert r['counts'][new] == expected[old]
        summary[label][offset] = counts
(HERE/'offsets.json').write_text(json.dumps(summary,indent=2)+'\n')

for metric in ('effective', 'eff_ik'):
    differences = [out[l]['Ours_j15']['counts'][metric]-out[l]['B1_genx_j15']['counts'][metric]
                   for l in main['per_layout']]
    seed_rates = [[out[str(s)][arm]['metrics'][metric] for s in (42,43,44)]
                  for arm in ('B1_genx_j15','Ours_j15')]
    print(metric, 'seed mean and sample SD (%)', [(np.mean(x).item(),np.std(x,ddof=1).item()) for x in seed_rates])
    remaining = [(sum(differences)-d)*100/(6*96) for d in differences]
    print(metric, 'leave-one-layout-out range in pp:',min(remaining),max(remaining))

# Trace the real captures mentioned in the layout comments, not simulator file equality.
project = ROOT.parent
split_file = project/'genx_adapter/outputs/stage1_1207_reg/split_manifest.json'
splits = json.loads(split_file.read_text())['splits']
source_dirs = list((project/'data/train1201').iterdir())
sources = []
for layout in main['per_layout']:
    first_line = (ROOT/'layouts'/(layout+'.yaml')).read_text().splitlines()[0]
    for folder in source_dirs:
        if not folder.is_dir() or folder.name not in first_line:
            continue
        meta, = folder.glob('workflow/*/scene_0001/scene_meta.json')
        scene_id = str(meta.parent.relative_to(folder/'workflow'))
        matches = [name for name,ids in splits.items() if scene_id in ids]
        copy = project/'data/train1207'/meta.relative_to(project/'data/train1201')
        sources.append([layout,folder.name,scene_id,matches,copy.exists() and copy.read_bytes()==meta.read_bytes()])
(HERE/'sources.json').write_text(json.dumps(sorted(sources),indent=2)+'\n')
