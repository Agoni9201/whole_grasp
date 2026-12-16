"""Paired cohorts for A0 and A1; never pool simulation and physical-cloud proxies."""
import hashlib,csv,json
from pathlib import Path
from collections import Counter
from statistics import median
import numpy as np

here=Path(__file__).resolve().parent
prior=here.parent/'real_replay_20261216'
def read(p):
    return json.loads(p.read_text())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,rows):
    with (here/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
def simulation():
    records=list(map(json.loads,(here/'simulation.jsonl').read_text().splitlines()))
    assert len(records)==42 and len({(r['layout'],r['seed'],r['arm']) for r in records})==42
    table=[]
    for arm in ('A0','A1'):
        cnt=Counter()
        seeds=Counter()
        for r in records:
            if r['arm']!=arm:continue
            assert len(r['candidates'])==32
            batch=Counter()
            for c in r['candidates']:
                flags={n if n in ('table','target') else 'obstacle' for n,v in c['collision_depth_mm'].items() if v>.5}
                eff=not flags and c['both_jaws_contact']
                assert eff==c['effective']
                batch.update(flags)
                batch.update(n=1,collision=int(bool(flags)),both=int(c['both_jaws_contact']),effective=int(eff),
                             eff_ik=int(eff and c['ik_reachable']))
            seeds[r['seed']]+=batch['eff_ik']
            cnt.update(batch)
            table.append(dict(layout=r['layout'],seed=r['seed'],arm=arm,
                              **{k:batch[k] for k in ['n','collision','table','target','obstacle','both','effective','eff_ik']}))
        assert cnt['n']==672
        print('sim',arm,dict(cnt),dict(seeds))
    for layout in sorted(set(r['layout'] for r in table)):
        print(layout,[sum(r['eff_ik'] for r in table if r['arm']==a and r['layout']==layout) for a in ('A0','A1')])
    save('sim_by_layout.csv',table)
def real():
    with (prior/'inventory.csv').open() as f:
        inventory={r['source']:r for r in csv.DictReader(f) if r['use'] in ('nbv_target','legacy_rebuild')}
    newsha=sha(here.parents[2]/'genx_adapter/outputs/stage1_1207_reg_a1_20261216/best.pt')
    detail=[]
    summary=[]
    for task in ('B2_1','Ours_05'):
        for group,n in [('nbv_target',21),('legacy_rebuild',26)]:
            pools={'A0':[],'A1':[]}
            changes=[]
            for p in sorted((prior/'runs').glob('*.json')):
                run=read(p)
                src=run['source']
                if inventory[src]['use']!=group:continue
                old=read(prior/'checks'/p.name)
                new=read(here/'real'/f'{p.stem}_{task}.json')
                b=next(b for b in run['blocks'] if b['arm']==task)
                assert new['prior_sha']==sha(p)==old['sha256'] and new['ck']==newsha
                assert new['source']==old['source']==src and new['arm']==task and b['hashes']==new['hashes']
                stats=[]
                for arm,cs in [('A0',old['checks'][task]),('A1',new['checks'])]:
                    assert [c['index'] for c in cs]==list(range(32))
                    assert all((c['clearance']<run['margin'])==(c['status']=='table') for c in cs)
                    passed=[c for c in cs if c['status']=='pass']
                    pools[arm].extend(cs)
                    stat=dict(n=len(cs),table_reject=sum(c['status']=='table' for c in cs),passed=len(passed),
                              j7_le100=sum(c['j7']<=100 for c in passed),all_le100=sum(c['max_joint']<=100 for c in passed))
                    detail.append(dict(task=task,group=group,arm=arm,source=src,**stat))
                    stats.append(stat)
                changes.append(stats[1]['passed']-stats[0]['passed'])
            assert len(changes)==n
            print(group,task,'A1 higher/tie/lower',sum(d>0 for d in changes),changes.count(0),sum(d<0 for d in changes))
            for arm,cs in pools.items():
                vs=[c for c in cs if c['status']=='pass']
                row=dict(task=task,group=group,arm=arm,n=len(cs),table_reject=sum(c['status']=='table' for c in cs),
                         passed=len(vs),j7_le100=sum(c['j7']<=100 for c in vs),all_le100=sum(c['max_joint']<=100 for c in vs),
                         j7_median=round(median(c['j7'] for c in vs),2),j7_p90=round(float(np.percentile([c['j7'] for c in vs],90)),2))
                summary.append(row)
                print(*row.values())
    save('real_by_scene.csv',detail)
    save('real_summary.csv',summary)
if __name__=='__main__':
    simulation()
    real()
