from pathlib import Path
import csv,json,hashlib,statistics
from collections import Counter,defaultdict
here=Path(__file__).resolve().parent
old=here.parents[2]/'grasp_simulation/outputs/a1_20261216'
prior=old.parent/'real_replay_20261216'
def read(path):
    return json.loads(path.read_text())
def save(path,rows):
    with (here/path).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

deltas=[]
for row in csv.DictReader((here/'captures.csv').open()):
    if int(row['byte_delta'])==0: continue
    folder=here.parents[2]/'data'/('test1207' if row['split']=='test' else 'train1207')/row['capture']/'workflow'/row['scene']
    delta=int(row['byte_delta'])
    for path in folder.glob('*.json'):
        text=path.read_bytes()
        assert hashlib.sha256(text).hexdigest()==row[path.name]
        data=json.loads(text)
        if path.name=='refined_grasps.json':
            (v,)=[a for a in data if a['executed']]
            assert v['physical_grasp_success'] is True
            reason=v.pop('physical_observation')
            v['physical_grasp_success']=None
        delta+=len((json.dumps(data,separators=(',',':'),ensure_ascii=False)+'\n').encode())-len(text)
    assert delta==0
    deltas.append(dict(split=row['split'],capture=row['capture'],reason=reason,delta=row['byte_delta'],hypothetical_delta=delta))
save('size_check.csv',deltas)
print('Size deviations consistent with physical annotation and JSON indentation',len(deltas))
scenes=[]; outcomes=defaultdict(dict)
arms=['B1','A0','A1','P1','D10']
for path in sorted((here/'P1').glob('*.json')):
    p1=read(path)
    d10=read(here/'D10'/path.name)
    ref=read(old/'real'/f'{path.stem}_Ours_05.json')
    b=read(prior/'checks'/path.name)
    assert b['source']==p1['source']==d10['source']==ref['source']
    assert p1['hashes']==d10['hashes']==ref['hashes']
    assert p1['prior_sha']==d10['prior_sha']==ref['prior_sha']==b['sha256']
    label=p1['label']
    for arm,checks in zip(arms,[b['checks']['B1'],b['checks']['Ours_05'],ref['checks'],p1['checks'],d10['checks']],strict=True):
        assert len(checks)==32 and len(set(r['index'] for r in checks))==32
        counts=Counter(r['status'] for r in checks)
        ok=[r for r in checks if r['status']=='pass']
        scenes.append(dict(id=path.stem,label=label,arm=arm,n=32,passed=len(ok),j7_le100=sum(r['j7']<=100 for r in ok),
                 max_le100=sum(r['max_joint']<=100 for r in ok),table=counts['table'],pre_ik=counts['pre_ik'],grasp_ik=counts['grasp_ik']))
        outcomes[arm][path.stem]=checks
assert len(scenes)==22*5
save('by_scene.csv',scenes)
labels=sorted({r['label'] for r in scenes})
totals=[]
for label in labels+['all']:
    for arm in arms:
        group=[r for r in scenes if r['arm']==arm and (r['label']==label or label=='all')]
        counts={k:sum(r[k] for r in group) for k in ('n','passed','j7_le100','max_le100','table','pre_ik','grasp_ik')}
        assert counts['n']==sum(counts[k] for k in ('passed','table','pre_ik','grasp_ik'))
        totals.append(dict(label=label,arm=arm,scenes=len(group),**counts))
    print(label,*(f"{r['arm']} {r['passed']}/{r['j7_le100']}" for r in totals[-5:]))
save('results.csv',totals)
for arm in arms:
    print(arm,'macro',round(statistics.mean(r['passed']/r['n'] for r in totals if r['label']!='all' and r['arm']==arm)*100,2))
for left,right in [('P1','A1'),('D10','P1'),('P1','B1')]:
    for key in ('passed','j7_le100'):
        def series(tag):
            return [r[key] for r in scenes if r['arm']==tag]
        diff=[x-y for x,y in zip(series(left),series(right),strict=True)]
        print(left,right,key,'delta',sum(diff),'win/tie/loss',sum(x>0 for x in diff),diff.count(0),sum(x<0 for x in diff))
