from prefix import *
from sim_pipeline.revo_opposition import PowerSweep, opposition_score
from sim_pipeline.common import dump
from sim_backend import SimNeroGraspArm
from collections import Counter
e=SimSceneManager().build()
s=PowerSweep(SimNeroGraspArm(e))
e.close()
rows=[]
for row in read(A/'split.json'):
    f=A/row['scene']
    m=read(f/'scene_meta.json')
    d=read(A/row['demo'])
    assert d['preset']=='power' and d['success'] is True and d['hold'] and d['released'] and d['contact']
    pts=np.load(f/'object_points.npy')
    assert hashlib.sha256(pts.tobytes()).hexdigest()==m['object_points']['sha256']==d['object_sha256']
    for key in ['T_base_genx','measured_T_base_genx']:
        scan=s.evaluate(d[key],pts)
        rows.append(dict(fold=row['split'],key=key,scene=m['parent_scene_id'],scan=scan,score=opposition_score(scan)))
        if not scan['bilateral']:print(row['split'],key,m['parent_scene_id'],scan)
print(Counter((r['fold'],r['key'],r['scan']['bilateral']) for r in rows))
dump(D/'positive.json',rows)
