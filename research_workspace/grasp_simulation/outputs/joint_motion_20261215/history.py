"""Extract original E0 pose-review plans; check how well the IK proxy recovers them."""
from pathlib import Path
import json, re, sys
import numpy as np
here=Path(__file__).resolve().parent
project=here.parents[2]
sys.path.insert(0,str(project))
from genx_adapter.evaluate_m2 import geometry_context
from genx_adapter.scripts.audit_compact import read_pose,replay

rows=[]
for p in sorted((project/'data/test1207').rglob('scene_meta.json')):
    m=json.loads(p.read_text())
    assert m['genx_adapter']['model']=='E0'
    log=(p.parents[3]/'terminal.log').read_text(errors='replace').splitlines()
    pattern=r'pose-review\] candidate=(\d+).*?dJ7_from_obs=([+-]?[.\d]+)deg max_wrist_from_obs=([.\d]+)deg'
    (lineno,match),=[(i,re.search(pattern,l)) for i,l in enumerate(log,1) if re.search(pattern,l)]
    g=int(match[1])
    assert g==m['grasp_pose_reviews'][0]['generator_index']
    refined=json.loads((p.parent/'refined_grasps.json').read_text())
    candidates=[r for r in refined if r['candidate_id']==m['scene_id']+f':g{g}' and
                r['method']=='native_pipeline' and r['validation_status']=='pass']
    row=dict(capture=p.parents[3].name,scene=m['scene_id'],line=lineno, index=g,
             signed_j7=float(match[2]),max_wrist=float(match[3]),native_variants=len(candidates),
             proxy_j7=None,status='ambiguous')
    if len(candidates)==1:
        vertices,chain,asset_to_tip,q0,height,margin,offset=geometry_context(m,project/'whole-grasp')
        pose=read_pose(candidates[0]['pose_base_asset'])
        pre=pose.copy()
        pre[:3,3]-=offset*pose[:3,2]
        q1=replay(chain,pre@asset_to_tip,q0,'start')['solution_rad']
        q2=None if q1 is None else replay(chain,pose@asset_to_tip,np.array(q1),'pre')['solution_rad']
        if q2 is not None:
            row.update(proxy_j7=float(np.degrees(q2[6]-q0[6])),status='pass')
        else:
            row.update(status='no_pre' if q1 is None else 'no_grasp')
    rows.append(row)
    print(row['capture'],row['signed_j7'],row['max_wrist'],row['status'],row['proxy_j7'])
assert len(rows)==19
(here/'history.json').write_text(json.dumps(rows,indent=2)+'\n')
for k in ['signed_j7','max_wrist']:
    x=np.abs([r[k] for r in rows])
    print(k,'median p90 max',np.percentile(x,[50,90,100]),'over90',sum(x>90))
ok=[r for r in rows if r['status']=='pass']
print('proxy matched',len(ok),'median absolute error of |delta J7|',np.median([abs(abs(r['signed_j7'])-abs(r['proxy_j7'])) for r in ok]))
