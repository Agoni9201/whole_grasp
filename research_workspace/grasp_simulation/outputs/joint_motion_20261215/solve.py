"""Compare bounded joint travel from measured start via pregrasp to grasp. No hardware or path execution."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json, time, sys
import numpy as np
here = Path(__file__).resolve().parent
project = here.parents[2]
sys.path.insert(0,str(project))
from genx_adapter.evaluate_m2 import geometry_context,table_clearance
from genx_adapter.scripts.audit_compact import read_pose,replay

@lru_cache(maxsize=20)
def context(scene_id, capture):
    path = project/'data/test1207'/capture/'workflow'/scene_id/'scene_meta.json'
    m = json.loads(path.read_text())
    assert m['scene_id']==scene_id and m['configuration']['tool_approach_axis']=='x'
    return geometry_context(m,project/'whole-grasp')

def solve(block):
    vertices,chain,asset_to_tip,q0,height,margin,offset=context(block['scene'],block['capture'])
    candidates = sorted(block.pop('rows'),key=lambda c:(-c['genx_score'],c['generator_index']))
    assert len(candidates)==40 and len({c['generator_index'] for c in candidates})==40
    checks=[]
    for rank,c in enumerate(candidates,1):
        g=read_pose(c['pose_base_asset'])
        clearance=table_clearance(g,vertices,height,offset)
        result=dict(rank=rank,index=c['generator_index'],score=c['genx_score'],clearance_m=float(clearance))
        checks.append(result)
        if clearance < margin:
            result['status']='table'
            continue
        pre=g.copy()
        pre[:3,3]-=offset*g[:3,2]
        first=replay(chain,pre@asset_to_tip,q0,'q_generation_start')
        if first['status']!='pass':
            result['status']='pre_ik'
            continue
        q1=np.asarray(first['solution_rad'])
        second=replay(chain,g@asset_to_tip,q1,'q_pre')
        if second['status']!='pass':
            result['status']='grasp_ik'
            continue
        q2=np.asarray(second['solution_rad'])
        steps=np.abs(np.diff(np.rad2deg([q0,q1,q2]),axis=0))
        totals=steps.sum(axis=0)
        result.update(status='pass',pre_rad=q1.tolist(),grasp_rad=q2.tolist(),travel_deg=totals.tolist(),
                      j7=float(totals[6]),wrist=float(totals[4]+totals[6]),max_step=float(steps.max()),
                      route_l2=float(np.linalg.norm(steps,axis=1).sum()),max_joint=float(totals.max()))
    return dict(**block, start_rad=q0.tolist(), margin_m=margin, pre_offset_m=offset, checks=checks)

def source():
    with (here/'poses.jsonl').open() as f:
        for _ in range(19*8):
            start=time.time()
            while True:
                position=f.tell()
                line=f.readline()
                if line.endswith('\n'):
                    yield json.loads(line)
                    break
                if time.time()-start>90:
                    raise RuntimeError('Timed out waiting for next generated arm')
                f.seek(position)
                time.sleep(.3)

if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool, (here/'joints.jsonl').open('w') as out:
        queue=[]
        def save(task):
            record=task.result()
            print(json.dumps(record,allow_nan=False),file=out,flush=True)
            print(record['capture'],record['arm'],sum(c['status']=='pass' for c in record['checks']),flush=True)
        for r in source():
            queue.append(pool.submit(solve,r))
            while queue and (queue[0].done() or len(queue)>10):
                save(queue.pop(0))
        for task in queue:
            save(task)
