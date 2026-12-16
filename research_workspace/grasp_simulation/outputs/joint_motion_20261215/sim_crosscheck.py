"""Cross-check previously saved simulation candidates. Endpoint-only, distinct from physical-cloud proxy."""
from pathlib import Path
import json,sys
import numpy as np
here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path.insert(0,str(root))
from sim_pipeline.common import ASSET_TCP
from sim_backend import NeroIK
from sim_framework.layout_loader import load_layout

rows=[json.loads(line) for line in (here.parent/'ours_smin5_20261215/cpu.jsonl').read_text().splitlines()]
hits=[]
for layout in sorted(set(r['layout'] for r in rows)):
    env=load_layout(root/'layouts'/(layout+'.yaml'),scene_seed=0)
    try:
        env.advance(1.2)
        q=env.data.qpos[env.q_indices].copy()
        ik=NeroIK(env,global_seeds=0)
        for r in rows:
            if r['layout']!=layout:
                continue
            checks=[]
            for c in sorted(r['candidates'],key=lambda c:-c['score']):
                if not c['effective']:
                    continue
                target=env.T_world_base@np.array(c['pose_base_asset'])@ASSET_TCP@np.linalg.inv(env.T_link7_tcp)
                final=ik._dls(target,q)
                assert (final is not None)==c['ik_reachable']
                if final is None:
                    continue
                travel=np.abs(np.degrees(env.validate_q(final)-q))
                checks.append(dict(index=c['sample_index'],j7=float(travel[6]),max_joint=float(max(travel)),
                                   L2=float(np.linalg.norm(travel))))
            assert len(checks)==r['eff_ik']
            hits.append(dict(layout=layout,seed=r['seed'],arm=r['arm'],checks=checks))
    finally:
        env.close()
(here/'sim.json').write_text(json.dumps(hits,indent=1)+'\n')
for arm in ('B1','full','Ours'):
    valid=[r['checks'] for r in hits if r['arm']==arm and r['checks']]
    print(arm,len(valid),'runs with feasible /21')
    for k in ('j7','max_joint','L2'):
        x=[v[0][k] for v in valid]
        print(k,'first median/p90',np.round(np.percentile(x,[50,90]),1),'first >90',sum(v>90 for v in x),
              'median of batch medians',round(np.median([np.median([c[k] for c in v]) for v in valid]),1))
