"""Check saved IK solutions against the capture URDF, limits, original candidate and offset."""
import json
from pathlib import Path
import numpy as np
from solve import context
from genx_adapter.scripts.audit_compact import fk, error_norms, POSITION_TOL_M, ROTATION_TOL_RAD
from genx_adapter.evaluate_m2 import table_clearance

here=Path(__file__).resolve().parent
def records(filename):
    with (here/filename).open() as f:
        for line in f:
            yield json.loads(line)
n=passed=0
errors=[]
for pose,joint in zip(records('poses.jsonl'),records('joints.jsonl'),strict=True):
    assert all(pose[k]==joint[k] for k in ('scene','seed','arm','hashes','checkpoint'))
    verts,chain,A,q,h,margin,d=context(joint['scene'],joint['capture'])
    lim=np.array([link[-2:] for link in chain])
    np.testing.assert_array_equal(q,joint['start_rad'])
    source={c['generator_index']:c for c in pose['rows']}
    assert len(source)==40 and sum(c['sampler_pass']==0 for c in source.values())==20
    previous=1.
    for c in joint['checks']:
        n+=1
        src=source[c['index']]
        assert previous>=c['score']==src['genx_score']
        previous=c['score']
        g=np.asarray(src['pose_base_asset'])
        assert (table_clearance(g,verts,h,d) < margin)==(c['status']=='table')
        if c['status']!='pass':
            continue
        passed+=1
        pre=g.copy()
        pre[:3,3]-=d*g[:3,2]
        for key,goal in [('pre_rad',pre),('grasp_rad',g)]:
            x=np.array(c[key])
            assert ((x>=lim[:,0]) & (x<=lim[:,1])).all()
            p,r=error_norms(fk(chain,x),goal@A)
            assert p<=POSITION_TOL_M and r<=ROTATION_TOL_RAD
            errors.append([p,r])
        t=np.abs(np.diff(np.array([q,c['pre_rad'],c['grasp_rad']]),axis=0))
        np.testing.assert_allclose(np.degrees(t.sum(0)),c['travel_deg'],atol=1e-8,rtol=0)
assert n==19*8*40
print(n,'candidate checks,',passed,'two-waypoint solutions; max FK error (m, rad)',np.max(errors,axis=0))
