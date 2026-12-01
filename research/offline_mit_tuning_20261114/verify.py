"""Independent mathematical and full-corpus checks for offline prototypes."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('offline_mit_analysis',OUT/'analyze.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


def main():
    checks=[]
    from real_nero_grasp.trajectory_time_param import time_parameterize_segment
    from control_backends.force_ctrl.gravity_comp import NeroGravityCompensator
    import mujoco
    rng=np.random.default_rng(20261114)
    for order,coeff in [(5,[6,-15,10,0,0,0]),(7,[-20,70,-84,35,0,0,0,0])]:
        p=np.poly1d(coeff);u=np.linspace(0,1,211)
        for derivative,values in enumerate(audit.poly(order,u)):
            np.testing.assert_allclose(values,np.polyder(p,derivative)(u),rtol=1e-10,atol=1e-10)
        s,v,a,j=audit.poly(order,np.array([0.,1.]))
        np.testing.assert_allclose(s,[0,1],atol=1e-12)
        np.testing.assert_allclose(v,0,atol=1e-12);np.testing.assert_allclose(a,0,atol=1e-12)
        if order==7:np.testing.assert_allclose(j,0,atol=1e-12)
    checks.append('Independent polynomial derivative and C3 endpoint checks')
    for _ in range(100):
        q0,q1=rng.uniform(-1,1,(2,7))
        baseline=time_parameterize_segment(q0,q1,np.deg2rad(8),np.deg2rad(8))
        old=audit.time_scale(q0,q1,5)
        np.testing.assert_allclose(old[0],baseline.duration_s,rtol=1e-8)
        for order in (5,7):
            duration,v,a,j=audit.time_scale(q0,q1,order)
            _,dv,da,_=audit.poly(order,np.linspace(0,1,50001))
            assert np.max(abs(dv[:,None]*(q1-q0)/duration))<=np.deg2rad(8)+1e-8
            assert np.max(abs(da[:,None]*(q1-q0)/duration**2))<=np.deg2rad(8)+1e-8
    checks.append('100 paths: reference quintic equivalence and dense velocity/acceleration limits')
    waypoints=np.array([[0]*7,[.1,0,0,0,0,0,0],[.1,.2,0,0,0,0,0]])
    q=np.vstack([np.linspace(waypoints[0],waypoints[1],101),np.linspace(waypoints[1],waypoints[2],101)])
    compressed=audit.corners(q)
    np.testing.assert_allclose(compressed,waypoints,atol=1e-12)
    checks.append('Corner preservation: a two-edge path is not replaced with a direct shortcut')
    grav=NeroGravityCompensator()
    for _ in range(20):
        q=np.array([0,.1,0,1.,0,-.2,.4])+rng.uniform(-.05,.05,7)
        g,addition=audit.dynamic_addition(grav,q,np.zeros(7),np.zeros(7))
        np.testing.assert_allclose(addition,0,atol=1e-12)
        acceleration=rng.uniform(-.1,.1,7)
        _,addition=audit.dynamic_addition(grav,q,np.zeros(7),acceleration)
        matrix=np.zeros((grav._model.nv,grav._model.nv))
        mujoco.mj_fullM(grav._model,grav._data,matrix)
        np.testing.assert_allclose(addition,matrix[:7,:7]@acceleration,rtol=1e-8,atol=1e-10)
    checks.append('20 model poses: zero static addition and independent mass-matrix acceleration identity')
    result=json.loads((OUT/'results.json').read_text());manifest=json.loads((OUT/'manifest.json').read_text())
    assert len(manifest)==result['coverage']['files']
    assert all(r['status']=='processed' for r in manifest)
    assert all(r.get('rows_by_type',{}).get('_invalid_json',0)==0 for r in manifest)
    assert sum(r.get('usable_cycles',0) for r in manifest)==result['coverage']['usable_cycles']
    assert len(result['observed_gain_sets'])==1
    checks.append('Full manifest: every selected source processed; no invalid JSON; gain-set coverage accounted')
    for t in result['trajectory_tests']:
        assert t['max_polyline_error_rad']<1e-5
        for p in t['profiles']:
            assert all(e['velocity_peak_deg_s']<=8.00001 and e['acceleration_peak_deg_s2']<=8.00001 for e in p['edges'])
        assert t['profiles'][1]['duration_s']>=t['profiles'][0]['duration_s']-1e-8
    checks.append('All 25 historical trajectory files: recorded geometry and rate bounds preserved')
    evaluated=sum(s['evaluated_cycles'] for s in result['saved_reference_dynamics'])
    excluded=sum(sum(s['excluded_cycles'].values()) for s in result['saved_reference_dynamics'])
    assert evaluated+excluded==result['coverage']['usable_cycles']
    assert all(s['static_addition_max_abs_nm'] is None or s['static_addition_max_abs_nm']<1e-10 for s in result['saved_reference_dynamics'])
    checks.append('All saved cycles accounted in inverse dynamics; no static gravity double-counting')
    before=json.loads((OUT/'runtime_hashes_before.json').read_text())
    after=json.loads((OUT/'runtime_hashes_after.json').read_text())
    actual={p:audit.sha(ROOT/p) for p in before}
    assert before==after==actual
    selection=json.loads((OUT/'candidate_parameters_OFFLINE_ONLY.json').read_text())
    assert selection['deployment_allowed'] is False
    assert selection['validated_optimum_available'] is False
    checks.append('Active source/config hashes unchanged; offline candidate cannot be labelled deployable or optimal')
    audit.dump(OUT/'verification.json',{'checks_passed':len(checks),'checks':checks,
        'historical_files':len(manifest),'historical_cycles':result['coverage']['usable_cycles'],
        'dynamic_cycles_evaluated':evaluated,'dynamic_cycles_excluded_with_reason':excluded,
        'physical_changed_gain_validation_performed':False})
    print(json.dumps({'checks_passed':len(checks),'files':len(manifest),'cycles':result['coverage']['usable_cycles'],
                      'dynamics_evaluated':evaluated,'dynamics_excluded':excluded},ensure_ascii=False))


if __name__=='__main__':main()
