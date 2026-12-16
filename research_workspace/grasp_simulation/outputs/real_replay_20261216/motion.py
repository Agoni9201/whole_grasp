"""Table and two-waypoint IK proxy only. Never ranks, repairs or flips proposals."""
from inputs import (here, project, chain, limits, ASSET_TCP, np, read, json, load, digest)
from genx_adapter.scripts.audit_compact import replay, pose, read_pose, fk, error_norms, POSITION_TOL_M, ROTATION_TOL_RAD
from concurrent.futures import ProcessPoolExecutor
import trimesh

mesh=project/'whole-grasp/third_party/GraspGenX/assets/x_grippers/nero_2f_100/coll_mesh.obj'
vertices=np.asarray(trimesh.load_mesh(mesh,process=False).vertices)
asset_tip=ASSET_TCP @ np.linalg.inv(pose([.165,0,-.025],[0,0,0]))

def measure(c,q,plane,margin,offset):
    g=read_pose(c['pose_base_asset'])
    pre=g.copy()
    pre[:3,3]-=offset*g[:3,2]
    n=plane[:3]
    clear=float((vertices@(g[:3,:3].T@n)).min()+min(pre[:3,3]@n,g[:3,3]@n)+plane[3])
    out=dict(index=c['generator_index'],clearance=clear,status='table')
    if clear<margin:
        return out
    path=[q]
    for name,goal in [('pre',pre),('grasp',g)]:
        target=goal@asset_tip
        solution=replay(chain,target,path[-1],'q_start' if name=='pre' else 'q_pre')
        if solution['status']!='pass':
            out.update(status=name+'_ik')
            return out
        x=np.asarray(solution['solution_rad'])
        pos,rot=error_norms(fk(chain,x),target)
        assert ((x>=limits[:,0]) & (x<=limits[:,1])).all()
        assert pos<=POSITION_TOL_M and rot<=ROTATION_TOL_RAD
        path.append(x)
        out[name+'_rad']=x.tolist()
    delta=np.abs(np.degrees(np.diff(path,axis=0))).sum(axis=0)
    return dict(out,status='pass',degrees=delta.tolist(),j7=float(delta[6]),max_joint=float(max(delta)))

def solve(p):
    record=read(p)
    source=record['source']
    _,_,q,plane,_,_,_,margin=load(project/source)
    assert record['q']==q.tolist() and plane.tolist()==record['plane'] and record['margin']==margin
    assert np.isclose(np.linalg.norm(plane[:3]),1.) and record['offset']==.05
    out=here/'checks'/p.name
    sha=digest(p.read_bytes())
    if out.exists() and read(out)['sha256']==sha:
        return p.name+' cached'
    checks={b['arm']:[measure(c,q,plane,margin,record['offset']) for c in b['rows']] for b in record['blocks']}
    tmp=out.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(source=source,sha256=sha,checks=checks),allow_nan=False))
    tmp.replace(out)
    return p.name+' done'

if __name__=='__main__':
    with ProcessPoolExecutor(6) as pool:
        for result in pool.map(solve,sorted((here/'runs').glob('*.json'))):
            print(result,flush=True)
