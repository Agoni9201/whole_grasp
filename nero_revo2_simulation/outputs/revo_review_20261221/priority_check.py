"""Exploratory fixed-budget replay, using only the training demonstrations to score contact."""
import json,numpy as np
from hashlib import sha256
from pathlib import Path
from sim_pipeline.genx_bridge import topdown_tcp
from sim_pipeline.common import dump
from sim_pipeline.fusion_nbv import fuse
from sim_backend import SimSceneManager
from sim_pipeline.planner import Planner
from sim_framework.executor import UnifiedExecutor, _Motion
from genx_adapter.scripts.audit_compact import centered_points
d=Path(__file__).parent
def feat(asset,center,plane):
    pose=np.asarray(asset)
    return np.r_[(center-pose[:3,3])@pose[:3,:3],.05*plane[:3]@pose[:3,:3]]
examples=[]
for s in json.loads((d/'split.json').read_text()):
    if s['split']!='train':continue
    p=d/s['scene']
    m=json.loads((p/'scene_meta.json').read_text())
    demo=json.loads((d/s['demo']).read_text())
    pl=np.array(m['table_plane_base'])
    examples.append(feat(demo['measured_T_base_genx'],topdown_tcp(np.load(p/'object_points.npy'),pl,0)[:3,3],pl))
mean=np.mean(examples,axis=0)
dest=d/'geometry_rank'
dest.mkdir(exist_ok=True)
for path in sorted((d/'comparison').glob('*.json')):
    r=json.loads(path.read_text());m=r['model']
    env=SimSceneManager().build(r['scene_family'],r['scene_seed'],q_init=r['q_init'],target_object=r['target_object'])
    env.advance(1.)
    f=fuse(env,r['strategy'],noise_seed=m['seed'])
    assert sha256(centered_points(f.target_points_base.astype(np.float32),np.array(m["T_base_genx_centered_camera"])).tobytes()).hexdigest()==m["model_centered_points_sha256"]
    planner=Planner(env,f); ex=UnifiedExecutor(env)
    q=planner.arm.get_joint_angles()
    np.testing.assert_allclose(q,r['q_planning_start'],rtol=0,atol=1e-8)
    def distance(row):return float(np.linalg.norm(feat(row['pose_base_asset'],planner.support_center,env.table_plane_base)-mean))
    out=dict(scene_id=r['scene_id'],mean=mean,selected=None)
    for row in sorted(r['raw_grasps'],key=distance):
        if not row['retained_by_sampler_topk'] or row['full_path']!='pass':continue
        approach=[_Motion(st,[np.array(row['ik_stages'][st]['q'])]) for st in ['pregrasp','grasp']]
        try:ex._audit_approach(approach,q,'target',table_touch=True)
        except (RuntimeError,ValueError):continue
        cur=planner.audit({k:row[k] for k in ('pose_base_asset','generator_index','genx_score')})
        if cur['full_path']!='pass':raise ValueError('replay path changed')
        for st in ('pregrasp','grasp'):
            np.testing.assert_allclose(cur['ik_stages'][st]['q'],row['ik_stages'][st]['q'],rtol=0,atol=1e-8)
        planner.execute(cur)
        out.update(selected=cur)
        break
    env.close()
    dump(dest/path.name,out)
    print("CHECK",path.stem,(out['selected'] or {}).get('physical_grasp_success'),flush=True)
