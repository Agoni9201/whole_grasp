"""Compare historical table checks and conventions; no parameter fitting."""
from inputs import *
from motion import vertices
from genx_adapter.model import load_adapter
from genx_adapter.data import scene_geometry
from genx_adapter.obs_features import compute_z_obs
from collections import Counter

def review_frames(paths,group):
    rows=[]
    for p in paths:
        m=read(p)
        T=read_pose(m['T_base_genx_centered_camera'])
        plane=m['configuration'].get('table_plane')
        if plane is None:
            plane=[0.,0.,1.,-m['table_height_m']]
        n=np.asarray(plane[:3])
        h=-plane[3]
        camera_n=np.array([0.,0.,1.])
        h0=m['table_height_m']
        obj=np.load(p.parent/'object_points.npy')
        env=np.load(p.parent/'environment_points.npy')
        q=np.asarray(m['q_generation_start']['value_rad'])
        def features(normal,height):
            g=scene_geometry(env,T,normal,height,m['required_table_clearance_m'],q,limits)
            z=compute_z_obs(obj,env,T[:3,3],normal,height)
            return g.numpy(),z
        g1,z1=features(n,h)
        g0,z0=features(camera_n,h0)
        rows.append(('T_camera_model_frame' in m['genx_model'],np.linalg.norm(n-camera_n)>1e-6,
                     abs(g1[21]-g0[21])*1000, np.max(np.abs(g1[:17]-g0[:17])),np.max(np.abs(z1-z0))))
    print(group,len(rows),'registered',sum(r[0] for r in rows),'tilted',sum(r[1] for r in rows))
    a=np.array([r[2:] for r in rows if r[1]])
    if len(a):
        print('tilted only: center height abs diff mm, z_env max abs diff, z_obs max abs diff')
        print('median, max',np.round(np.percentile(a,[50,100],axis=0),5),'changed >1e-6',np.sum(a>1e-6,axis=0))

_,meta=load_adapter(ck)
train=[p for p in (project/'data/train1207').rglob('scene_meta.json') if read(p)['scene_id'] in meta['splits']['train']]
assert len(train)==len(meta['splits']['train'])
review_frames(train,'train1207')
nbv=[p for p in compact.rglob('scene_meta.json') if read(p)['training_complete']]
review_frames([p for p in nbv if read(p)['plan_label']=='target'],'nbv_target')
for group,paths in [('nbv',nbv),('legacy',list(legacy.rglob('request.json')))]:
    delta=[]
    match=[]
    for p in paths:
        m=read(p)
        if group=='nbv':
            n=np.asarray(m['configuration']['table_plane'])
            offset=m['pregrasp_offset_m']
            margin=m['required_table_clearance_m']
            candidates=[(read_pose(c['pose_base_asset']),c['table_clearance_m'],c['table']=='pass')
                        for c in read(p.parent/'raw_grasps.json') if c['table'] in ('pass','fail')]
        else:
            n=np.array([0.,0.,1.,-m['table_z']])
            offset=m['pregrasp_offset']
            margin=m['table_margin']
            candidates=[(read_pose(m['T_base_camera'])@read_pose(c['pose_camera']),c['minimum_table_clearance_m'],c['table_safe'])
                        for c in read(p.parent/'candidates.json')['candidates']]
        for g,logged,ok in candidates:
            cmin=(vertices@(g[:3,:3].T@n[:3])).min()+n[:3]@g[:3,3]+n[3]+min(0.,-offset*(g[:3,2]@n[:3]))
            delta.append(abs(logged-cmin))
            match.append((cmin>=margin)==ok)
    print(group,len(delta),'clearances, abs difference (mm) median/max',np.round(np.percentile(delta,[50,100])*1000,7),'same decision',sum(match))
