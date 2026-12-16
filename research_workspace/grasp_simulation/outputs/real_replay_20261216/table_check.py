"""Signed conditioning discrepancy and independent MuJoCo surface intersections, in mm."""
from inputs import read, project, compact, ck, here, np, json
from genx_adapter.model import load_adapter
from sim_framework.layout_loader import load_layout
import mujoco as mj

_,meta=load_adapter(ck)
train=[read(p) for p in sorted((project/'data/train1207').rglob('scene_meta.json')) if read(p)['scene_id'] in meta['splits']['train']]
targets=[read(p) for p in sorted(compact.rglob('scene_meta.json')) if read(p)['training_complete'] and read(p)['plan_label']=='target']
assert len(train)==97 and len(targets)==21
for name,scenes in [('train',train),('recent',targets)]:
    diffs=[]
    for m in scenes:
        plane=m['configuration'].get('table_plane')
        if plane is None or np.allclose(plane[:3],[0,0,1]): continue
        center=np.asarray(m['T_base_genx_centered_camera'])[:3,3]
        horizontal=center[2]-m['table_height_m']
        registered=np.dot(plane[:3],center)+plane[3]
        diffs.append((horizontal-registered)*1000)
    print(name,len(diffs),'horizontal minus registered distance (mm), min median max',
          np.round(np.percentile(diffs,[0,50,100]),5),'positive',sum(d>0 for d in diffs),
          'abs >2mm',sum(abs(d)>2 for d in diffs),'abs >5mm',sum(abs(d)>5 for d in diffs))

layouts=sorted({json.loads(l)['layout'] for l in (here.parent/'ours_smin5_20261215/cpu.jsonl').read_text().splitlines()})
assert len(layouts)==7
for name in layouts:
    env=load_layout(project/'grasp_simulation/layouts'/(name+'.yaml'),scene_seed=0)
    try:
        env.advance(1.2)
        geom=env.model.geom('tabletop')
        assert geom.contype[0] or geom.conaffinity[0]
        body=env.data.geom('tabletop')
        T=env.T_world_base
        plane=env.table_plane_base
        err=[]
        for x in [-.25,0.,.25]:
            for y in [-.25,0.,.25]:
                origin=body.xpos + np.array([x,y,.4])
                dist=mj.mju_rayGeom(body.xpos,body.xmat,geom.size,origin,np.array([0.,0.,-1.]),int(geom.type[0]))
                assert dist>0
                hit=env.T_base_world @ np.r_[origin-[0.,0.,dist],1.]
                err.append(1000*abs(plane@hit))
        print(name,'plane',plane,'max_abs_mm',max(err),'max_coeff_gap_to_recent',
              max(np.max(np.abs(plane-m['configuration']['table_plane'])) for m in targets))
        assert max(err)<1e-6
    finally:
        env.close()
