"""Optional refresh of the regression fixture, in a separate read-only process."""
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'grasp_simulation'))
from sim_backend.scenes import SimSceneManager,FAMILIES
from sim_backend.env import CAMERA

def snapshot(e):
    m = e.model
    return {name:dict(pose=e.data.joint(name+'_free').qpos.tolist(),mass=m.body(name).mass.item(),
                      geoms=[dict(size=m.geom(i).size.tolist(),friction=m.geom(i).friction.tolist(),
                                  condim=m.geom(i).condim.item()) for i in range(m.ngeom)
                             if m.geom_bodyid[i]==m.body(name).id])
            for name in e.object_names}

if __name__=='__main__':
    data = {}
    for family in FAMILIES:
        for seed in (0,37):
            e = SimSceneManager().build(family,seed)
            data[f'{family}/{seed}'] = snapshot(e)
    data['arm'] = dict(base=e.T_world_base.tolist(),plane=e.table_plane_base.tolist(),
                       table=e.model.geom('tabletop').size.tolist(),camera=e.model.cam_intrinsic[e.model.camera(CAMERA).id].tolist(),
                       link=e.T_base_link7().tolist(),optical=e.T_base_camera_optical().tolist())
    (ROOT/'outputs/revo_review_20261221/reference_compare.json').write_text(json.dumps(data,indent=2))
