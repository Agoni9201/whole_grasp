import numpy as np, sys,itertools
from sim_backend import *
from sim_pipeline.physical_check import *
from sim_framework.executor import _Motion
from collections import Counter
def sample(f):
 e=SimSceneManager().build(f,0)
 e.advance(1.)
 with SimWristCamera(e) as cam:
    fr=cam.read();mask=fr.seg_body_ids==e.model.body("target").id
    p=cam.deproject_points_base(fr.depth_m,cv2.erode(mask.astype("uint8"),np.ones((3,3),"uint8")).astype(bool))
 return e,p
def scan(f):
 e,p=sample(f)
 ex=UnifiedExecutor(e)
 q=ex.arm.get_joint_angles()
 errors=Counter()
 for i,pose in enumerate(heuristic(p,e.table_plane_base)):
    link,tcp=map_pose(e,pose)
    try:
        a=ex._approach_route(tcp,q)
        ex._audit_approach(a,q,'target',table_touch=False)
        ex._audit_hand(a[-1].waypoints[-1],np.linspace(e.open_q,ex.arm.closure_target(),12),'target',stage='close')
    except (RuntimeError,UnreachablePose) as err:
        errors[str(err)[:44]]+=1
        if i<3:print(i,str(err)[:100],flush=True)
        continue
    print(f,i,'possible')
 print(f,errors.most_common(6))
if __name__=='__main__':
 for f in sys.argv[1:]:scan(f)
