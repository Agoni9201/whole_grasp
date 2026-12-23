from sim_backend import SimSceneManager
from sim_pipeline.fusion_nbv import fuse,SimNeroGraspArm
from sim_pipeline.common import dump
from pathlib import Path
import numpy as np
d=Path(__file__).parent
e=SimSceneManager().build('single_side_occluded',5,target_object='cup')
e.advance(1.)
move=SimNeroGraspArm.move_joints
def log(self,joints,**kwargs):
    try:
        return move(self,joints,**kwargs)
    finally:
        names=[tuple(e.model.body(int(e.model.geom_bodyid[i])).name for i in c.geom) for c in e.data.contact]
        print('CONTACT',set(names),'TRACK',self._read_joint_angles()-joints,flush=True)
        if np.max(abs(self._read_joint_angles()-joints))>.01:
            dump(d/'bad_view.json',dict(q=joints,actual=self._read_joint_angles(),contacts=names))
SimNeroGraspArm.move_joints=log
try:
    f=fuse(e)
finally:
    e.close()
