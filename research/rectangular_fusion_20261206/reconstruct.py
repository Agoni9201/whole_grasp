import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import sys,json
from types import SimpleNamespace
from unittest import mock
import cv2,numpy as np
ROOT=Path('/home/yx/yx/panda_ws/src/whole-grasp');sys.path.insert(0,str(ROOT))
from real_nero_grasp.cli import parse_args
from real_nero_grasp import perception,pointcloud_fusion as f
from real_nero_grasp.depth_processing import depth_to_xyz_image
from ultralytics import YOLO
run=ROOT/'logs/genx_collect_v2/train/box_20261206_114125/workflow/2026-12-06_11-41-26_224132_p98937'
out=ROOT/'research/rectangular_fusion_20261206';out.mkdir(parents=True,exist_ok=True)
sys.argv=['offline','--config',str(ROOT/'config/pipeline_orbbec.yaml'),'--calib-json','/tmp/unused.json','--target-class','box']
args=parse_args();model=YOLO(str(ROOT/'models/food18_visible_dual_v2_nov25_best.pt'))
class CPUModel:
 def predict(self,*a,**kw):return model.predict(*a,device='cpu',**kw)
for label,stamp in [('center','2026-12-06_11-42-22_213332'),('side','2026-12-06_11-43-17_482859')]:
 folder=run/'pointcloud_diagnostics/views'/stamp
 view=json.loads((folder/'view.json').read_text());T=np.array(view['T_base_camera'])
 bgr=cv2.imread(str(folder/'color.png'));intr=SimpleNamespace(**view['intrinsics'])
 depth=np.load(folder/'depth_m.npy');filtered=np.full(depth.shape,np.nan,np.float32)
 with np.load(folder/'after_gripper.npz') as z:
  valid=np.unpackbits(z['valid'],count=depth.size).astype(bool).reshape(depth.shape)
  filtered[valid]=z['depth_m']
 xyz=depth_to_xyz_image(filtered,intr);dest=out/label;dest.mkdir(exist_ok=True)
 with mock.patch('ultralytics.YOLO',lambda *_:CPUModel()):
  result=perception.capture_active_projected_target_cloud(args,dict(label='box'),T,
   np.array([-.507,.072,.091]),'active_'+label,
   capture_rgbd_xyz_frame_hook=lambda a:(bgr,xyz,intr,str(dest)))
 target=f.transform_cloud(result[1],T);scene=f.transform_cloud(result[2],T)
 np.savez_compressed(dest/'clouds.npz',target=np.asarray(target.points),scene=np.asarray(scene.points),pose=T)
 f.save_cloud(str(dest/'target_base.ply'),target)
 print('SAVED',label,len(target.points),flush=True)
