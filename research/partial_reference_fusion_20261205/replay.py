"""Saved RGB-D reconstruction, no robot/camera connections, CPU YOLO only."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json
import subprocess
from pathlib import Path
import sys
from types import SimpleNamespace, ModuleType
from unittest import mock
import cv2
import numpy as np
ROOT=Path('/home/yx/yx/panda_ws/src/whole-grasp')
sys.path.insert(0,str(ROOT))
from real_nero_grasp.cli import parse_args
from real_nero_grasp import pointcloud_fusion as fusion, perception
from real_nero_grasp.depth_processing import depth_to_xyz_image
from ultralytics import YOLO

source=ROOT/'logs/genx_collect_v2/train/stick_20261205_150722/workflow/2026-12-05_15-07-22_736046_p318393'
output=ROOT/'research/partial_reference_fusion_20261205'
output.mkdir(parents=True,exist_ok=True)
sys.argv=['replay','--config',str(ROOT/'config/pipeline_orbbec.yaml'),
          '--calib-json','/tmp/not_used.json','--target-class','stick',
          '--trajectory-executor','move_j']
args=parse_args()
args._active_fusion_target_shape_profile={'round_confidence':.27}
args.active_fusion_rigid_icp=False
model=YOLO(str(ROOT/'models/food18_visible_dual_v2_nov25_best.pt'))
class CPUModel:
    def predict(self,*a,**kw): return model.predict(*a,device='cpu',**kw)

targets=[]
scenes=[]
names=['center','side1','side2']
view_info=[]
for folder in sorted((source/'pointcloud_diagnostics/views').iterdir()):
    metadata=json.loads((folder/'view.json').read_text())
    if metadata['label']=='initial': continue
    label=names[len(targets)]
    pose=np.array(metadata['T_base_camera'])
    bgr=cv2.imread(str(folder/'color.png'))
    depth=np.load(folder/'depth_m.npy')
    with np.load(folder/'after_gripper.npz') as z:
        valid=np.unpackbits(z['valid'],count=depth.size).astype(bool).reshape(depth.shape)
        filtered=np.full(depth.shape,np.nan,dtype=np.float32)
        filtered[valid]=z['depth_m']
    intr=SimpleNamespace(**metadata['intrinsics'])
    xyz=depth_to_xyz_image(filtered,intr)
    dest=output/label
    dest.mkdir(exist_ok=True)
    with mock.patch('ultralytics.YOLO',lambda *_:CPUModel()):
        result=perception.capture_active_projected_target_cloud(
            args,{'label':'stick'},pose,np.array([-.493,.022,.115]),'active_'+label,
            capture_rgbd_xyz_frame_hook=lambda a:(bgr,xyz,intr,str(dest)))
    target=fusion.transform_cloud(result[1],pose)
    scene=fusion.transform_cloud(result[2],pose)
    targets.append(target);scenes.append(scene)
    view_info.append(dict(name=label,points=len(target.points),source_view=str(folder)))
    fusion.save_cloud(str(dest/'target_base.ply'),target)
    print('REPLAY',label,len(target.points),flush=True)

captured=[]
baseline=ModuleType('real_nero_grasp._fusion_before_partial_reference')
baseline.__package__='real_nero_grasp'
baseline_ref='de0a511095225bd699a66553e3cc8d01dfa86979'
baseline_source=subprocess.check_output(['git','show',baseline_ref+':real_nero_grasp/pointcloud_fusion.py'],cwd=ROOT,text=True)
exec(compile(baseline_source,'baseline_pointcloud_fusion.py','exec'),baseline.__dict__)
baseline_capture=[]
for i in range(1,3):
    baseline_capture.append(baseline._active_side_capture_overlap_ok(
        targets[0],targets[i],args,names[i]+'_baseline',reference_scene_base_cloud=scenes[0],side_scene_base_cloud=scenes[i]))
    captured.append(fusion._active_side_capture_overlap_ok(
        targets[0],targets[i],args,names[i],reference_scene_base_cloud=scenes[0],side_scene_base_cloud=scenes[i]))
corrected,_,registered=fusion.register_active_fusion_views(
    names,targets,scenes,np.eye(4),str(output),args)
diagnostic=fusion.diagnose_active_fusion(names,corrected,np.eye(4),str(output),args)
kept=[reg and diag and (i==0 or captured[i-1]) for i,(reg,diag) in enumerate(zip(registered,diagnostic))]
combined,fusion_stats=fusion.fuse_target_clouds(
    [cloud for cloud,keep in zip(corrected,kept) if keep],return_stats=True)
fusion.save_cloud(str(output/'fused_target_base.ply'),combined)
report=dict(mode='saved_rgbd_reconstruction',caveat='CPU resegmentation of archived RGB-D; original selected masks/raw per-target archives no longer available, so not an exact replay',
    source=str(source),baseline_ref=baseline_ref,views=view_info,baseline_capture_keep=baseline_capture,capture_keep=captured,registration_keep=registered,
    diagnostic_keep=diagnostic,kept_views=[n for n,k in zip(names,kept) if k],
    fusion_stats=fusion_stats,fused_voxels=len(combined.points),fused_height_m=float(np.ptp(np.asarray(combined.points)[:,2])))
(output/'replay.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2),flush=True)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(11,5))
for i,(cloud,name) in enumerate(zip(corrected,names)):
    p=np.asarray(cloud.points)
    if i==0 or baseline_capture[i-1]: axes[0].scatter(p[:,0],p[:,2],s=2,label=name)
    if kept[i]: axes[1].scatter(p[:,0],p[:,2],s=2,label=name)
for ax,title in zip(axes,['Original gate: only the top cap retained','Updated gate: complementary sides retained']):
    ax.set_title(title);ax.set_xlabel('X (m)');ax.set_ylabel('Z (m)');ax.legend();ax.grid(alpha=.2)
    ax.set_xlim(-.52,-.47);ax.set_ylim(-.015,.17)
fig.tight_layout();fig.savefig(output/'target_views.png',dpi=160)
