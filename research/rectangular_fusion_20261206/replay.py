"""Compare original and current gates on CPU-reconstructed saved RGB-D clouds."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType
os.environ.setdefault('MPLCONFIGDIR','/tmp/whole-grasp-mpl')
import numpy as np
ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[1];sys.path.insert(0,str(PROJECT))
from real_nero_grasp.cli import parse_args
from real_nero_grasp import pointcloud_fusion as fusion
from real_nero_grasp.visualization import get_o3d
sys.argv=['offline','--config',str(PROJECT/'config/pipeline_orbbec.yaml'),'--calib-json','/tmp/unused.json']
args=parse_args();o3d=get_o3d()
def cloud(points):return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
targets=[];scenes=[]
for label in ('center','side'):
    with np.load(ROOT/label/'clouds.npz') as z:
        targets.append(cloud(z['target']));scenes.append(cloud(z['scene']))
baseline_ref='de0a511095225bd699a66553e3cc8d01dfa86979'
baseline=ModuleType('real_nero_grasp._baseline_rectangular_fusion');baseline.__package__='real_nero_grasp'
source=subprocess.check_output(['git','show',baseline_ref+':real_nero_grasp/pointcloud_fusion.py'],cwd=PROJECT,text=True)
exec(compile(source,'baseline_fusion.py','exec'),baseline.__dict__)
old=baseline._active_side_capture_overlap_ok(targets[0],targets[1],args,'old_side',
    reference_scene_base_cloud=scenes[0],side_scene_base_cloud=scenes[1])
accepted=fusion._active_side_capture_overlap_ok(targets[0],targets[1],args,'new_side',
    reference_scene_base_cloud=scenes[0],side_scene_base_cloud=scenes[1])
corrected,_,registered=fusion.register_active_fusion_views(['center','side'],targets,scenes,np.eye(4),str(ROOT),args)
diagnostic=fusion.diagnose_active_fusion(['center','side'],corrected,np.eye(4),str(ROOT),args)
registration=json.loads((ROOT/'active_fusion_registration.json').read_text())['views'][0]
assert not old and accepted and registered==diagnostic==[True,True]
assert not registration['translation']['applied'] and not registration['icp']['applied']
fused,stats=fusion.fuse_target_clouds(corrected,return_stats=True)
fusion.save_cloud(str(ROOT/'fused_target_base.ply'),fused)
report=dict(mode='CPU reconstruction of saved RGB-D, not an exact original selected-mask replay',
    source_run='2026-12-06_11-41-26_224132_p98937',source_points=[len(p.points) for p in targets],
    baseline_ref=baseline_ref,baseline_capture_keep=old,current_capture_keep=accepted,
    registration_keep=registered,diagnostic_keep=diagnostic,
    surface_evidence=registration['complementary_surface'],
    target_transform=registration['target_transform'],background_transform=registration['background_transform'],
    fusion_stats=stats)
(ROOT/'replay.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(12,5))
for ax,title,views in zip(axes,['Original gate: reference only','Current gate: adjacent measured faces'],[[corrected[0]],corrected]):
    for p,label,color in zip(views,['reference face','partial side face'],['#2670ad','#d65e23']):
        points=np.asarray(p.points);ax.scatter(points[:,0],points[:,2],s=2,label=label,color=color)
    ax.set_title(title);ax.set_xlabel('Base X (m)');ax.set_ylabel('Base Z (m)');ax.grid(alpha=.2);ax.legend()
    ax.set_xlim(-.63,-.40);ax.set_ylim(.02,.12)
fig.tight_layout();fig.savefig(ROOT/'comparison.png',dpi=160)
