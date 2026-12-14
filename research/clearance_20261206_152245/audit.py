"""Offline measured-pose clearance and source-image audit; no hardware."""
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/whole-grasp-mpl')
import json, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1];sys.path.insert(0,str(ROOT))
from real_nero_grasp.collision import _motion_configuration_metrics, _motion_joint_path_metrics
from real_nero_grasp.motion_planning import _motion_context
from real_nero_grasp.types import MotionSafetyScene
from real_nero_grasp.gripper_fringe import load_observation,project

RUN=ROOT/'logs/genx_collect_v2/train/game box_20261206_152245/workflow/2026-12-06_15-22-45_883515_p257269'
meta=json.loads((RUN/'scene_0001/scene_meta.json').read_text())
exp=json.loads((RUN/'experiment_result.json').read_text())
args=SimpleNamespace(**meta['configuration'])
env=np.load(RUN/'scene_0001/environment_points.npy');target=np.load(RUN/'scene_0001/object_points.npy')
scene=MotionSafetyScene(full_scene_base=np.vstack([env,target]),environment_base=env,target_base=target)
context=_motion_context(scene,'free_open')
q=np.deg2rad(exp['path_clearance']['runtime_measured_joints_deg_at_minimum'])
metrics=_motion_configuration_metrics(q,context,args,runtime=True)
point=np.array(metrics['nearest_point_base']);dist,ids=cKDTree(env).query(point,k=12)
patch=env[ids]
report=dict(mode='Exact logged minimum-runtime joint pose, frozen saved planner cloud; not the unarchived failed live-preflight pose',
            runtime_metrics=metrics,nearest_environment_patch_base=patch.tolist(),
            target_distance_m=float(cKDTree(target).query(point)[0]),views=[])
reg=next((RUN/'pointcloud_diagnostics/fusion_registered').iterdir())
table=json.loads((reg/'table_reference_report.json').read_text())
fig,axes=plt.subplots(2,2,figsize=(15,9))
for ax,row in zip(axes.ravel(),table['gripper_fringe_filter']['registered_observations']):
    folder=RUN/'pointcloud_diagnostics/views'/Path(row['capture_source_dir']).name
    obs=load_observation(folder,np.array(row['T_base_camera']),row['view'])
    uv,z,valid=project(patch,obs);ids=np.flatnonzero(valid);u,v=uv[ids].T
    report['views'].append(dict(view=row['view'],visible=int(valid.sum()),pixels=uv[valid].tolist(),
        observed_minus_projected_depth_m=(obs['depth'][v,u]-z[ids]).tolist(),
        stable=obs['stable'][v,u].tolist(),self_mask=obs['self_mask'][v,u].tolist()))
    ax.imshow(plt.imread(folder/'color.png'));ax.scatter(u,v,s=25,facecolors='none',edgecolors='red')
    ax.set_title(row['view']+': nearest planner obstacle (red)');ax.axis('off')
fig.tight_layout();fig.savefig(OUT/'nearest_obstacle_projection.png',dpi=140)
(OUT/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2),flush=True)
