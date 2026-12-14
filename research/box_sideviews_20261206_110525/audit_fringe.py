"""Trace the largest detached elevated planner component to measured RGB-D."""
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('MPLCONFIGDIR','/tmp/whole-grasp-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[1]
sys.path.insert(0,str(PROJECT))
from real_nero_grasp.gripper_fringe import load_observation,project,_depth_votes,pose_groups
run=PROJECT/'logs/genx_collect_v2/train/box_20261206_110525/workflow/2026-12-06_11-05-25_487699_p54460'
folder=next((run/'pointcloud_diagnostics/fusion_registered').iterdir())
report=json.loads((folder/'table_reference_report.json').read_text())
with np.load(folder/'registered_scene.npz') as z:
    points=z['map_hard_environment_base'];target=z['map_target_base'];support=z['map_view_support']
edges=cKDTree(points).query_pairs(.020,output_type='ndarray')
graph=coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(len(points),len(points))).tocsr()
count,labels=connected_components(graph,directed=False)
components=[np.flatnonzero(labels==i) for i in range(count)]
components=[ids for ids in components if points[ids,2].min()>.03 and len(ids)>=5]
ids=max(components,key=len);patch=points[ids]
observations=[];views=[]
for row in report['gripper_fringe_filter']['registered_observations']:
    p=run/'pointcloud_diagnostics/views'/Path(row['capture_source_dir']).name
    obs=load_observation(p,np.array(row['T_base_camera']),row['view'])
    observations.append(obs);views.append((p,row))
supported,free,free_by_group=_depth_votes(patch,observations,pose_groups(observations))
result=dict(run_id=run.name,points=len(patch),bounds_base_m=[patch.min(0).tolist(),patch.max(0).tolist()],
    extent_m=np.ptp(patch,0).tolist(),single_view_points=int((support[ids]==1).sum()),
    multi_view_points=int((support[ids]>=2).sum()),min_target_distance_m=float(cKDTree(target).query(patch)[0].min()),
    final_component_two_free_fraction=float((free>=2).mean()),views=[])
fig,axes=plt.subplots(2,2,figsize=(15,10))
for ax,(p,row),obs in zip(axes.ravel(),views,observations):
    uv,depth,valid=project(patch,obs);px=uv[valid];idx=np.flatnonzero(valid)
    measured=obs['depth'][px[:,1],px[:,0]];stable=obs['stable'][px[:,1],px[:,0]]
    free_mask=stable & (obs['low'][px[:,1],px[:,0]]-depth[idx]>=.030)
    masked=obs['self_mask'][px[:,1],px[:,0]]
    result['views'].append(dict(view=row['view'],projected_points=int(valid.sum()),
        inside_self_mask=int(masked.sum()),stable_pixels=int(stable.sum()),free_pixels=int(free_mask.sum()),
        pixel_bounds=[px.min(0).tolist(),px.max(0).tolist()]))
    ax.imshow(plt.imread(p/'color.png'))
    ax.scatter(px[:,0],px[:,1],s=12,facecolors='none',edgecolors='#ff2929',linewidths=.8)
    # The white outline is the actual self-mask boundary used by the filter.
    ax.contour(obs['self_mask'],levels=[.5],colors=['cyan'],linewidths=.7)
    ax.set_title(f"{row['view']} | suspect component projection (red); self mask (cyan)")
    ax.set_xlim(0,1280);ax.set_ylim(720,0);ax.axis('off')
fig.tight_layout();fig.savefig(ROOT/'fringe_component_projection.png',dpi=140);plt.close(fig)
np.savez_compressed(ROOT/'fringe_component.npz',points=patch,environment_base=points,target_base=target)
(ROOT/'fringe_audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
