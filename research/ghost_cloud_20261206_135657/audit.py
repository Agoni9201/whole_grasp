"""Offline source/depth audit of a detached elevated planner component."""
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/whole-grasp-mpl')
from pathlib import Path
import sys, json
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
from tools.audit_recent_fusion_noise import component_audit
from real_nero_grasp.gripper_fringe import load_observation, project, pose_groups, _depth_votes, source_fringe_mask
RUN = ROOT / 'logs/genx_collect_v2/train/game box_20261206_135657/workflow/2026-12-06_13-56-58_278112_p222656'
REG = next((RUN / 'pointcloud_diagnostics/fusion_registered').iterdir())
report = json.loads((REG / 'table_reference_report.json').read_text())
with np.load(REG / 'registered_scene.npz') as z:
    points = z['map_hard_environment_base']; target = z['map_target_base']
    keys = z['map_voxel_keys']; support = z['map_view_support']
plane = np.asarray(report['physical_table_plane_base'])
components, mask = component_audit(points, target, .020, plane, .030, .015)
patch = points[mask]
observations, rows = [], []
for row in report['gripper_fringe_filter']['registered_observations']:
    folder = RUN / 'pointcloud_diagnostics/views' / Path(row['capture_source_dir']).name
    observations.append(load_observation(folder, np.asarray(row['T_base_camera']), row['view']))
    rows.append((folder, row))
groups = pose_groups(observations)
supported, free, free_groups = _depth_votes(patch, observations, groups)
result = dict(run_id=RUN.name, detached_components=[r for r in components['component_details'] if r['detached_elevated_suspect']],
              supported_groups=supported.tolist(), free_groups=free.tolist(), views=[])
fig, axes = plt.subplots(2, 2, figsize=(15, 9))
for ax, (folder, row), obs in zip(axes.ravel(), rows, observations):
    uv, z, valid = project(patch, obs)
    ids = np.flatnonzero(valid); px = uv[ids]; u, v = px.T
    result['views'].append(dict(view=row['view'], points=len(ids),
        self_mask=int(obs['self_mask'][v, u].sum()), stable=int(obs['stable'][v, u].sum()),
        source_fringe=int(source_fringe_mask(patch, obs).sum()),
        pixel_bounds=[px.min(0).tolist(), px.max(0).tolist()] if len(px) else [],
        depth_difference_m=(obs['depth'][v, u] - z[ids]).tolist()))
    ax.imshow(plt.imread(folder / 'color.png'))
    ax.scatter(u, v, s=22, facecolors='none', edgecolors='red')
    ax.contour(obs['self_mask'], levels=[.5], colors='cyan', linewidths=.7)
    ax.set_title(row['view'] + ': residual component (red), self-mask (cyan)')
    ax.axis('off')
fig.tight_layout(); fig.savefig(OUT / 'source_projection.png', dpi=130)
np.savez_compressed(OUT / 'component.npz', points=patch, full_environment=points, target=target)
(OUT / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
