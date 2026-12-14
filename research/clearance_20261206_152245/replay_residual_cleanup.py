"""Offline cleanup audit of retained occupancy, with estimated source membership.

Raw per-view PLY rows lived in a deleted temporary directory. Per-view depth
agreement attributes each saved planner point to possible contributing views;
any retained possible source keeps the point. This is not an exact re-fusion.
"""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import time

import numpy as np
from scipy.spatial import cKDTree

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
from real_nero_grasp.collision import _motion_configuration_metrics
from real_nero_grasp.gripper_fringe import load_observation, project, _depth_votes, pose_groups
from real_nero_grasp.multiview_residual import residual_keep_masks
from real_nero_grasp.motion_planning import _motion_context
from real_nero_grasp.multiview_archive import _write_binary_ply
from real_nero_grasp.types import MotionSafetyScene

RUN = ROOT / 'logs/genx_collect_v2/train/game box_20261206_152245/workflow/2026-12-06_15-22-45_883515_p257269'
REG = next((RUN / 'pointcloud_diagnostics/fusion_registered').iterdir())
meta = json.loads((RUN / 'scene_0001/scene_meta.json').read_text())
experiment = json.loads((RUN / 'experiment_result.json').read_text())
registration = json.loads((REG / 'table_reference_report.json').read_text())
points = np.load(RUN / 'scene_0001/environment_points.npy')
planning_target = np.load(RUN / 'scene_0001/object_points.npy')
protected_target = planning_target
observations = []
for row in registration['gripper_fringe_filter']['registered_observations']:
    folder = RUN / 'pointcloud_diagnostics/views' / Path(row['capture_source_dir']).name
    observations.append(load_observation(folder, np.array(row['T_base_camera']), row['view']))

memberships = []
for obs in observations:
    uv, depth, visible = project(points, obs)
    ids = np.flatnonzero(visible)
    u, v = uv[ids].T
    measured = obs['depth'][v, u]
    agrees = (np.isfinite(measured) & (measured > .05) & ~obs['self_mask'][v, u]
              & (np.abs(measured - depth[ids]) <= .010))
    memberships.append(ids[agrees])

started = time.monotonic()
masks, audit = residual_keep_masks([points[ids] for ids in memberships], observations,
                                   protected_target, registration['physical_table_plane_base'])
assigned = np.zeros(len(points), bool)
retained = np.zeros(len(points), bool)
for ids, keep in zip(memberships, masks):
    assigned[ids] = True
    retained[ids[keep]] = True
removed = assigned & ~retained
cleaned = points[~removed]
args = SimpleNamespace(**meta['configuration'])
q = np.deg2rad(experiment['path_clearance']['runtime_measured_joints_deg_at_minimum'])
comparison = []
for label, env in [('original', points), ('cleaned', cleaned)]:
    scene = MotionSafetyScene(full_scene_base=np.vstack([env, planning_target]), environment_base=env,
                              target_base=planning_target)
    metrics = _motion_configuration_metrics(q, _motion_context(scene, 'free_open'), args, runtime=True)
    comparison.append(dict(label=label, metrics=metrics))
old_point = comparison[0]['metrics']['nearest_point_base']
_, nearest = cKDTree(points).query(old_point, k=12)
protected = cKDTree(protected_target).query(points)[0] <= .015
assert not (removed & protected).any()
assert removed[nearest[0]], 'The offending anchor must be removed by independent free-space evidence'
assert comparison[1]['metrics']['margin'] >= 0.

summary = dict(mode=__doc__, run_id=RUN.name, input_points=len(points), removed_points=int(removed.sum()),
               remaining_points=len(cleaned), estimated_source_counts=[len(ids) for ids in memberships],
               unassigned_points_retained=int((~assigned).sum()),
               protected_target_points_removed=int((removed & protected).sum()),
               nearest_obstacle_patch_removed=removed[nearest].tolist(),
               elapsed_seconds=time.monotonic()-started, cleanup_audit=audit, comparisons=comparison)
np.save(OUT / 'cleaned_environment_base.npy', cleaned)
np.save(OUT / 'multiview_residual_removed_base.npy', points[removed])
_write_binary_ply(OUT / 'cleaned_environment_base.ply', cleaned, np.empty((0, 3)),
                  comment='Offline evidence replay, source memberships estimated from archived depth')
_write_binary_ply(OUT / 'multiview_residual_removed_base.ply', points[removed],
                  np.tile([1., .15, .1], (removed.sum(), 1)), comment='Two-view-contradicted obstacle returns')
(OUT / 'residual_cleanup_replay.json').write_text(json.dumps(summary, indent=2)+'\n')
print(json.dumps({key: value for key,value in summary.items() if key != 'cleanup_audit'}, indent=2), flush=True)
