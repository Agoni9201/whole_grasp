"""Numerical IK/path audit only; never opens a controller or camera."""
from pathlib import Path
import json, sys
from types import SimpleNamespace
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from real_nero_grasp.cli import parse_args
from real_nero_grasp.ik_solver import _solve_ik_solutions_for_flange_pose
from real_nero_grasp.collision import _motion_joint_path_metrics, _motion_configuration_metrics
from real_nero_grasp.motion_planning import _motion_context
from real_nero_grasp.transforms import _as_pose_list
from real_nero_grasp.types import MotionSafetyScene

OUT = Path(__file__).resolve().parent
RUN = ROOT / 'logs/genx_collect_v2/train/game box_20261206_135657/workflow/2026-12-06_13-56-58_278112_p222656'
SCENE = RUN / 'scene_0001'
meta = json.loads((SCENE / 'scene_meta.json').read_text())
rows = json.loads((SCENE / 'refined_grasps.json').read_text())
row = next(r for r in rows if r['variant_id'].endswith(':g2:v3'))
sys.argv = ['offline', '--calib-json', meta['configuration']['calib_json']]
args = parse_args(); vars(args).update(meta['configuration'])
args._planning_worker = True
q0 = np.asarray(meta['q_planning_start']['value_rad'])
solutions = _solve_ik_solutions_for_flange_pose(
    None, _as_pose_list(np.asarray(row['pregrasp_pose_base_flange'])), args, 'offline_pregrasp',
    current_joints_override=q0, top_k=6, quiet=True)
points = np.load(SCENE / 'environment_points.npy')
target = np.load(SCENE / 'object_points.npy')
with np.load(OUT / 'component.npz') as z:
    patch = z['points']
from scipy.spatial import cKDTree
remove = cKDTree(patch).query(points)[0] <= .0001
result = dict(mode='Fresh CPU IK solutions; archived original joint branches unavailable', removed_detached_points=int(remove.sum()), variants=[])
for index, q1 in enumerate(solutions):
    pair = []
    for tag, env in [('original', points), ('without_detached_component', points[~remove])]:
        scene = MotionSafetyScene(full_scene_base=np.vstack([env, target]), environment_base=env, target_base=target)
        context = _motion_context(scene, 'free_open')
        metrics = _motion_joint_path_metrics(q0, q1, context, args)
        pair.append(dict(tag=tag, metrics=metrics))
    result['variants'].append(dict(index=index, joints_deg=np.rad2deg(q1).tolist(), comparisons=pair))
    print(index, [(r['tag'], r['metrics']['primitive'], r['metrics']['nearest_clearance'], r['metrics'].get('nearest_point_base')) for r in pair], flush=True)
(OUT / 'path_replay.json').write_text(json.dumps(result, indent=2)+'\n')
