"""Offline full-scene forward/reverse collision validation of extra NBV endpoints."""
import json
import socket
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OriginalSocket = socket.socket
class NoCANSocket(OriginalSocket):
    def __init__(self, family=socket.AF_INET, *values, **keywords):
        if family == getattr(socket, "AF_CAN", None):raise RuntimeError("Offline only")
        super().__init__(family, *values, **keywords)
socket.socket = NoCANSocket

from real_nero_grasp.cli import parse_args
from real_nero_grasp.planning_process import _FrozenArm
from real_nero_grasp.nbv_geometry import _active_motion_scene_points
from real_nero_grasp.active_motion import plan_active_direct_route
from real_nero_grasp.collision import validate_motion_joint_path
from real_nero_grasp.motion_planning import _motion_context
from real_nero_grasp.transforms import _as_pose_list,_make_T_from_pose

OUT=Path(__file__).parent
replay=json.loads((OUT/'candidate_replay.json').read_text())
experiment=json.loads((Path(replay['run'])/'experiment_result.json').read_text())
sys.argv=list(experiment['command']);args=parse_args();args.execute=False;args._planning_worker=True
args.save_dir=str(OUT/'route_artifacts')
args.table_workspace_state=json.loads((OUT/'replay_artifacts/table_workspace/workspace.json').read_text())
args.table_workspace_registered=False
with np.load(OUT/'replay_geometry.npz') as d:data={key:d[key] for key in d.files}
q=data['q'];flange_T=_make_T_from_pose(data['flange'])
arm=_FrozenArm(dict(joints=q,flange=data['flange'],tcp=_as_pose_list(flange_T@_make_T_from_pose(args.tcp_offset))))
args.active_motion_noise_views={name:data[name+'_scene_base'] for name in ['initial','center']}
target=np.vstack([data['initial_target_base'],data['center_target_base']])
scene=np.vstack([data['initial_scene_base'],data['center_scene_base']])
rows=[]
with threadpool_limits(limits=1):
    scene=_active_motion_scene_points(target,scene,args)
    for candidate in replay['cases'][1]['candidates']:
        if candidate['reason']!='ok':continue
        item=dict(name=candidate['name'],joint_max_delta_deg=candidate['joint_max_delta_deg'],
                  joint_l2_delta_deg=candidate['joint_l2_delta_deg'])
        rows.append(item)
        try:
            plan=plan_active_direct_route(arm,candidate['flange'],q,scene,target,args,'audit_'+candidate['name'],
                args.active_side_max_joint_delta_deg,args.active_side_max_joint_l2_deg,
                goal_joints=candidate['planned_joint_target'],scene_capture_joints=q)
            reverse=validate_motion_joint_path(plan.before_close[-1].joints,q,
                _motion_context(plan.safety_scene,'free_open'),args,'audit_'+candidate['name']+'_reverse')
            item.update(status='round_trip_valid',forward_stages=len(plan.before_close),reverse_metrics=reverse)
        except Exception as exc:
            item.update(status='rejected',detail=str(exc),error_type=type(exc).__name__)
        print('ROUTE',json.dumps(item,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item(),ensure_ascii=False),flush=True)
        (OUT/'route_validation.json').write_text(json.dumps(dict(
            note='Offline reconstructed scene and current numerical checks; no motion command sent.',
            scene_points=len(scene),target_points=len(target),routes=rows),indent=2,
            default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item())+'\n')
assert 'real_nero_grasp.runtime' not in sys.modules
