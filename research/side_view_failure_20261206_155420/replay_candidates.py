"""Read-only replay of saved RGB-D into NBV candidate selection; no robot driver."""
import copy
import hashlib
import json
import socket
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OriginalSocket = socket.socket
class NoCANSocket(OriginalSocket):
    def __init__(self, family=socket.AF_INET, *values, **keywords):
        if family == getattr(socket, "AF_CAN", None):
            raise RuntimeError("Offline replay cannot open CAN")
        super().__init__(family, *values, **keywords)
socket.socket = NoCANSocket

from real_nero_grasp import active_view as av, perception as perception, pointcloud_fusion as fusion
from real_nero_grasp.cli import parse_args
from real_nero_grasp.depth_processing import depth_to_xyz_image, refine_xyz_inside_visible_mask
from real_nero_grasp.planning_process import _FrozenArm, _numerical_nbv_hooks
from real_nero_grasp.transforms import _as_pose_list, _make_T_from_pose
from real_nero_grasp.visualization import get_o3d
from real_nero_grasp.table_workspace import crop_capture

OUT = Path(__file__).parent
RUN = ROOT / "logs/genx_collect_v2/train/game box_20261206_155420/workflow/2026-12-06_15-54-20_981862_p298558"
experiment = json.loads((RUN / "experiment_result.json").read_text())
sys.argv = list(experiment["command"])
args = parse_args()
args.execute = False
args._planning_worker = True
args.save_dir = str(OUT / "replay_artifacts")
args.active_nbv_debug = True
args._active_target_label = "game box"
handeye = np.array(json.loads(Path(args.calib_json).read_text())["matrix_4x4"])
get_o3d()
views = {}
for p in sorted(RUN.glob("pointcloud_diagnostics/views/*/pose.json")):
    pose = json.loads(p.read_text());views[pose["label"]] = (p.parent, pose)
target_center = np.array([-.280275, -.319222, .053374])
reconstructed = {}
report = dict(run=str(RUN), reconstruction=[], cases=[],
    limitations=["Target masks re-inferred with the saved local YOLO weights; compare point counts to original terminal.",
                 "Saved command and current defaults; original per-candidate reason list was not retained.",
                 "Candidate acceptance is endpoint validation; full route validation is a separate check."])

def plain(value):
    if isinstance(value, np.ndarray):return value.tolist()
    if isinstance(value, np.generic):return value.item()
    if isinstance(value, dict):return {str(k):plain(v) for k,v in value.items() if not str(k).startswith("_")}
    if isinstance(value, (list,tuple)):return [plain(v) for v in value]
    return value

with threadpool_limits(limits=1):
    for label in ["initial", "center"]:
        folder, pose = views[label]
        destination = OUT / label;destination.mkdir(exist_ok=True)
        cached = destination / "clouds.npz"
        metadata = json.loads((folder / "view.json").read_text())
        T = np.array(pose["T_base_camera"])
        if cached.is_file():
            with np.load(cached) as data:
                clouds = [fusion._make_cloud_from_points_colors(data[k+"_points"],data[k+"_colors"]) for k in ["target","scene","obstacle"]]
            entry=json.loads((destination/'reconstruction.json').read_text())
        else:
            bgr = cv2.imread(str(folder / "color.png"))
            with np.load(folder / "after_gripper.npz") as data:
                valid=np.unpackbits(data["valid"],count=np.prod(data["shape"])).astype(bool).reshape(tuple(data["shape"]))
                depth=np.full(valid.shape,np.nan,np.float32);depth[valid]=data["depth_m"]
            xyz=depth_to_xyz_image(depth,SimpleNamespace(**metadata["intrinsics"]))
            current=copy.copy(args)
            if label=='center':current.yolo_conf=.05;current.target_class=None
            instances,_=perception.infer_yolo_instances(bgr,current,str(destination/'detections.png'))
            matching=[item for item in instances if perception._class_matches(item['label'],'game box')]
            def distance(item):
                mask=perception.mask_for_instance(item,xyz,current);p=xyz[mask];p=p[np.isfinite(p).all(1)]
                center=np.median(p,axis=0)@T[:3,:3].T+T[:3,3]
                return np.linalg.norm(center-target_center)
            selected=max(matching,key=lambda item:item['score']) if label=='initial' else min(matching,key=distance)
            mask=perception.mask_for_instance(selected,xyz,current)
            cv2.imwrite(str(destination/'target_mask.png'),mask.astype(np.uint8)*255)
            xyz=refine_xyz_inside_visible_mask(xyz,mask,SimpleNamespace(**metadata['intrinsics']),current,str(destination),label)
            clouds=[perception.cloud_from_mask(xyz,bgr,mask,current),perception.scene_cloud_from_xyz(xyz,bgr,current),perception.obstacle_cloud_from_non_target_mask(xyz,bgr,mask,current)]
            arrays={}
            for name,cloud in zip(['target','scene','obstacle'],clouds):
                arrays[name+'_points']=np.asarray(cloud.points);arrays[name+'_colors']=np.asarray(cloud.colors)
            np.savez_compressed(cached,**arrays)
            entry=dict(label=label,detected_instances=len(instances),selected_label=selected['label'],score=selected['score'],distance_to_logged_target_m=float(distance(selected)),raw_cloud_counts=[len(cloud.points) for cloud in clouds])
            (destination/'reconstruction.json').write_text(json.dumps(entry,indent=2)+'\n')
        print('RECONSTRUCTION',entry,flush=True)
        report['reconstruction'].append(entry)
        # Rebuild the frozen table footprint from the same initial scene, then
        # run the same per-capture cropping used before side-view selection.
        cropped=crop_capture(*clouds,T,args,label)
        reconstructed[label]=dict(clouds=cropped,T=T,pose=pose)

    initial=reconstructed['initial'];center=reconstructed['center']
    target,scene,obstacle=center['clouds'];T=center['T']
    q=np.array(center['pose']['capture_joints']);flange=T@np.linalg.inv(handeye)
    state=dict(joints=q,flange=_as_pose_list(flange),tcp=_as_pose_list(flange@_make_T_from_pose(args.tcp_offset)))
    arm=_FrozenArm(state)
    args.active_motion_noise_views={}
    for label,item in reconstructed.items():
        base=fusion.transform_cloud(item['clouds'][1],item['T'])
        args.active_motion_noise_views[label]=np.asarray(base.points).copy()
    args._active_fusion_target_shape_profile=av._active_target_shape_profile(
        np.asarray(fusion.transform_cloud(target,T).points),target_label='game box')
    hooks=_numerical_nbv_hooks(handeye)
    rank_traces=[]
    def rank(*values,**keywords):
        try:
            result=av._rank_active_lookat_roll_solutions(*values,hooks=hooks,**keywords)
            rank_traces.append(dict(label=values[7],result='ok',solutions=len(result)))
            return result
        except Exception as exc:
            rank_traces.append(dict(label=values[7],result=type(exc).__name__,detail=str(exc)))
            raise
    hooks=replace(hooks,rank_active_lookat_roll_solutions=rank)
    # Original bounded search, then an otherwise identical full-shell probe.
    for name,budget in [('original_budget',args.active_nbv_plan_candidate_num),('full_shell_budget',64)]:
        current=copy.copy(args);current.active_nbv_plan_candidate_num=budget
        offset=len(rank_traces)
        candidates=av._build_active_view_candidates(arm,current,target,scene,T,
            orbit_geometry='spherical_from_top',target_center_override=target_center if args.active_fixed_target_center else None,
            obstacle_cloud=obstacle,hooks=hooks)
        av._print_active_view_candidates(candidates,current)
        case=dict(name=name,budget=budget,reason_counts=dict(Counter(item['reason'].split(':')[0] for item in candidates)),
                  candidates=plain(candidates),rank_traces=rank_traces[offset:])
        report['cases'].append(case)
        print('CASE',name,case['reason_counts'],flush=True)
        (OUT/'candidate_replay.json').write_text(json.dumps(plain(report),indent=2)+'\n')
    arrays=dict(handeye=handeye,q=q,T_base_camera=T,flange=state['flange'])
    for label,item in reconstructed.items():
        for name,cloud in zip(['target','scene','obstacle'],item['clouds']):
            arrays[label+'_'+name+'_base']=np.asarray(fusion.transform_cloud(cloud,item['T']).points)
    np.savez_compressed(OUT/'replay_geometry.npz',**arrays)
assert 'real_nero_grasp.runtime' not in sys.modules
