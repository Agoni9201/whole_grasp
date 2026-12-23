"""Measured-prefix view selection; mesh and solid truth are accessed by evaluation only."""
from dataclasses import dataclass
from types import SimpleNamespace
from time import perf_counter

import cv2
import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from . import common
from .genx_bridge import topdown_tcp
from real_nero_grasp import perception_evidence as evidence
from real_nero_grasp.active_view_scoring import (
    _active_spherical_azimuths, _active_spherical_camera_position, _parse_active_orbit_tilts,
    _target_visibility_score,
)
from real_nero_grasp.active_view import _look_at_camera_pose_flange_roll_candidates, _spread_equivalent_roll_candidates
from real_nero_grasp.nbv_geometry import _build_scene_aware_nbv_records
from sim_backend import UnreachablePose
from sim_backend import SimNeroGraspArm, SimWristCamera

STRATEGIES = ("single_view", "heuristic_nbv", "evidence_nbv")


@dataclass
class Fusion:
    target_points_base: np.ndarray
    environment_points_base: np.ndarray
    views: list
    T_base_camera: np.ndarray
    metrics: list


def voxel(pts, size):
    return np.asarray(pts[evidence.representatives(pts,size)], dtype=np.float32)


class TargetNotVisible(ValueError):
    pass


def observe(env, camera, label, visualizer):
    f = camera.read()
    mask = f.seg_body_ids == env.model.body("target").id
    if visualizer is not None:
        visualizer.wrist(label, f.rgb, mask)
    objects = [env.model.body(n).id for n in (*env.object_names, "table") if n!="target"]
    environment = np.isin(f.seg_body_ids,objects)
    if visualizer is not None and label != "initial":
        pixels = environment & (f.depth_m>0) & np.isfinite(f.depth_m)
        visualizer.exposure(camera.deproject_points_base(f.depth_m,pixels),f.rgb[pixels])
    # Segmentation and depth resolve silhouettes differently under multisampling.
    # Remove their one-pixel boundary before deprojection, separately per instance.
    kernel = np.ones((3,3),np.uint8)
    def interior(binary):
        return cv2.erode(binary.astype(np.uint8), kernel).astype(bool)
    pts = voxel(camera.deproject_points_base(f.depth_m,interior(mask)),.0025)
    if len(pts)<8:
        raise TargetNotVisible("Target has insufficient wrist-depth support")
    safe_environment = np.logical_or.reduce([interior(f.seg_body_ids == bid) for bid in objects])
    obs = camera.deproject_points_base(f.depth_m,safe_environment)
    obs = voxel(obs[np.linalg.norm(obs-pts.mean(0),axis=1)<.5],.004)
    intr = dict(vars(f.intr), width=camera.width, height=camera.height)
    # Use full-resolution non-table instance depth samples for the hardware point-count gate.
    dense_obstacles = camera.deproject_points_base(f.depth_m, environment & (f.seg_body_ids != env.model.body("table").id))
    return pts,obs,dense_obstacles,evidence.DepthEvidence(str(f.sequence),f.T_base_camera,f.depth_m,mask,intr)


def probes(pts, plane):
    """Two symmetric jaw-axis hypotheses; their centers and widths use the center exposure."""
    result = []
    for yaw in (0.,np.pi/2):
        tcp = topdown_tcp(pts,plane,yaw)
        local = (pts-tcp[:3,3])@tcp[:3,:3]
        low,high = np.quantile(local[:,2],[.02,.98])
        contacts, cn, sweep, sn = [],[],[],[]
        for sign,edge in ((-1,low),(1,high)):
            for x in np.arange(-.020,.018,.004):
                for y in (-.008,-.004,0,.004,.008):
                    for bias in (-.005,0,.005):
                        contacts.append([x,y,edge+bias]); cn.append(sign*tcp[:3,2])
            for x in np.linspace(-.095,.006,18):
                for y in (-.008,0,.008):
                    for z in np.linspace(edge,sign*.055,8):
                        sweep.append([x,y,z]); sn.append((sign*tcp[:3,2]-tcp[:3,0])/np.sqrt(2))
        result.append((evidence.transform(contacts,tcp),np.array(cn),evidence.transform(sweep,tcp),np.array(sn)))
    return result


def sightline_solution(guard, center, position, roll_samples, roll_budget):
    env, arm = guard.env, guard.arm
    current = arm.get_joint_angles()
    camera_flange = np.linalg.inv(env.T_base_camera_optical()) @ env.T_base_link7()
    rolls = _look_at_camera_pose_flange_roll_candidates(
        position, center, camera_flange, arm.get_flange_pose(), roll_samples=roll_samples)
    # Minimum wrist change first, followed by alternatives spread around the optical axis.
    choices = _spread_equivalent_roll_candidates(rolls,roll_budget)
    reason = "ik_unreachable"
    for roll in choices:
        try:
            q = guard.ik.solve(roll["flange_pose"],current,frame="link7",first_feasible=True)
        except UnreachablePose:
            continue
        path = np.linspace(current,q,int(np.ceil(np.max(np.abs(q-current))/.018))+1)
        failure = next((f for node in path if (f:=guard._configuration(node))),None)
        if failure:
            reason = failure
            continue
        return dict(q=q.tolist(),roll_rad=roll["roll_rad"],T_command=roll["T_base_camera"].tolist(),
                    roundtrip_clear=True,rejection=None)
    return dict(roundtrip_clear=False,rejection=reason)


def view_guard(env, pts, obstacles):
    from .planner import Planner
    return Planner(env,SimpleNamespace(target_points_base=pts, environment_points_base=obstacles),
                   hold_pose="lift_only", table_margin=.002, observation_motion=True)


def score_views(env, arm, pts, obstacles, history, hypotheses, strategy):
    q = arm.get_joint_angles()
    start_pose = history[0].T_base_camera
    center = np.median(pts,axis=0).astype(float)
    radius = max(.30,float(np.linalg.norm(start_pose[:3,3]-center)))
    obstacle_cloud = voxel(obstacles,.008)
    obstacle_tree = cKDTree(obstacle_cloud)
    direction = start_pose[:3,3]-center
    direction /= np.linalg.norm(direction)
    guard = view_guard(env,pts,obstacles)
    config = SimpleNamespace(active_nbv_azimuth_step_deg=22.5)
    directions = _build_scene_aware_nbv_records(pts,None,guard.obstacles,center,config)
    records = []
    for azimuth in _active_spherical_azimuths(config.active_nbv_azimuth_step_deg):
        prior = next(r for r in directions if r["angle_rad"]==azimuth)
        for tilt in _parse_active_orbit_tilts(config):
            position = _active_spherical_camera_position(center,radius,azimuth,tilt)
            record = dict(azimuth_deg=float(np.rad2deg(azimuth)),tilt_deg=tilt,radius_m=radius,
                          target_center_base=center.tolist(),camera_position_base=position.tolist(),
                          azimuth_clearance=prior["detail"]["clearance"],utility=0.)
            record.update(sightline_solution(guard,center,position,16,8))
            records.append(record)
            if not record["roundtrip_clear"]:
                continue
            goal = np.asarray(record["q"])
            T = np.asarray(record["T_command"])
            ct=sw=conf=0.
            for points, normals, corridor, sweep_normals in hypotheses:
                state,_,_ = evidence.classify_prediction(points,pts,history,.004)
                space = evidence.classify_space(corridor,history,.004)
                def gain(x,n,mask):
                    if not np.any(mask):
                        return 0.
                    return mask.mean()*evidence.visible_validation_gain(T,x[mask],n[mask],np.ones(mask.sum()),
                                                                      obstacle_cloud)
                ct += gain(points,normals,state==evidence.UNKNOWN)
                sw += gain(corridor,sweep_normals,space==evidence.SPACE_UNKNOWN)
                conf += gain(points,normals,np.isin(state,[evidence.CONFLICT,evidence.INCONSISTENT]))
            ct, sw, conf = np.array([ct,sw,conf])/len(hypotheses)
            # Geometry-only baseline prefers a new viewing direction with visible proxy surface.
            rays = pts-center
            rays /= np.maximum(np.linalg.norm(rays,axis=1,keepdims=True),1e-8)
            new_dir = T[:3,3]-center
            angular = np.arccos(np.clip(new_dir@direction/np.linalg.norm(new_dir),-1,1))
            geom = _target_visibility_score(pts,rays,T[:3,3])*angular
            cost = .8+2*np.max(np.abs(goal-q))/.65  # acquisition/settle plus outbound and potential return
            # Sparse single-pixel z-buffers can see through gaps between obstacle voxels.
            # Test rays to the measured patch against their finite spatial support.
            witnesses = pts[::max(1,len(pts)//100)]
            ts = np.linspace(0., .986, 128)
            rays = T[:3,3] + ts[:,None,None]*(witnesses-T[:3,3])
            visibility = np.mean(obstacle_tree.query(rays)[0].min(axis=0) > .007)
            utility = visibility*(min(np.sin(angular), np.sin(np.deg2rad(25)))*(ct+sw+conf) if strategy=="evidence_nbv" else geom)/cost
            record.update(utility=float(utility),cost_s=cost,predicted_visibility=float(visibility),
                          contact_unknown_gain=ct,sweep_unknown_gain=sw,conflict_gain=conf,geometry_gain=geom)
    return sorted(records,key=lambda r:(not r["roundtrip_clear"],-r["utility"]))


def occupied_truth(env,points):
    world = points@env.T_world_base[:3,:3].T+env.T_world_base[:3,3]
    inside = np.zeros(len(points),bool)
    for name in (*env.object_names,"table"):
        b = env.model.body(name)
        for gid in range(b.geomadr.item(),b.geomadr.item()+b.geomnum.item()):
            g,pose = env.model.geom(gid),env.data.geom(gid)
            if not (g.contype.item() or g.conaffinity.item()):
                continue
            local = (world-pose.xpos)@pose.xmat.reshape(3,3)
            if g.type.item()==mj.mjtGeom.mjGEOM_BOX:
                inside |= np.all(np.abs(local)<=g.size,axis=1)
            elif g.type.item()==mj.mjtGeom.mjGEOM_CYLINDER:
                inside |= (np.linalg.norm(local[:,:2],axis=1)<=g.size[0]) & (np.abs(local[:,2])<=g.size[1])
            elif g.type.item()==mj.mjtGeom.mjGEOM_ELLIPSOID:
                inside |= np.sum((local/g.size)**2,axis=1) <= 1
            elif g.type.item()==mj.mjtGeom.mjGEOM_CAPSULE:
                dz = np.maximum(np.abs(local[:,2])-g.size[1],0)
                inside |= np.sum(local[:,:2]**2,axis=1)+dz**2 <= g.size[0]**2
            elif g.type.item()==mj.mjtGeom.mjGEOM_MESH:
                mesh = env.model.mesh(g.dataid.item())
                vs = env.model.mesh_vert[mesh.vertadr.item():mesh.vertadr.item()+mesh.vertnum.item()]
                planes = ConvexHull(vs).equations
                inside |= np.all(local@planes[:,:3].T+planes[:,3]<=0,axis=1)
            else:
                raise ValueError("Unsupported evaluator solid")
    return inside


def b1(env,pts,history,hypotheses):
    truth = env.get_body_surface_points_base("target",8192)
    measured_tree, reference_tree = cKDTree(pts), cKDTree(truth)
    a,b = measured_tree.query(truth)[0], reference_tree.query(pts)[0]
    contacts = np.vstack([h[0] for h in hypotheses])
    sweep = np.vstack([h[2] for h in hypotheses])
    supported = evidence.classify_prediction(contacts,pts,history,.004)[0]==evidence.SUPPORTED
    free = evidence.classify_space(sweep,history,.004)==evidence.SPACE_FREE
    correct = reference_tree.query(contacts)[0]<=.004
    blocked = occupied_truth(env,sweep)
    return dict(surface_coverage=float(np.mean(a<=.004)),chamfer_m=float((a.mean()+b.mean())/2),
                measured_to_surface_m=float(b.mean()),reference_to_measured_m=float(a.mean()),
                contact_support_precision=float(correct[supported].mean()) if supported.any() else None,
                contact_supported_n=int(supported.sum()),corridor_false_free=float(blocked[free].mean()) if free.any() else None,
                corridor_free_n=int(free.sum()),corridor_false_free_n=int((free&blocked).sum()))



def multiview_gate(pts, obstacles, history, hypotheses, strategy, mode):
    """Invoke the de0a511 proximity gate with the segmented non-target cloud in base_link."""
    from types import SimpleNamespace
    from real_nero_grasp.active_view import ActiveViewHooks, _should_use_active_multiview
    from real_nero_grasp.nbv_geometry import _prepare_active_obstacle_cloud
    from real_nero_grasp.pointcloud_fusion import _make_cloud_from_points_colors

    args = SimpleNamespace(active_multiview_gate=True, active_multiview_obstacle_distance=.055,
                           active_multiview_min_obstacle_points=80, active_obstacle_cap=20000,
                           active_obstacle_xy_radius=.40, active_obstacle_min_height_margin=-.005)
    report = dict(mode=mode, distance_m=args.active_multiview_obstacle_distance,
                  min_points=args.active_multiview_min_obstacle_points)
    contacts = np.vstack([h[0] for h in hypotheses])
    sweep = np.vstack([h[2] for h in hypotheses])
    report["contact_unknown_fraction"] = float(np.mean(
        evidence.classify_prediction(contacts,pts,history,.004)[0] == evidence.UNKNOWN))
    report["corridor_unknown_fraction"] = float(np.mean(
        evidence.classify_space(sweep,history,.004) == evidence.SPACE_UNKNOWN))

    def prepare(*values, **kwargs):
        filtered, weights, info = _prepare_active_obstacle_cloud(*values, **kwargs)
        distances = cKDTree(values[1]).query(filtered)[0]
        report.update(near_count=int(np.sum(distances <= args.active_multiview_obstacle_distance)),
                      nearest_m=float(distances.min()) if distances.size else None, filtered_count=len(filtered))
        return filtered, weights, info

    cloud = _make_cloud_from_points_colors(pts)
    obstacles = _make_cloud_from_points_colors(obstacles)
    prox = _should_use_active_multiview(cloud, obstacles, np.eye(4), args, obstacle_cloud=obstacles,
                                        hooks=ActiveViewHooks(prepare_active_obstacle_cloud=prepare))
    if strategy == "single_view":
        need, reason = False, "single_view_requested"
    elif mode == "feedback":
        need, reason = True, "feedback_mandatory_first_side"
    else:
        need, reason = prox, "nearby_obstacle" if prox else "insufficient_nearby_obstacle_points"
    report.update(triggered=bool(need), reason=reason, proximity_triggered=bool(prox))
    print(f"[sim][gate] {reason}, near={report['near_count']}/{report['min_points']}, "
          f"contact_unknown={report['contact_unknown_fraction']:.2f}, corridor_unknown={report['corridor_unknown_fraction']:.2f}", flush=True)
    return report

def fuse(env,strategy="evidence_nbv",*,camera_mode="clean", noise_seed=0, gate_mode="proximity", visualizer=None):
    if gate_mode not in ("proximity","feedback"):
        raise ValueError("Unknown multiview gate mode")
    if strategy not in STRATEGIES:
        raise ValueError("Unknown view strategy")
    arm = SimNeroGraspArm(env)
    records, history, metrics = [],[],[]
    with SimWristCamera(env,mode=camera_mode,noise_seed=noise_seed,width=1280,height=720) as camera:
        start = perf_counter()
        print("[active][initial] global wrist localization",flush=True)
        initial,initial_env,_,scan = observe(env,camera,"initial",visualizer)
        center = np.median(initial,axis=0).astype(float)
        records.append(dict(view="initial",fusion_used=False,q=arm.get_joint_angles().tolist(),
                            T_base_camera=scan.T_base_camera.tolist(),target_center_base=center.tolist(),
                            target_n=len(initial),sim_time=env.data.time))
        guard = view_guard(env,initial,initial_env)
        target = sightline_solution(guard,center,center+[0.,0.,.35],72,72)
        if not target["roundtrip_clear"]:
            raise RuntimeError(f"Centered wrist observation unavailable: {target['rejection']}")
        print("[active][center] moving to overhead wrist observation",flush=True)
        arm.move_joints(target["q"])
        env.advance(1.)
        pts,obs,obstacles,frame = observe(env,camera,"center",visualizer)
        history.append(frame)
        hypotheses = probes(pts,env.table_plane_base)
        metrics.append(b1(env,pts,history,hypotheses))
        records.append(dict(view="center",fusion_used=True,requested=target,q=arm.get_joint_angles().tolist(),T_base_camera=frame.T_base_camera.tolist(),
                            target_n=len(pts),wall_s=perf_counter()-start,sim_time=env.data.time))
        gate = multiview_gate(pts,obstacles,history,hypotheses,strategy,gate_mode)
        records[1]["gate"] = gate
        if visualizer is not None:
            visualizer.gate(gate)
        if gate["triggered"]:
            start = perf_counter()
            options = score_views(env,arm,pts,obs,history,hypotheses,strategy)
            if not options[0]["roundtrip_clear"] or options[0]["utility"]<=0:
                records.append(dict(view="side_rejected",ranking=options,sim_time=env.data.time))
                return Fusion(pts,obs,records,scan.T_base_camera,metrics)
            print(f"[active][spherical] azimuth={options[0]['azimuth_deg']:.1f} tilt={options[0]['tilt_deg']:.1f}",flush=True)
            arm.move_joints(options[0]["q"])
            env.advance(1.)
            try:
                additional,environment,_,frame = observe(env,camera,"side",visualizer)
            except TargetNotVisible:
                arm.move_joints(records[1]["q"])
                records.append(dict(view="target_not_visible",ranking=options,wall_s=perf_counter()-start,
                                    sim_time=env.data.time))
                return Fusion(pts,obs,records,scan.T_base_camera,metrics)
            history.append(frame)
            pts = voxel(np.vstack((pts,additional)),.0025)
            obs = voxel(np.vstack((obs,environment)),.004)
            records.append(dict(view="side",geometry="spherical_nbv",fusion_used=True,q=arm.get_joint_angles().tolist(),T_base_camera=frame.T_base_camera.tolist(),
                                ranking=options,target_n=len(additional),wall_s=perf_counter()-start,sim_time=env.data.time))
            metrics.append(b1(env,pts,history,hypotheses))
            # The real centered workflow returns to its validated center and publishes fused points in camera0.
            arm.move_joints(records[1]["q"])
            records[-1]["restored_center_q"] = arm.get_joint_angles().tolist()
    return Fusion(pts,obs,records,scan.T_base_camera,metrics)
