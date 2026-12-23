"""One additional wrist observation for missing Revo power contact evidence."""
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from .fusion_nbv import (SimWristCamera, TargetNotVisible, observe, sightline_solution,
                         view_guard, voxel, _active_spherical_azimuths,
                         _active_spherical_camera_position, _parse_active_orbit_tilts)


def missing_pads(sweep, proposals, plane):
    """Project fixed power fingertip paths into base coordinates, ignoring buried pads."""
    patches = []
    for pose, scan in proposals:
        t = np.asarray(pose)
        for side, key in enumerate(("thumb","opposite")):
            if scan[key] >= 3 or not len(sweep.pads[side]):
                continue
            pts = np.asarray(sweep.pads[side]) @ t[:3,:3].T + t[:3,3]
            pts = pts[pts @ plane[:3]+plane[3] > .0025]
            if len(pts):
                patches.append(pts)
    return patches


def visibility_scores(patches, center, target, environment, positions):
    """Mean visible fraction per missing side, with measured occluders and incidence."""
    tree = cKDTree(np.vstack((target,environment)))
    xyz = np.vstack(patches)
    weights = np.concatenate([np.full(len(p),1/len(p)/len(patches)) for p in patches])
    normals = xyz-center
    normals /= np.maximum(1.e-8,np.linalg.norm(normals,axis=1,keepdims=True))
    scores = []
    for pos in positions:
        ray = np.asarray(pos)-xyz
        length = np.linalg.norm(ray,axis=1,keepdims=True)
        ray /= np.maximum(1.e-8,length)
        # Exclude the final 10 mm near the expected pad/object contact.
        probes = xyz + np.linspace(.010,length,96)*ray
        clear = ~np.isfinite(tree.query(probes,distance_upper_bound=.005)[0]).any(axis=0)
        incidence = np.clip((normals*ray).sum(1),0.,1.)
        scores.append(float(weights @ (clear*(.2+.8*incidence))))
    return scores


def recover(env, fusion, sweep, rejected, report, camera_mode, seed, visualizer):
    """No regeneration until a distinct, reachable view really contributed depth."""
    pts, obs = fusion.target_points_base, fusion.environment_points_base
    patches = missing_pads(sweep, [(r["pose_base_asset"],r["revo_opposition"])
                                   for r in rejected[:3]],env.table_plane_base)
    if not patches:
        report.update(status="no_exposed_pad")
        return False
    center = np.median(pts,axis=0).astype(float)
    past = np.array([np.asarray(v["T_base_camera"])[:3,3] for v in fusion.views if v.get("fusion_used")])
    radius = max(.30,float(np.linalg.norm(past[0]-center)))
    dirs = past-center
    dirs /= np.linalg.norm(dirs,axis=1,keepdims=True)
    options = []
    for az in _active_spherical_azimuths(22.5):
        for tilt in _parse_active_orbit_tilts(SimpleNamespace()):
            p = _active_spherical_camera_position(center,radius,az,tilt)
            angle = np.arccos(np.clip(np.max(dirs @ (p-center)/radius),-1.,1.))
            if angle >= np.deg2rad(13.):
                options.append((p,angle))
    gain = visibility_scores(patches,center,pts,obs,[p for p,_ in options])
    order = sorted(range(len(gain)),key=lambda i:-gain[i]*min(options[i][1],np.pi/4))
    guard = view_guard(env,pts,obs)
    arm = guard.arm
    start = arm.get_joint_angles().copy()
    report.update(status="no_safe_view",checked=0,patches=len(patches))
    for i in order:
        if gain[i] <= 0:
            break
        p, angle = options[i]
        sol = sightline_solution(guard,center,p,16,8)
        report["checked"] += 1
        if sol["roundtrip_clear"]:
            break
    else:
        return False
    if gain[i] <= 0:
        return False
    report.update(pad_visibility=gain[i],novelty_deg=float(np.rad2deg(angle)),requested=sol)
    arm.move_joints(sol["q"])
    env.advance(1.)
    measured = arm.get_joint_angles().tolist()
    report["shots"] = 1
    try:
        with SimWristCamera(env,mode=camera_mode,noise_seed=seed+1,width=1280,height=720) as camera:
            extra,background,_,frame = observe(env,camera,"recovery",visualizer)
    except TargetNotVisible:
        report.update(status="target_not_visible")
        return False
    finally:
        arm.move_joints(start)
    fusion.target_points_base = voxel(np.vstack((pts,extra)),.0025)
    fusion.environment_points_base = voxel(np.vstack((obs,background)),.004)
    fusion.views.append(dict(view="recovery",geometry="missing_power_pad",fusion_used=True,
                             q=measured,T_base_camera=frame.T_base_camera.tolist(),target_n=len(extra),
                             restored_center_q=arm.get_joint_angles().tolist(),sim_time=env.data.time))
    report.update(status="fused",before_n=len(pts),after_n=len(fusion.target_points_base),
                  restored_q=arm.get_joint_angles().tolist())
    return True


def recheck_previous(planner, sweep, rejected, profile, approach_passes, report):
    """Exhausted fresh pool only. Never reuse old IK, trajectory or clearance."""
    from .revo_contact import order_routes
    checks = report["rechecked"] = []
    eligible = []
    for previous in rejected:
        pose = previous["pose_base_asset"]
        scan = sweep.evaluate(pose,planner.object)
        if not scan["bilateral"]:
            continue
        row = planner.audit({key:previous[key] for key in
                             ("pose_base_asset","generator_index","genx_score","retained_by_sampler_topk")})
        passed = row["full_path"]=="pass" and approach_passes(row)
        checks.append(dict(index=row["generator_index"],scan=scan,passed=passed,
                           reason=row.get("approach_preflight_failure") or row.get("failure_category")))
        if passed:
            row["revo_opposition"] = scan
            eligible.append(row)
    options = order_routes(eligible,planner.support_center,planner.plane,profile)
    return options[0] if options else None
