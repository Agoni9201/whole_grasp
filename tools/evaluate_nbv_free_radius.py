#!/usr/bin/env python3
"""Search the fixed observation directions with a continuous camera radius."""

import argparse
from collections import Counter
from itertools import product
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

from evaluate_nbv_candidate_grid import (
    AIM_TOLERANCE, AZIMUTHS, Audit, CLEARANCE, LIMIT_MARGIN, TILTS, WORK_SIZE_M, angle_deg, direction,
)
from real_nero_grasp.active_view import _look_at_camera_pose


def radius_bounds(work, ray):
    relative = work.center-work.shoulder
    along = relative @ ray
    transverse = np.linalg.norm(relative-along*ray)
    closest = abs(transverse-np.linalg.norm(work.wrist_offset[:2]))
    reachable_sq = (work.arm_reach+.0003)**2-closest**2
    if reachable_sq < 0:
        return None
    reach = np.sqrt(reachable_sq)
    middle = work.wrist_offset[2]-along
    low, high = max(1e-5, middle-reach), middle+reach
    return (low, high) if high > low else None


def probe(key):
    tilt, azimuth = key
    work = MODEL
    ray = direction(tilt, azimuth)
    exact = BASE[key]
    result = dict(tilt_deg=tilt, azimuth_deg=azimuth, radius_bounds_cm=None,
                  ik=None, endpoint=None, direct=None, proof=None, reused=False)
    candidates = [r["direct"] for r in exact if r["direct"]]
    if candidates:
        witness = min(candidates, key=lambda r:abs(r["radius_cm"]-50))
        result.update(ik=witness,endpoint=witness,direct=witness,reused=True)
        return result

    bounds = radius_bounds(work,ray)
    if bounds is None:
        result["proof"] = "wrist_reach_bound"
        return result
    low, high = bounds
    result["radius_bounds_cm"] = [float(100*low),float(100*high)]
    seen, seeds = [], []

    def consider(q):
        if q is None or any(np.linalg.norm(q-other)<.004 for other in seen):
            return False
        p, axis, _, _ = work.state(q)
        offset = p-work.center
        radius = offset @ ray
        if (radius < max(1e-6,low-1e-4) or radius > high+1e-4
                or angle_deg(axis,-ray)>AIM_TOLERANCE or angle_deg(offset,ray)>.02):
            return False
        witness = work.witness(q,radius,work.center+radius*ray)
        if witness is None:
            return False
        seen.append(q)
        result["ik"] = result["ik"] or witness
        allowed, gap, part, self_gap = work.check(q)
        seeds.append((gap,q,radius))
        if not allowed or witness["joint_margin_deg"] < np.degrees(LIMIT_MARGIN)-1e-5:
            return False
        witness.update(prism_clearance_mm=gap*1000,nearest_part=part,self_clearance_mm=self_gap*1000,
                       path=work.path(q,gap,self_gap))
        if not result["endpoint"] or witness["prism_clearance_mm"] > result["endpoint"]["prism_clearance_mm"]:
            result["endpoint"] = witness
        if witness["path"]["status"] == "direct":
            result["direct"] = witness
            return True
        return False

    preferred = []
    for row in exact:
        for witness in (row["endpoint"],row["raw_best"]):
            if witness:
                q = np.deg2rad(witness["joints_deg"])
                preferred.append(q)
                if consider(q):
                    return result

    relative = work.prior_positions-work.center
    projected = np.clip(relative @ ray,low,high)
    nearest = np.argsort(np.linalg.norm(relative-projected[:,None]*ray,axis=1))
    start_bank = [*preferred,work.q0,*work.prior_seeds[nearest[:14]],*work.seeds[1:]]
    starts = []
    for q in start_bank:
        if all(np.linalg.norm(q-other)>.025 for other in starts):
            starts.append(q)

    def residual(x):
        p, axis, _, _ = work.state(x[:7])
        return np.r_[p-work.center-x[7]*ray,.25*(axis+ray)]

    def jac(x):
        _, axis, r, _ = work.state(x[:7])
        jp,jz = work.camera_jacobian(x[:7],r,axis)
        return np.vstack((np.column_stack((jp,-ray)),np.column_stack((.25*jz,np.zeros(3)))))

    inner = np.r_[work.inner[0],low],np.r_[work.inner[1],high]
    for q in starts[:26]:
        radius = (work.state(q)[0]-work.center) @ ray
        x = least_squares(residual,np.clip(np.r_[q,radius],*inner),jac=jac,bounds=inner,
                          max_nfev=100,ftol=1e-9,xtol=1e-9,gtol=1e-9).x
        if consider(x[:7]):
            return result

    if not result["ik"]:
        outer = np.r_[work.low,low],np.r_[work.high,high]
        for q in starts:
            radius = (work.state(q)[0]-work.center) @ ray
            x = least_squares(residual,np.clip(np.r_[q,radius],*outer),jac=jac,bounds=outer,
                              max_nfev=120,ftol=1e-9,xtol=1e-9,gtol=1e-9).x
            if consider(x[:7]) or result["ik"]:
                break
        if result["direct"]:
            return result

    # Search radius and roll independently of the least-squares seed branch.
    base = _look_at_camera_pose(work.center+ray,work.center)[:3,:3]
    rotations = base @ Rotation.from_euler("z",np.arange(0.,360.,10.),degrees=True).as_matrix()
    table_ray = work.table_axes.T @ ray
    exits = np.r_[np.asarray((.20,.225))/np.maximum(np.abs(table_ray[:2]),1e-12),
                  .25/table_ray[2] if table_ray[2]>0 else np.inf]
    near_surface = min(exits)
    radii = np.linspace(low,high,max(2,int(np.ceil((high-low)/.0125))+1))
    # When a kinematic solution is known, search only radii near or outside the prism.
    if result["ik"]:
        radii = radii[radii>=near_surface-.015]
    for radius in sorted(radii,key=lambda r:abs(r-.50)):
        p = work.center+radius*ray
        viable_rolls = []
        for r in rotations:
            if np.linalg.norm(p+r@work.wrist_offset-work.shoulder) > work.arm_reach+.00015:
                continue
            flange = r@work.inverse_hand[:3,:3],p+r@work.inverse_hand[:3,3]
            clearance = work.prism_gap(None,rigid_only=True,flange=flange)[0]
            viable_rolls.append((clearance,flange))
        for clearance, flange in sorted(viable_rolls,key=lambda entry:-entry[0]):
            if result["ik"] and clearance<CLEARANCE-.0001:
                continue
            for seed in starts[:3]:
                q = work.trac.ik(flange[1],flange[0],np.clip(seed,*work.inner))
                if consider(q):
                    return result

    # Refine continuous radius and clearance at the best compatible IK branches.
    basis = np.linalg.qr(np.column_stack((ray,np.eye(3))))[0][:,1:].T
    def eq(x):
        p,z,_,_ = work.state(x[:7])
        return np.r_[10*(p-work.center-x[7]*ray),2.5*basis@z]

    def eq_jac(x):
        _,axis,r,_ = work.state(x[:7])
        jp,jz = work.camera_jacobian(x[:7],r,axis)
        return np.vstack((np.column_stack((10*jp,-10*ray)),
                          np.column_stack((2.5*basis@jz,np.zeros(2)))))

    def inequality(x):
        return np.r_[work.prism_gap(x[:7])[0]-.00505,
                     -.5-work.state(x[:7])[1]@ray]

    def motion_cost(x):
        return np.sum((x[:7]-work.q0)**2)+.1*(x[7]-.50)**2

    for _,q,radius in sorted(seeds,key=lambda item:-item[0])[:6]:
        x = minimize(motion_cost,np.clip(np.r_[q,radius],*inner),method="SLSQP",
                     bounds=list(zip(*inner)),
                     constraints=({"type":"eq","fun":eq,"jac":eq_jac},{"type":"ineq","fun":inequality}),
                     options={"maxiter":55,"ftol":1e-9}).x
        if consider(x[:7]):
            break
    return result


def classification(row):
    if row["direct"]:
        return "direct"
    if row["endpoint"]:
        return "endpoint_only"
    if row["ik"]:
        return "ik_only"
    return row["proof"] or "not_found"


def main():
    global MODEL, BASE
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default="config/pipeline_orbbec.yaml")
    p.add_argument("--exact-grid",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--jobs",type=int,default=10)
    args = p.parse_args()
    started = perf_counter()
    MODEL = Audit(args.config)
    MODEL.start_check = MODEL.check(MODEL.q0)
    archive = json.loads(args.exact_grid.read_text())
    if (not MODEL.start_check[0] or archive["max_direct_l2_deg"] is not None
            or not np.allclose(archive["center_base_m"],MODEL.center,atol=1e-8,rtol=0)
            or not np.allclose(archive["plane_base"],MODEL.plane.to_list(),atol=1e-8,rtol=0)
            or archive["protected_size_xyz_m"] != list(WORK_SIZE_M)
            or not np.allclose(archive["initial_joints_deg"],np.degrees(MODEL.q0),atol=1e-8,rtol=0)):
        raise ValueError("The replay grid must use this initial pose, workspace center and uncapped joint travel")
    keys = list(product(TILTS,AZIMUTHS))
    BASE = {key:[] for key in keys}
    for row in archive["results"]:
        BASE[row["tilt_deg"],row["azimuth_deg"]].append(row)
    with threadpool_limits(limits=1), mp.get_context("fork").Pool(args.jobs) as pool:
        results = []
        for i,row in enumerate(pool.imap(probe,keys,chunksize=1),1):
            row["status"] = classification(row)
            results.append(row)
            if i%24 == 0:
                print(i,Counter(r["status"] for r in results),flush=True)
    args.out.mkdir(parents=True,exist_ok=False)
    summary = dict(center_base_m=MODEL.center.tolist(),source_grid=str(args.exact_grid),
                   elapsed_s=perf_counter()-started,results=results)
    (args.out/"free_radius_results.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print("completed",Counter(r["status"] for r in results),flush=True)


if __name__ == "__main__":
    main()
