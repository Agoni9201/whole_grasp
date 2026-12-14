#!/usr/bin/env python3
"""Offline endpoint retries and low-motion observation detours for fixed NBV directions."""

import argparse
from collections import Counter
from itertools import combinations
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from evaluate_nbv_candidate_grid import AIM_TOLERANCE, Audit, CLEARANCE, WORK_SIZE_M, angle_deg, direction
from evaluate_nbv_free_radius import radius_bounds
from real_nero_grasp.active_motion import _independent_joint_progress_residual_deg
from real_nero_grasp.collision import nero_async_joint_sample
from real_nero_grasp.post_grasp_rrt import _shortcut, rrt_connect
from real_nero_grasp.probabilistic_nbv.view_optimizer import ViewOptimizerConfig

WEIGHTS = np.asarray(ViewOptimizerConfig().joint_weights)
RESIDUAL_DEG = 8.
FINE_STEP_DEG = .25


def distance(a,b):
    return float(np.linalg.norm(WEIGHTS*(np.asarray(a)-np.asarray(b))))


def motion_cost(path):
    return sum(distance(a,b) for a,b in zip(path,path[1:]))


def prism_exit(work, ray):
    local = work.table_axes.T @ ray
    sides = np.asarray(WORK_SIZE_M[:2])*.5/np.maximum(np.abs(local[:2]),1e-12)
    top = WORK_SIZE_M[2]/local[2] if local[2]>0 else np.inf
    return float(min(*sides,top))


def unique_seeds(seeds, tolerance=.025):
    unique = []
    for q in seeds:
        if all(np.linalg.norm(q-last)>tolerance for last in unique):
            unique.append(q)
    return unique


def find_endpoints(work, row):
    ray = direction(row["tilt_deg"],row["azimuth_deg"])
    bounds = radius_bounds(work,ray)
    threshold = prism_exit(work,ray)
    notes = dict(prism_exit_cm=100*threshold, radius_bounds_cm=None, terminal_search_count=0)
    if bounds is None:
        return [], dict(notes, reason="wrist_bound")
    low, high = bounds
    notes["radius_bounds_cm"] = [100*low,100*high]
    low = max(low,threshold)
    if high <= low:
        return [], dict(notes, reason="camera_cannot_exit_prism")
    lower,upper = np.r_[work.inner[0],low],np.r_[work.inner[1],high]
    basis = np.linalg.qr(np.column_stack((ray,np.eye(3))))[0][:,1:].T
    endpoints = []
    sample_failures = Counter()

    def consider(q):
        xyz,z,_,_ = work.state(q)
        v = xyz-work.center
        radius = v @ ray
        if (radius < low-1e-4 or radius > high+1e-4 or angle_deg(v,ray)>.02
                or angle_deg(z,-ray)>AIM_TOLERANCE or np.any(q<work.inner[0]-1e-7)
                or np.any(q>work.inner[1]+1e-7)):
            return
        ok,gap,part,self_gap = work.check(q)
        if not ok:
            sample_failures[part] += 1
            return
        if any(np.linalg.norm(q-other)<.015 for other,_ in endpoints):
            return
        witness = work.witness(q,radius,work.center+radius*ray)
        if witness:
            witness.update(prism_clearance_mm=gap*1000,self_clearance_mm=self_gap*1000)
            endpoints.append((q,witness))

    fixed = FIXED[(row["tilt_deg"],row["azimuth_deg"])]
    prior = [row.get("endpoint"),row.get("ik")]
    for entry in fixed:
        prior.extend([entry.get("endpoint"),entry.get("raw_best")])
    same = [np.deg2rad(w["joints_deg"]) for w in prior if w]
    for q in same:
        consider(q)

    target_seeds = sorted(SAFE_BANK,key=lambda item: -item[1]@ray)
    nearby_new = [q for q,u in NEW_ENDPOINTS if angle_deg(u,ray)<20.]
    relative = work.prior_positions-work.center
    guess_radii = np.clip(relative@ray,low,high)
    nearest = np.argsort(np.linalg.norm(relative-guess_radii[:,None]*ray,axis=1))
    seeds = unique_seeds([*same,*nearby_new,*[q for q,_ in target_seeds[:8]],
                          *work.prior_seeds[nearest[:10]],*work.seeds[:8]])

    def equality(x):
        p,z,_,_ = work.state(x[:7])
        return np.r_[10*(p-work.center-x[7]*ray),2.5*basis@z]

    def jacobian(x):
        _,z,r,_ = work.state(x[:7])
        jp,jz = work.camera_jacobian(x[:7],r,z)
        pose_columns = np.vstack((np.column_stack((10*jp,-10*ray)),
                                  np.column_stack((2.5*basis@jz,np.zeros(2)))))
        return np.pad(pose_columns,((0,0),(0,len(x)-8)))

    def clearance_parts(q):
        prism = [gap for gap,_ in work.prism_gap(q,all_parts=True)]
        tip = work.data.oMf[work.tip]
        table = np.min(work.plane.signed_height(work.gripper_points @ tip.rotation.T+tip.translation))
        return np.r_[prism,table]

    def constraint(x):
        parts=clearance_parts(x[:7])
        return np.r_[10*(parts-.00515),-.5-work.state(x[:7])[1]@ray]

    def slack_constraint(x):
        parts=clearance_parts(x[:7])
        return np.r_[10*(parts-x[8]),-.5-work.state(x[:7])[1]@ray]

    def go(x):
        return distance(x[:7],work.q0)**2

    eq = {"type":"eq","fun":equality,"jac":jacobian}
    margin = {"type":"ineq","fun":constraint}
    slack = {"type":"ineq","fun":slack_constraint}
    max_bound = list(zip(np.r_[lower,-.35],np.r_[upper,.30]))
    max_pose = min(18,len(seeds))
    for q in seeds[:max_pose]:
        x0 = np.clip(np.r_[q,(work.state(q)[0]-work.center)@ray],lower,upper)
        if not endpoints:
            s0 = np.clip(clearance_parts(x0[:7]).min(),-.35,.30)
            fit = minimize(lambda x:-x[8],np.r_[x0,s0],method="SLSQP",bounds=max_bound,
                           constraints=(eq,slack),options={"maxiter":62,"ftol":2e-8})
            notes["terminal_search_count"] += 1
            consider(fit.x[:7])
        else:
            fit = minimize(go,x0,method="SLSQP",bounds=list(zip(lower,upper)),constraints=(eq,margin),
                           options={"maxiter":62,"ftol":2e-9})
            notes["terminal_search_count"] += 1
            consider(fit.x[:7])
        if len(endpoints)>=8:
            break
    notes["sampled_endpoint_rejections"] = dict(sample_failures)
    if not endpoints:
        notes["reason"] = "no_collision_free_endpoint_found"
    endpoints.sort(key=lambda item: distance(item[0],work.q0))
    return endpoints, notes


def dispatch_nodes(path):
    dispatch = [np.asarray(path[0],dtype=float)]
    for q0,q1 in zip(path,path[1:]):
        count = max(1,int(np.ceil(_independent_joint_progress_residual_deg(q0,q1)/RESIDUAL_DEG-1e-12)))
        dispatch.extend(q0+(i/count)*(q1-q0) for i in range(1,count+1))
    return dispatch


class RouteChecks:
    def __init__(self,work):
        self.work=work
        self.config_cache={}
        self.edge_cache={}

    def node(self,q):
        key = tuple(np.round(q,8))
        if key not in self.config_cache:
            if np.any(q<self.work.inner[0]-1e-7) or np.any(q>self.work.inner[1]+1e-7):
                self.config_cache[key]=(False,0.,"joint_limits",None)
            else:
                self.config_cache[key]=self.work.check(q)
        return self.config_cache[key]

    def edge(self,a,b,step_deg):
        key=(tuple(np.round(a,8)),tuple(np.round(b,8)),step_deg)
        if key in self.edge_cache:
            return self.edge_cache[key]
        gap=np.inf
        self_gap=np.inf
        count=0
        dispatch=dispatch_nodes((a,b))
        for q0,q1 in zip(dispatch,dispatch[1:]):
            samples=max(2,int(np.ceil(np.max(np.abs(np.degrees(q1-q0)))/step_deg))+1)
            for f in np.linspace(0,1,samples):
                ok,d,part,s=self.node(nero_async_joint_sample(q0,q1,float(f)))
                count+=1
                if not ok:
                    self.edge_cache[key]=None
                    return None
                gap=min(gap,d)
                self_gap=min(self_gap,s)
        result=(gap,self_gap,count)
        self.edge_cache[key]=result
        return result

    def coarse(self,a,b):
        return self.edge(a,b,3.) is not None

    def symmetric(self,a,b):
        return self.coarse(a,b) and self.coarse(b,a)

    def verify(self,path):
        nodes=dispatch_nodes(path)
        prism,self_gap,count=np.inf,np.inf,0
        for a,b in zip(nodes,nodes[1:]):
            result=self.edge(a,b,FINE_STEP_DEG)
            if result is None:
                return None
            prism=min(prism,result[0])
            self_gap=min(self_gap,result[1])
            count+=result[2]
        return dict(
            weighted_cost_deg=float(np.degrees(motion_cost(nodes))),
            total_l2_deg=float(sum(np.linalg.norm(np.degrees(b-a)) for a,b in zip(nodes,nodes[1:]))),
            min_prism_clearance_mm=prism*1000,min_self_clearance_mm=self_gap*1000,
            samples=count,nominal_waypoints_deg=np.degrees(path).tolist(),
            dispatch_waypoints_deg=np.degrees(nodes).tolist(),
        )


def choose_route(work,endpoints,seed):
    validator=RouteChecks(work)
    best=None
    verified_count=0
    attempts=Counter()

    def offer(path,method,goal):
        nonlocal best,verified_count
        cost=np.degrees(motion_cost(path))
        if best and cost>best["weighted_cost_deg"]+1e-8:
            return
        attempts[method]+=1
        if all(validator.coarse(a,b) for a,b in zip(path,path[1:])):
            checked=validator.verify(path)
            if checked:
                verified_count+=1
                checked.update(method=method,goal=goal,
                               endpoint_lower_bound_deg=float(np.degrees(distance(path[0],path[-1]))))
                if best is None or (checked["weighted_cost_deg"],len(checked["dispatch_waypoints_deg"])) < (
                        best["weighted_cost_deg"],len(best["dispatch_waypoints_deg"])):
                    best=checked

    for i,(goal,witness) in enumerate(endpoints[:7]):
        q0=work.q0
        low_cost=np.degrees(distance(q0,goal))
        if best and low_cost>best["weighted_cost_deg"]+1e-8:
            break
        offer([q0,goal],"direct_with_dispatch_subdivision",witness)
        if best and best["weighted_cost_deg"] <= low_cost+1e-8:
            continue
        delta=goal-q0
        elbow_masks=[group for size in (1,2,3) for group in combinations(range(7),size)]
        waypoints=[q for q,_ in SAFE_BANK]
        for indices in elbow_masks:
            q=q0.copy()
            q[list(indices)]+=delta[list(indices)]
            waypoints.append(q)
            waypoints.append(q0+delta-(q-q0))
        waypoints.extend([q0+d*delta for d in (.25,.5,.75)])
        waypoints=sorted(waypoints,key=lambda q: distance(q0,q)+distance(q,goal))
        for q in unique_seeds(waypoints,.04)[:56]:
            offer([q0,q,goal],"intermediate_waypoint",witness)
        for attempt in range(4 if i<2 else 2):
            if best and best["weighted_cost_deg"] <= low_cost*1.003:
                break
            attempts["rrt_trials"]+=1
            path=rrt_connect(q0,goal,*work.inner,validator.symmetric,step_rad=np.deg2rad(12+4*attempt),
                             timeout_s=2.0 if i<2 else 1.2,max_nodes=430,goal_bias=.22,
                             seed=seed+137*i+attempt)
            if path:
                offer(path,"rrt",witness)
                short=_shortcut(path,validator.coarse,attempts=14)
                if len(short)<len(path) or motion_cost(short)<motion_cost(path)-1e-9:
                    offer(short,"rrt_shortcut",witness)
    return best,dict(attempts=dict(attempts),full_paths_verified=verified_count)


def plan(row):
    previous = PREVIOUS.get((row["tilt_deg"],row["azimuth_deg"]))
    if previous and previous["route"]:
        return refine_route(previous)
    if previous and previous["terminal"].get("reason") in ("camera_cannot_exit_prism","wrist_bound"):
        return previous
    endpoints,reason=find_endpoints(MODEL,row)
    result=dict(tilt_deg=row["tilt_deg"],azimuth_deg=row["azimuth_deg"],
                prior_status=row["status"], endpoints_found=len(endpoints),terminal=reason,
                endpoint_samples=[w for _,w in endpoints],route=None)
    if endpoints:
        seed=20261208+int(row["tilt_deg"]*360+row["azimuth_deg"]*4)
        route,search=choose_route(MODEL,endpoints,seed)
        result.update(route=route,search=search,status="route_found" if route else "no_route_found")
    else:
        result["status"]="no_safe_endpoint"
    return result


def refine_route(row):
    route = row["route"]
    path = list(np.deg2rad(route["nominal_waypoints_deg"]))
    checks = RouteChecks(MODEL)
    if checks.verify(path) is None:
        raise ValueError("Previously selected route failed replay")
    old_cost = route["weighted_cost_deg"]
    best = route
    full_verifications = 0
    for step in np.deg2rad([4.,2.,1.,.4]):
        for _ in range(2):
            improves = False
            for i in range(1,len(path)-1):
                before,old,after = path[i-1:i+2]
                candidates = [old + sign*step*axis for axis in np.eye(7) for sign in (-1,1)]
                chord = after-before
                chord_sq = chord@chord
                if chord_sq>1e-12:
                    closest = before+chord*np.clip((old-before)@chord/chord_sq,0.,1.)
                    offset = closest-old
                    length = np.linalg.norm(offset)
                    if length>1e-9:
                        candidates.append(old+offset*min(1.,step/length))
                candidates = sorted(candidates,key=lambda q:distance(before,q)+distance(q,after))
                for q in candidates:
                    trial=path[:i]+[q]+path[i+1:]
                    if np.degrees(motion_cost(trial))>=best["weighted_cost_deg"]-1e-7:
                        break
                    if not all(checks.coarse(a,b) for a,b in ((before,q),(q,after))):
                        continue
                    full_verifications+=1
                    checked=checks.verify(trial)
                    if checked is not None and checked["weighted_cost_deg"]<best["weighted_cost_deg"]-1e-7:
                        best=dict(checked,method="waypoint_cost_refinement",goal=route["goal"],
                                  endpoint_lower_bound_deg=route["endpoint_lower_bound_deg"])
                        path=trial
                        improves=True
                        break
            if not improves:
                break
    return dict(row,route=best,refinement=dict(original_cost_deg=old_cost,full_checks=full_verifications))


def main():
    global MODEL,FIXED,SAFE_BANK,PREVIOUS,NEW_ENDPOINTS
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default="config/pipeline_orbbec.yaml")
    p.add_argument("--free-grid",required=True,type=Path)
    p.add_argument("--fixed-grid",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--jobs",type=int,default=10)
    p.add_argument("--refine-from",type=Path,help="Refine previous routes and retry missing endpoints from new nearby seeds")
    args=p.parse_args()
    started=perf_counter()
    MODEL=Audit(args.config)
    start=MODEL.check(MODEL.q0)
    if not start[0]:
        raise ValueError(f"The initial position failed static checks: {start}")
    free=json.loads(args.free_grid.read_text())
    fixed=json.loads(args.fixed_grid.read_text())
    if (not np.allclose(MODEL.center,free["center_base_m"],atol=1e-8,rtol=0)
            or not np.allclose(MODEL.center,fixed["center_base_m"],atol=1e-8,rtol=0)
            or not np.allclose(np.degrees(MODEL.q0),fixed["initial_joints_deg"],atol=1e-8,rtol=0)):
        raise ValueError("Grid sources use a different initial position or fixed sphere")
    SAFE_BANK=[]
    FIXED={}
    for row in fixed["results"]:
        FIXED.setdefault((row["tilt_deg"],row["azimuth_deg"]),[]).append(row)
    for row in free["results"]:
        if row["direct"]:
            SAFE_BANK.append((np.deg2rad(row["direct"]["joints_deg"]),direction(row["tilt_deg"],row["azimuth_deg"])))
    pending=sorted((r for r in free["results"] if not r["direct"]),key=lambda r:r["endpoint"] is None)
    PREVIOUS={}
    NEW_ENDPOINTS=[]
    if args.refine_from:
        previous=json.loads(args.refine_from.read_text())
        if (not np.allclose(previous["center_base_m"],MODEL.center,rtol=0,atol=1e-8)
                or not np.allclose(previous["initial_joints_deg"],np.degrees(MODEL.q0),rtol=0,atol=1e-8)):
            raise ValueError("Refinement results use a different initial position or sphere")
        PREVIOUS={(r["tilt_deg"],r["azimuth_deg"]):r for r in previous["results"]}
        for row in previous["results"]:
            ray=direction(row["tilt_deg"],row["azimuth_deg"])
            for endpoint in row["endpoint_samples"]:
                NEW_ENDPOINTS.append((np.deg2rad(endpoint["joints_deg"]),ray))
            if row["route"]:
                for q in row["route"]["nominal_waypoints_deg"][1:]:
                    SAFE_BANK.append((np.deg2rad(q),ray))
    print("pending",len(pending),flush=True)
    results=[]
    with threadpool_limits(limits=1),mp.get_context("fork").Pool(args.jobs) as pool:
        for i,row in enumerate(pool.imap_unordered(plan,pending,chunksize=1),1):
            results.append(row)
            if row["route"] or i%12==0:
                print(i,(row["tilt_deg"],row["azimuth_deg"]),row["status"],
                      round(row["route"]["weighted_cost_deg"],2) if row["route"] else None,flush=True)
    results.sort(key=lambda row:(row["tilt_deg"],row["azimuth_deg"]))
    data=dict(center_base_m=MODEL.center.tolist(),initial_joints_deg=np.degrees(MODEL.q0).tolist(),
              source_grid=str(args.free_grid),weights=WEIGHTS.tolist(),fine_sample_step_deg=FINE_STEP_DEG,
              residual_subdivision_deg=RESIDUAL_DEG,elapsed_s=perf_counter()-started,results=results)
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/"routes.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    print("finished",Counter(r["status"] for r in results),f"{data['elapsed_s']:.1f}s",flush=True)


if __name__=="__main__":
    main()
