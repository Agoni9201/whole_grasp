#!/usr/bin/env python3
"""Offline, fixed-radius camera pose and direct-path audit for the Nero arm."""

import argparse
from collections import Counter
import csv
from itertools import product
import json
import multiprocessing as mp
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import coal
import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits
from trac_ik import TracIK
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from real_nero_grasp import collision
from real_nero_grasp.active_view import _look_at_camera_pose
from real_nero_grasp.active_view_scoring import _active_spherical_camera_position
from real_nero_grasp.arm_collision_geometry import load_arm_geometry
from real_nero_grasp.ik_solver import _all_joint_halton_seeds
from real_nero_grasp.paths import DEFAULT_IK_URDF
from real_nero_grasp.probabilistic_nbv.camera_pose import load_handeye_transform
from real_nero_grasp.probabilistic_nbv.observation_prism import open_gripper_parts
from real_nero_grasp.probabilistic_nbv.self_collision import _SelfCollisionModel
from real_nero_grasp.table_plane import TablePlane
from tools.real_nero_point_test import DEFAULT_TCP_OFFSET

TILTS = (20, 30, 35, 40, 45, 50, 55, 60, 75)
AZIMUTHS = tuple(i * 22.5 for i in range(16))
RADII_M = (.40, .45, .50, .55)
MAP_SIZE_M = (.40, .80, .25)  # X (0/180), Y (90/270), table-normal height.
WORK_SIZE_M = (.40, .45, .25)
CLEARANCE = .005
LIMIT_MARGIN = np.deg2rad(1.5)
NEIGHBOR_LIMIT = 10.0
POSITION_TOLERANCE = .00010
AIM_TOLERANCE = .02
TILT_TOLERANCE = .02
PATH_STEP = np.deg2rad(1.)


def direction(tilt, azimuth):
    return _active_spherical_camera_position(np.zeros(3), 1., np.deg2rad(azimuth), tilt)


def angle_deg(a, b):
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b)))


def capsule(a, b, radius):
    delta = b - a
    length = np.linalg.norm(delta)
    if length < 1e-10:
        return coal.Sphere(radius), np.eye(3), a
    z = delta / length
    x = np.cross(z, np.eye(3)[np.argmin(np.abs(z))])
    x /= np.linalg.norm(x)
    return coal.Capsule(radius, length), np.column_stack((x, np.cross(z, x), z)), (a + b) / 2




class Audit:
    def __init__(self, config, *, optical_center=False):
        cfg = yaml.safe_load(Path(config).read_text())
        camera = cfg["wrist_camera"]
        calibration = Path(config).parent / camera["grasp_calib_json"]
        self.args = SimpleNamespace(
            ik_urdf=str(ROOT / DEFAULT_IK_URDF), ik_base_link="base_link", ik_tip_link="link7",
            arm_collision_model="urdf_capsules", calib_json=str(calibration), tcp_offset=DEFAULT_TCP_OFFSET,
            handeye_convention=cfg["wrist_camera"]["grasp_convention"],
            camera_collision_geometry=cfg["wrist_camera"]["collision_geometry"],
            gripper_open_width=.100, gripper_hardware_max_width=.100,
            tool_approach_axis="x", tcp_gripper_width_axis="z",
        )
        self.plane = TablePlane.from_plane(cfg["grasp"]["table_plane"])
        self.normal = np.asarray(self.plane.normal)
        self.hand = load_handeye_transform(calibration)
        self.inverse_hand = np.linalg.inv(self.hand)
        self.model = pin.buildModelFromUrdf(self.args.ik_urdf)
        self.data = self.model.createData()
        self.tip = self.model.getFrameId("link7")
        self.q0 = np.deg2rad(cfg["grasp"]["initial_joints_deg"])
        self.low, self.high = self.model.lowerPositionLimit, self.model.upperPositionLimit
        self.inner = self.low + LIMIT_MARGIN, self.high - LIMIT_MARGIN
        self.trac = TracIK("base_link", "link7", urdf_path=self.args.ik_urdf,
                           timeout=.004, epsilon=1e-5, solver_type="Speed")
        self.trac.joint_limits = self.inner
        initial = self.camera_pose(self.q0)
        p = initial[:3, 3]
        self.center_pixel = None
        self.intrinsics_source = None
        if optical_center:
            axis = initial[:3, 2]
        else:
            self.intrinsics_source = Path(config).parent / camera["self_mask_calibration"]
            reference = json.loads(self.intrinsics_source.read_text())
            profile, intrinsics = reference["profile"], reference["intrinsics"]
            if any(camera[key] != profile[key] for key in ("serial", "width", "height")):
                raise ValueError("RGB intrinsics reference does not match the configured camera/profile")
            u, v = (profile["width"]-1)/2, (profile["height"]-1)/2
            self.center_pixel = (u, v)
            ray = np.array([(u-intrinsics["cx"])/intrinsics["fx"], (v-intrinsics["cy"])/intrinsics["fy"], 1.])
            axis = initial[:3, :3] @ (ray/np.linalg.norm(ray))
        if self.plane.signed_height(p) <= 0 or self.normal @ axis >= 0:
            raise ValueError("The initial image-center ray must meet the table in front of the camera")
        self.center = p - axis * self.plane.signed_height(p) / (self.normal @ axis)
        self.table_axes = self.plane.T_base_from_table()[:3, :3]
        self.prism = coal.Box(*WORK_SIZE_M)
        self.enforce_prism = True
        box_center = self.center + self.normal * WORK_SIZE_M[2] / 2
        self.prism_pose = coal.Transform3s(self.table_axes, box_center)
        self.request = coal.DistanceRequest()
        self.request.gjk_tolerance = 1e-7
        self.request.epa_tolerance = 1e-7
        chain = collision._load_urdf_joint_chain(self.args)
        geometry = load_arm_geometry(self.args, chain)["models"]
        self.links = [(f"{name}_{i}", self.model.getFrameId(name), *capsule(a, b, r))
                      for name, parts in geometry.items() for i, (a, b, r) in enumerate(parts)]
        self.rigid = [(b.name, coal.Box(*(2*b.half_extents)), b.axes, b.center, 0.)
                      for b in collision._camera_collision_geometry(np.eye(4), self.args, .055)]
        self.gripper = list(open_gripper_parts(self.args))
        self.rigid.extend((name, shape, np.eye(3), np.zeros(3), padding)
                          for name, shape, _, padding in self.gripper)
        self.gripper_points = np.concatenate([vertices for _, _, vertices, _ in self.gripper])
        self.self_model = _SelfCollisionModel(self.args)
        joints = {joint.get("name"): joint for joint in ET.parse(self.args.ik_urdf).getroot().findall("joint")}
        offset = lambda name: np.fromstring(joints[name].find("origin").get("xyz"), sep=" ")
        self.shoulder = offset("joint1") + offset("joint2")
        self.arm_reach = np.linalg.norm(offset("joint3")) + np.linalg.norm(offset("joint5"))
        self.wrist_offset = self.inverse_hand[:3, 3] - np.linalg.norm(offset("joint7")) * self.inverse_hand[:3, 2]
        self.seeds = [self.q0, (self.low + self.high) / 2,
                      *_all_joint_halton_seeds(20, self.low, self.high, LIMIT_MARGIN)]
        seed_source = ROOT / "artifacts/fixed_observation_ik_20261207/results.json"
        old = json.loads(seed_source.read_text())["candidates"]
        self.prior_seeds = np.deg2rad([row["exact"]["joints_deg"] for row in old if row["exact"]])
        self.prior_positions = np.asarray([self.state(q)[0] for q in self.prior_seeds])

    def state(self, q):
        pin.framesForwardKinematics(self.model, self.data, q)
        flange = self.data.oMf[self.tip]
        r, p = flange.rotation.copy(), flange.translation.copy()
        return p + r @ self.hand[:3, 3], r @ self.hand[:3, 2], r, p

    def camera_pose(self, q):
        p, _, rotation, _ = self.state(q)
        result = np.eye(4)
        result[:3, :3] = rotation @ self.hand[:3, :3]
        result[:3, 3] = p
        return result

    def camera_jacobian(self, q, rotation, axis):
        jac = pin.computeFrameJacobian(self.model, self.data, q, self.tip, pin.LOCAL_WORLD_ALIGNED)
        return (jac[:3] + np.cross(jac[3:].T, rotation @ self.hand[:3, 3]).T,
                np.cross(jac[3:].T, axis).T)

    def prism_gap(self, q, *, rigid_only=False, flange=None, all_parts=False):
        if flange is None:
            _, _, r, p = self.state(q)
        else:
            r, p = flange
        d = [(coal.distance(self.prism, self.prism_pose, shape, coal.Transform3s(r @ local, p + r @ off),
                            self.request, coal.DistanceResult()) - padding, name)
             for name, shape, local, off, padding in self.rigid]
        if not rigid_only:
            for name, idx, shape, local, off in self.links:
                link = self.data.oMf[idx]
                d.append((coal.distance(
                    self.prism, self.prism_pose, shape,
                    coal.Transform3s(link.rotation @ local, link.translation + link.rotation @ off),
                    self.request, coal.DistanceResult()), name))
        return d if all_parts else min(d)

    def check(self, q):
        if self.enforce_prism:
            gap, part = self.prism_gap(q)
            if gap < CLEARANCE:
                return False, gap, part, None
        else:
            self.state(q)
        kp = self.data.oMf[self.tip]
        lowest = np.min(self.plane.signed_height(self.gripper_points @ kp.rotation.T + kp.translation))
        if lowest < CLEARANCE:
            return False, float(lowest), "gripper_vs_table", None
        self_gap, pair = self.self_model.clearance(q)
        if self_gap < CLEARANCE:
            return False, float(self_gap), "/".join(pair), float(self_gap)
        if not self.enforce_prism:
            return True, float(lowest), "gripper_vs_table", float(self_gap)
        return True, float(gap), part, float(self_gap)

    def path(self, q, end_gap, end_self):
        delta = q - self.q0
        l2 = float(np.degrees(np.linalg.norm(delta)))
        count = max(2, int(np.ceil(np.max(np.abs(delta)) / PATH_STEP)) + 1)
        gap, part, self_gap = min(self.start_check[1], end_gap), None, min(self.start_check[3], end_self)
        if self.start_check[1] <= end_gap:
            part = self.start_check[2]
        for a in np.linspace(0, 1, count)[1:-1]:
            ok, distance, link, self_distance = self.check(collision.nero_async_joint_sample(self.q0, q, a))
            if not ok:
                return dict(status="path_blocked", l2_deg=l2, clearance_mm=distance*1000,
                            limiting_part=link, failed_fraction=float(a), samples=count)
            if distance < gap:
                gap, part = distance, link
            self_gap = min(self_gap, self_distance)
        return dict(status="direct",
                    l2_deg=l2, clearance_mm=gap*1000, limiting_part=part,
                    self_clearance_mm=self_gap*1000, samples=count)

    def witness(self, q, radius, target, *, exact=True):
        p, axis, flange_r, _ = self.state(q)
        offset = p - self.center
        position_error = np.linalg.norm(p - target)
        radius_error = abs(np.linalg.norm(offset) - radius)
        aim_error = angle_deg(axis, -offset)
        if radius_error > POSITION_TOLERANCE or aim_error > AIM_TOLERANCE:
            return None
        if exact and position_error > POSITION_TOLERANCE:
            return None
        reference = _look_at_camera_pose(p, self.center)[:3, :3]
        relative = reference.T @ (flange_r @ self.hand[:3, :3])
        return dict(
            position_m=p.tolist(), joints_deg=np.degrees(q).tolist(),
            radius_cm=float(np.linalg.norm(offset)*100),
            tilt_deg=float(np.degrees(np.arctan2(np.linalg.norm(offset[:2]), offset[2]))),
            azimuth_deg=float(np.degrees(np.arctan2(offset[1], offset[0])) % 360.),
            roll_deg=float(np.degrees(np.arctan2(relative[1, 0], relative[0, 0]))),
            aim_error_deg=aim_error, displacement_mm=float(position_error*1000),
            joint_margin_deg=float(np.degrees(np.min(np.minimum(q-self.low, self.high-q)))),
        )

    def nearest_seeds(self, target):
        nearest = np.argsort(np.linalg.norm(self.prior_positions-target, axis=1))[:8]
        return [self.q0, *self.prior_seeds[nearest], *self.seeds[1:]]

    def exact(self, radius_cm, tilt, azimuth, *, preferred=()):
        radius = radius_cm / 100
        u = direction(tilt, azimuth)
        p = self.center + radius*u
        row = dict(radius_cm=radius_cm, tilt_deg=tilt, azimuth_deg=azimuth, position_m=p.tolist(),
                   ik_found=False, endpoint=None, direct=None, raw_best=None,
                   rejected_reasons={}, proof=None)
        along = (p-self.shoulder) @ (-u)
        perp = np.linalg.norm(p-self.shoulder+along*u)
        lower = np.hypot(along+self.wrist_offset[2], perp-np.linalg.norm(self.wrist_offset[:2]))
        if lower > self.arm_reach + .0003:
            row["proof"] = "wrist_reach_bound"
        coords = self.table_axes.T @ (p-self.center)
        if (self.enforce_prism and np.all(np.abs(coords[:2]) < np.asarray(WORK_SIZE_M[:2])/2)
                and 0 < coords[2] < WORK_SIZE_M[2]):
            row["proof"] = "camera_origin_inside_prism"

        rejections = Counter()
        seen = []

        def consider(q):
            if q is None or any(np.linalg.norm(q-v) < .005 for v in seen):
                return False
            w = self.witness(q, radius, p)
            if w is None:
                return False
            seen.append(q)
            row["ik_found"] = True
            allowed, gap, part, self_gap = self.check(q)
            w.update(prism_clearance_mm=float(self.prism_gap(q)[0] * 1000), nearest_part=part)
            if row["raw_best"] is None or gap > row["raw_best"]["safety_gap_mm"]/1000:
                row["raw_best"] = dict(w, safety_gap_mm=gap*1000)
            if w["joint_margin_deg"] < np.degrees(LIMIT_MARGIN)-1e-5:
                rejections["joint_limit_margin"] += 1
                return False
            if not allowed:
                rejections[part] += 1
                return False
            w.update(self_clearance_mm=self_gap*1000, path=self.path(q, gap, self_gap))
            previous = row["endpoint"]
            def rank(x):
                return x["path"]["status"] != "direct", x["path"]["l2_deg"]
            if previous is None or rank(w) < rank(previous):
                row["endpoint"] = w
            if w["path"]["status"] == "direct":
                row["direct"] = w
                return True
            return False

        def residual(q):
            xyz, axis, _, _ = self.state(q)
            return np.r_[xyz-p,.25*(axis+u)]

        def jac(q):
            _, axis, r, _ = self.state(q)
            jp, jz = self.camera_jacobian(q, r, axis)
            return np.vstack((jp, .25*jz))

        if row["proof"] != "wrist_reach_bound":
            seeds = [*preferred, *self.nearest_seeds(p)]
            for q0 in seeds[:10 if not row["proof"] else 6]:
                q = least_squares(residual, np.clip(q0, *self.inner), jac=jac, bounds=self.inner,
                                  max_nfev=75, ftol=1e-8, xtol=1e-8, gtol=1e-8).x
                if consider(q):
                    break
            if not row["direct"] and not row["proof"]:
                base = _look_at_camera_pose(p, self.center)[:3,:3]
                rotations = base @ Rotation.from_euler("z", np.arange(-180, 180, 5), degrees=True).as_matrix()
                for k in np.argsort(-np.einsum("nij,ij->n", rotations, self.initial_rotation)):
                    r = rotations[k]
                    if np.linalg.norm(p + r @ self.wrist_offset-self.shoulder) > self.arm_reach+.00015:
                        continue
                    flange = r @ self.inverse_hand[:3,:3], p + r @ self.inverse_hand[:3,3]
                    if (self.enforce_prism and row["ik_found"]
                            and self.prism_gap(None, rigid_only=True, flange=flange)[0] < CLEARANCE-.0001):
                        continue
                    for seed in seeds[:3]:
                        if consider(self.trac.ik(flange[1], flange[0], np.clip(seed, *self.inner))):
                            break
                    if row["direct"]:
                        break
            if not row["ik_found"]:
                for seed in seeds[:7]:
                    bounds = (self.low,self.high)
                    q = least_squares(residual,np.clip(seed,*bounds),jac=jac,bounds=bounds,max_nfev=85).x
                    if consider(q) or row["ik_found"]:
                        break
        row["rejected_reasons"] = dict(rejections)
        return row

    def adjust(self, row, sources):
        radius = row["radius_cm"]/100
        u = direction(row["tilt_deg"],row["azimuth_deg"])
        target = self.center + radius*u

        def build(w):
            q = np.deg2rad(w["joints_deg"])
            delta = angle_deg(u,(np.asarray(w["position_m"])-self.center)/radius)
            return dict(w,direction_change_deg=delta, displacement_mm=float(np.linalg.norm(np.asarray(w["position_m"])-target)*1000))

        best = None
        best_direct = None
        def keep(w):
            nonlocal best, best_direct
            if (w["direction_change_deg"] > NEIGHBOR_LIMIT + .001
                    or not min(TILTS)-TILT_TOLERANCE <= w["tilt_deg"] <= max(TILTS)+TILT_TOLERANCE):
                return
            if best is None or w["direction_change_deg"] < best["direction_change_deg"]:
                best = w
            if w["path"]["status"] == "direct" and (best_direct is None or
                    w["direction_change_deg"] < best_direct["direction_change_deg"]):
                best_direct = w

        for src in sources[:8]:
            w = build(src)
            keep(w)
        # Refine the nearest archived safe branches at exactly the same radius.
        def eq(q):
            p,axis,_,_ = self.state(q)
            return 10*(p+radius*axis-self.center)
        def eq_jac(q):
            _,axis,r,_ = self.state(q)
            jp,jz = self.camera_jacobian(q,r,axis)
            return 10*(jp+radius*jz)
        def objective(q):
            p = self.state(q)[0]
            return 100*np.sum((p-target)**2)
        def objective_jac(q):
            p,axis,r,_ = self.state(q)
            return 200*(p-target) @ self.camera_jacobian(q,r,axis)[0]
        def gap(q):
            return self.prism_gap(q)[0]-.00505
        height_bounds = radius * np.cos(np.deg2rad([max(TILTS), min(TILTS)]))
        def tilt_range(q):
            height = self.state(q)[0][2]-self.center[2]
            return np.array([height-height_bounds[0], height_bounds[1]-height])
        constraints = [{"type":"eq","fun":eq,"jac":eq_jac},{"type":"ineq","fun":tilt_range}]
        if self.enforce_prism:
            constraints.append({"type":"ineq","fun":gap})
        for src in sources[:4]:
            w0 = build(src)
            if w0["direction_change_deg"] > 24.:
                continue
            q0 = np.deg2rad(src["joints_deg"])
            result = minimize(objective,q0,jac=objective_jac,bounds=list(zip(*self.inner)),method="SLSQP",
                              constraints=constraints,
                              options={"maxiter":48,"ftol":1e-9})
            q = result.x
            w = self.witness(q,radius,target,exact=False)
            if w is None or w["joint_margin_deg"] < np.degrees(LIMIT_MARGIN)-1e-5:
                continue
            w = build(w)
            if w["direction_change_deg"] > NEIGHBOR_LIMIT+.001:
                continue
            ok, distance, part, self_gap = self.check(q)
            if ok:
                w.update(prism_clearance_mm=distance*1000,nearest_part=part,self_clearance_mm=self_gap*1000,
                         path=self.path(q,distance,self_gap))
                keep(w)
        return best, best_direct


def do_exact(spec):
    return MODEL.exact(*spec)


def do_adjust(row):
    key = row["radius_cm"]
    u = direction(row["tilt_deg"],row["azimuth_deg"])
    sources = sorted(SOURCES[key], key=lambda w: -u @ (np.asarray(w["position_m"])-MODEL.center))
    best, direct = MODEL.adjust(row,sources)
    return row["grid_index"], best, direct


def diagnose_prism(row):
    result = dict(radius_cm=row["radius_cm"], tilt_deg=row["tilt_deg"], azimuth_deg=row["azimuth_deg"],
                  baseline=summarize(row)["selected_source"])
    if row["direct"]:
        return dict(result, cause="original_direct")
    if row["proof"] == "wrist_reach_bound":
        return dict(result, cause="wrist_reach_bound")

    preferred = [np.deg2rad(w["joints_deg"]) for w in (row["endpoint"], row["raw_best"]) if w]
    comparison = MODEL.exact(row["radius_cm"], row["tilt_deg"], row["azimuth_deg"], preferred=preferred)
    witness = comparison["direct"]
    if witness is None:
        if not comparison["ik_found"]:
            cause = "no_ik_found_without_prism"
        elif not comparison["endpoint"]:
            cause = "other_endpoint_block"
        else:
            cause = "other_path_block"
        return dict(result, cause=cause, other_rejections=comparison["rejected_reasons"],
                    counterfactual_path=(comparison["endpoint"]["path"] if comparison["endpoint"] else None))

    return dict(result, **compare_prism_route(witness))


def compare_prism_route(witness):
    # Replay the very same collision-checked route against the original prism.
    q = np.deg2rad(witness["joints_deg"])
    alphas = np.linspace(0., 1., witness["path"]["samples"])
    gaps = [MODEL.prism_gap(collision.nero_async_joint_sample(MODEL.q0, q, a)) for a in alphas]
    worst = min(range(len(gaps)), key=lambda i: gaps[i][0])
    blocked = [i for i, (gap, _) in enumerate(gaps) if gap < CLEARANCE]
    if not blocked:
        corrected = dict(witness, prism_clearance_mm=gaps[-1][0]*1000, nearest_part=gaps[-1][1])
        corrected["path"] = dict(witness["path"], clearance_mm=gaps[worst][0]*1000,
                                 limiting_part=gaps[worst][1])
        return dict(cause="recovered_with_prism", recovered=corrected)
    endpoint_gap, endpoint_part = gaps[-1]
    cause = "work_prism_at_endpoint" if endpoint_gap < CLEARANCE else "work_prism_along_path"
    limiting = len(gaps)-1 if cause == "work_prism_at_endpoint" else worst
    return dict(cause=cause, limiting_part=gaps[limiting][1],
                prism_clearance_mm=gaps[limiting][0]*1000, endpoint_clearance_mm=endpoint_gap*1000,
                first_prism_violation_fraction=float(alphas[blocked[0]]), without_prism=witness)


def diagnose_prism_neighbor(row):
    _, _, direct = do_adjust(row)
    return row["grid_index"], compare_prism_route(direct) if direct else None


def read_matching_grid(path, model, specs):
    cached = json.loads(path.read_text())
    rows = cached["results"]
    grid = [(row["radius_cm"],row["tilt_deg"],row["azimuth_deg"]) for row in rows]
    if (grid != specs or not np.allclose(cached["center_base_m"],model.center,atol=1e-8,rtol=0)
            or not np.allclose(cached["plane_base"],model.plane.to_list(),atol=1e-8,rtol=0)
            or not np.allclose(cached["initial_joints_deg"],np.degrees(model.q0),atol=1e-8,rtol=0)
            or cached["protected_size_xyz_m"] != list(WORK_SIZE_M)):
        raise ValueError("Cached exact grid differs from this workspace or initial pose")
    return rows


def summarize(row):
    exact, adjusted = row["endpoint"], row["adjusted"]
    available = row["direct"] or row["adjusted_direct"] or exact or adjusted
    return dict(radius_cm=row["radius_cm"],tilt_deg=row["tilt_deg"],azimuth_deg=row["azimuth_deg"],
                exact_ik=row["ik_found"],exact_safe_endpoint=exact is not None,exact_direct=row["direct"] is not None,
                exact_path_status=exact["path"]["status"] if exact else "",
                adjusted_endpoint=adjusted is not None,adjusted_direct=row["adjusted_direct"] is not None,
                selected_source=("exact_direct" if row["direct"] else "adjusted_direct" if row["adjusted_direct"]
                                 else "exact_endpoint" if exact else "adjusted_endpoint" if adjusted else "none"),
                actual_tilt_deg=available.get("tilt_deg") if available else None,
                actual_azimuth_deg=available.get("azimuth_deg") if available else None,
                actual_roll_deg=available.get("roll_deg") if available else None,
                direction_change_deg=available.get("direction_change_deg",0) if available else None,
                prism_clearance_mm=available.get("prism_clearance_mm") if available else None,
                path_clearance_mm=available["path"]["clearance_mm"] if available else None,
                joint_l2_deg=available["path"]["l2_deg"] if available else None,
                joints_deg=" ".join(f"{q:.6f}" for q in available["joints_deg"]) if available else "",
                failure=row["proof"] or "; ".join(row["rejected_reasons"]))


def main():
    global MODEL, SOURCES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="config/pipeline_orbbec.yaml")
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--jobs",type=int,default=8)
    parser.add_argument("--optical-center",action="store_true",help="Use the principal ray as the workspace origin")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reuse-exact",type=Path,help="Repeat only the neighbor search using a matching grid JSON")
    mode.add_argument("--diagnose-prism",type=Path,help="Compare missed exact views with the prism removed offline")
    cli = parser.parse_args()
    started = perf_counter()
    MODEL = Audit(cli.config,optical_center=cli.optical_center)
    MODEL.initial_rotation = MODEL.camera_pose(MODEL.q0)[:3,:3]
    MODEL.start_check = MODEL.check(MODEL.q0)
    if not MODEL.start_check[0]:
        raise ValueError(f"Configured initial position is inside a restricted region: {MODEL.start_check}")
    radii_cm = tuple(int(round(r*100)) for r in RADII_M)
    specs = list(product(radii_cm,TILTS,AZIMUTHS))
    print("center",MODEL.center.tolist(),"initial",MODEL.start_check,"combinations",len(specs),flush=True)
    if cli.diagnose_prism:
        baseline = read_matching_grid(cli.diagnose_prism,MODEL,specs)
        MODEL.enforce_prism = False
        MODEL.start_check = MODEL.check(MODEL.q0)
        with threadpool_limits(limits=1), mp.get_context("fork").Pool(cli.jobs) as workers:
            results = []
            for i, result in enumerate(workers.imap(diagnose_prism,baseline,chunksize=1),1):
                results.append(result)
                if i%96 == 0:
                    print(f"diagnosed {i}/{len(baseline)}",flush=True)
        SOURCES = {r:[] for r in radii_cm}
        for row, result in zip(baseline,results):
            witness = row["direct"] or result.get("without_prism") or result.get("recovered")
            if witness is not None:
                SOURCES[row["radius_cm"]].append(witness)
        pending = [row for row, result in zip(baseline,results)
                   if not (row["direct"] or row["adjusted_direct"] or result["cause"].startswith("work_prism")
                           or result["cause"] == "recovered_with_prism")]
        with threadpool_limits(limits=1), mp.get_context("fork").Pool(cli.jobs) as workers:
            for i, (index, result) in enumerate(workers.imap_unordered(diagnose_prism_neighbor,pending,chunksize=1),1):
                results[index]["neighbor"] = result or {"cause":"no_neighbor_direct_found_without_prism"}
                if i%80 == 0:
                    print(f"diagnosed neighbors {i}/{len(pending)}",flush=True)
        cli.out.mkdir(parents=True,exist_ok=False)
        (cli.out/"prism_diagnosis.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
        print("diagnosis", Counter(r["cause"] for r in results), f"{perf_counter()-started:.1f}s", flush=True)
        return
    with threadpool_limits(limits=1):
        if cli.reuse_exact:
            rows = read_matching_grid(cli.reuse_exact,MODEL,specs)
            for row in rows:
                row.update(adjusted=None,adjusted_direct=None)
                endpoint = row["endpoint"]
                if endpoint and endpoint["path"]["status"] == "above_l2_limit":
                    # The cached status was assigned only after all path samples passed geometry.
                    path = endpoint["path"]
                    if min(path["clearance_mm"], path["self_clearance_mm"]) < CLEARANCE*1000:
                        raise ValueError("Cached path did not meet the geometric clearance")
                    path["status"] = "direct"
                    row["direct"] = endpoint
        else:
            with mp.get_context("fork").Pool(cli.jobs) as workers:
                rows = []
                for i,row in enumerate(workers.imap(do_exact,specs,chunksize=1)):
                    row.update(grid_index=i,adjusted=None,adjusted_direct=None)
                    rows.append(row)
                    if (i+1)%96 == 0:
                        print(f"exact {i+1}/{len(specs)}",flush=True)
        SOURCES = {r:[row["endpoint"] for row in rows if row["radius_cm"]==r and row["endpoint"]] for r in radii_cm}
        pending = [row for row in rows if not row["direct"]]
        print("exact finished",Counter((r["ik_found"],r["endpoint"] is not None,r["direct"] is not None) for r in rows),
              "adjust pending",len(pending),flush=True)
        with mp.get_context("fork").Pool(cli.jobs) as workers:
            for count,(i,best,direct) in enumerate(workers.imap_unordered(do_adjust,pending,chunksize=1),1):
                row = rows[i]
                if direct and direct["displacement_mm"] <= POSITION_TOLERANCE*1000:
                    row.update(ik_found=True,endpoint=direct,direct=direct)
                    direct = None
                if best and best["displacement_mm"] <= POSITION_TOLERANCE*1000:
                    row["ik_found"] = True
                    if row["endpoint"] is None:
                        row["endpoint"] = best
                    best = None
                row.update(adjusted=best,adjusted_direct=direct)
                if count%80 == 0:
                    print(f"adjust {count}/{len(pending)}",flush=True)
    cli.out.mkdir(parents=True,exist_ok=False)
    flat = [summarize(row) for row in rows]
    with (cli.out/"candidate_grid.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    elapsed = perf_counter()-started
    report = dict(center_base_m=MODEL.center.tolist(),plane_base=MODEL.plane.to_list(),
                  projection_base=("initial optical axis" if cli.optical_center else "initial RGB image-center ray"),
                  center_pixel=MODEL.center_pixel,
                  intrinsics_source=str(MODEL.intrinsics_source) if MODEL.intrinsics_source else None,
                  initial_joints_deg=np.degrees(MODEL.q0).tolist(),initial_pose=MODEL.camera_pose(MODEL.q0).tolist(),
                  map_size_xyz_m=MAP_SIZE_M,protected_size_xyz_m=WORK_SIZE_M,table_axes=MODEL.table_axes.tolist(),
                  min_prism_clearance_mm=5.,min_self_clearance_mm=5.,min_joint_limit_margin_deg=1.5,
                  max_direct_l2_deg=None,neighbor_direction_limit_deg=NEIGHBOR_LIMIT,
                  neighbor_tilt_bounds_deg=[min(TILTS),max(TILTS)],
                  max_path_sample_joint_step_deg=float(np.degrees(PATH_STEP)),elapsed_s=elapsed,results=rows)
    (cli.out/"candidate_grid.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("completed",len(rows),Counter(r["selected_source"] for r in flat),f"{elapsed:.1f}s",flush=True)


if __name__ == "__main__":
    main()
