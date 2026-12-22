"""Observed evidence for ranking only. Never admits a trajectory or sends a command."""
from dataclasses import replace
import numpy as np

from . import perception_evidence as ev
from .types import PlanNotExecutable


def score_target(object_base_m, plane, asset_base, raw):
    """Return raw confidence combined with visible target stability, without a motion bonus."""
    points = np.asarray(object_base_m, float)
    a = np.asarray(asset_base, float)
    plane = np.asarray(plane, float)
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points) or a.shape != (4, 4)
            or plane.shape != (4,) or not np.isclose(np.linalg.norm(plane[:3]), 1., atol=1e-5)
            or not all(np.isfinite(x).all() for x in (points, a, plane, raw))):
        raise ValueError("Invalid pose, plane, point cloud or score")
    x, y, z = ((points - a[:3, 3]) @ a[:3, :3]).T
    mask = (abs(x) < .05) & (abs(y) < .022) & (z > .071) & (z < .1413)
    pads = []
    for sign in (-1, 1):
        side = mask & (sign * x > .001)
        if side.sum() < 5:
            break
        patch = side & (sign * x >= np.quantile(sign * x[side], .90) - .0015)
        pads.append((np.median(x[patch]), np.median(z[patch])))
    depth = balance = .5
    if len(pads) == 2:
        depth = np.clip((.1413 - max(v[1] for v in pads)) * 1000 / 15, 0., 1.)
        balance = np.clip((28 - abs(sum(v[0] for v in pads)) * 1000) / 20, 0., 1.)
    tilt = np.degrees(np.arccos(np.clip(-plane[:3] @ a[:3, 2], -1, 1)))
    stable = .45 * depth + .30 * np.clip(1 - tilt / 60, 0, 1) + .25 * balance
    return float((.4 * raw + .5 * stable) / .9)


def view_scores(geometry, evidence):
    """Score already screened views. Geometry and normalized contact visibility are per view."""
    g, a = (np.asarray(v, float) for v in (geometry, evidence))
    if (g.ndim != 1 or not g.size or g.shape != a.shape or not np.isfinite([g, a]).all()
            or (g < 0).any() or (a < 0).any() or (a > 1).any()):
        raise ValueError("Invalid paired gains")
    return .3 * g / max(g.max(), 1e-9) + .7 * a


def rank_native(rows, target, plane, camera, environment, asset_tcp, args):
    """Keep every safe candidate. Clearance uses observed gripper sweep to delay interference."""
    if environment is not None:
        from .graspgenx_integration import open_gripper_vertices_tcp
        from scipy.spatial import cKDTree
        vertices = open_gripper_vertices_tcp(args)
        tree = cKDTree(environment)
        distance = float(args.pregrasp_offset)
        offsets = np.linspace(0., distance, max(2, int(np.ceil(distance / .004)) + 1))
    for row in rows:
        pose = camera @ np.asarray(row["pose_camera"])
        if environment is None:
            priority = score_target(target, plane, pose, float(row["score"]))
        else:
            tcp = pose @ asset_tcp
            mesh = vertices @ tcp[:3, :3].T + tcp[:3, 3]
            hit = any(np.isfinite(tree.query(mesh - d * tcp[:3, 0],
                                             distance_upper_bound=.004)[0]).any() for d in offsets)
            row["experiment_sweep_risk"] = hit
            priority = float(row["score"]) - 2. * hit
        row["experiment_priority"] = priority
    rows.sort(key=lambda r: (-r["experiment_priority"], r["index"]))


def endpoint_screen(arm, args):
    """Use a single solver seed per endpoint. An unresolved result affects observation only."""
    from .ik_solver import _solve_ik_for_flange_pose
    from .transforms import _as_pose_list, _make_T_from_pose
    tool_to_flange = np.linalg.inv(_make_T_from_pose(args.tcp_offset))

    def solve(pose, q):
        try:
            return _solve_ik_for_flange_pose(
                arm, _as_pose_list(pose @ tool_to_flange), args, "experiment_nbv",
                current_joints_override=np.asarray(q).copy(), quiet=True, seed_limit=1)
        except PlanNotExecutable:
            return None

    def reachable(row, q):
        if solve(row.T_base_pregrasp_tcp, q) is not None:
            return True
        end = solve(row.T_base_tcp, q)
        return end is not None and solve(row.T_base_pregrasp_tcp, end) is not None

    return reachable


def rank_views(ranked, candidates, snapshot, target, scene, history, current, reachable,
               *, grazing_start_deg=55.0, grazing_end_deg=75.0, grazing_min_weight=1.0):
    """Score known-safe observation hypotheses, leaving later view verification intact."""
    from scipy.spatial import cKDTree
    from .probabilistic_nbv.visibility import grazing_reliability
    details = dict(reason=snapshot.reason, selected=[], raw=snapshot.raw_count,
                   filtered=snapshot.filtered_count, rejected_ik=0)
    if not snapshot.ready and snapshot.reason not in (
            "no_inference_candidates", "no_candidates_passed_geometry", "no_candidates_above_score_threshold"):
        raise RuntimeError(f"Experiment observation failed: {snapshot.reason}")
    if not ranked or not snapshot.ready:
        return ranked, details
    poses = {v.candidate_id: v for v in candidates}
    env = scene[cKDTree(target).query(scene)[0] > .005]
    env = env[ev.representatives(env, .004)] if len(env) else env
    scores = np.zeros(len(ranked))
    for row in snapshot.selected:
        if not reachable(row, current):
            details["rejected_ik"] += 1
            continue
        evidence = ev.contact_evidence(row.T_base_tcp, target, np.empty((0, 3)), history)
        prefix = "target" if len(evidence["target_points"]) else "contact"
        points, normals, weights = (evidence[f"{prefix}_{k}"] for k in ("points", "normals", "weights"))
        if not len(points):
            continue
        details["selected"].append(row.candidate_index)
        for i, option in enumerate(ranked):
            view = poses[option.candidate_id]
            gain = ev.visible_validation_gain(view.T_base_cam, points, normals, weights, env,
                                              intrinsics=history[-1].intrinsics)
            if gain > 0:
                scores[i] += row.score * gain * (1. if reachable(row, view.joints_rad) else .5)
        if len(details["selected"]) == 4:
            break
    if scores.max() <= 0:
        details["reason"] = "no_visible_reachable_evidence"
        return ranked, details
    grazing = np.array([
        grazing_reliability(
            float(poses[v.candidate_id].tilt_deg),
            start_deg=grazing_start_deg, end_deg=grazing_end_deg, min_weight=grazing_min_weight,
        )
        for v in ranked
    ], dtype=float)
    geometry = np.array([v.total_gain for v in ranked])
    evidence = scores / scores.max()
    gain = view_scores(geometry, evidence) * grazing
    details.update(reason="candidate_evidence", scores=[
        dict(id=v.candidate_id, geometry=float(g), evidence=float(e),
             grazing_weight=float(gw), combined=float(x))
        for v, g, e, gw, x in zip(ranked, geometry, evidence, grazing, gain)])
    result = [replace(v, total_gain=float(value)) for v, value in zip(ranked, gain)]
    return tuple(sorted(result, key=lambda r: (-r.total_gain, r.candidate_id))), details
