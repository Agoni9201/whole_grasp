"""Offline paired CAD/endpoint-IK metrics for an M2 generation file."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation
import trimesh

from .frozen_genx import file_sha256
from .scripts.audit_compact import load_chain, pose, read_capture, read_pose, replay


def table_clearance(grasp, vertices, height, pregrasp):
    # Canonical approach is +Z. The open gripper moves at fixed orientation.
    approach = grasp[:3, 2]
    if np.ndim(height) == 1:
        # A1 supplies the base-frame plane [nx, ny, nz, d] instead of a scalar z.
        plane = np.asarray(height)
        n = plane[:3]
        contact = (vertices @ (grasp[:3, :3].T @ n)).min() + grasp[:3, 3] @ n + plane[3]
        return float(contact + min(0., -pregrasp * (approach @ n)))
    contact_clearance = float(np.min(vertices @ grasp[2, :3]) + grasp[2, 3] - height)
    pre_clearance = contact_clearance - pregrasp * approach[2]
    return float(min(contact_clearance, pre_clearance))


def audit_candidate(item):
    row, vertices, chain, asset_to_tip, seed, height, margin, pregrasp = item
    started = perf_counter()
    grasp = read_pose(row["pose_base_asset"])
    clearance = table_clearance(grasp, vertices, height, pregrasp)
    table_pass = clearance >= margin
    geom_seconds = perf_counter() - started
    ik = replay(chain, grasp @ asset_to_tip, seed, "q_generation_start")
    return {
        **row, "min_open_mesh_table_clearance_m": clearance, "table_contact": clearance <= 0,
        "table_pass": table_pass, "ik": ik,
        "direct_full_path": "unknown" if table_pass else "table_rejected",
        "table_seconds": geom_seconds, "endpoint_ik_seconds": perf_counter() - started - geom_seconds,
    }


def geometry_context(meta, whole_grasp):
    config = meta["configuration"]
    identity = meta["configuration_files"]["ik_urdf"]
    urdf = whole_grasp / identity["path"].split("/whole-grasp/", 1)[1]
    if file_sha256(urdf) != identity["sha256"]:
        raise ValueError("evaluation URDF does not match capture")
    chain = load_chain(urdf, config["ik_base_link"], config["ik_tip_link"])
    asset = whole_grasp / "third_party/GraspGenX/assets/x_grippers" / meta["gripper_model"]
    vertices = trimesh.load_mesh(asset / "coll_mesh.obj", process=False).vertices
    offset = config["tcp_offset"]
    asset_to_tip = read_pose(meta["T_genx_asset_tcp"]) @ np.linalg.inv(pose(offset[:3], offset[3:]))
    seed = np.asarray(meta["q_generation_start"]["value_rad"])
    return (vertices, chain, asset_to_tip, seed, meta["table_height_m"],
            meta["required_table_clearance_m"], meta["pregrasp_offset_m"])


def angles(a, b):
    return np.degrees(Rotation.from_matrix(a.swapaxes(-2, -1) @ b).magnitude())


def summarize(run, candidates, baseline):
    by_sample = sorted(candidates, key=lambda r: (r["sampler_pass"], r["sample_index"]))
    matrices = np.array([r["pose_base_asset"] for r in by_sample])
    reference = np.array([r["pose_base_asset"] for r in baseline])
    scores = np.array([r["score"] for r in candidates])
    paired_t = 1000 * np.linalg.norm(matrices[:, :3, 3] - reference[:, :3, 3], axis=1)
    paired_r = angles(matrices[:, :3, :3], reference[:, :3, :3])
    pair = np.triu_indices(len(matrices), k=1)
    rot = matrices[:, :3, :3]
    return {
        "scene": run["object_class"], "lambda": run["strength"], "n": len(candidates),
        "table_contacts": sum(r["table_contact"] for r in candidates),
        "table_rejected": sum(not r["table_pass"] for r in candidates),
        "endpoint_ik_pass": sum(r["ik"]["status"] == "pass" for r in candidates),
        "table_and_endpoint_ik_pass": sum(r["table_pass"] and r["ik"]["status"] == "pass" for r in candidates),
        "full_path_verified_pass": 0,
        "full_path_unknown": sum(r["direct_full_path"] == "unknown" for r in candidates),
        "top1_direct_full_path": candidates[0]["direct_full_path"],
        "top1_endpoint_ik": candidates[0]["ik"]["status"],
        "top1_ranked_sample": [candidates[0]["sampler_pass"], candidates[0]["sample_index"]],
        "score_mean": float(scores.mean()), "score_min": float(scores.min()), "score_max": float(scores.max()),
        "paired_translation_median_mm": float(np.median(paired_t)),
        "paired_translation_p95_mm": float(np.quantile(paired_t, .95)),
        "paired_rotation_median_deg": float(np.median(paired_r)),
        "paired_rotation_p95_deg": float(np.quantile(paired_r, .95)),
        "candidate_diversity_translation_median_mm": float(np.median(pdist(matrices[:, :3, 3])) * 1000),
        "candidate_diversity_rotation_median_deg": float(np.median(angles(rot[pair[0]], rot[pair[1]]))),
        "mean_table_and_endpoint_ik_ms": 1000 * float(np.mean([
            r["table_seconds"] + r["endpoint_ik_seconds"] for r in candidates
        ])),
        "generation_seconds": run["generation_seconds"],
        "applied_rms_range": [min(r["applied_rms"] for r in run["trace"]),
                              max(r["applied_rms"] for r in run["trace"])] if run["strength"] else [0, 0],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--whole-grasp", type=Path, default=Path("whole-grasp"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    generation = json.loads(args.generation.read_text())
    captures = {}
    for archive in sorted(args.data.glob("*/scene_*.zip")):
        meta = json.loads(read_capture(archive)["scene_meta.json"])
        captures[meta["scene_id"]] = geometry_context(meta, args.whole_grasp)
    baseline = {}
    summaries, evaluated = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for run in generation["runs"]:
            scene_id = run["scene_id"]
            key = (scene_id, run["seed"])
            context = captures[scene_id]
            rows = list(pool.map(audit_candidate, ((row, *context) for row in run["candidates"]), chunksize=8))
            if run["strength"] == 0:
                baseline[key] = sorted(rows, key=lambda r: (r["sampler_pass"], r["sample_index"]))
            summaries.append(summarize(run, rows, baseline[key]))
            summaries[-1]["seed"] = run["seed"]
            evaluated.append({"scene_id": scene_id, "seed": run["seed"], "lambda": run["strength"], "candidates": rows})
            print(json.dumps(summaries[-1]), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    result = {
        "endpoint_ik": "M0.5 bounded SciPy URDF solve with q_generation_start",
        "path_scope": "table-rejected can rule out the fixed CAD approach; remaining full-arm paths unverified",
        "timing_scope": "table and endpoint IK per candidate under the same worker count; excludes full planning",
        "runs": summaries,
    }
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (args.output / "candidate_checks.json").write_text(json.dumps(evaluated, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
