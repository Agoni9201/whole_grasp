"""Paired 20-step evaluation of both adapters with and without geometric guidance."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace
import warnings

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
import torch

from .dataset_1201 import load_1201_splits
from .energy_guidance import (GuidanceStep, ONLINE_GUIDANCE, OnlineGraspEnergy, SceneEnergyContext,
                              clean_estimate, guidance_descent, guided_noise_step, scene_folders)
from .eval_stage1 import summarize
from .evaluate_m2 import angles, audit_candidate, geometry_context
from .frozen_genx import FrozenGenX, file_sha256
from .infer import adapter_residual, sample
from .local_geometry import LocalGeometry, capture_geometry
from .model import load_adapter
from .round2 import write_json


def sample_mode(genx, scene, adapter, strength, seed, energy_ctx, cfg, *, local_geometry=None):
    sampler_args = dict(count=64, passes=2, local_geometry=local_geometry)
    if energy_ctx is None:
        return sample(genx, scene, adapter, strength, seed, **sampler_args)[:2]

    geometry = scene.geometry.to(genx.device)
    obj_dim = adapter.config.scene_dim - geometry.numel()
    teacher = ONLINE_GUIDANCE
    step = GuidanceStep(teacher.eta_pos, teacher.eta_rot, teacher.clip_pos, teacher.clip_rot, teacher.pivot_mode)

    @torch.inference_mode(False)
    def intervene(_module, inputs, base):
        obs, timestep, x_s = inputs
        cond = torch.cat((obs[:, :obj_dim], geometry.expand(len(x_s), -1)), dim=-1)
        with torch.no_grad():
            eps = base + strength * adapter_residual(genx, adapter, x_s, base, timestep, cond, local_geometry,
                                                     strength=strength)
        if isinstance(energy_ctx, SceneEnergyContext):
            return guided_noise_step(x_s, eps, timestep, energy_ctx, genx, cfg)
        if not teacher.s_min <= int(timestep) <= teacher.s_max:
            return eps
        x0, alpha = clean_estimate(genx, x_s, eps, timestep)

        def energy(pose, _):
            return energy_ctx(pose, local_geometry.field.penetration)

        improved, _, _ = guidance_descent(x0, energy, genx, step, energy_ctx.tcp_local)
        return (x_s - alpha.sqrt() * improved) / (1 - alpha).sqrt()

    # This hook owns the fused prediction. The native sampler's zero-strength
    # hook only observes the trajectory, preserving its RNG and scoring path.
    with genx.generator.diffusion_head.register_forward_hook(intervene):
        return sample(genx, scene, adapter, 0., seed, **sampler_args)[:2]


def evaluate_candidates(poses, scores, cad, surface, workers):
    retained = np.argsort(-scores.reshape(2, 64), kind="stable")[:, :20] + np.array([[0], [64]])
    retained = retained.ravel()
    rows = (({"pose_base_asset": p}, *cad) for p in poses)
    checks = workers.map(audit_candidate, rows, chunksize=8)
    flags = np.array([(r["table_pass"], r["ik"]["status"] == "pass") for r in checks])
    flags = np.column_stack((flags, flags.all(axis=1)))
    top = poses[retained]
    i, j = np.triu_indices(len(top), 1)
    distances, _ = surface.query(top[:, :3, 3])
    return (flags.sum(axis=0), flags[retained].sum(axis=0), 1000 * pdist(top[:, :3, 3]),
            angles(top[i, :3, :3], top[j, :3, :3]), 1000 * distances)


def summarize_group(runs):
    result = summarize([r[:4] for r in runs])
    result["top40"]["mean_grasp_to_object_surface_mm"] = float(np.concatenate([r[4] for r in runs]).mean())
    return result


def report(rows):
    lines = ["# Stage 2 offline evaluation", "",
             "Each scene and seed uses two paired 64-grasp, 20-step passes. "
             "Top-40 retains the 20 highest discriminator scores from each pass.", "",
             "CAD checks full-mesh contact and pregrasp table clearance. IK checks endpoint feasibility. "
             "Joint requires both checks to pass. Δt and ΔR are pooled median within-run pairwise distances. "
             "Surface distance is the mean distance from each retained grasp origin to its nearest captured object point.",
             "", "| Split | Mode | λ | CAD 128 | IK 128 | Joint 128 | CAD 40 | IK 40 | Joint 40 "
             "| Δt (mm) | ΔR (°) | Surface distance (mm) |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        rates = [row[pool][key] for pool in ("all128", "top40")
                 for key in ("table_pass_rate", "endpoint_ik_pass_rate", "joint_pass_rate")]
        top = row["top40"]
        cells = [row["split"], row["mode"], f"{row['lambda']:g}", *(f"{r:.1%}" for r in rates),
                 f"{top['translation_diversity_median_mm']:.2f}", f"{top['rotation_diversity_median_deg']:.2f}",
                 f"{top['mean_grasp_to_object_surface_mm']:.2f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1", type=Path, required=True)
    parser.add_argument("--stage2", type=Path, required=True)
    parser.add_argument("--allow-different-stage1", action="store_true", help="Explicit cross-base comparison")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", choices=["val", "test"], default=["val", "test"])
    parser.add_argument("--lambdas", nargs="+", type=float, default=[0.75, 1.])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--eta-pos", type=float)
    parser.add_argument("--eta-rot", type=float)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device("cuda:0" if args.device == "cuda" else args.device)
    stage1, meta1 = load_adapter(args.stage1)
    stage2, meta2 = load_adapter(args.stage2)
    stage1_sha = file_sha256(args.stage1)
    parent = meta2.get("stage1_sha256")
    if parent and parent != stage1_sha and not args.allow_different_stage1:
        parser.error("Stage 1 differs from the Stage 2 training base. Use --allow-different-stage1 for a cross-base comparison.")
    if not parent:
        warnings.warn("No Stage 1 hash recorded in this checkpoint. Training base cannot be verified.")
    cfg = SimpleNamespace(**meta2["training"])
    locked = meta2.get("teacher", {}).get("version") == "online-v2"
    if locked:
        recorded = meta2["teacher"]
        current = asdict(ONLINE_GUIDANCE)
        missing = current.keys() - recorded.keys()
        changed = [k for k in current if k in recorded and recorded[k] != current[k]]
        if missing or changed:
            warnings.warn(f"Using current Teacher v2. Missing checkpoint fields: {sorted(missing)}, "
                          f"different fields: {changed}. Historical guidance is not verified.")
        cfg.eta_pos, cfg.eta_rot = ONLINE_GUIDANCE.eta_pos, ONLINE_GUIDANCE.eta_rot
        if args.eta_pos not in (None, cfg.eta_pos) or args.eta_rot not in (None, cfg.eta_rot):
            parser.error("Teacher v2 evaluation uses the locked guidance gains")
    if args.eta_pos is not None:
        cfg.eta_pos = args.eta_pos
    if args.eta_rot is not None:
        cfg.eta_rot = args.eta_rot
    whole_grasp = Path(cfg.whole_grasp)
    # Stage 2 records train/val only. Its verified parent also records the test IDs.
    expected = dict(meta1.get("splits", {})) if parent == stage1_sha else {}
    expected.update(meta2.get("splits", {}))
    _, val, test, features, _ = load_1201_splits(cfg.train_root, cfg.test_root, whole_grasp,
                                                expected_splits=expected)
    scenes = {split: {"val": val, "test": test}[split] for split in args.splits}
    if not all(scenes.values()):
        parser.error("Empty evaluation split. Check the checkpoint dataset roots.")
    if set(meta1.get("splits", {}).get("train", ())).intersection(s.scene_id for v in scenes.values() for s in v):
        parser.error("Evaluation scenes overlap Stage 1 training data.")
    genx = FrozenGenX(whole_grasp / "third_party/GraspGenX", [s.meta for group in scenes.values() for s in group],
                      device)
    for adapter, meta in ((stage1, meta1), (stage2, meta2)):
        if genx.identity != meta["genx"] or features != meta["features"] or adapter.config.scene_dim != 596:
            raise ValueError("Adapter GenX or conditioning features differ from the evaluation captures")
        adapter.to(device).eval().requires_grad_(False)

    groups = defaultdict(list)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as workers:
        for split, group in scenes.items():
            folders = scene_folders(cfg.test_root if split == "test" else cfg.train_root)
            for scene in group:
                folder = folders[scene.scene_id]
                cad = geometry_context(scene.meta, whole_grasp)
                local_geometry = None
                if locked or stage2.config.local_geo_dim:
                    env, obj, plane = capture_geometry(scene.meta, folder)
                    world = np.asarray(scene.meta["T_base_genx_centered_camera"])
                    tcp, pre = scene.meta["T_genx_asset_tcp"], scene.meta["pregrasp_offset_m"]
                    local_geometry = LocalGeometry.from_scene(env, obj, scene.meta["T_base_camera"], world,
                                                              plane, tcp, pre, device)
                if locked:
                    gripper = scene.meta["gripper_model"]
                    mesh = whole_grasp / "third_party/GraspGenX/assets/x_grippers" / gripper / "coll_mesh.obj"
                    energy = OnlineGraspEnergy.from_scene(mesh, obj, world, plane, tcp, pre,
                                                         scene.meta["required_table_clearance_m"], device,
                                                         obstacle_field=local_geometry.field)
                else:
                    energy = SceneEnergyContext.from_scene(scene.meta, folder, whole_grasp, device,
                                                           obstacle_mode=getattr(cfg, "obstacle_mode", "unsigned_points"))
                surface = cKDTree(np.load(folder / "object_points.npy"))
                for seed in args.seeds:
                    for strength in args.lambdas:
                        modes = [("baseline", stage1, None)] if strength == 0 else [
                            ("stage1", stage1, None), ("stage2", stage2, None),
                            ("stage1_guided", stage1, energy), ("stage2_guided", stage2, energy)]
                        for mode, adapter, ctx in modes:
                            poses, scores = sample_mode(genx, scene, adapter, strength, seed, ctx, cfg,
                                                        local_geometry=local_geometry)
                            groups[split, mode, strength].append(evaluate_candidates(poses, scores, cad, surface, workers))
                print(f"{split} {scene.scene_id} complete", flush=True)

    rows = [{"split": split, "mode": mode, "lambda": strength, **summarize_group(runs)}
            for (split, mode, strength), runs in groups.items()]
    write_json(args.output / "eval_summary.json", {
        "stage1_sha256": stage1_sha, "stage2_sha256": file_sha256(args.stage2),
        "eta_pos": cfg.eta_pos, "eta_rot": cfg.eta_rot,
        "seeds": args.seeds, "scenes": {k: [s.scene_id for s in v] for k, v in scenes.items()},
        "steps": genx.identity["inference_steps"], "passes": 2, "per_pass": 64, "top_per_pass": 20,
        "by_split_mode_lambda": rows})
    (args.output / "EVAL_REPORT.md").write_text(report(rows))


if __name__ == "__main__":
    main()
