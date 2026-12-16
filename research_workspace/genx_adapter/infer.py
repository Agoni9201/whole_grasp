"""M2 paired generation with the original GenX sampling loop and scorer."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .data import load_scenes
from .frozen_genx import FrozenGenX, file_sha256
from .model import load_adapter
from .scripts.audit_compact import read_pose


def adapter_residual(genx, adapter, noisy, base, timestep, conditions, local_geometry, *, strength):
    if adapter.config.local_geo_dim:
        if local_geometry is None:
            raise ValueError("B1 inference requires scene evidence and gripper geometry")
        eps_query = base
        if adapter.config.local_geo_query_s1:
            eps_query = base + strength * adapter(noisy, base, timestep, conditions, global_only=True)
        features = local_geometry.query_step(genx, noisy, eps_query, timestep,
                                             normalized=adapter.config.local_geo_normalized)
        return adapter(noisy, base, timestep, conditions, features)
    return adapter(noisy, base, timestep, conditions)


@torch.inference_mode()
def sample(genx, scene, adapter, strength, seed, count, passes, *, require_nonzero=True, local_geometry=None):
    geometry = scene.geometry.to(genx.device).expand(count, -1)
    trace, poses, scores, initial, embeddings = [], [], [], [], []
    object_dim = adapter.config.scene_dim - geometry.shape[-1]

    def intervene(_module, inputs, base):
        observation, timestep, noisy = inputs
        step = int(timestep)
        if step == genx.identity["inference_steps"] - 1:
            initial.append(noisy.clone())
            embeddings.append(observation[0, :object_dim].clone())
        if strength == 0:
            trace.append({"timestep": step})
            return None
        conditions = torch.cat((observation[:, :object_dim], geometry), -1)
        residual = adapter_residual(genx, adapter, noisy, base, timestep, conditions, local_geometry,
                                    strength=strength)
        fused = base + strength * residual
        trace.append({"timestep": step, "base_rms": base.square().mean().sqrt(),
                      "residual_rms": residual.square().mean().sqrt(),
                      "applied_rms": (fused - base).square().mean().sqrt()})
        return fused

    generator = genx.generator
    original_count = generator.num_grasps_per_object
    points = scene.points.to(genx.device)
    device_ids = [genx.device.index] if genx.device.type == "cuda" else []
    started = perf_counter()
    handle = generator.diffusion_head.register_forward_hook(intervene)
    try:
        generator.num_grasps_per_object = count
        with torch.random.fork_rng(devices=device_ids):
            torch.manual_seed(seed)
            for _ in range(passes):
                output, _, _ = genx.model.infer({"points": points, "sweep_volume_open_and_mid": genx.volume})
                poses.append(output["grasps_pred"][0].cpu().numpy())
                scores.append(output["grasp_confidence"][0, :, 0].cpu().numpy())
    finally:
        handle.remove()
        generator.num_grasps_per_object = original_count
    expected_steps = list(range(genx.identity["inference_steps"] - 1, -1, -1))
    if [row["timestep"] for row in trace] != expected_steps * passes:
        raise RuntimeError("unexpected upstream denoising trajectory")
    trace = [{k: float(v) if torch.is_tensor(v) else v for k, v in row.items()} for row in trace]
    if strength and any(not np.isfinite(list(row.values())).all()
                        or (require_nonzero and row["applied_rms"] <= 0) for row in trace):
        raise RuntimeError("nonzero Adapter failed to produce a finite, nonzero step correction")
    transform = read_pose(scene.meta["T_base_genx_centered_camera"])
    matrices, confidence = np.concatenate(poses), np.concatenate(scores)
    if matrices.shape != (count * passes, 4, 4) or confidence.shape != (count * passes,):
        raise RuntimeError("unexpected candidate count or shape")
    if not np.isfinite(confidence).all() or np.any((confidence < 0) | (confidence > 1)):
        raise RuntimeError("score outside the discriminator's expected range")
    for matrix in matrices:
        read_pose(matrix)
    return transform @ matrices, confidence, torch.stack(initial), trace, perf_counter() - started, torch.stack(embeddings).cpu().tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--whole-grasp", type=Path, default=Path("whole-grasp"))
    parser.add_argument("--data", type=Path, help="Relocate the checkpoint's train/test directories under this root")
    parser.add_argument("--audit", type=Path, default=Path("genx_adapter/docs/M05_MANUAL_RECORDS.jsonl"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--split", choices=("train", "val", "test"), default="val",
                        help="Dataset split for Stage 1 and Stage 2 checkpoints")
    args = parser.parse_args()
    if args.seeds and len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be unique")
    if args.device == "cpu":
        torch.set_num_threads(2)
    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    adapter, meta = load_adapter(args.weights)
    folders = {}
    if meta["features"]["version"] == "stage1-1201":
        from .dataset_1201 import load_1201_splits
        from .energy_guidance import scene_folders

        cfg = meta.get("training", {})
        train_root = Path(cfg.get("train_root", "data/train1201"))
        test_root = Path(cfg.get("test_root", "data/test1201"))
        if args.data is not None:
            train_root, test_root = args.data / train_root.name, args.data / test_root.name
        train, val, test, features, _ = load_1201_splits(
            train_root, test_root, args.whole_grasp, expected_splits=meta.get("splits", {}),
            use_recorded_table_plane=meta["features"].get("use_recorded_table_plane", False))
        scenes = {"train": train, "val": val, "test": test}[args.split]
        if not scenes:
            parser.error(f"Empty {args.split} split. Check {train_root} and {test_root}.")
        folders = scene_folders(test_root if args.split == "test" else train_root)
    else:
        scenes, features = load_scenes(args.data or Path("data"), args.audit, args.whole_grasp)
    genx = FrozenGenX(args.whole_grasp / "third_party/GraspGenX", [s.meta for s in scenes], device)
    if meta["genx"] != genx.identity:
        raise ValueError("Adapter GenX identity or Scheduler configuration mismatch")
    if meta["features"] != features:
        raise ValueError("Adapter scene geometry or joint-normalization metadata mismatch")
    adapter.to(device)
    before = genx.frozen_state()
    results = []
    for scene in scenes:
        config = scene.meta["configuration"]
        seed = scene.meta["seed"]
        count = config["graspgenx_num_grasps"]
        topk = config["graspgenx_topk_per_pass"]
        passes = scene.meta["genx_model"]["sampler_passes"]
        local_geometry = None
        if adapter.config.local_geo_dim:
            from .local_geometry import LocalGeometry, capture_geometry

            env, obj, plane = capture_geometry(scene.meta, folders[scene.scene_id])
            local_geometry = LocalGeometry.from_scene(
                env, obj, scene.meta["T_base_camera"], scene.meta["T_base_genx_centered_camera"],
                plane, scene.meta["T_genx_asset_tcp"], scene.meta["pregrasp_offset_m"], device)
        # Warm the native kernels before timing any comparison group.
        sample(genx, scene, adapter, 0, seed, count, passes)
        for seed in args.seeds or [seed]:
            baseline_initial = None
            for strength in (0.0, 0.1, 0.5, 1.0):
                poses, scores, initial, trace, elapsed, embeddings = sample(
                    genx, scene, adapter, strength, seed, count, passes, local_geometry=local_geometry)
                if baseline_initial is None:
                    baseline_initial = initial
                else:
                    torch.testing.assert_close(initial, baseline_initial, atol=0, rtol=0)
                retained = set()
                for start in range(0, len(scores), count):
                    retained.update(start + i for i in np.argsort(-scores[start:start + count], kind="stable")[:topk])
                order = np.argsort(-scores, kind="stable")
                inverse = np.linalg.inv(read_pose(scene.meta["T_base_genx_centered_camera"]))
                pose_codes = genx.matrix_to_rt(torch.as_tensor(inverse @ poses, dtype=torch.float32),
                                               genx.identity["grasp_repr"], genx.identity["kappa"]).tolist()
                candidates = [{
                    "sample_index": int(i % count), "sampler_pass": int(i // count), "rank": rank,
                    "score": float(scores[i]), "pose_code": pose_codes[i], "pose_base_asset": poses[i].tolist(), "retained_by_topk": i in retained,
                } for rank, i in enumerate(order, 1)]
                results.append({"scene_id": scene.scene_id, "object_class": getattr(scene, "object_class", scene.meta.get("object_id")),
                                "strength": strength, "seed": seed, "generation_seconds": elapsed,
                                "object_embeddings": embeddings, "scene_geometry": scene.geometry.tolist(),
                                "q_generation_start_rad": scene.meta["q_generation_start"]["value_rad"],
                                "initial_noise_equal": True, "trace": trace, "candidates": candidates})
                print(f"{results[-1]['object_class']} seed={seed} λ={strength}: "
                      f"{len(candidates)} candidates, {len(trace)} denoising calls", flush=True)
    if genx.frozen_state() != before:
        raise RuntimeError("frozen GenX state changed during M2 inference")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"weights_sha256": file_sha256(args.weights), "genx_state_sha256": before,
                                      "runs": results}, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
