#!/usr/bin/env python3
"""Headless GraspGenX worker for one measured or MGPC proposal cloud."""

import argparse
import json
import random
import sys
import time
import hashlib
from contextlib import nullcontext
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GENX = ROOT / "third_party/GraspGenX"
sys.path.insert(0, str(GENX))
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--request", type=Path)
    command.add_argument("--check", action="store_true", help="Check CUDA and checkpoint configuration without loading weights")
    args = parser.parse_args()
    import torch
    from graspgenx.utils.checkpoint_io import load_model_cfg

    checkpoint = GENX / "ext/graspgenx_checkpoints/release"
    cfg = load_model_cfg(str(checkpoint / "gen"), str(checkpoint / "dis"))
    if not torch.cuda.is_available():
        raise RuntimeError("GraspGenX requires CUDA in the worker Python environment")
    if args.check:
        for path in (cfg.eval.gen_checkpoint, cfg.eval.dis_checkpoint):
            if Path(path).stat().st_size < 1000:
                raise ValueError(f"Invalid GraspGenX checkpoint: {path}")
        return

    request = json.loads(args.request.read_text())
    gripper_name = request.get("gripper_name", "nero_2f_85")
    if gripper_name not in ("nero_2f_85", "nero_2f_100"):
        raise ValueError(f"Unsupported Nero gripper asset: {gripper_name}")
    from graspgenx.grasp_server import GraspGenXSampler
    from graspgenx.samplers import run_planner_on_object
    from graspgenx.x_grippers import resolve_gripper_info
    from tools.check_graspgenx_table import assess_table

    seed = int(request["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    points = np.load(request["input_npy"], allow_pickle=False)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 100 or not np.isfinite(points).all():
        raise ValueError("invalid nonempty Nx3 proposal cloud")
    sampler = GraspGenXSampler(cfg, gripper_name, assets_dir=str(GENX / "assets"))
    center = points.mean(axis=0)
    adapter = None
    generator = sampler.model.grasp_generator
    if request.get("adapter"):
        from tools.genx_adapter_inference import DenoisingAdapter
        adapter = DenoisingAdapter(generator, cfg, request, GENX, ROOT / "genx_adapter")
    training_meta = None
    training_outputs = []
    if "training_object_path" in request:
        from omegaconf import OmegaConf
        training_meta = dict(release="GraspGenX ext/graspgenx_checkpoints/release",
            data_config=OmegaConf.to_container(cfg.data, resolve=True),
            diffusion=OmegaConf.to_container(cfg.diffusion, resolve=True),
            discriminator=OmegaConf.to_container(cfg.discriminator, resolve=True),
            checkpoints={name: dict(path=str(path), bytes=path.stat().st_size,
                mtime_ns=path.stat().st_mtime_ns) for name, path in (
                ("generator", Path(cfg.eval.gen_checkpoint)), ("discriminator", Path(cfg.eval.dis_checkpoint)))},
            source_sha256={str(path.relative_to(GENX)): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (GENX / "graspgenx/models/generator.py", GENX / "graspgenx/models/discriminator.py")},
            torch_version=torch.__version__, same_input_all_passes=True, sampler_passes=0)
        training_meta.update(grasp_repr=generator.grasp_repr, kappa=generator.kappa,
            model_output_pose="T_camera_asset (asset points to camera); recovered centering; metres",
            effective_schedulers={name: dict(getattr(generator, name).config)
                for name in ("noise_scheduler", "noise_scheduler_pos", "noise_scheduler_rot")
                if hasattr(generator, name)},
            inference_steps=generator.num_diffusion_iters_eval)
        first_digest = []

    if training_meta is not None or adapter is not None:
        def observe_model_points(model_points, inner_center):
            origin = center + inner_center.detach().cpu().numpy()
            if adapter is not None:
                adapter.begin_pass(origin)
            if training_meta is None:
                return
            value = model_points.detach().cpu().numpy().astype(np.float32)
            digest = hashlib.sha256(value.tobytes()).hexdigest()
            training_meta["sampler_passes"] += 1
            if not first_digest:
                np.save(request["training_object_path"], value, allow_pickle=False)
                first_digest.append(digest)
                training_meta["model_input_origin_camera_m"] = origin.tolist()
            elif first_digest[0] != digest:
                training_meta["same_input_all_passes"] = False

        sampler.training_observer = observe_model_points

    if training_meta is not None or request.get("inspect_all_candidates"):
        raw_origins = []

        def observe_raw_outputs(grasps, confidence, inner_center):
            local_origin = inner_center.detach().cpu().numpy()
            raw_origins.append(center + local_origin)
            value = grasps.detach().cpu().numpy().copy()
            value[:, :3, 3] += local_origin
            # Match the normal path's float32 inner-centering then float64
            # outer-centering, so provenance matching does not need a loose
            # spatial tolerance between very close grasps.
            value = value.astype(np.float64)
            value[:, :3, 3] += center
            value[:, 3, :] = [0., 0., 0., 1.]
            training_outputs.append((value, confidence.detach().cpu().numpy().copy()))

        sampler.training_output_observer = observe_raw_outputs
    if training_meta is not None or adapter is not None:
        from real_nero_grasp.genx_training_log import write_json
        write_json(request["training_ready_path"], {"ready_monotonic": time.monotonic()})
        waiting = time.monotonic()
        while not Path(request["training_release_path"]).exists():
            if time.monotonic() - waiting > float(request.get("training_state_timeout_s", 30.)):
                raise RuntimeError("compact recorder did not acknowledge generation state")
            time.sleep(.01)
        if adapter is not None:
            adapter.set_scene(json.loads(Path(request["training_release_path"]).read_text()))
        if training_meta is not None:
            training_meta["generation_started_monotonic"] = time.monotonic()
    started = time.perf_counter()
    with adapter.installed() if adapter is not None else nullcontext():
        poses, scores, tags, _ = run_planner_on_object(
            (points - center).astype(np.float32), sampler,
            planner="diffusion", grasp_threshold=-1.0,
            num_grasps=int(request["num_grasps"]),
            topk_num_grasps=int(request["topk_per_pass"]),
        )
    generation_seconds = time.perf_counter() - started
    poses = np.asarray(poses, dtype=float).reshape(-1, 4, 4)
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if len(poses) != len(scores) or not len(scores) or not np.isfinite(poses).all() or not np.isfinite(scores).all():
        raise RuntimeError("GraspGenX produced no valid candidates")
    poses[:, :3, 3] += center
    gripper = resolve_gripper_info(gripper_name, str(GENX / "assets"))
    vertices = np.asarray(gripper.collision_mesh.vertices, dtype=float)
    if len(vertices) < 100:
        raise RuntimeError("Nero collision mesh is missing or empty")
    table = assess_table(
        poses, scores, vertices, np.asarray(request.get("T_table_camera", request["T_base_camera"]), dtype=float),
        table_z=float(request["table_z"]), margin=float(request["table_margin"]),
        pregrasp_offset=float(request["pregrasp_offset"]),
    )
    ranking = sorted(range(len(scores)), key=lambda index: -scores[index])
    payload = {
        "source": f"GraspGenX diffusion, {gripper_name}",
        "seed": seed, "input_points": len(points),
        "candidate_count": len(scores),
        "table_safe_count": sum(row["table_safe"] for row in table),
        "candidates": [
            {"index": int(index), "pose_camera": poses[index].tolist(),
             "score": float(scores[index]), "branch": tags[index],
             **table[index]}
            for index in ranking
        ],
    }
    if adapter is not None:
        payload["adapter"] = dict(adapter.metadata(), generation_seconds=generation_seconds)
    if training_meta is not None or request.get("inspect_all_candidates"):
        # Record pre-top-k poses without checking poses discarded by the sampler.
        from real_nero_grasp.genx_training_log import all_raw_candidates
        raw = payload["training_raw_candidates"] = all_raw_candidates(training_outputs, payload["candidates"])
        if adapter is not None or request.get("inspect_all_candidates"):
            from graspgenx.utils.transformations import matrix_to_rt
            centered = np.asarray([row["pose_camera"] for row in raw], dtype=np.float32)
            centered[:, :3, 3] -= np.asarray([raw_origins[row["sampler_pass"]] for row in raw])
            with torch.inference_mode():
                codes = matrix_to_rt(torch.from_numpy(centered), generator.grasp_repr, generator.kappa)
            for row, pose_code in zip(raw, codes.tolist()):
                row["pose_genx_centered_code"] = pose_code
    if request.get("inspect_all_candidates"):
        payload["generation_seconds"] = generation_seconds
        raw = payload["training_raw_candidates"]
        raw_table = assess_table(np.asarray([r["pose_camera"] for r in raw]),
            np.asarray([r["score"] for r in raw]), vertices, np.asarray(request.get("T_table_camera", request["T_base_camera"])),
            table_z=float(request["table_z"]), margin=float(request["table_margin"]),
            pregrasp_offset=float(request["pregrasp_offset"]))
        for row, clearance in zip(raw, raw_table):
            row.update({key: value for key, value in clearance.items() if key not in ("index", "score")})
    if training_meta is not None:
        training_meta["raw_before_topk_count"] = len(payload["training_raw_candidates"])
        training_meta["planner_returned_count"] = len(scores)
        training_meta["table_check_scope"] = "all" if request.get("inspect_all_candidates") else "retained_by_sampler_topk"
        training_meta["generation_seconds"] = generation_seconds
        payload["training_metadata"] = training_meta
    output = Path(request["output_json"])
    output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(f"[graspgenx] inferred {len(scores)}; table-safe {payload['table_safe_count']}", flush=True)


if __name__ == "__main__":
    main()
