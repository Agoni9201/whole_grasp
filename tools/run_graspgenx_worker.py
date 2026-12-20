#!/usr/bin/env python3
"""Headless GraspGenX worker for measured or MGPC proposal clouds."""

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


def table_first_candidates(sample_pass, score_table, center, top_k):
    """Select native grasps after table screening each of two sampling passes."""
    selected = []
    summaries = []
    next_index = 0
    for pass_index in range(2):
        poses, scores, _tags, _ = sample_pass()
        poses = np.asarray(poses, dtype=float).reshape(-1, 4, 4).copy()
        scores = np.asarray(scores, dtype=float).reshape(-1)
        if len(poses) != len(scores) or not np.isfinite(poses).all() or not np.isfinite(scores).all():
            raise RuntimeError("GraspGenX produced invalid poses or scores")
        poses[:, :3, 3] += center
        table = score_table(poses, scores)
        ranked = sorted(range(len(scores)), key=lambda index: -scores[index])
        safe = [index for index in ranked if table[index]["table_safe"]]
        native = safe[:top_k]
        # Keep the table-rejected seeds from the former score shortlist for
        # local repair. They cannot enter the native IK queue.
        repair = [index for index in ranked[:top_k] if not table[index]["table_safe"]]
        for index in native + repair:
            selected.append(dict(
                table[index], index=next_index + index, sampler_pass=pass_index,
                pose_camera=poses[index].tolist(), branch="diff",
            ))
        summaries.append(dict(
            sampler_pass=pass_index, sampled=len(scores), table_safe=len(safe),
            native_retained=len(native), refinement_seeds=len(repair),
        ))
        next_index += len(scores)
    return sorted(selected, key=lambda row: (-row["score"], row["index"])), summaries


def main():
    worker_started = time.monotonic()
    parser = argparse.ArgumentParser()
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--request", type=Path)
    command.add_argument("--check", action="store_true", help="Check CUDA and checkpoint configuration without loading weights")
    command.add_argument("--preload", action="store_true", help="Load once, then read one request JSON path from stdin")
    parser.add_argument("--gripper-name", choices=("nero_2f_85", "nero_2f_100"), default="nero_2f_100")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--persistent", action="store_true", help="Serve sequential preload requests until stdin closes")
    parser.add_argument("--preload-ready", type=Path)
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

    request = None if args.preload else json.loads(args.request.read_text())
    gripper_name = args.gripper_name if args.preload else request.get("gripper_name", "nero_2f_85")
    if gripper_name not in ("nero_2f_85", "nero_2f_100"):
        raise ValueError(f"Unsupported Nero gripper asset: {gripper_name}")
    from graspgenx.grasp_server import GraspGenXSampler
    seed = args.seed if args.preload else int(request["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    def load_points(value):
        points = np.load(value["input_npy"], allow_pickle=False)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 100 or not np.isfinite(points).all():
            raise ValueError("invalid nonempty Nx3 proposal cloud")
        return points

    if request is not None:
        points = load_points(request)
    model_started = time.monotonic()
    sampler = GraspGenXSampler(cfg, gripper_name, assets_dir=str(GENX / "assets"))
    torch.cuda.synchronize()
    model_load_seconds = time.monotonic() - model_started
    preload_ready = time.monotonic()
    if args.preload:
        if args.preload_ready is None:
            raise ValueError("--preload requires --preload-ready")
        from real_nero_grasp.genx_training_log import write_json
        write_json(args.preload_ready, dict(ready_monotonic=preload_ready,
            startup_seconds=preload_ready-worker_started, model_load_seconds=model_load_seconds,
            gripper_name=gripper_name, seed=seed, persistent=args.persistent))
        print(f"[graspgenx][preload] ready in {preload_ready-worker_started:.3f}s", flush=True)
    cache = {}
    def generate(request, points, index):
        try:
            _generate(request, points, sampler, cfg, gripper_name, seed, args.preload,
                      preload_ready-worker_started if index == 1 else 0.,
                      model_load_seconds if index == 1 else 0., cache, index)
        finally:
            sampler.training_observer = None
            sampler.training_output_observer = None

    if not args.preload:
        return generate(request, points, 1)

    # Match the post-construction random state of a fresh seeded worker on each call.
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all()
    for index, line in enumerate(sys.stdin, 1):
        message = json.loads(line)
        request = json.loads(Path(message["request_json"]).read_text())
        if request.get("gripper_name", "nero_2f_85") != gripper_name or int(request["seed"]) != seed:
            raise ValueError("Preloaded GenX gripper/seed does not match request")
        random.setstate(rng[0])
        np.random.set_state(rng[1])
        torch.set_rng_state(rng[2])
        torch.cuda.set_rng_state_all(rng[3])
        generate(request, load_points(request), index)
        if not args.persistent:
            return
        sys.stdout.flush()
        sys.stderr.flush()
        write_json(message["done"], {"index": index})


def _generate(request, points, sampler, cfg, gripper_name, seed, preloaded,
              startup_seconds, model_load_seconds, cache, index):
    import torch
    from graspgenx.samplers import run_planner_on_object
    from graspgenx.x_grippers import resolve_gripper_info
    from tools.check_graspgenx_table import assess_table

    request_received = time.monotonic()
    center = points.mean(axis=0)
    adapter = None
    generator = sampler.model.grasp_generator
    legacy_adapter = False
    if request.get("adapter"):
        from genx_adapter.experiment import LEGACY_MODELS
        legacy_adapter = request["adapter"]["model"] in LEGACY_MODELS
        if legacy_adapter:
            from tools.genx_legacy_inference import DenoisingAdapter
        else:
            from tools.genx_adapter_inference import DenoisingAdapter
        adapter = DenoisingAdapter(generator, cfg, request, GENX, ROOT / "genx_adapter", cache=cache)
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
            if legacy_adapter:
                adapter.begin_pass(origin)
            elif adapter is not None:
                adapter.begin_pass(origin, model_points.detach().cpu().numpy())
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

    record_raw_outputs = training_meta is not None or request.get("inspect_all_candidates")
    if record_raw_outputs:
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
    gripper = resolve_gripper_info(gripper_name, str(GENX / "assets"))
    vertices = np.asarray(gripper.collision_mesh.vertices, dtype=float)
    if len(vertices) < 100:
        raise RuntimeError("Nero collision mesh is missing or empty")

    def score_table(poses, scores):
        return assess_table(
            poses, scores, vertices,
            np.asarray(request.get("T_table_camera", request["T_base_camera"]), dtype=float),
            table_z=float(request["table_z"]), margin=float(request["table_margin"]),
            pregrasp_offset=float(request["pregrasp_offset"]),
        )

    model_points = (points - center).astype(np.float32)
    num_grasps = int(request["num_grasps"])
    top_k = int(request["topk_per_pass"])
    table_first = bool(request.get("table_first_two_pass", False))

    def single_sampling_pass():
        observed = len(training_outputs)
        result = run_planner_on_object(
            model_points, sampler, planner="diffusion", grasp_threshold=-1.0,
            num_grasps=num_grasps, topk_num_grasps=None, diffusion_max_tries=1,
        )
        if record_raw_outputs and len(training_outputs) == observed:
            # Preserve the pass number of any subsequent nonempty round.
            training_outputs.append((np.empty((0, 4, 4)), np.empty(0)))
            raw_origins.append(None)
        return result

    started = time.perf_counter()
    with adapter.installed() if adapter is not None else nullcontext():
        if table_first:
            candidates, table_first_passes = table_first_candidates(
                single_sampling_pass, score_table, center, top_k,
            )
        else:
            poses, scores, tags, _ = run_planner_on_object(
                model_points, sampler, planner="diffusion", grasp_threshold=-1.0,
                num_grasps=num_grasps, topk_num_grasps=top_k,
            )
    generation_seconds = time.perf_counter() - started
    if not table_first:
        poses = np.asarray(poses, dtype=float).reshape(-1, 4, 4)
        scores = np.asarray(scores, dtype=float).reshape(-1)
        if len(poses) != len(scores) or not np.isfinite(poses).all() or not np.isfinite(scores).all():
            raise RuntimeError("GraspGenX produced invalid poses or scores")
        poses[:, :3, 3] += center
        table = score_table(poses, scores)
        ranking = sorted(range(len(scores)), key=lambda index: -scores[index])
        candidates = [
            {"index": int(index), "pose_camera": poses[index].tolist(),
             "score": float(scores[index]), "branch": tags[index], **table[index]}
            for index in ranking
        ]
    if not candidates:
        raise RuntimeError("GraspGenX produced no valid candidates")
    payload = {
        "source": f"GraspGenX diffusion, {gripper_name}",
        "seed": seed, "input_points": len(points),
        "candidate_count": len(candidates),
        "table_safe_count": sum(row["table_safe"] for row in candidates),
        "candidates": candidates,
    }
    if table_first:
        payload["table_first_passes"] = table_first_passes
        print(f"[graspgenx][table-first] {table_first_passes}", flush=True)
    if adapter is not None:
        payload["adapter"] = dict(adapter.metadata(), generation_seconds=generation_seconds)
        if not legacy_adapter:
            payload["obstacle_sdf_source"] = adapter.obstacle_sdf_source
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
    if request.get("inspect_all_candidates") or (table_first and record_raw_outputs):
        payload["generation_seconds"] = generation_seconds
        raw = payload["training_raw_candidates"]
        raw_table = score_table(
            np.asarray([r["pose_camera"] for r in raw]), np.asarray([r["score"] for r in raw]),
        )
        for row, clearance in zip(raw, raw_table):
            row.update({key: value for key, value in clearance.items() if key not in ("index", "score")})
    if training_meta is not None:
        training_meta["raw_before_topk_count"] = len(payload["training_raw_candidates"])
        training_meta["planner_returned_count"] = len(candidates)
        training_meta["table_check_scope"] = (
            "all" if table_first or request.get("inspect_all_candidates") else "retained_by_sampler_topk"
        )
        if table_first:
            training_meta["table_first_passes"] = table_first_passes
        training_meta["generation_seconds"] = generation_seconds
        payload["training_metadata"] = training_meta
        training_meta.update(worker_preloaded=preloaded,
            worker_model_load_seconds=model_load_seconds,
            worker_startup_seconds=startup_seconds,
            worker_request_seconds=time.monotonic()-request_received)
    payload["worker_timing"] = dict(preloaded=preloaded, request_index=index,
        model_reused=index > 1, adapter_reused=bool(adapter and adapter.reused),
        startup_seconds=startup_seconds, model_load_seconds=model_load_seconds,
        request_seconds=time.monotonic()-request_received)
    output = Path(request["output_json"])
    output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(f"[graspgenx] inferred {len(candidates)}; table-safe {payload['table_safe_count']}", flush=True)


if __name__ == "__main__":
    main()
