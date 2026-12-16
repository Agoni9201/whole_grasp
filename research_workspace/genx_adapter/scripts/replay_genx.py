"""Exercise the unmodified upstream diffusion and discriminator without robot I/O."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random
import sys
from unittest.mock import patch

import numpy as np
import torch

from audit_compact import centered_points, read_capture, read_pose


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--genx-root", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--model-input-cpu", action="store_true",
                        help="Run the original models on the reconstructed model-input array on CPU.")
    args = parser.parse_args()
    if args.repeat < 2:
        parser.error("--repeat must be at least 2")
    if not args.model_input_cpu and not torch.cuda.is_available():
        raise RuntimeError("upstream GenX requires CUDA")

    sys.path.insert(0, str(args.genx_root.resolve()))
    from graspgenx.grasp_server import GraspGenXSampler
    from graspgenx.models.grasp_gen import GraspGen
    from graspgenx.samplers import run_planner_on_object
    from graspgenx.utils.checkpoint_io import load_model_cfg
    from graspgenx.x_grippers import resolve_gripper_info

    files = read_capture(args.capture)
    meta = json.loads(files["scene_meta.json"])
    model_meta = meta["genx_model"]
    base_points = np.load(BytesIO(files["object_points.npy"]), allow_pickle=False)
    transform = read_pose(meta["T_base_genx_centered_camera"])
    centered = centered_points(base_points, transform)
    genx_root = args.genx_root.resolve()
    release = genx_root / "ext/graspgenx_checkpoints/release"
    cfg = load_model_cfg(
        str(release / "gen"), str(release / "dis"),
        gen_pth=Path(model_meta["checkpoints"]["generator"]["path"]).name,
        dis_pth=Path(model_meta["checkpoints"]["discriminator"]["path"]).name,
    )
    assets = str(genx_root / "assets")
    num_grasps = int(meta["configuration"]["graspgenx_num_grasps"])
    topk = int(meta["configuration"]["graspgenx_topk_per_pass"])
    if args.model_input_cpu:
        if {cfg.diffusion.gripper_backbone, cfg.discriminator.gripper_backbone} != {"sweep_volume_v2"}:
            raise ValueError("CPU model-input check supports the capture's sweep_volume_v2 configuration")
        torch.set_num_threads(2)
        model = GraspGen.from_config(cfg.diffusion, cfg.discriminator).eval()
        model.load_state_dict(cfg.eval.gen_checkpoint, cfg.eval.dis_checkpoint)
        model.grasp_generator.num_grasps_per_object = num_grasps
        gripper = resolve_gripper_info(meta["gripper_model"], assets)
        volume = np.concatenate([gripper.sweep_volume, gripper.sweep_volume_mid]).astype(np.float32)
        points = torch.from_numpy(centered[None])
        volume = torch.from_numpy(volume[None])

        def sample():
            poses, scores = [], []
            with torch.inference_mode():
                for _ in range(model_meta["sampler_passes"]):
                    output, _, _ = model.infer({"points": points, "sweep_volume_open_and_mid": volume})
                    conf = output["grasp_confidence"][0, :, 0].numpy()
                    indices = np.argsort(-conf, kind="stable")[:topk]
                    poses.append(output["grasps_pred"][0].numpy()[indices])
                    scores.append(conf[indices])
            return np.concatenate(poses), np.concatenate(scores)
    else:
        sampler = GraspGenXSampler(cfg, meta["gripper_model"], assets_dir=assets)
        model = sampler.model

        def sample():
            poses, scores, _, _ = run_planner_on_object(
                centered.copy(), sampler, planner="diffusion", grasp_threshold=-1.0,
                num_grasps=num_grasps, topk_num_grasps=topk,
            )
            return poses, scores

    counts = []
    candidates = []
    for _ in range(args.repeat):
        seed = meta["seed"]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if not args.model_input_cpu:
            torch.cuda.manual_seed_all(seed)
        scorer = model.grasp_discriminator
        with patch.object(scorer, "infer", wraps=scorer.infer) as score_call:
            poses, scores = sample()
        scores = scores.reshape(-1)
        if (score_call.call_count == 0 or len(poses) != model_meta["planner_returned_count"]
                or len(poses) != len(scores) or not np.isfinite(poses).all()
                or not np.all((scores >= 0) & (scores <= 1))):
            raise RuntimeError("invalid upstream baseline result")
        for matrix in poses:
            read_pose(matrix)
        ranking = np.argsort(-scores, kind="stable")
        counts.append(score_call.call_count)
        candidates.append((transform @ poses[ranking], scores[ranking]))

    poses, scores = candidates[0]
    position_error = max(float(np.max(np.abs(p[:, :3, 3] - poses[:, :3, 3])))
                         for p, _ in candidates[1:])
    matrix_error = max(float(np.max(np.abs(p - poses))) for p, _ in candidates[1:])
    score_error = max(float(np.max(np.abs(s - scores))) for _, s in candidates[1:])
    result = {
        "scope": ("upstream GraspGen.infer on CPU, reconstructed model-consumed input"
                  if args.model_input_cpu else
                  "upstream public diffusion planner on CUDA, reconstructed compact input"),
        "capture_equivalence": "not_verified",
        "centered_input_sha256_matches_capture": sha256(centered.tobytes()).hexdigest()
        == meta["object_points"]["model_centered_points_sha256"],
        "scene_id": meta["scene_id"],
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device": "cpu" if args.model_input_cpu else torch.cuda.get_device_name(),
        "seed": meta["seed"],
        "discriminator_calls_per_repeat": counts,
        "repeat_max_abs_translation_m": position_error,
        "repeat_max_abs_matrix": matrix_error,
        "repeat_max_abs_score": score_error,
        "same_input_repeat_pass": matrix_error <= 1e-5 and score_error <= 1e-5,
        "pose_base_asset": poses.tolist(),
        "genx_score": scores.tolist(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in {"pose_base_asset", "genx_score"}}, indent=2))
    if not result["same_input_repeat_pass"]:
        raise SystemExit("same-input repeat exceeded the configured numerical tolerance")


if __name__ == "__main__":
    main()
