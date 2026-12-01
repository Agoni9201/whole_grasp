"""Read-only boundary for the audited upstream GenX release."""
from copy import deepcopy
from hashlib import file_digest, sha256
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch


WEIGHTS = {
    "generator": ("gen", "epoch_736.pth", "8b55f31cdb8340a573b4df27b027c15cff326bd6debcb389bf631d2aaab7ac44"),
    "discriminator": ("dis", "epoch_1056.pth", "cbf3f3bdb2e4c03fca8486ed24de0e6a8a859e6bd22bce2f1434a610335abd3e"),
}


def zero_residual_prediction(prediction, residual):
    """Require exact no-op behavior at the Adapter boundary, independently of encoder jitter."""
    if not torch.isfinite(prediction).all() or not torch.isfinite(residual).all():
        raise RuntimeError("non-finite prediction or residual during zero-output check")
    if torch.count_nonzero(residual).item():
        raise RuntimeError("zero-initialized adapter produced a nonzero residual")
    fused = prediction + residual
    if not torch.equal(fused, prediction):
        raise RuntimeError("zero Adapter changed the original noise prediction")
    return fused


def zero_output_comparison(baseline, enabled, native_repeats=()):
    """Bound full-pipeline differences using measured native repeats only when needed.

    Exact zero fusion is checked separately at every denoising step. This comparison
    covers two independent encoder/scorer executions, whose CUDA reductions can differ.
    No independent-pipeline difference above 5e-5 is accepted.
    """
    strict_atol, hard_cap, jitter_multiplier = 1e-5, 5e-5, 2.0
    records = {}
    for index, label in enumerate(("pose", "score")):
        reference, actual = baseline[index], enabled[index]
        torch.testing.assert_close(actual, reference, atol=float("inf"), rtol=0, equal_nan=False)
        if not torch.isfinite(reference).all() or not torch.isfinite(actual).all():
            raise RuntimeError(f"{label}: non-finite zero-output comparison")
        error = float((reference - actual).abs().max())
        jitter = 0.0
        natives = [baseline, *native_repeats]
        for i, first in enumerate(natives):
            for second in natives[i + 1:]:
                torch.testing.assert_close(second[index], first[index], atol=float("inf"), rtol=0, equal_nan=False)
                if not torch.isfinite(second[index]).all():
                    raise RuntimeError(f"{label}: non-finite native repeat")
                jitter = max(jitter, float((first[index] - second[index]).abs().max()))
        tolerance = min(hard_cap, max(strict_atol, jitter_multiplier * jitter))
        if jitter > hard_cap or error > tolerance:
            raise AssertionError(f"{label} zero-output mismatch: max_abs={error:.9g}, "
                                 f"native_repeat_max_abs={jitter:.9g}, allowed={tolerance:.9g}, "
                                 f"hard_cap={hard_cap:.9g}")
        records.update({f"{label}_max_abs": error, f"{label}_native_repeat_max_abs": jitter,
                        f"{label}_effective_atol": tolerance})
    return {**records, "atol": strict_atol, "hard_cap_atol": hard_cap,
            "native_repeat_count": len(native_repeats), "jitter_multiplier": jitter_multiplier,
            "calibrated_cuda_repeat_check": bool(native_repeats)}


def file_sha256(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


class FrozenGenX:
    def __init__(self, root: Path, captures, device):
        root = root.resolve()
        self.device = device
        release = root / "ext/graspgenx_checkpoints/release"
        weight_hashes = {}
        for label, (folder, name, digest) in WEIGHTS.items():
            path = release / folder / name
            weight_hashes[label] = file_sha256(path)
            if weight_hashes[label] != digest or any(
                Path(m["genx_model"]["checkpoints"][label]["path"]).name != name
                for m in captures
            ):
                raise ValueError(f"{label}: checkpoint differs from the M0 audit")
        source_hashes = {
            source: file_sha256(root / source) for source in captures[0]["genx_model"]["source_sha256"]
        }
        if any(m["genx_model"]["source_sha256"] != source_hashes for m in captures):
            raise ValueError("local GenX generator/discriminator code differs from capture")
        if any(m["gripper_model"] != "nero_2f_100" or m["opening_m"] != 0.1 for m in captures):
            raise ValueError("M1 expects the audited Nero 100 mm gripper")
        asset_folder = root / "assets/x_grippers/nero_2f_100"
        asset_hashes = {
            name: file_sha256(asset_folder / name)
            for name in ("config.json", "gripper.urdf", "points.json", "coll_mesh.obj")
        }
        if asset_hashes["config.json"] != "d581a4fecb8876708eaa042b34f3951eb38405f9890506d3887ac223794fea27":
            raise ValueError("GenX conditioning asset differs from the M0 audit")

        sys.path.insert(0, str(root))
        from graspgenx.models.grasp_gen import GraspGen
        from graspgenx.utils.checkpoint_io import load_model_cfg
        from graspgenx.utils.transformations import matrix_to_rt, rt_to_matrix
        from graspgenx.x_grippers import resolve_gripper_info

        cfg = load_model_cfg(str(release / "gen"), str(release / "dis"),
                             gen_pth=WEIGHTS["generator"][1], dis_pth=WEIGHTS["discriminator"][1])
        model = GraspGen.from_config(cfg.diffusion, cfg.discriminator)
        model.load_state_dict(cfg.eval.gen_checkpoint, cfg.eval.dis_checkpoint)
        self.model = model.requires_grad_(False).eval().to(device)
        self.generator = model.grasp_generator
        g = self.generator
        actual = (g.grasp_repr, g.output_dim, g.kappa, g.object_backbone, g.gripper_backbone,
                  g.pose_repr, g.num_object_dim, g.num_gripper_dim, g.grid_size,
                  g.compositional_schedular, g.num_diffusion_iters_eval)
        if actual != ("r3_so3", 6, 3.27, "ptv3vanilla", "sweep_volume_v2", "mlp",
                      512, 512, 0.01, True, 20):
            raise ValueError(f"unexpected released GenX configuration: {actual}")
        scheduler_configs = {}
        for name in ("noise_scheduler_pos", "noise_scheduler_rot"):
            scheduler = getattr(g, name)
            effective = {k: v for k, v in dict(scheduler.config).items() if not k.startswith("_")}
            for capture in captures:
                if effective != capture["genx_model"]["effective_schedulers"][name]:
                    raise ValueError(f"{name} differs from audited capture")
            scheduler_configs[name] = effective
        # Diffusers 0.11.1 may move alphas_cumprod in add_noise. Keep reverse-sampling
        # scheduler instances owned by upstream untouched by the training forward process.
        self.pos = deepcopy(g.noise_scheduler_pos)
        self.rot = deepcopy(g.noise_scheduler_rot)
        self.matrix_to_rt = matrix_to_rt
        self.rt_to_matrix = rt_to_matrix
        gripper = resolve_gripper_info("nero_2f_100", str(root / "assets"))
        sweep = np.concatenate([gripper.sweep_volume, gripper.sweep_volume_mid]).astype(np.float32)
        self.volume = torch.from_numpy(sweep[None]).to(device)
        commit = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip() if (root / ".git").exists() else None
        self.identity = {
            "commit": commit,
            "source_sha256": source_hashes,
            "checkpoint_sha256": weight_hashes,
            "checkpoint_names": {name: details[1] for name, details in WEIGHTS.items()},
            "config_sha256": {folder: file_sha256(release / folder / "config.yaml") for folder in ("gen", "dis")},
            "asset_sha256": asset_hashes,
            "gripper": "nero_2f_100", "opening_m": 0.1, "grasp_repr": g.grasp_repr,
            "kappa": g.kappa, "grid_size_m": g.grid_size, "inference_steps": g.num_diffusion_iters_eval,
            "effective_schedulers": scheduler_configs,
            "point_input": "reconstructed model-consumed centered camera XYZ, then native kappa and PTv3 formatting",
        }

    @torch.no_grad()
    def training_batch(self, clean, observation, conditions, timesteps, eps):
        parts = (self.pos.add_noise(clean[:, :3], eps[:, :3], timesteps),
                 self.rot.add_noise(clean[:, 3:], eps[:, 3:], timesteps))
        for scheduler, part, target, noise in zip(
            (self.pos, self.rot), parts, clean.split(3, dim=-1), eps.split(3, dim=-1), strict=True
        ):
            alpha = scheduler.alphas_cumprod[timesteps, None]
            torch.testing.assert_close(part, alpha.sqrt() * target + (1 - alpha).sqrt() * noise,
                                       atol=1e-7, rtol=0)
        noisy = torch.cat(parts, dim=-1)
        prediction = self.generator.diffusion_head(observation, timesteps, noisy)
        return noisy, prediction, timesteps, conditions, eps - prediction

    def frozen_state(self):
        if any(module.training for module in self.model.modules()):
            raise RuntimeError("a GenX module has left eval mode")
        if any(p.requires_grad or p.grad is not None for p in self.model.parameters()):
            raise RuntimeError("a GenX parameter is trainable or has gradients")
        fingerprints = {}
        for name, module in (("generator", self.generator), ("discriminator", self.model.grasp_discriminator)):
            digest = sha256()
            for key, tensor in module.state_dict().items():
                digest.update(f"{key}|{tensor.dtype}|{tuple(tensor.shape)}\n".encode())
                digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
            fingerprints[name] = digest.hexdigest()
        return fingerprints

    @torch.no_grad()
    def prepare_scene(self, scene, adapter, seed, count=16):
        """Cache an actual native embedding and verify zero-output parity."""
        adapter.eval()
        g = self.generator
        calls = 0
        cached_observation = None
        baseline_steps, enabled_steps = [], []
        baseline_initial = None
        geometry = scene.geometry.to(self.device)[None]

        def capture_observation(_head, args, _eps_base):
            nonlocal cached_observation, baseline_initial
            baseline_steps.append(int(args[1]))
            if cached_observation is None:
                observation = args[0]
                if observation.shape != (count, 1024):
                    raise ValueError("unexpected GenX observation shape")
                cached_observation = observation[:1].clone()
                baseline_initial = args[2].clone()

        def zero_residual(_head, args, eps_base):
            nonlocal calls
            observation, timestep, x_t = args
            enabled_steps.append(int(timestep))
            if calls == 0:
                torch.testing.assert_close(x_t, baseline_initial, atol=0, rtol=0)
            torch.testing.assert_close(observation, cached_observation.expand_as(observation),
                                       atol=1e-5, rtol=1e-5)
            conditions = torch.cat((observation[:, :512], geometry.expand(len(x_t), -1)), dim=-1)
            delta = adapter(x_t, eps_base, timestep, conditions)
            fused = zero_residual_prediction(eps_base, delta)
            calls += 1
            return fused

        original_count = g.num_grasps_per_object
        outputs = []
        native_repeats = []
        def native_run():
            device_ids = [self.device.index] if self.device.type == "cuda" else []
            with torch.random.fork_rng(devices=device_ids):
                torch.manual_seed(seed)
                result, _, _ = self.model.infer({
                    "points": scene.points.to(self.device),
                    "sweep_volume_open_and_mid": self.volume,
                })
                return result["grasps_pred"].clone(), result["grasp_confidence"].clone()

        try:
            g.num_grasps_per_object = count
            for enabled in (False, True):
                handle = g.diffusion_head.register_forward_hook(zero_residual if enabled else capture_observation)
                try:
                    outputs.append(native_run())
                finally:
                    handle.remove()
            expected_steps = list(range(self.identity["inference_steps"] - 1, -1, -1))
            if baseline_steps != expected_steps or enabled_steps != expected_steps:
                raise RuntimeError("zero parity did not cover the original denoising trajectory")
            try:
                comparison = zero_output_comparison(*outputs)
            except AssertionError:
                if self.device.type != "cuda":
                    raise
                # Measure native-vs-native variation with identical RNG, never an active Adapter.
                native_repeats = [native_run() for _ in range(2)]
                comparison = zero_output_comparison(*outputs, native_repeats)
                print(f"{scene.scene_id}: exact zero fusion verified; CUDA native-repeat comparison "
                      f"pose={comparison['pose_max_abs']:.3g}, score={comparison['score_max_abs']:.3g}", flush=True)
        finally:
            g.num_grasps_per_object = original_count
        if calls != self.identity["inference_steps"]:
            raise RuntimeError("zero parity did not cover every denoising step")
        parity = {
            "scene_id": scene.scene_id, "seed": seed, "candidates": count, "adapter_calls": calls,
            "per_step_noise_prediction_exact": True, "initial_noise_exact": True, **comparison,
        }
        poses = scene.poses.to(self.device)
        clean = self.matrix_to_rt(poses, g.grasp_repr, g.kappa)
        roundtrip = self.rt_to_matrix(clean, g.grasp_repr, g.kappa)
        torch.testing.assert_close(roundtrip, poses, rtol=0, atol=1e-5)
        conditions = torch.cat((cached_observation[:, :512], geometry), dim=-1)
        if clean.shape != (len(poses), 6) or not all(
            torch.isfinite(t).all() for t in (cached_observation, clean, conditions)
        ):
            raise RuntimeError("invalid GenX scene embeddings or clean targets")
        return (clean, cached_observation, conditions), parity
