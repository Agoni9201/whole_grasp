"""Worker-side connection between the trained Adapter and native GenX."""

from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import torch


class DenoisingAdapter:
    def __init__(self, generator, cfg, request, genx_root, bundle, *, cache=None):
        bundle = Path(bundle) / "legacy"
        from genx_adapter.legacy.genx_adapter.data import FEATURES, scene_geometry
        from genx_adapter.legacy.genx_adapter.frozen_genx import file_sha256
        from genx_adapter.legacy.genx_adapter.model import load_adapter
        from genx_adapter.legacy.genx_adapter.scripts.audit_compact import load_chain, read_pose

        options = request["adapter"]
        model = options["model"]
        manifest = json.loads((bundle / "MODEL_MANIFEST.json").read_text())
        model_info = manifest["models"][model]
        checkpoint = bundle / model_info["file"]
        if file_sha256(checkpoint) != model_info["sha256"]:
            raise ValueError(f"Adapter {model} checkpoint SHA-256 mismatch")
        expected = json.loads((bundle / "metadata/genx_identity.json").read_text())
        weights = {"generator": Path(cfg.eval.gen_checkpoint), "discriminator": Path(cfg.eval.dis_checkpoint)}
        asset = genx_root / "assets/x_grippers" / request["gripper_name"]
        release = genx_root / "ext/graspgenx_checkpoints/release"
        schedulers = ("noise_scheduler_pos", "noise_scheduler_rot")
        identity = dict(expected,
            commit=subprocess.check_output(["git", "-C", str(genx_root), "rev-parse", "HEAD"], text=True).strip(),
            source_sha256={name: file_sha256(genx_root / name) for name in expected["source_sha256"]},
            checkpoint_sha256={name: file_sha256(path) for name, path in weights.items()},
            checkpoint_names={name: path.name for name, path in weights.items()},
            config_sha256={name: file_sha256(release / name / "config.yaml") for name in ("gen", "dis")},
            asset_sha256={name: file_sha256(asset / name) for name in expected["asset_sha256"]},
            gripper=request["gripper_name"], opening_m=request["opening_m"], grasp_repr=generator.grasp_repr,
            kappa=generator.kappa, grid_size_m=generator.grid_size, inference_steps=generator.num_diffusion_iters_eval,
            effective_schedulers={name: {k: v for k, v in dict(getattr(generator, name).config).items()
                if not k.startswith("_")} for name in schedulers})
        if identity != expected or not generator.compositional_schedular:
            raise ValueError("Adapter requires matching GenX release, Nero asset and two Schedulers")

        # Loading instantiates Linear layers on CPU. Restore the native RNG
        # state before sampling, including when switching model weights.
        # Keep only verified weights. Scene conditions and hooks are request-local.
        key = (model, model_info["sha256"], json.dumps(identity, sort_keys=True))
        self.reused = cache is not None and key in cache
        if self.reused:
            adapter, meta = cache[key]
        else:
            with torch.random.fork_rng(devices=[]):
                adapter, meta = load_adapter(checkpoint, expected_genx=identity)
        if (vars(adapter.config) != manifest["shared_architecture"]
                or sum(p.numel() for p in adapter.parameters()) != model_info["parameters"]
                or (generator.num_object_dim, generator.output_dim, generator.pose_repr) != (512, 6, "mlp")):
            raise ValueError("Adapter and GenX feature dimensions do not match the export")

        urdf = Path(options["ik_urdf"])
        chain = load_chain(urdf, options["ik_base_link"], options["ik_tip_link"])
        self.limits = np.array([[joint[3], joint[4]] for joint in chain])
        features = dict(FEATURES, joint_names=[joint[0] for joint in chain],
            joint_limits_rad=self.limits.tolist(), ik_urdf_sha256=file_sha256(urdf),
            units={"length": "m", "joints": "rad"})
        if meta["features"] != features:
            raise ValueError("Adapter scene features or URDF differ from training")

        self.generator = generator
        self.adapter = adapter.requires_grad_(False).to(next(generator.parameters()).device)
        if cache is not None and not self.reused:
            cache.clear()
            cache[key] = (self.adapter, meta)
        self.scene_geometry = scene_geometry
        self.camera = read_pose(request["T_base_camera"])
        plane = request.get("physical_table_plane_base", [0., 0., 1., -request["table_z"]])
        self.table_normal = plane[:3]
        self.table = (-plane[3], request["table_margin"])
        self.position = float(options["lambda_position"])
        self.rotation = float(options["lambda_rotation"])
        self.steps = []
        self.elapsed_s = 0.0
        self.conditions = None
        self.report = dict(model=model, checkpoint=str(checkpoint), checkpoint_sha256=model_info["sha256"],
            epoch=model_info["epoch"], lambda_position=self.position, lambda_rotation=self.rotation,
            scene_dim=551, geometry_dim=39, time_dim=64, feature_version=features["version"],
            environment_frame="base_link", environment_source="MotionSafetyScene.environment_base", passes=[])

    def set_scene(self, state):
        self.joints = np.asarray(state["q_generation_start"]["value_rad"], dtype=float)
        self.environment = np.load(state["environment_base_path"], allow_pickle=False)
        if (self.environment.ndim != 2 or self.environment.shape[1] != 3
                or not np.isfinite(self.environment).all()):
            raise ValueError("Adapter environment_base must contain finite Nx3 base_link coordinates")

    def begin_pass(self, center_camera):
        transform = self.camera.copy()
        transform[:3, 3] += self.camera[:3, :3] @ np.asarray(center_camera)
        self.geometry = self.scene_geometry(
            self.environment, transform, self.table_normal, *self.table, self.joints, self.limits)
        if self.geometry.shape != (39,) or not torch.isfinite(self.geometry).all():
            raise ValueError("Adapter geometry must contain 39 finite features")
        self.conditions = None
        self.steps = []
        self.report["passes"].append(dict(T_base_genx_centered_camera=transform.tolist(), timesteps=self.steps))

    def correct_noise(self, _module, inputs, base):
        started = perf_counter()
        observation, timestep, noisy = inputs
        if self.conditions is None:
            geometry = self.geometry.to(observation).expand(len(noisy), -1)
            self.conditions = torch.cat((observation[:, :512], geometry), dim=-1)
            if self.conditions.shape != (len(noisy), 551) or not torch.isfinite(self.conditions).all():
                raise ValueError("Adapter scene must contain 551 finite features per candidate")
            self.report["passes"][-1]["condition"] = self.conditions[0].cpu().tolist()
        residual = self.adapter(noisy, base, timestep, self.conditions)
        if residual.shape != base.shape or base.shape != noisy.shape or base.shape[-1] != 6:
            raise ValueError("Adapter requires matched 6D noisy pose, base noise and residual")
        pos, rot = base.split(3, dim=-1)
        if self.position:
            pos = pos + self.position * residual[..., :3]
        if self.rotation:
            rot = rot + self.rotation * residual[..., 3:]
        corrected = torch.cat((pos, rot), dim=-1)
        if not torch.isfinite(corrected).all() or not torch.isfinite(residual).all():
            raise ValueError("Adapter produced non-finite noise")
        self.steps.append(int(timestep))
        self.elapsed_s += perf_counter() - started
        return corrected

    @contextmanager
    def installed(self):
        handle = self.generator.diffusion_head.register_forward_hook(self.correct_noise)
        try:
            yield
        finally:
            handle.remove()

    def metadata(self):
        passes = self.report["passes"]
        expected = list(range(self.generator.num_diffusion_iters_eval - 1, -1, -1))
        if len(passes) != 2 or any(p["timesteps"] != expected for p in passes):
            raise RuntimeError("Adapter did not run on both native 20-step denoising passes")
        if passes[0]["condition"] == passes[1]["condition"]:
            passes[1].pop("condition")
            passes[1]["condition_from_pass"] = 0
        return dict(self.report, applied_steps=sum(len(p["timesteps"]) for p in passes),
                    hook_seconds=self.elapsed_s)
