"""Worker-side connection between the Stage 1/2 Adapters, J15 online guidance, and native GenX."""

from contextlib import contextmanager
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch


def load_four_state_sdf_npz(path, device="cpu"):
    """Load an exported physical base_link four-state SDF .npz into a MultiViewEvidenceField."""
    path = Path(path)
    try:
        from genx_adapter.energy_guidance import MultiViewEvidenceField
        from genx_adapter.four_state_sdf import VoxelState
    except ImportError:
        workspace_root = str(Path(__file__).resolve().parents[2])
        if workspace_root not in sys.path:
            sys.path.insert(0, workspace_root)
        from genx_adapter.energy_guidance import MultiViewEvidenceField
        from genx_adapter.four_state_sdf import VoxelState

    with np.load(path, allow_pickle=False) as archive:
        distances = np.asarray(archive["distances"], dtype=np.float32)
        states = np.asarray(archive["states"], dtype=np.uint8)
        origin = np.asarray(archive["origin"], dtype=np.float64)
        base_to_voxel = np.asarray(archive["base_to_voxel"], dtype=np.float64)
        last_voxel = np.asarray(archive["last_voxel"], dtype=np.int64)
        basis = np.asarray(archive["basis"], dtype=np.float64)
        voxel_size_m = float(archive["voxel_size_m"])

    if distances.ndim != 3 or states.shape != distances.shape:
        raise ValueError("four_state_sdf.npz distances and states must be matching 3D arrays")
    if origin.shape != (3,) or base_to_voxel.shape != (3, 3) or last_voxel.shape != (3,) or basis.shape != (3, 3):
        raise ValueError("four_state_sdf.npz geometry metadata has invalid shape")
    if not np.isfinite(voxel_size_m) or voxel_size_m <= 0.0:
        raise ValueError("four_state_sdf.npz voxel_size_m must be finite and positive")

    volume = np.empty((6, *distances.shape), dtype=np.float32)
    volume[0] = distances
    gradient_xyz = np.gradient(volume[0], voxel_size_m, axis=(2, 1, 0))
    np.einsum("ij,jzyx->izyx", basis.astype(np.float32), gradient_xyz, out=volume[1:4])
    volume[4] = states == VoxelState.UNKNOWN
    volume[5] = states == VoxelState.INFERRED_OCCUPIED
    tensor_volume = torch.as_tensor(volume, device=device)
    return MultiViewEvidenceField(
        tensor_volume[0],
        torch.as_tensor(states, device=device),
        torch.as_tensor(origin, dtype=torch.float32, device=device),
        torch.as_tensor(base_to_voxel, dtype=torch.float32, device=device),
        torch.as_tensor(last_voxel, dtype=torch.float32, device=device),
        tensor_volume,
    )


def _expected_stage1_features(features_base, obs_spec):
    return {
        **features_base,
        "version": "stage1-1201",
        "scene_dim": 596,
        "scene_fields": [*features_base["scene_fields"], ["z_obs", 45]],
        "z_obs": obs_spec,
    }


def _verify_genx_identity(expected, generator, cfg, request, genx_root, file_sha256):
    weights = {"generator": Path(cfg.eval.gen_checkpoint), "discriminator": Path(cfg.eval.dis_checkpoint)}
    asset = genx_root / "assets/x_grippers" / request["gripper_name"]
    release = genx_root / "ext/graspgenx_checkpoints/release"
    schedulers = ("noise_scheduler_pos", "noise_scheduler_rot")
    identity = dict(
        expected,
        source_sha256={name: file_sha256(genx_root / name) for name in expected["source_sha256"]},
        checkpoint_sha256={name: file_sha256(path) for name, path in weights.items()},
        checkpoint_names={name: path.name for name, path in weights.items()},
        config_sha256={name: file_sha256(release / name / "config.yaml") for name in ("gen", "dis")},
        asset_sha256={name: file_sha256(asset / name) for name in expected["asset_sha256"]},
        gripper=request["gripper_name"],
        opening_m=request["opening_m"],
        grasp_repr=generator.grasp_repr,
        kappa=generator.kappa,
        grid_size_m=generator.grid_size,
        inference_steps=generator.num_diffusion_iters_eval,
        effective_schedulers={
            name: {k: v for k, v in dict(getattr(generator, name).config).items() if not k.startswith("_")}
            for name in schedulers
        },
    )
    if (genx_root / ".git").exists():
        identity["commit"] = subprocess.check_output(
            ["git", "-C", str(genx_root), "rev-parse", "HEAD"], text=True
        ).strip()
    if identity != expected or not generator.compositional_schedular:
        raise ValueError("Adapter requires matching GenX release, Nero 100mm asset and two Schedulers")
    return identity


def validate_geometry(request):
    plane = np.asarray(request.get("physical_table_plane_base"), dtype=float)
    if (plane.shape != (4,) or not np.isfinite(plane).all() or plane[2] <= 0
            or not np.isclose(np.linalg.norm(plane[:3]), 1., atol=1e-5, rtol=0)):
        raise ValueError("Expected measured upward unit table plane")
    offset, margin = request["pregrasp_offset"], request["table_margin"]
    reverse = request.get("grasp_reverse_pregrasp_search", False)
    if (type(reverse) is not bool or not np.isfinite([offset, margin]).all() or margin <= 0
            or offset < 0 or reverse != (offset == 0)):
        raise ValueError("Invalid experiment table clearance or pregrasp distance")


class DenoisingAdapter:
    profile = None

    @staticmethod
    def _manifest(bundle):
        return json.loads((bundle / "MODEL_MANIFEST.json").read_text())

    @staticmethod
    def _load_checkpoint(path):
        from genx_adapter.model import load_adapter
        return load_adapter(path)

    @staticmethod
    def _expected_features(features, obs_spec):
        return _expected_stage1_features(features, obs_spec)

    def __init__(self, generator, cfg, request, genx_root, bundle, *, cache=None):
        bundle = Path(bundle)
        root = bundle.parent
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))

        from genx_adapter.experiment import PROFILES, A0_SHA
        from genx_adapter.data import FEATURES, scene_geometry
        from genx_adapter.energy_guidance import (
            GuidanceStep,
            ONLINE_GUIDANCE,
            OnlineGraspEnergy,
            clean_estimate,
            guidance_descent,
        )
        from genx_adapter.frozen_genx import file_sha256
        from genx_adapter.local_geometry import LocalGeometry
        from genx_adapter.obs_features import OBS_FEATURES_SPEC, compute_z_obs
        from genx_adapter.scripts.audit_compact import load_chain, read_pose

        options = request["adapter"]
        model = options["model"]
        manifest = self._manifest(bundle)
        if model not in manifest["modes"] or model == "B0":
            raise ValueError(f"Unsupported active GenX Adapter mode: {model}")
        mode_spec = manifest["modes"][model]
        cutoff = mode_spec.get("residual_s_min", 0)
        if type(cutoff) is not int or cutoff != (5 if model in ("Ours", "A0") else 0):
            raise ValueError(f"Unexpected residual schedule for {model}")
        self.profile = PROFILES.get(model)
        if self.profile:
            expected = self.profile
            if (mode_spec["checkpoint"] != expected.checkpoint or not mode_spec["online_guidance"]
                    or mode_spec.get("table_projection") is not expected.protect
                    or mode_spec.get("strength") != expected.strength
                    or options["lambda_position"] != expected.strength
                    or options["lambda_rotation"] != expected.strength
                    or request.get("gripper_name") != "nero_2f_100" or request.get("opening_m") != .1
                    or generator.num_diffusion_iters_eval != 20
                    or (ONLINE_GUIDANCE.s_max, ONLINE_GUIDANCE.s_min, ONLINE_GUIDANCE.eta_pos,
                        ONLINE_GUIDANCE.eta_rot, ONLINE_GUIDANCE.pivot_mode) != (16, 5, 3., 4.5, "tcp")):
                raise ValueError("Experiment configuration differs from the frozen profile")
            validate_geometry(request)
        ckpt_key = mode_spec["checkpoint"]
        self.online_guidance = bool(mode_spec["online_guidance"])

        device = next(generator.parameters()).device
        self.device = device
        self.generator = generator
        self.adapter = None
        self.reused = False
        self.needs_local_geo = False
        checkpoint_path = None
        checkpoint_sha256 = None
        checkpoint_epoch = None

        if ckpt_key is not None:
            ckpt_info = manifest["checkpoints"][ckpt_key]
            checkpoint_path = bundle / ckpt_info["file"]
            checkpoint_sha256 = file_sha256(checkpoint_path)
            if checkpoint_sha256 != ckpt_info["sha256"]:
                raise ValueError(f"Adapter {model} checkpoint SHA-256 mismatch")

            # Loading instantiates Linear layers on CPU. Restore the native RNG
            # state before sampling, including when switching model weights.
            # Only weights are persistent. Recheck the identity and rebuild scene data per request.
            key = (model, checkpoint_sha256, str(device))
            self.reused = cache is not None and key in cache
            if self.reused:
                adapter, meta = cache[key]
            else:
                with torch.random.fork_rng(devices=[]):
                    if model == "View80":
                        from genx_adapter.replay_model import load_view80
                        adapter, meta = load_view80(checkpoint_path)
                    else:
                        if model == "A0" and checkpoint_sha256 != A0_SHA:
                            raise ValueError("Unexpected A0 checkpoint")
                        adapter, meta = self._load_checkpoint(checkpoint_path)
            _verify_genx_identity(meta["genx"], generator, cfg, request, genx_root, file_sha256)
            if (
                sum(p.numel() for p in adapter.parameters()) != ckpt_info["parameters"]
                or adapter.config.scene_dim != 596
                or (generator.num_object_dim, generator.output_dim, generator.pose_repr) != (512, 6, "mlp")
            ):
                raise ValueError("Adapter and GenX feature dimensions do not match the checkpoint")
            expected_features = self._expected_features(FEATURES, OBS_FEATURES_SPEC)
            if model == "View80":
                expected_features["use_recorded_table_plane"] = True
            if meta["features"] != expected_features:
                raise ValueError("Adapter scene features differ from Stage 1/2 training schema")

            self.adapter = adapter.requires_grad_(False).eval().to(device)
            if cache is not None and not self.reused:
                cache.clear()
                cache[key] = (self.adapter, meta)
            self.needs_local_geo = bool(adapter.config.local_geo_dim)
            checkpoint_epoch = ckpt_info["epoch"]
        else:
            if not generator.compositional_schedular or generator.grasp_repr != "r3_so3":
                raise ValueError("Online guidance requires compositional r3_so3 GraspGenX generator")

        self.genx = None
        if self.needs_local_geo or self.online_guidance:
            from graspgenx.utils.transformations import matrix_to_rt, rt_to_matrix

            self.genx = SimpleNamespace(
                generator=generator,
                pos=generator.noise_scheduler_pos,
                rot=generator.noise_scheduler_rot,
                rt_to_matrix=rt_to_matrix,
                matrix_to_rt=matrix_to_rt,
            )

        urdf = Path(options["ik_urdf"])
        chain = load_chain(urdf, options["ik_base_link"], options["ik_tip_link"])
        self.limits = np.array([[joint[3], joint[4]] for joint in chain], dtype=float)

        self.scene_geometry = scene_geometry
        self.compute_z_obs = compute_z_obs
        self.LocalGeometry = LocalGeometry
        self.OnlineGraspEnergy = OnlineGraspEnergy
        self.ONLINE_GUIDANCE = ONLINE_GUIDANCE
        self.GuidanceStep = GuidanceStep
        self.clean_estimate = clean_estimate
        self.guidance_descent = guidance_descent

        self.camera = read_pose(request["T_base_camera"])
        self.physical_camera = read_pose(request.get("physical_T_base_camera", request["T_base_camera"]))
        plane = np.asarray(request.get("physical_table_plane_base", [0.0, 0.0, 1.0, -float(request["table_z"])]), dtype=float)
        self.table_plane = plane
        self.table_normal = plane[:3]
        self.table = (-float(plane[3]), float(request["table_margin"]))
        self.pregrasp_offset = float(request["pregrasp_offset"])
        self.mesh_path = genx_root / "assets/x_grippers" / request["gripper_name"] / "coll_mesh.obj"
        if self.profile and self.profile.protect:
            from genx_adapter.table_projection import _vertices
            self.vertices = torch.as_tensor(_vertices(self.mesh_path), device=device, dtype=torch.float32)
        self.asset_tcp = read_pose(options["T_genx_asset_tcp"]) if "T_genx_asset_tcp" in options else None
        if (self.needs_local_geo or self.online_guidance) and self.asset_tcp is None:
            raise ValueError(f"Mode {model} requires T_genx_asset_tcp in adapter request")

        self.input_points = np.load(request["input_npy"], allow_pickle=False)
        self.position = float(options["lambda_position"])
        self.rotation = float(options["lambda_rotation"])
        self.steps = []
        self.guided_steps = 0
        self.elapsed_s = 0.0
        self.conditions = None
        self.geometry = None
        self.local_geometry = None
        self.energy = None
        self.four_state_sdf_path = options.get("four_state_sdf_path")
        self._external_four_state_field = (
            load_four_state_sdf_npz(self.four_state_sdf_path, device=device)
            if self.four_state_sdf_path else None
        )
        self.obstacle_sdf_source = (
            "nbv_four_state_voxel_map" if self._external_four_state_field is not None else "single_view_depth"
        )
        self.report = dict(
            model=model,
            description=mode_spec["description"],
            checkpoint=str(checkpoint_path) if checkpoint_path is not None else None,
            checkpoint_sha256=checkpoint_sha256,
            epoch=checkpoint_epoch,
            online_guidance=self.online_guidance,
            online_guidance_settings=asdict(ONLINE_GUIDANCE) if self.online_guidance else None,
            local_geometry=self.needs_local_geo,
            lambda_position=self.position,
            lambda_rotation=self.rotation,
            residual_s_min=cutoff,
            scene_dim=596 if self.adapter is not None else None,
            geometry_dim=84 if self.adapter is not None else None,
            time_dim=64 if self.adapter is not None else None,
            feature_version="stage1-1201" if self.adapter is not None else "online-j15-only",
            environment_frame="base_link",
            environment_source="MotionSafetyScene.environment_base",
            obstacle_sdf_source=self.obstacle_sdf_source,
            passes=[],
        )

        if self.profile:
            self.report.update(required_table_clearance_m=self.table[1], pregrasp_offset_m=self.pregrasp_offset,
                               table_plane_base=self.table_plane.tolist(), plane_protection=self.profile.protect)

    def set_scene(self, state):
        self.joints = np.asarray(state["q_generation_start"]["value_rad"], dtype=float)
        if self.profile:
            if (self.joints.shape != (7,) or self.limits.shape != (7, 2) or not np.isfinite(self.joints).all()
                    or (self.joints < self.limits[:, 0]).any() or (self.joints > self.limits[:, 1]).any()):
                raise ValueError("Experiment requires measured joint feedback within URDF limits")
            self.report["q_generation_start_rad"] = self.joints.tolist()
        self.environment = np.load(state["environment_base_path"], allow_pickle=False)
        if (
            self.environment.ndim != 2
            or self.environment.shape[1] != 3
            or not np.isfinite(self.environment).all()
        ):
            raise ValueError("Adapter environment_base must contain finite Nx3 base_link coordinates")

    @torch.inference_mode(False)
    def begin_pass(self, center_camera, model_points=None):
        transform = self.camera.copy()
        transform[:3, 3] += self.camera[:3, :3] @ np.asarray(center_camera, dtype=float)
        if model_points is not None:
            obj_base = np.asarray(model_points, dtype=np.float64) @ transform[:3, :3].T + transform[:3, 3]
        else:
            obj_base = np.asarray(self.input_points, dtype=np.float64) @ self.camera[:3, :3].T + self.camera[:3, 3]
        if obj_base.ndim != 2 or obj_base.shape[1] != 3 or not np.isfinite(obj_base).all():
            raise ValueError("Adapter object points must contain finite Nx3 base_link coordinates")

        if self.adapter is not None:
            base_geo = self.scene_geometry(
                self.environment, transform, self.table_normal, *self.table, self.joints, self.limits
            )
            obs_geo = self.compute_z_obs(
                obj_base, self.environment, transform[:3, 3], self.table_normal, self.table[0]
            )
            self.geometry = torch.cat((base_geo, torch.from_numpy(obs_geo)))
            if self.geometry.shape != (84,) or not torch.isfinite(self.geometry).all():
                raise ValueError("Adapter geometry must contain 84 finite features (39 base + 45 z_obs)")
        else:
            self.geometry = None

        self.local_geometry = None
        self.energy = None
        if self.needs_local_geo or self.online_guidance:
            self.local_geometry = self.LocalGeometry.from_scene(
                self.environment,
                obj_base,
                self.physical_camera,
                transform,
                self.table_plane,
                self.asset_tcp,
                self.pregrasp_offset,
                self.device,
                field=self._external_four_state_field,
            )
        if self.online_guidance:
            self.energy = self.OnlineGraspEnergy.from_scene(
                self.mesh_path,
                obj_base,
                transform,
                self.table_plane,
                self.asset_tcp,
                self.pregrasp_offset,
                self.table[1],
                self.device,
                obstacle_field=self.local_geometry.field,
            )

        self.conditions = None
        self.steps = []
        self.report["passes"].append(dict(T_base_genx_centered_camera=transform.tolist(),
                                          timesteps=self.steps, residual_timesteps=[]))

        if self.profile:
            self.report["passes"][-1].update(table_projection=[], j15_timesteps=[])

    def _apply_residual(self, base, residual):
        if residual.shape != base.shape or base.shape[-1] != 6:
            raise ValueError("Adapter requires matched 6D base noise and residual")
        pos, rot = base.split(3, dim=-1)
        if self.position:
            pos = pos + self.position * residual[..., :3]
        if self.rotation:
            rot = rot + self.rotation * residual[..., 3:]
        return torch.cat((pos, rot), dim=-1)

    @torch.inference_mode(False)
    def correct_noise(self, _module, inputs, base):
        started = perf_counter()
        observation, timestep, noisy = inputs
        if base.shape != noisy.shape or base.shape[-1] != 6:
            raise ValueError("Adapter requires matched 6D noisy pose and base noise")

        noisy_work = noisy.detach().clone()
        base_work = base.detach().clone()
        obs_work = observation.detach().clone()
        s = int(timestep)

        if self.adapter is not None and s >= self.report.get("residual_s_min", 0) and (self.position or self.rotation):
            if self.conditions is None:
                geometry = self.geometry.to(obs_work).expand(len(noisy_work), -1)
                self.conditions = torch.cat((obs_work[:, :512], geometry), dim=-1)
                if self.conditions.shape != (len(noisy_work), 596) or not torch.isfinite(self.conditions).all():
                    raise ValueError("Adapter scene must contain 596 finite features per candidate")
                self.report["passes"][-1]["condition"] = self.conditions[0].cpu().tolist()
            with torch.no_grad():
                if self.needs_local_geo:
                    eps_query = base_work
                    if self.adapter.config.local_geo_query_s1:
                        s1_res = self.adapter(noisy_work, base_work, timestep, self.conditions, global_only=True)
                        eps_query = self._apply_residual(base_work, s1_res)
                    local_feats = self.local_geometry.query_step(
                        self.genx,
                        noisy_work,
                        eps_query,
                        timestep,
                        normalized=self.adapter.config.local_geo_normalized,
                    )
                    residual = self.adapter(noisy_work, base_work, timestep, self.conditions, local_feats)
                else:
                    residual = self.adapter(noisy_work, base_work, timestep, self.conditions)
            if not torch.isfinite(residual).all():
                raise ValueError("Adapter produced non-finite noise")
            corrected = self._apply_residual(base_work, residual)
            self.report["passes"][-1]["residual_timesteps"].append(s)
        else:
            corrected = base_work

        if getattr(self, "profile", None) and s < 5 and self.profile.protect:
            from genx_adapter.table_projection import project_table
            current = self.report["passes"][-1]
            corrected, count = project_table(
                self.genx, self.vertices.to(noisy_work),
                noisy_work.new_tensor(current["T_base_genx_centered_camera"]),
                noisy_work.new_tensor(self.table_plane), self.pregrasp_offset,
                self.table[1], noisy_work, corrected, timestep)
            current["table_projection"].append(dict(step=s, count=count))
        if self.online_guidance:
            teacher = self.ONLINE_GUIDANCE
            if teacher.s_min <= s <= teacher.s_max:
                x0, alpha = self.clean_estimate(self.genx, noisy_work, corrected, timestep)
                step = self.GuidanceStep(
                    teacher.eta_pos,
                    teacher.eta_rot,
                    teacher.clip_pos,
                    teacher.clip_rot,
                    teacher.pivot_mode,
                )

                def energy(pose, _):
                    return self.energy(pose, self.local_geometry.field.penetration)

                improved, _, _ = self.guidance_descent(x0, energy, self.genx, step, self.energy.tcp_local)
                corrected = (noisy_work - alpha.sqrt() * improved) / (1.0 - alpha).sqrt()
                self.guided_steps += 1
                if getattr(self, "profile", None):
                    self.report["passes"][-1]["j15_timesteps"].append(s)

        if not torch.isfinite(corrected).all():
            raise ValueError("Adapter produced non-finite noise")
        self.steps.append(s)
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
        active = self.adapter is not None and (self.position or self.rotation)
        scheduled = [s for s in expected if active and s >= self.report.get("residual_s_min", 0)]
        if any(p["residual_timesteps"] != scheduled for p in passes):
            raise RuntimeError("Unexpected Adapter residual timesteps")
        if "condition" in passes[0] and passes[0]["condition"] == passes[1].get("condition"):
            passes[1].pop("condition")
            passes[1]["condition_from_pass"] = 0
        return dict(
            self.report,
            applied_steps=sum(len(p["timesteps"]) for p in passes),
            residual_steps=sum(len(p["residual_timesteps"]) for p in passes),
            guided_steps=self.guided_steps,
            hook_seconds=self.elapsed_s,
        )
