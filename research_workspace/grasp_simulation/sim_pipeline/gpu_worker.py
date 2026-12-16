"""Invoked only by genx_bridge using the adapter interpreter."""
import hashlib
import json
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace


def run(folder, model_cache=None):
    import numpy as np
    import torch
    from genx_adapter.data import FEATURES, scene_geometry
    from genx_adapter.energy_guidance import (
        GuidanceStep, OBSTACLE_MODES, ONLINE_GUIDANCE, OnlineGraspEnergy, VoxelState, build_obstacle_sdf,
        build_four_state_sdf, clean_estimate, farthest_point_sample, guidance_descent, mean_squared_penetration,
        uniform_sample,
    )
    from genx_adapter.frozen_genx import FrozenGenX, file_sha256
    from genx_adapter.infer import adapter_residual, sample
    from genx_adapter.local_geometry import LocalGeometry
    from genx_adapter.model import load_adapter
    from genx_adapter.obs_features import OBS_FEATURES_SPEC, compute_z_obs
    from genx_adapter.scripts.audit_compact import centered_points, load_chain

    r = json.loads((folder/"request.json").read_text())
    root = Path(r["genx_root"])
    identity = json.loads((Path(r["adapter_root"])/"outputs/deployment_transfer_20261125/metadata/genx_identity.json").read_text())
    model = dict(checkpoints={k:{"path":v} for k,v in identity["checkpoint_names"].items()},
                 source_sha256=identity["source_sha256"], effective_schedulers=identity["effective_schedulers"])
    meta = dict(genx_model=model, gripper_model="nero_2f_100", opening_m=.1,
                T_base_genx_centered_camera=r["T_base_genx_centered_camera"])
    device = torch.device("cuda:0")
    start = time.perf_counter()
    if model_cache is not None and root in model_cache:
        genx = model_cache[root]
    else:
        genx = FrozenGenX(root, [meta], device)
        if model_cache is not None:
            model_cache[root] = genx
    if genx.identity != identity:
        raise ValueError("Unexpected GenX release")
    mode = r["generator"]
    cameras = r.get("evidence_view_cameras", ())
    evidence_views = []
    with np.load(folder/"points.npz") as arrays:
        obj, env = arrays["obj"], arrays["env"]
        if cameras:
            evidence_views = [(arrays[f"view_{index}_env"], arrays[f"view_{index}_obj"], camera)
                              for index, camera in enumerate(cameras)]
    if evidence_views and not len(evidence_views[0][1]):
        anchor = next((index for index, (_, target, _) in enumerate(evidence_views) if len(target)), None)
        if anchor is None:
            raise ValueError("Expected a visible target in at least one evidence view")
        evidence_views.insert(0, evidence_views.pop(anchor))
    T = np.asarray(r["T_base_genx_centered_camera"])
    plane = np.asarray(r["table_plane_base"])
    urdf_key = ("urdf_limits", str(r["urdf"]))
    if model_cache is not None and urdf_key in model_cache:
        limits = model_cache[urdf_key]
    else:
        limits = np.array([j[3:] for j in load_chain(Path(r["urdf"]), "base_link", "link7")])
        if model_cache is not None:
            model_cache[urdf_key] = limits
    lower, upper = limits.T
    q_start = np.asarray(r["q_generation_start"], dtype=float)
    # MuJoCo's compliant joint limits can allow slight PD overshoot.
    if (q_start.shape == lower.shape and np.isfinite(q_start).all()
            and np.all((q_start >= lower - 0.02) & (q_start <= upper + 0.02))
            and np.any((q_start < lower) | (q_start > upper))):
        q_start = np.clip(q_start, lower + 1e-6, upper - 1e-6)
    geom = scene_geometry(env, T, plane[:3], -plane[3], r["required_table_clearance_m"],
                          q_start, limits)
    fields = FEATURES["scene_fields"]
    version = FEATURES["version"]
    adapter = SimpleNamespace(config=SimpleNamespace(scene_dim=sum(width for _, width in fields), local_geo_dim=0))
    if mode != "E0":
        ck_path = str(r["checkpoint"])
        adapter_key = ("adapter", ck_path)
        cached_adapter = model_cache.get(adapter_key) if model_cache is not None else None
        if cached_adapter is not None:
            adapter, ck_meta = cached_adapter
        else:
            adapter, ck_meta = load_adapter(ck_path, expected_genx=identity)
        features = ck_meta["features"]
        version = features.get("version")
        fields_with_obs = [*fields, ["z_obs", 45]]
        if (version == "stage1-1201" and features.get("scene_fields") == fields_with_obs
                and features.get("z_obs") == OBS_FEATURES_SPEC):
            obs_features = compute_z_obs(obj, env, T[:3, 3], plane[:3], -plane[3])
            geom = torch.cat((geom, torch.from_numpy(obs_features)))
            fields = fields_with_obs
        elif version != FEATURES["version"] or features.get("scene_fields") != fields:
            raise ValueError(f"Unsupported Adapter conditioning schema: {features}")
        scene_dim = sum(width for _, width in fields)
        if (adapter.config.scene_dim != scene_dim or features.get("scene_dim", scene_dim) != scene_dim
                or any(features.get(key) != value for key, value in FEATURES.items()
                       if key not in ("version", "scene_fields"))):
            raise ValueError(f"Adapter architecture or feature parameters disagree with {version}")
        if cached_adapter is None:
            adapter.to(device).requires_grad_(False).eval()
            if model_cache is not None:
                model_cache[adapter_key] = (adapter, ck_meta)
    object_dim = adapter.config.scene_dim - geom.numel()
    if object_dim != fields[0][1]:
        raise ValueError("Adapter geometry width does not match its declared features")
    points = torch.from_numpy(centered_points(obj,T))[None]
    scene = SimpleNamespace(meta=meta, geometry=geom, points=points)
    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)
    guidance = ONLINE_GUIDANCE
    diagnostic = r.get("diagnostic")
    baseline = diagnostic and diagnostic["baseline"]
    trace_terms = diagnostic and r.get("trace_guidance")
    if diagnostic and "settings" in diagnostic:
        # Historical sweeps constructed fresh settings, including their original table defaults.
        guidance = type(ONLINE_GUIDANCE)(**diagnostic["settings"])
    guidance = replace(guidance, **r.get("guidance_energy", {}))
    # The CLI scale is calibrated to the locked translation gain. Apply the
    # same multiplier to rotation so the default keeps the verified 3:4.5 ratio.
    multiplier = r["guidance_scale"] / guidance.eta_pos
    step = GuidanceStep(r.get("eta_pos", multiplier * guidance.eta_pos),
                        r.get("eta_rot", multiplier * guidance.eta_rot),
                        r.get("clip_pos", guidance.clip_pos), r.get("clip_rot", guidance.clip_rot),
                        r.get("pivot_mode", guidance.pivot_mode))
    guided = step.active
    residual_s_min = r.get("residual_s_min", 0)
    if residual_s_min and (not guided or mode != "E2"):
        raise ValueError("Residual scheduling requires a guided E2 adapter")
    obstacle_mode = r.get("obstacle_mode", guidance.obstacle_mode)
    if obstacle_mode not in OBSTACLE_MODES:
        raise ValueError(f"Unknown obstacle mode: {obstacle_mode}")
    if evidence_views:
        obstacle_mode = "sdf"
    if diagnostic and (not guided or obstacle_mode != "unsigned_points"):
        raise ValueError("Guidance sampling diagnostics require guided unsigned-point mode")
    guide_steps = []
    residual_timesteps = []
    guidance_diag = []
    raw_gradients = []
    sdf_query_events = []
    sdf = None
    local_geometry = None

    def obstacle_penetration(sweep, margin):
        if sdf is not None:
            start_query, end_query = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start_query.record()
            obstacle = sdf.penetration(sweep, margin)
            end_query.record()
            sdf_query_events.append((start_query, end_query))
            return obstacle
        if len(obstacles):
            # Center both inputs to reduce roundoff in the matrix-product Euclidean distance.
            if baseline:
                dist = torch.cdist(sweep, obstacles, compute_mode="donot_use_mm_for_euclid_dist").amin(2)
            else:
                dist = torch.cdist(sweep - obstacle_origin, centered_obstacles,
                                   compute_mode="use_mm_for_euclid_dist").amin(2)
            if trace_terms:
                nearest = dist.detach().amin(dim=1)
                guidance_diag[-1].update(fraction_within_8mm=float((nearest < .008).float().mean()),
                                         fraction_sweep_vertices_within_8mm=float((dist < .008).float().mean()),
                                         min_distance_mm=float(nearest.min()) * 1000)
            return mean_squared_penetration(margin - dist)
        return sweep.new_zeros(len(sweep))

    @torch.inference_mode(False)
    def guide(_module, inputs, base):
        observation, timestep, x = inputs
        s = int(timestep)
        eps = base
        if mode != "E0" and r["strength"] and s >= residual_s_min:
            with torch.no_grad():
                cond = torch.cat((observation[:, :object_dim], geometry_gpu.expand(len(x), -1)), dim=-1)
                eps = base + r["strength"] * adapter_residual(genx, adapter, x, base, timestep, cond,
                                                               local_geometry, strength=r["strength"])
            residual_timesteps.append(s)
        if not guidance.s_min <= s <= guidance.s_max:
            return eps
        x0, alpha = clean_estimate(genx, x, eps, timestep)

        def energy(pose, v):
            if not trace_terms:
                return pose_energy(pose, obstacle_penetration)
            row = dict(timestep=s, fraction_within_8mm=0., fraction_sweep_vertices_within_8mm=0.,
                       min_distance_mm=None)
            guidance_diag.append(row)
            terms = pose_energy(pose, obstacle_penetration, return_terms=True)
            row["mean_abs_grad"] = {
                name: float(torch.autograd.grad(term.sum(), v, retain_graph=True)[0].abs().mean())
                if term.requires_grad else 0.
                for name, term in zip(("table", "obstacle", "support"), terms)
            }
            return terms[0] + terms[1] + terms[2]

        improved, grad, clipped = guidance_descent(x0.detach(), energy, genx, step, pose_energy.tcp_local)
        if not torch.isfinite(clipped).all() or not torch.isfinite(improved).all():
            raise FloatingPointError("Nonfinite clean-estimate gradient")
        guide_steps.append(float(clipped.norm(dim=1).mean()))
        if trace_terms:
            guidance_diag[-1].update(mean_delta_norm=guide_steps[-1], mean_applied_xyz_mm=float(
                (improved-x0)[:, :3].norm(dim=1).mean()) * 1000 / abs(genx.generator.kappa))
        if r.get("trace_guidance"):
            raw_gradients.append((s, grad.reshape(-1, 2, 3).norm(dim=-1)))
        return (x-alpha.sqrt()*improved)/(1-alpha).sqrt()
    torch.cuda.synchronize()
    load_s = time.perf_counter()-start

    def infer_once(*, profile=False):
        nonlocal sdf, local_geometry, pose_energy, obstacle_origin, obstacles, centered_obstacles, geometry_gpu, obs
        nonlocal evidence_field, evidence_build_ms
        # Release the warmup and prior repetition's scene tensors before resetting the allocator peak.
        sdf = local_geometry = pose_energy = obstacle_origin = obstacles = centered_obstacles = geometry_gpu = None
        evidence_field = evidence_build_ms = None
        guide_steps.clear()
        residual_timesteps.clear()
        guidance_diag.clear()
        raw_gradients.clear()
        sdf_query_events.clear()
        torch.cuda.synchronize(device)
        if profile:
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        if evidence_views:
            evidence_field = build_four_state_sdf(views=evidence_views, table_plane=plane, device=device)
            torch.cuda.synchronize(device)
            evidence_build_ms = (time.perf_counter() - start) * 1000
        if adapter.config.local_geo_dim and r["strength"]:
            field_options = {"field": evidence_field} if evidence_field is not None else {}
            local_geometry = LocalGeometry.from_scene(env, obj, r["T_base_camera"], T, plane, r["asset_tcp"],
                                                      r["pregrasp_offset_m"], device, **field_options)
        if guided:
            field = evidence_field if evidence_field is not None else (
                local_geometry.field if local_geometry is not None else None)
            if field is None and (obstacle_mode == "sdf" or guidance.support_mode == "belly"):
                field = build_obstacle_sdf(env, obj, r["T_base_camera"], plane, device)
            sdf = field if obstacle_mode == "sdf" else None
            pose_energy = OnlineGraspEnergy.from_scene(root/"assets/x_grippers/nero_2f_100/coll_mesh.obj",
                                                      obj, T, plane, r["asset_tcp"], r["pregrasp_offset_m"],
                                                      r["required_table_clearance_m"], device,
                                                      settings=guidance, obstacle_field=field)
            if baseline:
                import trimesh
                mesh = root/"assets/x_grippers/nero_2f_100/coll_mesh.obj"
                raw = np.asarray(trimesh.load_mesh(mesh, process=False).vertices)
                if len(raw) > 128:
                    low = np.argsort(raw[:, 2], kind="stable")[:32]
                    remaining = np.setdiff1d(np.arange(len(raw)), low)
                    raw = raw[np.r_[low, uniform_sample(remaining, 96)]]
                pose_energy = replace(pose_energy, verts=tensor(raw))
            obstacle_origin = pose_energy.world[:3, 3]
        if guided and obstacle_mode == "unsigned_points":
            obs = env[(env@plane[:3]+plane[3]>.006) & (np.linalg.norm(env-T[:3,3],axis=1)<.22)]
            obstacles = tensor(uniform_sample(obs, 384) if baseline else farthest_point_sample(obs, 384))
            centered_obstacles = obstacles - obstacle_origin
        has_geometry = guided or local_geometry is not None or evidence_field is not None
        if has_geometry:
            torch.cuda.synchronize(device)
        build_s = time.perf_counter() - start if has_geometry else None
        geometry_gpu = geom.to(device) if guided else None
        with genx.generator.diffusion_head.register_forward_hook(guide) if guided else nullcontext():
            result = sample(genx, scene, adapter, 0. if guided else r["strength"],
                            r["seed"], r["count"], r["passes"], local_geometry=local_geometry)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated(device) if profile else None
        return result, dict(inference_s=elapsed, obstacle_build_s=build_s, peak_cuda_allocated_bytes=peak)

    pose_energy = obstacle_origin = obstacles = centered_obstacles = geometry_gpu = obs = None
    evidence_field = evidence_build_ms = None
    repeats = r.get("profile_repeats", 0)
    profiles = []
    if repeats:
        infer_once()  # Warm up the same batch and inference path once.
        for _ in range(repeats):
            result, profile = infer_once(profile=True)
            profiles.append(profile)
            poses, scores, initial, trace, _, _ = result
            initial = initial.cpu()
            del result
    else:
        result, profile = infer_once()
        poses, scores, initial, trace, _, _ = result
    elapsed = float(np.median([row["inference_s"] for row in profiles])) if profiles else profile["inference_s"]
    obstacle_build_s = profile["obstacle_build_s"]
    sdf_stats = None
    field = evidence_field if evidence_field is not None else (local_geometry.field if local_geometry is not None else sdf)
    if field is not None:
        counts = np.bincount(field.states.cpu().numpy().ravel(), minlength=len(VoxelState))
        query_times_s = [a.elapsed_time(b) / 1000 for a, b in sdf_query_events]
        sdf_stats = dict(state_counts={state.name.lower(): int(counts[state]) for state in VoxelState},
                         query_forward_s=sum(query_times_s),
                         first_query_forward_s=query_times_s[0] if query_times_s else None)
    np.savez(folder/"result.npz",poses=poses,scores=scores)
    report = dict(device=torch.cuda.get_device_name(device), torch_version=str(torch.__version__),
                  load_s=load_s, inference_s=elapsed, guidance_gradient_norms=guide_steps,
                  obstacle_build_s=obstacle_build_s, sdf_stats=sdf_stats,
                  gripper_samples=len(pose_energy.verts) if guided else None,
                  guidance_parameters=dict(w_obs=guidance.w_obs, clip_norm=guidance.clip_pos,
                                           s_min=guidance.s_min, s_max=guidance.s_max,
                                           guidance_scale=r["guidance_scale"]) if guided else None,
                  guidance_energy=dict(obs_margin_m=guidance.obs_margin_m, w_table=guidance.w_table,
                                       table_margin_m=guidance.table_margin_m,
                                       support_mode=guidance.support_mode) if guided else None,
                  guidance_step=vars(step),
                  obstacle_mode=obstacle_mode, pivot_mode=step.pivot_mode,
                  raw_guidance_gradient_norms=[dict(timestep=s, pos_rot=norms.cpu().tolist())
                                               for s, norms in raw_gradients],
                  checkpoint_sha256=file_sha256(Path(r["checkpoint"])) if r["checkpoint"] else None,
                  conditioning=dict(version=version, scene_fields=fields,
                                    scene_dim=adapter.config.scene_dim, geometry_dim=geom.numel(),
                                    local_geo_dim=adapter.config.local_geo_dim),
                  initial_noise_sha256=hashlib.sha256(initial.cpu().numpy().tobytes()).hexdigest(),
                  denoising_steps=len(trace), model_centered_points_sha256=hashlib.sha256(points.numpy().tobytes()).hexdigest(), checkpoints=model["checkpoints"], source_sha256=identity["source_sha256"],
                  effective_schedulers=identity["effective_schedulers"], identity=identity, step_trace=trace)
    if guided:
        report.update(residual_s_min=residual_s_min, residual_timesteps=residual_timesteps)
    if diagnostic:
        report.update(diag_vertices=pose_energy.verts.cpu().tolist(), diag_obstacles=obstacles.cpu().tolist(),
                      diag_obstacle_pool_size=len(obs), guidance_diag=guidance_diag)
    if profiles:
        report["cuda_profile_trials"] = profiles
    if evidence_field is not None:
        fractions = counts / counts.sum()
        report["evidence_field_stats"] = dict(view_count=len(evidence_views), build_ms=evidence_build_ms,
                                              unknown_fraction=float(fractions[VoxelState.UNKNOWN]),
                                              free_fraction=float(fractions[VoxelState.RAY_CONFIRMED_FREE]),
                                              observed_occ_fraction=float(fractions[VoxelState.OBSERVED_OCCUPIED]),
                                              inferred_occ_fraction=float(fractions[VoxelState.INFERRED_OCCUPIED]))
        (folder/"report.json").write_text(json.dumps(report,allow_nan=False))
    (folder/"model.json").write_text(json.dumps(report,allow_nan=False))


def serve(reply_fd):
    """Process serial requests while retaining the frozen CUDA model."""
    models = {}
    with open(reply_fd, "w", buffering=1) as reply:
        for line in sys.stdin:
            try:
                run(Path(line.rstrip("\n")), models)
            except Exception:
                traceback.print_exc()
                reply.write("1\n")
                return
            reply.write("0\n")


if __name__ == "__main__":
    if sys.argv[1] == "--serve":
        serve(int(sys.argv[2]))
    else:
        run(Path(sys.argv[1]))
