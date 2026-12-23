"""Invoked only by genx_bridge using the adapter interpreter."""
import hashlib
import json
import os
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace


def tail_step(step, index, kappa, *, decay=False, cap_mm=None):
    """Scale the final clean-estimate updates, limiting translation at the TCP."""
    if index >= 5 or (not decay and cap_mm is None):
        return step
    gain = (index + 1) / 6. if decay else 1.
    eta_pos = step.eta_pos * gain
    clip_pos = step.clip_pos
    if cap_mm is not None:
        if step.pivot_mode != "tcp" or not 0 < cap_mm < float("inf"):
            raise ValueError("A positive finite translation cap requires a TCP pivot")
        if eta_pos:
            clip_pos = min(clip_pos, cap_mm * .001 * abs(kappa) / eta_pos)
    return replace(step, eta_pos=eta_pos, eta_rot=step.eta_rot * gain, clip_pos=clip_pos)


def with_revo_support(energy, spec, hand):
    """Use one asymmetric hand anchor and one measured target center.

    The shared squared nearest-point term then equals ||R anchor + t - center||².
    Only this request's two probe tensors change. Keep the CAD, TCP and sweep intact.
    """
    import numpy as np
    if (hand != "revo2_right" or spec.get("hand") != hand or spec.get("preset") != "power"
            or spec.get("mode") != "power_center" or energy.settings.support_mode != "jaws"):
        raise ValueError("Incompatible Revo 2 power support configuration")
    anchor = np.asarray(spec["anchor_asset_m"], dtype=float)
    center = np.asarray(spec["center_base_m"], dtype=float)
    if (anchor.shape != (3,) or center.shape != (3,) or not np.isfinite([anchor, center]).all()
            or not spec.get("profile_sha256")):
        raise ValueError("Invalid Revo support coordinates or profile")
    return replace(energy, jaws=energy.jaws.new_tensor(anchor[None]),
                   target=energy.target.new_tensor(center[None]))


def run(folder, model_cache=None):
    import torch
    request = json.loads((folder/"request.json").read_text())
    if not request.get("stable_sampling"):
        return _run(folder, model_cache, request, torch)
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("Stable sampling requires a worker started with CUBLAS_WORKSPACE_CONFIG=:4096:8")
    # CUDA grid_sample backward in J15 lacks a strict deterministic kernel.
    # Keep the warning and verify actual reproducibility with output hashes.
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        return _run(folder, model_cache, request, torch)
    finally:
        torch.set_deterministic_debug_mode(previous)


def load_revo_genx(r, model_cache=None):
    """Shared frozen checkpoint verification and actual Revo 2 conditioning."""
    import numpy as np
    import torch
    from genx_adapter.frozen_genx import FrozenGenX, file_sha256

    root = Path(r["genx_root"])
    identity = json.loads((Path(r["adapter_root"])/"outputs/deployment_transfer_20261125/metadata/genx_identity.json").read_text())
    model = dict(checkpoints={k:{"path":v} for k,v in identity["checkpoint_names"].items()},
                 source_sha256=identity["source_sha256"], effective_schedulers=identity["effective_schedulers"])
    # FrozenGenX verifies the original release bundle. Keep its identity separate
    # from the hand actually supplied to the sweep-volume encoder at inference.
    meta = dict(genx_model=model, gripper_model=identity["gripper"], opening_m=identity["opening_m"],
                T_base_genx_centered_camera=r["T_base_genx_centered_camera"])
    device = torch.device("cuda:0")
    if model_cache is not None and root in model_cache:
        genx = model_cache[root]
    else:
        genx = FrozenGenX(root, [meta], device)
        from graspgenx.x_grippers import resolve_gripper_info
        revo2_assets = Path(__file__).resolve().parents[1] / "assets"
        revo2_info = resolve_gripper_info("revo2_right", str(revo2_assets))
        revo2_sweep = np.concatenate([revo2_info.sweep_volume, revo2_info.sweep_volume_mid]).astype(np.float32)
        genx.volume = torch.from_numpy(revo2_sweep[None]).to(device)
        if model_cache is not None:
            model_cache[root] = genx
    if genx.identity != identity:
        raise ValueError("Unexpected GenX release")
    hand_dir = Path(__file__).resolve().parents[1] / "assets/x_grippers/revo2_right"
    hand_identity = dict(identity, gripper="revo2_right", opening_m=None,
                         asset_sha256={p.name: file_sha256(p) for p in hand_dir.iterdir() if p.is_file()},
                         sweep_sha256=hashlib.sha256(genx.volume.cpu().numpy().tobytes()).hexdigest())
    meta.update(gripper_model="revo2_right", opening_m=None)
    return genx, identity, hand_identity, meta, model


def _run(folder, model_cache, r, torch):
    import numpy as np
    from genx_adapter.data import FEATURES, scene_geometry
    from genx_adapter.energy_guidance import (
        GuidanceStep, OBSTACLE_MODES, ONLINE_GUIDANCE, OnlineGraspEnergy, VoxelState, build_obstacle_sdf,
        build_four_state_sdf, clean_estimate, farthest_point_sample, guidance_descent, mean_squared_penetration,
        uniform_sample,
    )
    from genx_adapter.frozen_genx import file_sha256
    from genx_adapter.infer import adapter_residual, sample
    from genx_adapter.local_geometry import LocalGeometry
    from genx_adapter.model import load_adapter
    from genx_adapter.obs_features import OBS_FEATURES_SPEC, compute_z_obs
    from genx_adapter.scripts.audit_compact import centered_points, load_chain

    device = torch.device("cuda:0")
    start = time.perf_counter()
    genx, identity, hand_identity, meta, model = load_revo_genx(r, model_cache)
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
            adapter, ck_meta = load_adapter(ck_path)
        if ck_meta["genx"] not in (identity, hand_identity):
            raise ValueError("Checkpoint does not match the release or the Revo 2 geometry")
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
    if "guidance_s_min" in r:
        if not 0 <= r["guidance_s_min"] <= guidance.s_max:
            raise ValueError("Empty or invalid guidance interval")
        guidance = replace(guidance, s_min=r["guidance_s_min"])
    # The CLI scale is calibrated to the locked translation gain. Apply the
    # same multiplier to rotation so the default keeps the verified 3:4.5 ratio.
    multiplier = r["guidance_scale"] / guidance.eta_pos
    step = GuidanceStep(r.get("eta_pos", multiplier * guidance.eta_pos),
                        r.get("eta_rot", multiplier * guidance.eta_rot),
                        r.get("clip_pos", guidance.clip_pos), r.get("clip_rot", guidance.clip_rot),
                        r.get("pivot_mode", guidance.pivot_mode))
    guided = step.active
    support = r.get("revo_support")
    if support is not None and (not guided or (mode != "E0" and ck_meta["genx"] != hand_identity)):
        raise ValueError("Revo power support requires active guidance and a matching hand")
    tail_steps = {}
    if r.get("tail_decay") or r.get("tail_tcp_cap_mm") is not None:
        tail_steps = {i: tail_step(step, i, genx.generator.kappa, decay=r.get("tail_decay", False),
                                   cap_mm=r.get("tail_tcp_cap_mm"))
                      for i in range(4, guidance.s_min - 1, -1)}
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

    capture = r.get("capture_states", False)
    if capture and (not guided or r.get("profile_repeats")):
        raise ValueError("State capture requires one guided inference")
    states, applied = [], []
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
        if capture:
            states.append((s, x.detach().clone(), base.detach().clone(),
                           observation[:, :object_dim].detach().clone()))
        eps = base
        if mode != "E0" and r["strength"] and s >= residual_s_min:
            with torch.no_grad():
                cond = torch.cat((observation[:, :object_dim], geometry_gpu.expand(len(x), -1)), dim=-1)
                eps = base + r["strength"] * adapter_residual(genx, adapter, x, base, timestep, cond,
                                                               local_geometry, strength=r["strength"])
            residual_timesteps.append(s)
        if not guidance.s_min <= s <= guidance.s_max:
            if capture:
                applied.append(eps.detach().clone())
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

        active_step = tail_steps.get(s, step)
        improved, grad, clipped = guidance_descent(x0.detach(), energy, genx, active_step, pose_energy.tcp_local)
        if not torch.isfinite(clipped).all() or not torch.isfinite(improved).all():
            raise FloatingPointError("Nonfinite clean-estimate gradient")
        guide_steps.append(float(clipped.norm(dim=1).mean()))
        if trace_terms:
            guidance_diag[-1].update(mean_delta_norm=guide_steps[-1], mean_applied_xyz_mm=float(
                (improved-x0)[:, :3].norm(dim=1).mean()) * 1000 / abs(genx.generator.kappa))
        if r.get("trace_guidance"):
            raw_gradients.append((s, grad.reshape(-1, 2, 3).norm(dim=-1)))
        output = (x-alpha.sqrt()*improved)/(1-alpha).sqrt()
        if capture:
            applied.append(output.detach().clone())
        return output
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
            revo2_coll = Path(__file__).resolve().parents[1] / "assets/x_grippers/revo2_right/coll_mesh.obj"
            pose_energy = OnlineGraspEnergy.from_scene(revo2_coll,
                                                      obj, T, plane, r["asset_tcp"], r["pregrasp_offset_m"],
                                                      r["required_table_clearance_m"], device,
                                                      settings=guidance, obstacle_field=field)
            if baseline:
                import trimesh
                mesh = revo2_coll
                raw = np.asarray(trimesh.load_mesh(mesh, process=False).vertices)
                if len(raw) > 128:
                    low = np.argsort(raw[:, 2], kind="stable")[:32]
                    remaining = np.setdiff1d(np.arange(len(raw)), low)
                    raw = raw[np.r_[low, uniform_sample(remaining, 96)]]
                pose_energy = replace(pose_energy, verts=tensor(raw))
            if support is not None:
                pose_energy = with_revo_support(pose_energy, support, hand_identity["gripper"])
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
    if capture:
        steps, noisy, frozen, embedding = zip(*states)
        if list(steps) != list(range(19, -1, -1)) * r["passes"]:
            raise ValueError("Unexpected trajectory layout")
        def batches(values):
            return torch.stack(values).cpu().numpy().reshape(r["passes"], 20, r["count"], -1)
        np.savez_compressed(folder/"states.npz", steps=np.asarray(steps).reshape(-1,20),
                            x_t=batches(noisy), eps_base=batches(frozen), eps_applied=batches(applied),
                            observation=batches(embedding), geometry=geom.cpu().numpy())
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
                                       support_mode=support["mode"] if support is not None else guidance.support_mode) if guided else None,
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
                  effective_schedulers=identity["effective_schedulers"], identity=hand_identity, frozen_release_identity=identity,
                  adapter_trained_gripper=ck_meta["genx"]["gripper"] if mode != "E0" else None,
                  step_trace=trace)
    if r.get("stable_sampling"):
        report.update(sampling_policy="deterministic_warn_only",
                      poses_sha256=hashlib.sha256(poses.tobytes()).hexdigest(),
                      scores_sha256=hashlib.sha256(scores.tobytes()).hexdigest())
    if tail_steps:
        report["tail_steps"] = {str(i): vars(value) for i, value in tail_steps.items()}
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
