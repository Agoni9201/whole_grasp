"""Invoked only by genx_bridge using the adapter interpreter."""
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace


def run(folder):
    import numpy as np
    import torch
    from genx_adapter.data import FEATURES, scene_geometry
    from genx_adapter.energy_guidance import (
        GuidanceStep, OBSTACLE_MODES, ONLINE_GUIDANCE, VoxelState, build_obstacle_sdf,
        farthest_point_sample, gripper_vertices, guidance_descent, mean_squared_penetration, predicted_x0,
        scheduler_alphas, uniform_sample,
    )
    from genx_adapter.frozen_genx import FrozenGenX, file_sha256
    from genx_adapter.infer import sample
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
    genx = FrozenGenX(root,[meta],device)
    if genx.identity != identity:
        raise ValueError("Unexpected GenX release")
    mode = r["generator"]
    with np.load(folder/"points.npz") as arrays:
        obj, env = arrays["obj"], arrays["env"]
    T = np.asarray(r["T_base_genx_centered_camera"])
    plane = np.asarray(r["table_plane_base"])
    limits = np.array([j[3:] for j in load_chain(Path(r["urdf"]), "base_link", "link7")])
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
    adapter = SimpleNamespace(config=SimpleNamespace(scene_dim=sum(width for _, width in fields)))
    if mode != "E0":
        adapter, ck_meta = load_adapter(r["checkpoint"], expected_genx=identity)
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
        adapter.to(device).requires_grad_(False).eval()
    object_dim = adapter.config.scene_dim - geom.numel()
    if object_dim != fields[0][1]:
        raise ValueError("Adapter geometry width does not match its declared features")
    points = torch.from_numpy(centered_points(obj,T))[None]
    scene = SimpleNamespace(meta=meta, geometry=geom, points=points)
    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)
    guidance = ONLINE_GUIDANCE
    # The CLI scale is calibrated to the locked translation gain. Apply the
    # same multiplier to rotation so the default keeps the verified 3:4.5 ratio.
    multiplier = r["guidance_scale"] / guidance.eta_pos
    step = GuidanceStep(r.get("eta_pos", multiplier * guidance.eta_pos),
                        r.get("eta_rot", multiplier * guidance.eta_rot),
                        r.get("clip_pos", guidance.clip_pos), r.get("clip_rot", guidance.clip_rot),
                        r.get("pivot_mode", guidance.pivot_mode))
    guided = step.active
    obstacle_mode = r.get("obstacle_mode", guidance.obstacle_mode)
    if obstacle_mode not in OBSTACLE_MODES:
        raise ValueError(f"Unknown obstacle mode: {obstacle_mode}")
    if guided:
        verts = tensor(gripper_vertices(root/"assets/x_grippers/nero_2f_100/coll_mesh.obj"))
        target = tensor(uniform_sample(obj, 384))
        world, normal = tensor(T), tensor(plane[:3])
        obstacle_origin = world[:3, 3]
        # Jaw witnesses in canonical +X closing / +Z approach coordinates. Locate the
        # contact band relative to the configured SDK TCP, not the asset root.
        tcp_local = tensor(r["asset_tcp"])[:3,3]
        span = np.clip(np.quantile(np.linalg.norm(obj-T[:3,3],axis=1),.65),.008,.045)
        jaws = tcp_local + tensor([[-span,0,0],[span,0,0]])
    guide_steps = []
    raw_gradients = []
    sdf_query_events = []
    sdf = None
    @torch.inference_mode(False)
    def guide(_module, inputs, base):
        observation, timestep, x = inputs
        eps = base
        if mode != "E0" and r["strength"]:
            with torch.no_grad():
                cond = torch.cat((observation[:, :object_dim], geometry_gpu.expand(len(x), -1)), dim=-1)
                eps = base + r["strength"]*adapter(x,base,timestep,cond)
        s = int(timestep)
        if not guidance.s_min <= s <= guidance.s_max:
            return eps
        alpha = scheduler_alphas(genx, timestep.to(device).expand(len(x)), x)
        x0 = predicted_x0(x,eps,alpha,genx).detach()

        def energy(pose, v):
            poses = world @ pose
            R, t = poses[:,:3,:3], poses[:,None,:3,3]
            cad = verts @ R.transpose(1,2) + t
            sweep = torch.cat([cad-h*R[:,None,:,2] for h in (0.,.5*r["pregrasp_offset_m"],r["pregrasp_offset_m"])],dim=1)
            table = mean_squared_penetration(r["required_table_clearance_m"] - sweep @ normal - plane[3])
            obstacle = torch.zeros_like(table)
            if sdf is not None:
                start_query, end_query = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start_query.record()
                obstacle = sdf.penetration(sweep, .008)
                end_query.record()
                sdf_query_events.append((start_query, end_query))
            elif len(obstacles):
                # Center both inputs to reduce roundoff in the matrix-product Euclidean distance.
                dist = torch.cdist(sweep - obstacle_origin, centered_obstacles,
                                   compute_mode="use_mm_for_euclid_dist").amin(2)
                obstacle = mean_squared_penetration(.008 - dist)
            fingers = jaws @ R.transpose(1,2) + t
            support = torch.cdist(fingers,target,compute_mode="donot_use_mm_for_euclid_dist").amin(2).square().mean(1)
            obstacle = guidance.w_obs * obstacle
            return table + obstacle + support

        improved, grad, clipped = guidance_descent(x0, energy, genx, step, tcp_local)
        if not torch.isfinite(clipped).all() or not torch.isfinite(improved).all():
            raise FloatingPointError("Nonfinite clean-estimate gradient")
        guide_steps.append(float(clipped.norm(dim=1).mean()))
        if r.get("trace_guidance"):
            raw_gradients.append((s, grad.reshape(-1, 2, 3).norm(dim=-1)))
        return (x-alpha.sqrt()*improved)/(1-alpha).sqrt()
    torch.cuda.synchronize()
    load_s = time.perf_counter()-start
    start = time.perf_counter()
    from contextlib import nullcontext
    if guided and obstacle_mode == "unsigned_points":
        obs = env[(env@plane[:3]+plane[3]>.006) & (np.linalg.norm(env-T[:3,3],axis=1)<.22)]
        obstacles = tensor(farthest_point_sample(obs, 384))
        centered_obstacles = obstacles - obstacle_origin
    elif guided:
        sdf = build_obstacle_sdf(env, obj, r["T_base_camera"], plane, device)
    if guided:
        torch.cuda.synchronize()
    obstacle_build_s = time.perf_counter() - start if guided else None
    geometry_gpu = geom.to(device) if guided else None
    with genx.generator.diffusion_head.register_forward_hook(guide) if guided else nullcontext():
        poses,scores,initial,trace,_,_ = sample(genx,scene,adapter,0. if guided else r["strength"],
                                                r["seed"],r["count"],r["passes"])
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    sdf_stats = None
    if sdf is not None:
        counts = np.bincount(sdf.states.cpu().numpy().ravel(), minlength=len(VoxelState))
        query_times_s = [a.elapsed_time(b) / 1000 for a, b in sdf_query_events]
        sdf_stats = dict(state_counts={state.name.lower(): int(counts[state]) for state in VoxelState},
                         query_forward_s=sum(query_times_s),
                         first_query_forward_s=query_times_s[0] if query_times_s else None)
    np.savez(folder/"result.npz",poses=poses,scores=scores)
    report = dict(device=torch.cuda.get_device_name(device), torch_version=str(torch.__version__),
                  load_s=load_s, inference_s=elapsed, guidance_gradient_norms=guide_steps,
                  obstacle_build_s=obstacle_build_s, sdf_stats=sdf_stats,
                  gripper_samples=len(verts) if guided else None,
                  guidance_parameters=dict(w_obs=guidance.w_obs, clip_norm=guidance.clip_pos,
                                           s_min=guidance.s_min, s_max=guidance.s_max,
                                           guidance_scale=r["guidance_scale"]) if guided else None,
                  guidance_step=vars(step),
                  obstacle_mode=obstacle_mode, pivot_mode=step.pivot_mode,
                  raw_guidance_gradient_norms=[dict(timestep=s, pos_rot=norms.cpu().tolist())
                                               for s, norms in raw_gradients],
                  checkpoint_sha256=file_sha256(Path(r["checkpoint"])) if r["checkpoint"] else None,
                  conditioning=dict(version=version, scene_fields=fields,
                                    scene_dim=adapter.config.scene_dim, geometry_dim=geom.numel()),
                  initial_noise_sha256=hashlib.sha256(initial.cpu().numpy().tobytes()).hexdigest(),
                  denoising_steps=len(trace), model_centered_points_sha256=hashlib.sha256(points.numpy().tobytes()).hexdigest(), checkpoints=model["checkpoints"], source_sha256=identity["source_sha256"],
                  effective_schedulers=identity["effective_schedulers"], identity=identity, step_trace=trace)
    (folder/"model.json").write_text(json.dumps(report,allow_nan=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
