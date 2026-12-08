"""A filesystem request to an isolated CUDA interpreter; no SDK or ROS in either process."""
from pathlib import Path
import os
import subprocess
import json
import tempfile
import time

import numpy as np

from .common import ADAPTER, ASSET_TCP, DEFAULT_IK_URDF, HARDWARE, MARGIN, PRE, PROJECT, dump

DEFAULT_WORKBENCH_CHECKPOINT = ADAPTER / "outputs/stage2_1201_run01/best.pt"


def model_root():
    for root in (HARDWARE, PROJECT / "whole-grasp"):
        path = root / "third_party/GraspGenX"
        weight = path / "ext/graspgenx_checkpoints/release/gen/epoch_736.pth"
        if weight.exists() and weight.stat().st_size > 1_000_000:
            return path
    raise FileNotFoundError("Released GraspGen-X generator weights missing")


def topdown_tcp(points, plane, yaw):
    # Depth of the tabletop directly below the observed top center.
    lo, hi = np.quantile(points, [.01, .99], axis=0)
    center = (lo+hi)/2
    table_z = -(plane[:2] @ center[:2]+plane[3])/plane[2]
    center[2] = (hi[2] + table_z)/2
    jaw = np.array([-np.sin(yaw), np.cos(yaw), 0.])
    T = np.eye(4)
    T[:3, :3] = np.column_stack(([0., 0., -1.], np.cross(jaw, [0., 0., -1.]), jaw))
    T[:3, 3] = center
    return T


def generate(object_points_base, environment_points_base, q_cur, table_plane_base, T_base_camera,
             *, generator="E0", seed=42, count=32, passes=1, topk=20, guidance_scale=None,
             checkpoint=None, strength=1., obstacle_mode=None, eta_pos=None, eta_rot=None,
             clip_pos=None, clip_rot=None, pivot_mode=None, trace_guidance=False):
    obj, obstacles = (np.asarray(p, dtype=np.float32) for p in (object_points_base, environment_points_base))
    if any(p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all() for p in (obj, obstacles)) or len(obj)<8:
        raise ValueError("Expected finite base-frame point clouds and a visible target")
    if min(count, passes, topk) < 1 or not np.isfinite(strength) or strength < 0:
        raise ValueError("Invalid sampler configuration")
    scale = 0. if guidance_scale is None else float(guidance_scale)
    if not np.isfinite(scale) or scale < 0:
        raise ValueError("Invalid guidance scale")
    step = {key: float(value) for key, value in dict(eta_pos=eta_pos, eta_rot=eta_rot,
                                                     clip_pos=clip_pos, clip_rot=clip_rot).items()
            if value is not None}
    if any(not np.isfinite(value) or value < 0 for value in step.values()):
        raise ValueError("Invalid guidance gain or clip")
    if pivot_mode not in (None, "asset", "tcp"):
        raise ValueError(f"Unknown guidance pivot: {pivot_mode}")
    T = np.asarray(T_base_camera, float)
    camera_pts = (obj.astype(float)-T[:3, 3]) @ T[:3, :3]
    origin = camera_pts.mean(0)
    translation = np.eye(4)
    translation[:3, 3] = origin
    centered = T @ translation
    req = dict(generator=generator, seed=seed, count=count, passes=passes, topk=min(topk,count),
               strength=0. if generator=="E0" else strength, guidance_scale=scale,
               T_base_genx_centered_camera=centered, model_input_origin_camera_m=origin,
               T_base_camera=T, table_plane_base=table_plane_base, q_generation_start=q_cur,
               required_table_clearance_m=MARGIN, pregrasp_offset_m=PRE,
               trace_guidance=trace_guidance, **step)
    if obstacle_mode is not None:
        req["obstacle_mode"] = obstacle_mode
    if pivot_mode is not None:
        req["pivot_mode"] = pivot_mode
    start = time.perf_counter()
    if generator == "geometric_topdown":
        if scale or checkpoint or step or pivot_mode not in (None, "asset"):
            raise ValueError("Geometric baseline has no diffusion model")
        # Include both closing axes around the measured target, without using its true pose.
        yaws = np.linspace(-np.pi, np.pi, count*passes, endpoint=False)
        poses = [topdown_tcp(obj, table_plane_base, yaw) @ np.linalg.inv(ASSET_TCP) for yaw in yaws]
        scores = np.ones(len(poses))
        info = dict(device="cpu", inference_s=time.perf_counter()-start, sampler="geometric_topdown")
    else:
        if generator not in ("E0","E2","E3"):
            raise ValueError("Unknown generator")
        root = model_root()
        bundle = ADAPTER/"outputs"
        ck = Path(checkpoint) if checkpoint else (bundle/("round2_full300" if generator=="E2" else "round2")/generator/"validation_best.pt")
        if ck.is_dir():
            ck = ck / ("best.pt" if (ck / "best.pt").is_file() else "validation_best.pt")
        if generator != "E0" and not ck.is_file():
            raise FileNotFoundError(f"Adapter checkpoint does not exist: {ck}")
        req.update(genx_root=str(root), checkpoint=None if generator=="E0" else str(ck.resolve()),
                   asset_tcp=ASSET_TCP, urdf=DEFAULT_IK_URDF, adapter_root=str(ADAPTER))
        with tempfile.TemporaryDirectory(prefix="nero-genx-") as tmp:
            p = Path(tmp)
            dump(p/"request.json", req)
            np.savez(p/"points.npz", obj=obj, env=obstacles)
            process_env = dict(os.environ, PYTHONPATH=str(PROJECT), OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                               PYTHONNOUSERSITE="1")
            result = subprocess.run([str(ADAPTER/".venv-m0/bin/python"), str(Path(__file__).with_name("gpu_worker.py")), tmp],
                                    env=process_env, capture_output=True, text=True, timeout=240)
            if result.returncode:
                raise RuntimeError(f"CUDA worker failed ({result.returncode})\n{result.stderr[-5000:]}\n{result.stdout[-1000:]}")
            with np.load(p/"result.npz") as arrays:
                poses, scores = arrays["poses"], arrays["scores"]
            info = json.loads((p/"model.json").read_text())
    # Native diffusion emits float32 rotations. Remove roundoff before composing
    # meter-scale CAD transforms or passing a pose to the double-precision IK.
    poses = np.asarray(poses, dtype=np.float64)
    rotations = poses[:,:3,:3]
    u, singular, vh = np.linalg.svd(rotations)
    if np.max(np.abs(singular-1)) > 1e-5 or (np.linalg.det(rotations)<=0).any():
        raise ValueError("Sampler produced an invalid rotation")
    normalized = u @ vh
    info["rotation_roundoff_max_abs"] = float(np.max(np.abs(normalized-rotations)))
    rotations[:] = normalized
    candidates = []
    for k in range(passes):
        keep = set(np.argsort(-scores[k*count:(k+1)*count],kind="stable")[:topk].tolist())
        for j in range(count):
            i = k*count+j
            candidates.append(dict(generator_index=i, pose_base_asset=np.asarray(poses[i]).tolist(),
                                   genx_score=float(scores[i]), sampler_pass=k, sample_index=j, retained_by_sampler_topk=j in keep))
    return candidates, {**req, **info, "wall_s":time.perf_counter()-start, "sampler_passes":passes}
