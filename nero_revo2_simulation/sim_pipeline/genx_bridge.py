"""A filesystem request to an isolated CUDA interpreter; no SDK or ROS in either process."""
import atexit
from pathlib import Path
import os
import select
import subprocess
import json
import tempfile
import threading
import time

import numpy as np

from .common import ADAPTER, ASSET_TCP, DEFAULT_IK_URDF, HARDWARE, MARGIN, PRE, PROJECT, dump

DEFAULT_WORKBENCH_CHECKPOINT = ADAPTER / "outputs/stage2_1201_run01/best.pt"
_UNSET_TABLE_MARGIN = object()


class PersistentCudaWorker:
    """Keep gpu_worker.py alive in --serve mode to avoid per-call cold starts."""

    def __init__(self):
        self._lock = threading.Lock()
        self._process = None
        self._command_prefix = None
        self._workspace = None
        self._reply = None
        self._log = None

    def _stop_unlocked(self):
        proc, reply, log = self._process, self._reply, self._log
        self._process = self._reply = self._log = self._command_prefix = None
        if proc is not None:
            try:
                if proc.stdin is not None and not proc.stdin.closed:
                    proc.stdin.close()
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            except OSError:
                try:
                    proc.kill()
                    proc.wait()
                except OSError:
                    pass
        if reply is not None:
            try:
                reply.close()
            except OSError:
                pass
        if log is not None:
            try:
                log.close()
            except OSError:
                pass

    def stop(self):
        with self._lock:
            self._stop_unlocked()

    def _start_unlocked(self, command_prefix, env):
        self._stop_unlocked()
        self._log = tempfile.TemporaryFile(mode="w+b")
        read_fd, write_fd = os.pipe()
        self._reply = os.fdopen(read_fd, "r")
        try:
            self._process = subprocess.Popen(
                [*command_prefix, "--serve", str(write_fd)],
                env=env,
                stdin=subprocess.PIPE,
                stdout=self._log,
                stderr=subprocess.STDOUT,
                text=True,
                pass_fds=(write_fd,),
            )
            self._command_prefix = command_prefix
            self._workspace = (os.environ if env is None else env).get("CUBLAS_WORKSPACE_CONFIG")
        except Exception:
            self._stop_unlocked()
            raise
        finally:
            os.close(write_fd)

    def _read_log_tail(self, limit=8000):
        if self._log is None:
            return ""
        size = os.fstat(self._log.fileno()).st_size
        return os.pread(self._log.fileno(), limit, max(0, size - limit)).decode(errors="replace")

    def __call__(self, command, *, env=None, timeout=240, **kwargs):
        command_prefix = tuple(command[:2])
        request_dir = str(command[2])
        with self._lock:
            if (self._process is None or self._process.poll() is not None
                    or self._command_prefix != command_prefix
                    or self._workspace != (os.environ if env is None else env).get("CUBLAS_WORKSPACE_CONFIG")):
                self._start_unlocked(command_prefix, env)
            try:
                self._process.stdin.write(request_dir + "\n")
                self._process.stdin.flush()
            except (BrokenPipeError, OSError):
                self._start_unlocked(command_prefix, env)
                self._process.stdin.write(request_dir + "\n")
                self._process.stdin.flush()
            if not select.select([self._reply], [], [], timeout)[0]:
                self._stop_unlocked()
                raise subprocess.TimeoutExpired(command, timeout)
            status = self._reply.readline().strip()
            if status == "0":
                return subprocess.CompletedProcess(command, 0, "", "")
            tail = self._read_log_tail()
            self._stop_unlocked()
            return subprocess.CompletedProcess(command, 1, "", tail)


_DEFAULT_WORKER = PersistentCudaWorker()
atexit.register(_DEFAULT_WORKER.stop)


def shutdown_worker():
    """Stop the default resident CUDA worker process if running."""
    _DEFAULT_WORKER.stop()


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
             clip_pos=None, clip_rot=None, pivot_mode=None, trace_guidance=False, profile_repeats=0,
             worker_runner=None, evidence_views=None, use_single_view_evidence=False,
             obs_margin_m=None, w_table=None, table_margin_m=_UNSET_TABLE_MARGIN, support_mode=None,
             diagnostic=None, residual_s_min=0, stable_sampling=False, guidance_s_min=None,
             tail_decay=False, tail_tcp_cap_mm=None, state_buffer=None, revo_support=None):
    """Sample grasps, with an opt-in to the fused field builder for a single exposure.

    Pass table_margin_m=None to use the required table clearance for guidance.
    Historical diagnostics use full residuals unless explicitly opted in.
    """
    obj, obstacles = (np.asarray(p, dtype=np.float32) for p in (object_points_base, environment_points_base))
    if any(p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all() for p in (obj, obstacles)) or len(obj)<8:
        raise ValueError("Expected finite base-frame point clouds and a visible target")
    if min(count, passes, topk) < 1 or not np.isfinite(strength) or strength < 0:
        raise ValueError("Invalid sampler configuration")
    scale = 0. if guidance_scale is None else float(guidance_scale)
    if not np.isfinite(scale) or scale < 0:
        raise ValueError("Invalid guidance scale")
    if guidance_s_min is not None:
        if (type(guidance_s_min) is not int or not 0 <= guidance_s_min <= 16
                or not scale or generator == "geometric_topdown"):
            raise ValueError("guidance_s_min requires positive diffusion guidance and an integer from 0 to 16")
    if type(residual_s_min) is not int or not 0 <= residual_s_min < 20:
        raise ValueError("residual_s_min must be an integer from 0 to 19")
    if residual_s_min and (generator != "E2" or not scale):
        raise ValueError("residual_s_min requires a guided E2 adapter")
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
               residual_s_min=residual_s_min,
               T_base_genx_centered_camera=centered, model_input_origin_camera_m=origin,
               T_base_camera=T, table_plane_base=table_plane_base, q_generation_start=q_cur,
               required_table_clearance_m=MARGIN, pregrasp_offset_m=PRE,
               trace_guidance=trace_guidance, **step)
    if revo_support is not None:
        if not scale or generator == "geometric_topdown" or support_mode is not None:
            raise ValueError("Revo power support requires guided diffusion with no other support override")
        req["revo_support"] = revo_support
    if state_buffer is not None:
        if state_buffer or not scale or profile_repeats:
            raise ValueError("Provide an empty state buffer and positive guidance, without profiling")
        req["capture_states"] = True
    if diagnostic is not None:
        req["diagnostic"] = diagnostic
    if guidance_s_min is not None:
        req["guidance_s_min"] = guidance_s_min
    if tail_decay or tail_tcp_cap_mm is not None:
        if guidance_s_min is None or guidance_s_min >= 5:
            raise ValueError("Tail guidance requires guidance_s_min between 0 and 4")
        if tail_tcp_cap_mm is not None:
            if pivot_mode == "asset" or not np.isfinite(tail_tcp_cap_mm) or tail_tcp_cap_mm <= 0:
                raise ValueError("tail_tcp_cap_mm must be finite and positive and use a TCP pivot")
            req["tail_tcp_cap_mm"] = float(tail_tcp_cap_mm)
        req["tail_decay"] = bool(tail_decay)
    if obstacle_mode is not None:
        req["obstacle_mode"] = obstacle_mode
    if pivot_mode is not None:
        req["pivot_mode"] = pivot_mode
    energy = {key: float(value) for key, value in dict(obs_margin_m=obs_margin_m, w_table=w_table).items()
              if value is not None}
    if table_margin_m is not _UNSET_TABLE_MARGIN:
        energy["table_margin_m"] = None if table_margin_m is None else float(table_margin_m)
    if support_mode is not None:
        energy["support_mode"] = support_mode
    if energy:
        req["guidance_energy"] = energy
    if profile_repeats:
        if profile_repeats < 0 or generator == "geometric_topdown":
            raise ValueError("CUDA profiling requires a positive repeat count and a diffusion model")
        req["profile_repeats"] = profile_repeats
    start = time.perf_counter()
    if generator == "geometric_topdown":
        if scale or checkpoint or step or energy or pivot_mode not in (None, "asset"):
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
        point_arrays = dict(obj=obj, env=obstacles)
        if evidence_views is not None and len(evidence_views) >= (1 if use_single_view_evidence else 2):
            cameras = []
            for index, (view_env, view_obj, camera) in enumerate(evidence_views):
                clouds = (np.asarray(points, dtype=np.float32) for points in (view_env, view_obj))
                view_env, view_obj = clouds
                camera = np.asarray(camera, dtype=float)
                if (any(points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
                        for points in (view_env, view_obj)) or
                        camera.shape != (4, 4) or not np.isfinite(camera).all()):
                    raise ValueError("Expected finite [N, 3] evidence clouds and [4, 4] camera poses")
                point_arrays.update({f"view_{index}_env": view_env, f"view_{index}_obj": view_obj})
                cameras.append(camera)
            if not any(len(point_arrays[f"view_{index}_obj"]) for index in range(len(cameras))):
                raise ValueError("Expected a visible target in at least one evidence view")
            req["evidence_view_cameras"] = cameras
        with tempfile.TemporaryDirectory(prefix="nero-genx-") as tmp:
            p = Path(tmp)
            if stable_sampling:
                req["stable_sampling"] = True
            dump(p/"request.json", req)
            np.savez(p/"points.npz", **point_arrays)
            process_env = dict(os.environ, PYTHONPATH=str(PROJECT), OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                               PYTHONNOUSERSITE="1")
            if stable_sampling:
                process_env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            runner = _DEFAULT_WORKER if worker_runner is None else worker_runner
            result = runner([str(ADAPTER/".venv-m0/bin/python"), str(Path(__file__).with_name("gpu_worker.py")), tmp],
                            env=process_env, capture_output=True, text=True, timeout=240)
            if result.returncode:
                raise RuntimeError(f"CUDA worker failed ({result.returncode})\n{result.stderr[-5000:]}\n{result.stdout[-1000:]}")
            with np.load(p/"result.npz") as arrays:
                poses, scores = arrays["poses"], arrays["scores"]
            if state_buffer is not None:
                with np.load(p/"states.npz", allow_pickle=False) as arrays:
                    state_buffer.update({key: arrays[key] for key in arrays.files})
            report = "report.json" if "evidence_view_cameras" in req else "model.json"
            info = json.loads((p/report).read_text())
            if stable_sampling and info.get("sampling_policy") != "deterministic_warn_only":
                raise RuntimeError("Worker did not confirm stable sampling")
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


def map_pose(env, pose_base_asset):
    """Canonical asset pose to link7 and configured TCP, both in base coordinates."""
    from sim_backend.env import as_transform
    link = as_transform(pose_base_asset) @ np.linalg.inv(env.T_link7_genx)
    return link, link @ env.T_link7_tcp
