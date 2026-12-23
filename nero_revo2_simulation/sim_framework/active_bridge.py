"""Object-independent wrist perception, grasp feedback, and next-best views."""

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
from inspect import Parameter, signature
import json
import math
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from scipy.spatial import cKDTree

from manipulator_grasp.utils.continuous_motion import ContinuousJointCurve
from sim_backend import NeroIK, SimNeroGraspArm, SimWristCamera, UnreachablePose
from sim_backend.env import NeroSimEnv
from sim_pipeline.revo_approach import pregrasp, map_vertical_region
from sim_pipeline.revo_opposition import PowerSweep, opposition_score
from sim_pipeline.genx_bridge import topdown_tcp
from sim_pipeline.revo_contact import contact_features, read_profile

from .contracts import (
    NBV_MODES, FrameworkConfig, GraspCandidate, ObservationArchive, ObservationFrame, PerceptionGraspFeedback, _integer,
)
from .executor import UnifiedExecutor, collision_blockers
from .generators import GraspGenXAdapterGenerator, GraspGenXGenerator, HeuristicAntipodalGenerator
from ._grasp_probe import GraspProbe, deproject_pixels, evidence_views
from real_nero_grasp import perception_evidence as evidence
from real_nero_grasp.active_view import _look_at_camera_pose, _look_at_camera_pose_flange_roll_candidates
from real_nero_grasp.active_view_scoring import _active_spherical_azimuths, _active_spherical_camera_position

_TIME_FIELDS = ("perception", "probe", "nbv_select", "side_motion", "generation")
_GENERATORS = {"heuristic": HeuristicAntipodalGenerator, "graspgenx": GraspGenXGenerator,
               "adapter": GraspGenXAdapterGenerator}
_TOP_PROBES = 16
_TOP_UNKNOWN_PROPOSALS = 8
_NBV_VOXEL_M = .008
_VOXEL_PRIOR_ENTROPY_BITS = 1.0  # H(Bernoulli(0.5))
_FALSIFIED = {"occupied_blocked", "table_clearance", "contact_conflict"}
_VIEW_SPEED = .65
_VIEW_ACCELERATION = 1.4
_VIEW_OVERHEAD_S = .5
_ADMITTED_STOP = "SUPPORTED_AND_TRAJECTORY_PREFLIGHT"
_VIEW_GAIN_ETA = .90
_VIEW_JOINT_WEIGHTS = np.array([1.5, 1.5, 1.2, 1.2, 1.0, .8, .6], dtype=float)
_VIEW_MAX_PATH_CHECKS = 2
_VIEW_POOL_STEP_DEG = 22.5
_VIEW_POOL_TILTS_DEG = (20., 30., 40.)
_VIEW_POOL_LIMIT_MARGIN_RAD = np.deg2rad(1.5)
_VIEW_POOL_CENTER_HEIGHT_M = .04
_VIEW_POOL_CACHE_SCHEMA_VERSION = 1
_VIEW_POOL_CACHE_ENV_VAR = "GRASP_SIM_VIEW_POOL_CACHE_DIR"
_DEFAULT_VIEW_POOL_CACHE_DIR = Path(__file__).resolve().parents[1] / "configs" / "view_pool_cache"
_VIEW_POOL_CACHE: dict[tuple, tuple] = {}
_NBV_TORCH_DEVICE: str | None = None
_NBV_GRIPPER_GEOMETRY = None
_NBV_GRIPPER_GEOMETRY_USES_CAD: bool | None = None


def _nbv_scoring_device() -> str:
    # BatchedDDA executes a per-step Python frontier loop; CPU avoids thousands of CUDA sync stalls
    # and eliminates ~1.7s CUDA context initialization overhead in standalone processes.
    return "cpu"


def _get_nbv_gripper_geometry():
    global _NBV_GRIPPER_GEOMETRY, _NBV_GRIPPER_GEOMETRY_USES_CAD
    if _NBV_GRIPPER_GEOMETRY is not None:
        return _NBV_GRIPPER_GEOMETRY, _NBV_GRIPPER_GEOMETRY_USES_CAD
    from real_nero_grasp.paths import PROJECT_ROOT as REAL_ROOT
    from real_nero_grasp.probabilistic_nbv.grasp_region_mapping import (
        NeroGripperGeometry,
        load_nero_gripper_geometry,
    )

    _NBV_GRIPPER_GEOMETRY = NeroGripperGeometry(
        asset="revo2_right",
        opening_m=0.078,
        tool_approach_axis="x",
        tcp_gripper_width_axis="z",
        # Aligned with CENTER=[0.058, 0.004, 0], TCP_Z=0.090 (tcp_z = 0.058 - H_x).
        # Exact fingertip-to-environment clearance is verified downstream by L1 MuJoCo mesh audit.
        left_finger_bounds_m=((-0.055, -0.015, -0.044), (0.005, 0.015, -0.024)),
        right_finger_bounds_m=((-0.040, -0.030, 0.026), (0.015, 0.030, 0.048)),
        body_bounds_m=(((-0.095, -0.038, 0.028), (-0.035, 0.038, 0.072)),),
    )
    _NBV_GRIPPER_GEOMETRY_USES_CAD = False
    return _NBV_GRIPPER_GEOMETRY, False


def _build_probabilistic_grasp_region(voxel_map, rows, approach_mode="legacy"):
    """Map non-falsified grasp hypotheses to voxel grasp potential using probabilistic_nbv."""
    from real_nero_grasp.probabilistic_nbv.genx_potential import GraspPotentialCandidate
    from real_nero_grasp.probabilistic_nbv.grasp_region_mapping import (
        GraspRegionMapResult,
        _map_candidate,
        map_grasp_regions,
    )

    unknown_rows = [r for r in rows if getattr(r, "outcome", None) == "unknown"]
    usable = unknown_rows or [r for r in rows if getattr(r, "outcome", None) not in _FALSIFIED]
    usable = sorted(usable, key=lambda r: -float(getattr(r.candidate, "score", 0.0)))[:_TOP_PROBES]
    if not usable:
        return None

    candidates = []
    for idx, row in enumerate(usable):
        tcp = np.asarray(row.candidate.pose_base_tcp, dtype=float)
        if tcp.shape != (4, 4) or not np.isfinite(tcp).all():
            continue
        pre, _, _ = pregrasp(tcp, approach_mode)
        score = float(np.clip(getattr(row.candidate, "score", 0.5), 0.01, 1.0))
        clearance = float(getattr(row, "table_clearance_m", 0.0))
        candidates.append(GraspPotentialCandidate(
            candidate_index=idx,
            score=score,
            T_base_tcp=tcp,
            T_base_pregrasp_tcp=pre,
            opening_m=0.10,
            table_clearance_m=clearance,
            passed_known_obstacle_filter=True,
        ))
    if not candidates:
        return None

    geometry, uses_cad = _get_nbv_gripper_geometry()
    if uses_cad:
        region = map_grasp_regions(voxel_map, candidates)
        return region if region.mapped_candidate_count > 0 else None

    start = perf_counter()
    potential = np.zeros(voxel_map.shape, dtype=np.float32)
    masks = tuple(np.zeros(voxel_map.shape, dtype=bool) for _ in range(5))
    above_table = ~voxel_map.table_below_mask()
    mapper = map_vertical_region if approach_mode == "vertical" else _map_candidate
    mapped = sum(
        mapper(voxel_map, c, geometry, 0.01, above_table, (potential, *masks))
        for c in candidates
    )
    if not mapped:
        return None
    roi = masks[0]
    axes = [np.flatnonzero(roi.any(axis=other)) for other in ((1, 2), (0, 2), (0, 1))]
    bbox = tuple((int(axis[0]), int(axis[-1]) + 1) for axis in axes)
    return GraspRegionMapResult(potential, *masks, bbox, mapped, perf_counter() - start)


def _pool_cache_hash(key: tuple) -> str:
    hasher = hashlib.sha256()
    for part in key:
        if isinstance(part, bytes):
            hasher.update(b"B:")
            hasher.update(len(part).to_bytes(4, "little"))
            hasher.update(part)
        else:
            encoded = repr(part).encode("utf-8")
            hasher.update(b"R:")
            hasher.update(len(encoded).to_bytes(4, "little"))
            hasher.update(encoded)
    return hasher.hexdigest()


def _load_view_pool_disk(cache_dir: Path, key_hash: str) -> tuple | None:
    path = cache_dir / f"pool_{key_hash[:16]}.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(payload, Mapping)
                or payload.get("schema_version") != _VIEW_POOL_CACHE_SCHEMA_VERSION
                or payload.get("cache_key") != key_hash
                or not isinstance(payload.get("candidates"), list)):
            return None
        return tuple(
            _StaticViewCandidate(
                joints_rad=np.asarray(row["joints_rad"], dtype=float),
                T_base_cam=np.asarray(row["T_base_cam"], dtype=float),
                azimuth_deg=float(row["azimuth_deg"]),
                tilt_deg=float(row["tilt_deg"]),
                position=np.asarray(row["position"], dtype=float),
            )
            for row in payload["candidates"]
        )
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None


def _save_view_pool_disk(cache_dir: Path, key_hash: str, pool: tuple) -> None:
    path = cache_dir / f"pool_{key_hash[:16]}.json"
    tmp_path = cache_dir / f".pool_{key_hash[:16]}.{os.getpid()}.tmp"
    payload = {
        "schema_version": _VIEW_POOL_CACHE_SCHEMA_VERSION,
        "cache_key": key_hash,
        "candidates": [
            {
                "joints_rad": candidate.joints_rad.tolist(),
                "T_base_cam": candidate.T_base_cam.tolist(),
                "azimuth_deg": float(candidate.azimuth_deg),
                "tilt_deg": float(candidate.tilt_deg),
                "position": candidate.position.tolist(),
            }
            for candidate in pool
        ],
    }
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_path.write_text(json.dumps(payload, allow_nan=False, indent=2), encoding="utf-8")
        os.replace(tmp_path, path)
    except OSError:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


@dataclass(frozen=True, eq=False)
class _StaticViewCandidate:
    joints_rad: np.ndarray
    T_base_cam: np.ndarray
    azimuth_deg: float
    tilt_deg: float
    position: np.ndarray

    def __post_init__(self):
        for name, shape in (("joints_rad", (7,)), ("T_base_cam", (4, 4)), ("position", (3,))):
            value = np.array(getattr(self, name), dtype=float, copy=True)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid {name}")
            value.flags.writeable = False
            object.__setattr__(self, name, value)


@dataclass
class _ProbeRound:
    rows: list
    candidate: GraspCandidate | None
    endpoint_ik_checked: int
    blocking_ratio: dict[str, float]
    preflight_blocked: bool
    trajectory_failures: list
    preflight_budget_exhausted: bool = False

    @property
    def all_blocked(self):
        return bool(self.blocking_ratio) and self.all_falsified

    @property
    def all_falsified(self):
        return bool(self.rows) and all(r.outcome in _FALSIFIED for r in self.rows)

    @property
    def has_unknown(self):
        return any(r.outcome == "unknown" for r in self.rows)


def _grasp_entropy_voxels(rows):
    proposals = sorted((row for row in rows if row.outcome == "unknown" and len(row.verify_points)),
                       key=lambda row: -row.candidate.score)[:_TOP_UNKNOWN_PROPOSALS]
    if not proposals:
        return np.empty((0, 3)), np.empty((0, 3)), np.empty(0)

    scores = np.maximum([row.candidate.score for row in proposals], 0.)
    max_score = scores.max()
    # Uniform weights cover generators that provide no positive scores.
    weights = scores / max_score if max_score > 0 else np.ones(len(proposals))
    weights /= weights.sum()

    points, normals, importance = [], [], []
    for row, weight in zip(proposals, weights):
        if weight == 0:
            continue
        indices = evidence.representatives(row.verify_points, _NBV_VOXEL_M)
        points.append(row.verify_points[indices])
        normals.append(row.verify_normals[indices])
        importance.append(np.full(len(indices), weight))

    points = np.vstack(points)
    # Each proposal contributes its weight once per voxel. Shared voxels keep
    # the highest-scoring proposal's geometry and sum the proposals' weights.
    _, representatives, voxel_ids = np.unique(np.floor(points / _NBV_VOXEL_M).astype(np.int64), axis=0,
                                             return_index=True, return_inverse=True)
    voxel_weights = np.bincount(voxel_ids, weights=np.concatenate(importance))
    return points[representatives], np.vstack(normals)[representatives], voxel_weights


def _accepts_evidence_views(backend):
    declared = getattr(backend, "supports_evidence_views", None)
    if declared is not None:
        return declared
    # Preserve the calling convention of external generators without a declaration.
    try:
        parameters = signature(backend.generate).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(param.kind == Parameter.VAR_KEYWORD or
               (param.name == "evidence_views" and
                param.kind in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY))
               for param in parameters)


class ActivePerceptionBridge:
    """Acquire a grasp hypothesis without executing it.

    Pass the primary target's instance ID to apply the separate target and
    obstacle budgets. With no primary ID, every instance uses the target budget.
    The caller owns an injected camera. Each call replaces `last_trace`.
    """

    def __init__(self, env, archive=None, *, config=None, camera=None, generator=None, target_instance_id=None,
                 executor=None, debug_log=None, camera_mode="clean", noise_seed=0):
        self.env = env
        self.archive = ObservationArchive.for_scene(env) if archive is None else archive
        self.config = FrameworkConfig() if config is None else config
        self.camera = camera
        self.camera_mode = camera_mode
        self.noise_rng = np.random.default_rng(noise_seed)
        self.generator = generator
        self.sampling_renderer = None
        self.debug_log = debug_log
        self.target_instance_id = None if target_instance_id is None else _integer(target_instance_id, "target_instance_id")
        self.arm = SimNeroGraspArm(env)
        self.ik = NeroIK(env, global_seeds=3)
        self.executor = UnifiedExecutor(env, config=self.config) if executor is None else executor
        self.power_sweep = (PowerSweep(self.executor.arm)
                            if self.config.revo_opposition or self.config.revo_opposition_gate else None)
        self.revo_contact = None
        if self.config.revo_contact_profile is not None:
            if self.executor.arm.preset != "power":
                raise ValueError("Revo contact ranking requires fixed power closure")
            self.revo_contact = read_profile(self.config.revo_contact_profile)
        self._view_data = mj.MjData(env.model)
        self._robot = {i for i in range(env.model.nbody) if env.model.body(i).name.startswith(("nero_", "right_"))}
        self._table_ids = self._collect_table_body_ids(env.model)
        self.last_trace = {}
        self.last_blocking_ratio: dict[str, float] = {}
        self.last_admitted_candidates = []
        self._view_pool_key = None
        self._view_pool = ()
        self._view_anchor = None

    @staticmethod
    def _collect_table_body_ids(model):
        try:
            root = int(model.body("table").id)
        except Exception:
            return set()
        ids = {root}
        parentid = getattr(model, "body_parentid", None)
        if parentid is not None:
            changed = True
            while changed:
                changed = False
                for body_id in range(model.nbody):
                    if body_id not in ids and int(parentid[body_id]) in ids:
                        ids.add(body_id)
                        changed = True
        return ids

    def _generator(self, override):
        backend = override if override is not None else self.generator
        if backend is None:
            backend = self.config.generator
        if isinstance(backend, str):
            if backend not in _GENERATORS:
                raise ValueError(f"Unknown generator {backend!r}")
            return _GENERATORS[backend]()
        if not callable(getattr(backend, "generate", None)):
            raise TypeError("Expected a generator name or a grasp generator")
        return backend

    def _capture(self, label):
        if self.camera is None:
            # Reuse the RNG across exposures even when the renderer is reopened.
            with SimWristCamera(self.env, width=640, height=360, mode=self.camera_mode,
                                noise_seed=self.noise_rng) as camera:
                frame = camera.read()
                if (self.sampling_renderer is None and isinstance(self.generator, GraspGenXGenerator)
                        and self.generator.sampler_options.get("stable_sampling")):
                    from OpenGL import GL
                    self.sampling_renderer = (GL.glGetString(GL.GL_RENDERER) or b"unknown").decode(errors="replace")
        else:
            frame = self.camera.read()
        self.archive.add_frame(ObservationFrame.from_sim_frame(frame, label))

    def _observe(self, instance_id, target_masks, whole_masks, times):
        start = perf_counter()
        observation = self.archive.build_instance_observation_from_archive(
            instance_id, target_mask_override=target_masks, whole_object_mask_override=whole_masks)
        times["perception"] += perf_counter()-start
        return observation

    def _generate(self, backend, observation, times):
        if len(observation.target_points_base) < 8:
            return []
        start = perf_counter()
        frame = self.archive.frames[-1]
        count = sum(np.any(v.target_mask & np.isfinite(v.depth) & (v.depth > .05) & (v.depth < 3.))
                    for v in observation.views)
        generate = backend.generate
        options = {"source_view_count": count}
        if _accepts_evidence_views(backend):
            options["evidence_views"] = evidence_views(observation.views)
        candidates = generate(observation.target_points_base, observation.environment_points_base,
                              self.env.table_plane_base, frame.T_base_camera, self.arm.get_joint_angles(), **options)
        if isinstance(backend, GraspGenXGenerator) and backend.sampler_options.get("stable_sampling"):
            backend.sampling_log[-1].update(renderer=self.sampling_renderer,
                                            depth_sha256=hashlib.sha256(frame.depth_m.tobytes()).hexdigest(),
                                            segmentation_sha256=hashlib.sha256(frame.seg_body_ids.tobytes()).hexdigest())
        times["generation"] += perf_counter()-start
        self.last_trace["generation_calls"] += 1
        return sorted(candidates, key=lambda c: -c.score)[:_TOP_PROBES]

    def _endpoint_ik(self, tcp, seed):
        """Run only one DLS seed to the commanded grasp endpoint."""
        env = self.env
        world_flange = env.T_world_base @ tcp @ np.linalg.inv(env.T_link7_tcp)
        return self.ik._dls(world_flange, seed)

    def _probe(self, memory, observation, times, *, instance_id, clear_slot_index, ignore_blocker_ids=None):
        start = perf_counter()
        probe = GraspProbe(observation, self.env.table_plane_base, self.config, ignore_blocker_ids=ignore_blocker_ids)
        rows = [probe.evaluate(candidate) for candidate in memory]
        opposition = {}
        if self.power_sweep is not None and self.env.model.body(instance_id).name == "target":
            for row in rows:
                row.candidate.meta.pop("revo_opposition", None)
                if row.outcome == "supported":
                    candidate = row.candidate
                    scan = self.power_sweep.evaluate(candidate.pose_base_asset, observation.target_points_base)
                    candidate.meta["revo_opposition"] = scan
                    opposition[candidate.candidate_id] = scan
                    if not scan["bilateral"]:
                        # Incomplete point clouds cannot establish that IK failed.
                        row.outcome = "unknown"
        eligible = [row for row in rows if row.outcome == "supported"]
        if opposition and self.config.revo_opposition:
            eligible.sort(key=lambda row: (-opposition_score(row.candidate.meta["revo_opposition"]),
                                           -row.candidate.score))
        # Only prioritize supported target grasps. Recompute against the current
        # observation for both reused and new candidates. Leave NBV scores alone.
        if self.revo_contact is not None and eligible and self.env.model.body(instance_id).name == "target":
            mean, scale, digest = self.revo_contact
            plane = self.env.table_plane_base
            center = topdown_tcp(observation.target_points_base, plane, 0.)[:3,3]
            for row in eligible:
                c = row.candidate
                feat = contact_features(c.pose_base_asset, center, plane, scale)
                c.meta.update(revo_contact_distance_m=float(np.linalg.norm(feat-mean)),
                              revo_contact_profile_sha256=digest)
            eligible.sort(key=lambda row: row.candidate.meta["revo_contact_distance_m"])
        seed = np.array(self.arm.get_joint_angles(), dtype=float, copy=True)
        checked = trajectory_checked = 0
        admitted = []
        trajectory_failures = []
        blockers = set()
        excluded = set(ignore_blocker_ids or ()) | {instance_id, self.target_instance_id}
        max_admitted = self.config.max_admitted_candidates
        max_preflights = self.config.max_trajectory_preflights
        for row in eligible:
            if len(admitted) >= max_admitted or trajectory_checked >= max_preflights:
                break
            checked += 1
            candidate = row.candidate
            if self._endpoint_ik(np.asarray(candidate.pose_base_tcp), seed.copy()) is None:
                continue
            body_name = self.env.model.body(instance_id).name
            mode = "target" if body_name == "target" else "clear_obstacle"
            trajectory_checked += 1
            preflight = self.executor.execute_pick(body_name, candidate, mode=mode, clear_slot_index=clear_slot_index,
                                                   preflight_only=True)
            if preflight.preflight_passed:
                admitted.append(candidate)
                if len(admitted) >= max_admitted:
                    break
                continue
            trajectory_failures.append(dict(candidate_id=candidate.candidate_id, reason=preflight.failure_reason))
            blockers.update(i for i in collision_blockers(self.env, preflight.failure_reason)
                            if i not in excluded)
        self.last_admitted_candidates = admitted
        best = admitted[0] if admitted else None
        ratio = probe.blocking_ratio(rows)
        if blockers and best is None:
            # Keep preflight-only IDs without assigning them a measured penetration.
            weight = 0. if ratio else 1. / len(blockers)
            for instance in sorted(blockers):
                ratio.setdefault(str(instance), weight)
        remaining = [row.candidate.candidate_id for row in eligible[checked:]]
        exhausted = best is None and trajectory_checked >= max_preflights and bool(remaining)
        result = _ProbeRound(rows, best, checked, ratio, bool(blockers), trajectory_failures, exhausted)
        self.last_blocking_ratio = dict(result.blocking_ratio)
        report = dict(candidate_count=len(rows), revo_opposition=opposition, endpoint_ik_checked=checked, all_blocked=result.all_blocked,
                      preflight_budget_exhausted=exhausted, unchecked_supported_ids=remaining,
                      preflight_limit=max_preflights, supported_count=len(eligible),
                      trajectory_preflight_checked=trajectory_checked, trajectory_failures=trajectory_failures,
                      selected_id=best.candidate_id if best else None, candidates=[r.report() for r in rows])
        self.last_trace["probe_rounds"].append(report)
        if self.debug_log is not None:
            self.last_observation, self.last_candidates = observation, list(memory)
            totals = np.sum([r.ray_counts for r in rows], axis=0) if rows else np.zeros(3)
            ray_total = totals.sum()
            self.debug_log("L2 L0/L1/L2 probes", dict(
                instance_id=self.last_trace["instance_id"],
                Occupied=float(totals[0] / ray_total) if ray_total else None,
                Unknown=float(totals[2] / ray_total) if ray_total else None,
                blocked_candidate_fraction=(sum(r.outcome == "occupied_blocked" for r in rows) / len(rows)
                                            if rows else None),
                blocking_instance_ids=list(map(int, ratio)), **report))
        times["probe"] += perf_counter()-start
        return result

    @staticmethod
    def _source_novelty(previous_points, new_view):
        depth = new_view.depth
        v, u = np.nonzero(new_view.target_mask & np.isfinite(depth) & (depth > .05) & (depth < 3.))
        if not len(v):
            return 0.
        points = deproject_pixels(new_view, v, u, depth[v, u])
        points = points[evidence.representatives(points, .0025)]
        if not len(previous_points):
            return 1.
        return float(np.mean(cKDTree(previous_points).query(points)[0] > .004))

    @staticmethod
    def _merge(previous, new):
        # IDs may restart at zero on a new sampler call. Preserve distinct poses.
        candidates = []
        seen = set()
        for candidate in sorted([*previous, *new], key=lambda c: -c.score):
            key = np.asarray(candidate.pose_base_tcp).round(5).tobytes()
            if key not in seen:
                candidates.append(candidate)
                seen.add(key)
        return candidates

    def _capture_view_anchor(self):
        if getattr(self, "_view_anchor", None) is not None:
            return
        executor = getattr(self, "executor", None)
        q_obs = getattr(executor, "observation_q", None)
        if q_obs is None or not isinstance(q_obs, np.ndarray) or q_obs.shape != (7,):
            arm = getattr(self, "arm", None)
            if arm is None or not callable(getattr(arm, "get_joint_angles", None)):
                return
            q_obs = np.array(arm.get_joint_angles(), dtype=float, copy=True)
        else:
            q_obs = np.array(q_obs, dtype=float, copy=True)
        env = getattr(self, "env", None)
        if env is None or not callable(getattr(env, "T_base_camera_optical", None)) or not callable(getattr(env, "T_base_link7", None)):
            return
        try:
            T_cam = np.array(env.T_base_camera_optical(q_obs), dtype=float, copy=True)
            T_link7 = np.array(env.T_base_link7(q_obs), dtype=float, copy=True)
        except TypeError:
            T_cam = np.array(env.T_base_camera_optical(), dtype=float, copy=True)
            T_link7 = np.array(env.T_base_link7(), dtype=float, copy=True)
        arm = getattr(self, "arm", None)
        flange_pose = None
        if arm is not None and callable(getattr(arm, "get_flange_pose", None)):
            flange_pose = np.array(arm.get_flange_pose(), dtype=float, copy=True)
        self._view_anchor = (q_obs, T_cam, T_link7, flange_pose)

    @staticmethod
    def _estimate_pool_center(T_base_cam, table_plane):
        T = np.asarray(T_base_cam, dtype=float)
        plane = np.asarray(table_plane, dtype=float)
        norm = np.linalg.norm(plane[:3])
        if not np.isfinite(norm) or norm < 1.e-9:
            return None
        normal = plane[:3] / norm
        d = plane[3] / norm
        origin = T[:3, 3]
        ray = T[:3, 2]
        height = float(origin @ normal + d)
        if height < 0:
            normal, d, height = -normal, -d, -height
        down = float(-ray @ normal)
        if height <= 0 or down <= 1.e-6:
            return None
        center = origin + (height / down) * ray + _VIEW_POOL_CENTER_HEIGHT_M * normal
        return center if np.isfinite(center).all() else None

    def _pool_cache_key(self):
        q_obs, T_cam, T_link7, _ = self._view_anchor

        def packed(value):
            return np.asarray(value, dtype=np.float64).round(9).tobytes()

        return (
            packed(self.env.table_plane_base),
            packed(self.env.T_world_base),
            packed(q_obs),
            packed(T_cam),
            packed(T_link7),
            packed(self.env.lower),
            packed(self.env.upper),
            _VIEW_POOL_STEP_DEG,
            _VIEW_POOL_TILTS_DEG,
            _VIEW_POOL_LIMIT_MARGIN_RAD,
            _VIEW_POOL_CENTER_HEIGHT_M,
        )

    def _view_joint_limits_ok(self, q):
        q = np.asarray(q, dtype=float)
        margin = _VIEW_POOL_LIMIT_MARGIN_RAD
        return bool(
            q.shape == (7,)
            and np.isfinite(q).all()
            and np.all(q >= np.asarray(self.env.lower) + margin)
            and np.all(q <= np.asarray(self.env.upper) - margin)
        )

    def _prepare_view_obstacles(self, observation):
        """Build a conservative surface check from visible object pixels only."""
        self._view_obstacles = None
        if getattr(getattr(self, "config", None), "view_collision_mode", "oracle") != "observed":
            return
        model = self.env.model
        if model.nmocap:
            raise ValueError("Observed NBV requires a scene without mocap bodies")
        world = self.env.T_world_base
        parts = []
        for view in observation.views:
            v, u = np.nonzero(view.valid & (view.whole_object_mask | (view.non_target_instance_ids >= 0)))
            if len(v):
                parts.append(deproject_pixels(view, v, u, view.depth[v, u]))
        points = np.vstack(parts) if parts else np.empty((0, 3))
        self._view_obstacles = cKDTree(points @ world[:3, :3].T + world[:3, 3])
        self._arm_geoms = np.flatnonzero(
            np.isin(model.geom_bodyid, list(self._robot)) & ((model.geom_contype | model.geom_conaffinity) != 0))

    def _init_view_data(self, *, execution_check=False):
        env, d = self.env, self._view_data
        if not execution_check and getattr(self, "_view_obstacles", None) is not None:
            # This scratch state never uses measured free-body poses. Park all
            # scene objects away from the arm; retain self and table collisions.
            d.qpos[:] = env.model.qpos0
            for i, name in enumerate(env.object_names):
                joint = d.joint(name + "_free")
                joint.qpos[:] = (5. + i, 0., 5., 1., 0., 0., 0.)
            for name in ("gripper_joint1", "gripper_joint2"):
                d.joint(name).qpos[:] = env.data.joint(name).qpos
            return
        d.qpos[:] = env.data.qpos
        if getattr(env.model, "nmocap", 0):
            d.mocap_pos[:] = env.data.mocap_pos
            d.mocap_quat[:] = env.data.mocap_quat

    def _view_surface_overlap(self):
        tree = getattr(self, "_view_obstacles", None)
        if tree is None or not tree.n:
            return False
        data = self._view_data
        ids = self._arm_geoms
        bounds = self.env.model.geom_aabb[ids]
        rotations = data.geom_xmat[ids].reshape(-1, 3, 3)
        centers = data.geom_xpos[ids] + np.einsum("nij,nj->ni", rotations, bounds[:, :3])
        half = bounds[:, 3:] + .005
        nearby = tree.query_ball_point(centers, np.linalg.norm(half, axis=1))
        for i, rows in enumerate(nearby):
            if rows:
                local = (tree.data[rows] - centers[i]) @ rotations[i]
                if np.any(np.all(np.abs(local) <= half[i], axis=1)):
                    return True
        return False

    def _view_endpoint_safe(self, q, *, static_only=False):
        if not self._view_joint_limits_ok(q):
            return False
        env, d = self.env, self._view_data
        model = env.model
        self._init_view_data()
        d.qpos[env.q_indices] = q
        mj.mj_kinematics(model, d)
        mj.mj_comPos(model, d)
        mj.mj_collision(model, d)
        table_ids = getattr(self, "_table_ids", set())
        for contact in d.contact:
            if contact.dist >= 0:
                continue
            a, b = (int(i) for i in model.geom_bodyid[contact.geom])
            robot_a, robot_b = a in self._robot, b in self._robot
            if not (robot_a or robot_b):
                continue
            if not static_only:
                return False
            if robot_a and robot_b:
                return False
            if a in table_ids or b in table_ids:
                return False
        return static_only or not self._view_surface_overlap()

    def _resolve_view_pool_cache_dir(self) -> Path | None:
        override = getattr(self, "_view_pool_cache_dir", None)
        if override is not None:
            return Path(override)
        env_override = os.environ.get(_VIEW_POOL_CACHE_ENV_VAR)
        if env_override:
            return Path(env_override)
        if isinstance(getattr(self, "env", None), NeroSimEnv) and isinstance(getattr(self, "arm", None), SimNeroGraspArm):
            return _DEFAULT_VIEW_POOL_CACHE_DIR
        return None

    def _get_view_pool(self):
        if getattr(self, "_view_anchor", None) is None:
            return ()
        env = self.env
        required = ("table_plane_base", "T_world_base", "lower", "upper", "q_indices",
                    "T_base_camera_optical", "T_base_link7", "model", "data")
        if not all(hasattr(env, name) for name in required) or getattr(self, "ik", None) is None:
            return ()
        key = self._pool_cache_key()
        if key == getattr(self, "_view_pool_key", None):
            return self._view_pool
        cached = _VIEW_POOL_CACHE.get(key)
        if cached is not None:
            self._view_pool_key = key
            self._view_pool = cached
            return cached
        cache_dir = self._resolve_view_pool_cache_dir()
        key_hash = _pool_cache_hash(key)
        if cache_dir is not None:
            disk_cached = _load_view_pool_disk(cache_dir, key_hash)
            if disk_cached is not None:
                _VIEW_POOL_CACHE[key] = disk_cached
                self._view_pool_key = key
                self._view_pool = disk_cached
                return disk_cached
        q_obs, T_cam, T_link7, flange_pose = self._view_anchor
        center = self._estimate_pool_center(T_cam, env.table_plane_base)
        if center is None:
            self._view_pool_key = key
            self._view_pool = ()
            return ()
        camera_flange = np.linalg.inv(T_cam) @ T_link7
        radius = float(np.clip(np.linalg.norm(T_cam[:3, 3] - center), .34, .44))
        pool = []
        for azimuth in _active_spherical_azimuths(_VIEW_POOL_STEP_DEG):
            for tilt in _VIEW_POOL_TILTS_DEG:
                position = _active_spherical_camera_position(center, radius, azimuth, tilt)
                rolls = _look_at_camera_pose_flange_roll_candidates(
                    position, center, camera_flange, flange_pose, roll_samples=12)
                for roll in rolls[:6]:
                    try:
                        q = self.ik.solve(roll["flange_pose"], q_obs.copy(), frame="link7", first_feasible=True)
                    except UnreachablePose:
                        continue
                    q = np.asarray(q, dtype=float)
                    if not self._view_endpoint_safe(q, static_only=True):
                        continue
                    goal_cam = np.asarray(roll["T_base_camera"], dtype=float)
                    try:
                        T_candidate = np.asarray(env.T_base_camera_optical(q), dtype=float)
                    except TypeError:
                        T_candidate = goal_cam
                    angle_cos = (np.trace(T_candidate[:3, :3].T @ goal_cam[:3, :3]) - 1.) * .5
                    if (np.linalg.norm(T_candidate[:3, 3] - goal_cam[:3, 3]) > .003
                            or np.arccos(np.clip(angle_cos, -1., 1.)) > np.deg2rad(1.)):
                        continue
                    pool.append(_StaticViewCandidate(
                        joints_rad=q,
                        T_base_cam=T_candidate,
                        azimuth_deg=float(np.rad2deg(azimuth)),
                        tilt_deg=float(tilt),
                        position=T_candidate[:3, 3],
                    ))
                    break
        result = tuple(pool)
        _VIEW_POOL_CACHE[key] = result
        if cache_dir is not None and result:
            _save_view_pool_disk(cache_dir, key_hash, result)
        self._view_pool_key = key
        self._view_pool = result
        return result

    def _safe_view_path(self, start, goal, *, execution_check=False):
        env, d = self.env, self._view_data
        curve = ContinuousJointCurve([start, goal], env.lower, env.upper, .3, _VIEW_SPEED, _VIEW_ACCELERATION)
        samples = max(2, math.ceil(curve.duration*_VIEW_SPEED/.018)+1)
        self._init_view_data(execution_check=execution_check)
        for q in curve.position(np.linspace(0, curve.duration, samples)):
            d.qpos[env.q_indices] = q
            mj.mj_kinematics(env.model, d)
            mj.mj_comPos(env.model, d)
            mj.mj_collision(env.model, d)
            for contact in d.contact:
                if contact.dist < 0 and any(int(i) in self._robot for i in env.model.geom_bodyid[contact.geom]):
                    return False, curve.duration
            if not execution_check and self._view_surface_overlap():
                return False, curve.duration
        return True, curve.duration

    def _view_motion_allowed(self, goal, trace):
        """After selection, the simulator can veto the move but cannot rerank views."""
        if self.config.view_collision_mode == "oracle":
            return True
        safe, _ = self._safe_view_path(self.arm.get_joint_angles(), goal, execution_check=True)
        trace.setdefault("execution_checks", []).append(bool(safe))
        if not safe:
            trace["status"] = "view_motion_veto"
        return safe

    @staticmethod
    def _fallback_view_grid(center, radius):
        for azimuth in _active_spherical_azimuths(22.5):
            for tilt in (20., 30., 40.):
                position = _active_spherical_camera_position(center, radius, azimuth, tilt)
                yield dict(
                    position=position,
                    T_base_cam=_look_at_camera_pose(position, center),
                    azimuth_deg=float(np.rad2deg(azimuth)),
                    tilt_deg=float(tilt),
                )

    def _score_pool_probabilistic_nbv(self, pool, observation, round_result, mode, center, positions, direction, fixed_azimuth):
        """Score fixed-center pool views via real_nero_grasp.probabilistic_nbv (VoxelMap + M3 + R1_soft)."""
        points, _, views = observation
        if not views or len(points) < 5:
            return None

        eligible = []
        for idx, candidate in enumerate(pool):
            position = np.asarray(candidate.position, dtype=float)
            ray = position - center
            distance = float(np.linalg.norm(ray))
            if distance < 1.e-9:
                continue
            ray = ray / distance
            separation = float(np.min(np.arccos(np.clip(direction @ ray, -1., 1.))))
            if separation < np.deg2rad(13.) or np.min(np.linalg.norm(positions - position, axis=1)) < .07:
                continue
            azimuth = float(np.arctan2(ray[1], ray[0]))
            fixed_error = abs(np.arctan2(np.sin(azimuth - fixed_azimuth), np.cos(azimuth - fixed_azimuth)))
            fixed_cost = float(fixed_error + abs(candidate.tilt_deg - 30.) / 30.)
            eligible.append((idx, candidate, distance, fixed_cost))
        if not eligible:
            return None

        from real_nero_grasp.probabilistic_nbv.sensor_model import update_from_depth_image
        from real_nero_grasp.probabilistic_nbv.target_region import build_target_region
        from real_nero_grasp.probabilistic_nbv.task_gain import evaluate_task_gain
        from real_nero_grasp.probabilistic_nbv.voxel_map import VoxelMap

        anchor = getattr(self, "_view_anchor", None)
        pool_center = (
            self._estimate_pool_center(anchor[1], self.env.table_plane_base)
            if anchor is not None else None
        )
        if pool_center is None:
            pool_center = center

        voxel_map = VoxelMap(pool_center, self.env.table_plane_base)
        for view in views:
            non_target_mask = view.non_target_instance_ids >= 0
            depth = view.depth
            t_mask = view.target_mask
            intr = view.intrinsics
            h, w = depth.shape[:2]
            if h >= 240 and w >= 320:
                stride = 2
                depth = depth[::stride, ::stride]
                t_mask = t_mask[::stride, ::stride]
                non_target_mask = non_target_mask[::stride, ::stride]
                intr = dict(
                    fx=intr["fx"] / stride,
                    fy=intr["fy"] / stride,
                    cx=intr["cx"] / stride,
                    cy=intr["cy"] / stride,
                    width=depth.shape[1],
                    height=depth.shape[0],
                )
            update_from_depth_image(
                voxel_map,
                depth,
                intr,
                view.T_base_camera,
                target_mask=t_mask,
                non_target_mask=non_target_mask,
            )
        if voxel_map.version == 0:
            return None

        last_view = views[-1]
        try:
            target_region = build_target_region(
                voxel_map,
                points,
                last_view.T_base_camera,
                last_view.intrinsics,
            )
        except ValueError:
            return None

        grasp_enabled = mode != "geometry_nbv"
        grasp_region = (
            _build_probabilistic_grasp_region(voxel_map, getattr(round_result, "rows", ()), self.config.approach_mode)
            if grasp_enabled else None
        )

        by_id = {}
        wrapped = []
        for idx, candidate, distance, fixed_cost in eligible:
            by_id[idx] = (candidate, fixed_cost)
            wrapped.append(SimpleNamespace(
                candidate_id=idx,
                T_base_cam=candidate.T_base_cam,
                tilt_deg=candidate.tilt_deg,
                azimuth_deg=candidate.azimuth_deg,
                radius_m=distance,
            ))

        report = evaluate_task_gain(
            wrapped,
            voxel_map,
            target_region,
            last_view.intrinsics,
            grasp_enabled=(grasp_region is not None),
            grasp_lambda=1.0,
            grasp_region=grasp_region,
            distance_model="M3",
            visibility_model="R1_soft",
            target_points_base=points,
            resolution_wh=(80, 45),
            device=_nbv_scoring_device(),
        )

        ranked = []
        for score in report.ranked_scores:
            candidate, fixed_cost = by_id[score.candidate_id]
            ranked.append(dict(
                position=candidate.position,
                T_base_cam=candidate.T_base_cam,
                joints_rad=candidate.joints_rad,
                azimuth_deg=candidate.azimuth_deg,
                tilt_deg=candidate.tilt_deg,
                expected_entropy_drop_bits=float(score.total_gain),
                geometry_gain=float(score.geometry_gain),
                grasp_gain=float(score.grasp_gain),
                total_gain=float(score.total_gain),
                grasp_share=float(score.grasp_share),
                fixed_cost=fixed_cost,
                scoring_backend="probabilistic_nbv_r1_soft",
                nbv_distance_model=report.distance_model,
                nbv_visibility_model=report.visibility_model,
                nbv_grasp_status=report.grasp_status,
            ))
        return ranked

    def _view_ranking(self, observation, round_result, mode):
        frames = self.archive.frames
        points, environment, _ = observation
        if not len(points):
            return np.empty((0, 3)), []
        center = np.median(points, axis=0)
        positions = np.array([f.T_base_camera[:3, 3] for f in frames])
        direction = positions-center
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        radius = float(np.clip(np.linalg.norm(positions[0]-center), .34, .44))
        fixed_azimuth = np.arctan2(*direction[0, [1, 0]]) + (1 if len(frames) == 1 else -1)*np.deg2rad(65.)

        pool = self._get_view_pool()
        if pool and mode in ("adaptive", "geometry_nbv"):
            unified = self._score_pool_probabilistic_nbv(
                pool, observation, round_result, mode, center, positions, direction, fixed_azimuth,
            )
            if unified:
                return center, sorted(unified, key=lambda r: -r["expected_entropy_drop_bits"])

        explore = mode == "geometry_nbv"
        if not explore:
            witnesses, normals, weights = _grasp_entropy_voxels(round_result.rows)
            explore = not len(witnesses)
        if explore:
            # Observed surface voxels stand in for geometry exposed by a new angle.
            surface = points[evidence.representatives(points, _NBV_VOXEL_M)]
            witnesses = surface[np.linspace(0, len(surface)-1, min(80, len(surface)), dtype=int)]
            normals = witnesses-center
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1.e-9)
            weights = np.ones(len(witnesses))

        plane = self.env.table_plane_base
        nearby = environment[(np.max(np.abs(environment-center), axis=1) < .25)
                             & (environment @ plane[:3]+plane[3] > .010)]
        nearby = nearby[evidence.representatives(nearby, .007)]
        # A coarse z-buffer predicts visibility from the measured scene only.

        def rank(candidates):
            ranked = []
            for option in candidates:
                position = np.asarray(option["position"], dtype=float)
                ray = position - center
                distance = np.linalg.norm(ray)
                if distance < 1.e-9:
                    continue
                ray = ray / distance
                separation = float(np.min(np.arccos(np.clip(direction @ ray, -1., 1.))))
                if separation < np.deg2rad(13.) or np.min(np.linalg.norm(positions - position, axis=1)) < .07:
                    continue
                visible = evidence.visible_validation_gain(option["T_base_cam"], witnesses, normals, weights, nearby)
                novelty = math.sin(min(separation, math.pi/2)) if explore else 1.
                # The visibility helper normalizes by total voxel weight.
                entropy_bits = float(_VOXEL_PRIOR_ENTROPY_BITS * visible * novelty)
                if not np.isfinite(entropy_bits) or entropy_bits < 0:
                    continue
                azimuth = float(np.arctan2(ray[1], ray[0]))
                tilt = option["tilt_deg"]
                fixed_error = abs(np.arctan2(np.sin(azimuth-fixed_azimuth), np.cos(azimuth-fixed_azimuth)))
                fixed_cost = fixed_error+abs(tilt-30.)/30.
                ranked.append(dict(
                    **option,
                    expected_entropy_drop_bits=entropy_bits,
                    fixed_cost=float(fixed_cost),
                ))
            return ranked

        records = []
        if pool:
            records = rank(
                dict(
                    position=c.position,
                    T_base_cam=c.T_base_cam,
                    joints_rad=c.joints_rad,
                    azimuth_deg=c.azimuth_deg,
                    tilt_deg=c.tilt_deg,
                )
                for c in pool
            )
        if not records:
            records = rank(self._fallback_view_grid(center, radius))
        return center, sorted(records, key=lambda r: r["fixed_cost"] if mode == "fixed_3view"
                              else -r["expected_entropy_drop_bits"])

    def _select_center_view(self, center):
        q_start = self.arm.get_joint_angles()
        position = np.asarray(center, dtype=float) + np.array([0., 0., .35])
        camera_flange = np.linalg.inv(self.env.T_base_camera_optical()) @ self.env.T_base_link7()
        rolls = _look_at_camera_pose_flange_roll_candidates(
            position, center, camera_flange, self.arm.get_flange_pose(), roll_samples=24)
        for roll in rolls[:12]:
            try:
                q = self.ik.solve(roll["flange_pose"], q_start, frame="link7", first_feasible=True)
            except UnreachablePose:
                continue
            safe, duration = self._safe_view_path(q_start, q)
            if safe:
                return q_start, q, dict(position=position.tolist(), center=np.asarray(center, dtype=float).tolist(),
                                        roll_rad=float(roll["roll_rad"]), motion_duration_s=duration)
        return q_start, None, dict(position=position.tolist(), center=np.asarray(center, dtype=float).tolist(),
                                   rejection="unreachable_or_collision")

    def _center_without_target_depth(self, view):
        camera = view.T_base_camera
        normal, d = self.env.table_plane_base[:3], self.env.table_plane_base[3]
        v, u = np.nonzero(view.whole_object_mask)
        origin = camera[:3, 3]
        ray = (deproject_pixels(view, np.array([np.median(v)]), np.array([np.median(u)]), np.ones(1))[0] - origin
               if len(v) else camera[:3, 2])
        height, down = origin @ normal + d, -ray @ normal
        return origin + height/down*ray if height > 0 and down > 1e-6 else origin - height*normal

    def _capture_center(self, observation, label, times, trigger):
        points = observation.target_points_base
        center = np.median(points, axis=0) if len(points) else self._center_without_target_depth(observation.views[-1])
        start = perf_counter()
        self._prepare_view_obstacles(observation)
        _, q_center, trace = self._select_center_view(center)
        times["nbv_select"] += perf_counter()-start
        trace.update(view_label=label, trigger=trigger)
        self.last_trace["center_view"] = trace
        self.last_trace["views"].append(trace)
        if q_center is None:
            if self.debug_log is not None:
                self.debug_log("L2 center skipped", trace)
            return False
        if self.debug_log is not None:
            self.debug_log("L2 center move", trace)
        start = perf_counter()
        if not self._view_motion_allowed(q_center, trace):
            times["side_motion"] += perf_counter()-start
            return False
        try:
            self.arm.move_joints(q_center, velocity=_VIEW_SPEED, acceleration=_VIEW_ACCELERATION)
        except RuntimeError:
            trace["status"] = "motion_failed"
            return False
        times["side_motion"] += perf_counter()-start
        start = perf_counter()
        self._capture(label)
        times["perception"] += perf_counter()-start
        return True

    def _select_view_funnel(self, options, q_start, mode):
        fixed = mode == "fixed_3view"
        options = sorted(
            options,
            key=lambda o: o["fixed_cost"] if fixed else -o["expected_entropy_drop_bits"],
        )
        trace = dict(
            grid_size=len(_active_spherical_azimuths(22.5))*3,
            eligible_views=len(options),
            lazy_ik_checked=0,
            lazy_ik_calls=0,
            endpoint_checked=0,
            endpoint_safe=0,
            path_checked=0,
            funnel_rounds=0,
            gain_eta=_VIEW_GAIN_ETA,
            candidate_source="fixed_pool",
        )
        cursor = 0
        while cursor < len(options):
            near = []
            reference_gain = None
            reference_cost = None
            while cursor < len(options):
                option = options[cursor]
                gain = float(option["expected_entropy_drop_bits"])
                if not np.isfinite(gain) or gain < 0:
                    cursor += 1
                    continue
                if reference_gain is not None:
                    if fixed:
                        if option["fixed_cost"] > reference_cost + 1.e-12:
                            break
                    elif gain < _VIEW_GAIN_ETA * reference_gain:
                        break
                index = cursor
                cursor += 1
                trace["lazy_ik_checked"] += 1
                trace["endpoint_checked"] += 1
                q = np.asarray(option["joints_rad"], dtype=float)
                if not self._view_endpoint_safe(q):
                    continue
                trace["endpoint_safe"] += 1
                if reference_gain is None:
                    reference_gain = gain
                    reference_cost = float(option.get("fixed_cost", 0.))
                proxy = float(np.linalg.norm(_VIEW_JOINT_WEIGHTS * (q - q_start)))
                near.append((proxy, -gain, index, q.copy(), option))
            if not near:
                break
            trace["funnel_rounds"] += 1
            near.sort(key=lambda item: item[:3])
            successful = []
            for proxy, negative_gain, index, q, option in near[:_VIEW_MAX_PATH_CHECKS]:
                trace["path_checked"] += 1
                safe, duration = self._safe_view_path(q_start, q)
                if not safe or not np.isfinite(duration) or duration < 0:
                    continue
                successful.append((float(duration), proxy, negative_gain, index, q, option))
            if not successful:
                continue
            duration, proxy, _, _, q, option = min(successful, key=lambda item: item[:4])
            gain = float(option["expected_entropy_drop_bits"])
            trace.update({
                key: value for key, value in option.items()
                if key not in ("position", "joints_rad", "T_base_cam")
            })
            trace.update(
                position=np.asarray(option["position"]).tolist(),
                reference_gain=float(reference_gain),
                joint_proxy_cost=proxy,
                motion_duration_s=duration,
                voi_bits_per_s=gain / (duration + _VIEW_OVERHEAD_S),
            )
            return q_start, q.copy(), trace
        return q_start, None, trace

    def _prioritize_missing_pads(self, observation, result, center, options, q_start):
        """Discount existing gain for views occluded at a reachable missing pad."""
        from sim_pipeline.revo_recovery import missing_pads, visibility_scores
        proposals = []
        for row in sorted(result.rows, key=lambda row: -row.candidate.score):
            candidate = row.candidate
            scan = candidate.meta.get("revo_opposition")
            if row.outcome != "unknown" or not scan or scan["bilateral"]:
                continue
            if self._endpoint_ik(np.asarray(candidate.pose_base_tcp), q_start.copy()) is None:
                continue
            proposals.append((candidate.pose_base_asset, scan))
            if len(proposals) >= 3:
                break
        patches = missing_pads(self.power_sweep, proposals, self.env.table_plane_base)
        if not patches:
            return options
        visibility = visibility_scores(patches, center, observation.target_points_base,
                                       observation.environment_points_base, [o["position"] for o in options])
        adjusted = []
        for option, vis in zip(options, visibility):
            score = option["expected_entropy_drop_bits"]
            adjusted.append(dict(option, pad_visibility=vis, original_gain_bits=score,
                                 expected_entropy_drop_bits=score*(.5+.5*vis)))
        return sorted(adjusted, key=lambda o: -o["expected_entropy_drop_bits"])

    def _select_view(self, observation, round_result, mode):
        self._prepare_view_obstacles(observation)
        center, options = self._view_ranking(observation, round_result, mode)
        q_start = np.array(self.arm.get_joint_angles(), dtype=float, copy=True)
        if (options and mode == "adaptive" and self.config.revo_opposition_gate
                and self.power_sweep is not None and round_result.candidate is None):
            options = self._prioritize_missing_pads(observation, round_result, center, options, q_start)
        if options and all("joints_rad" in option for option in options):
            return self._select_view_funnel(options, q_start, mode)
        camera_flange = np.linalg.inv(self.env.T_base_camera_optical()) @ self.env.T_base_link7()
        trace = dict(grid_size=len(_active_spherical_azimuths(22.5))*3, eligible_views=len(options),
                     lazy_ik_checked=0, lazy_ik_calls=0, candidate_source="spherical_fallback")
        feasible = []
        limit = 1 if mode == "fixed_3view" else 5
        for option in options:
            trace["lazy_ik_checked"] += 1
            rolls = _look_at_camera_pose_flange_roll_candidates(
                option["position"], center, camera_flange, self.arm.get_flange_pose(), roll_samples=12)
            for roll in rolls[:6]:
                trace["lazy_ik_calls"] += 1
                try:
                    q = self.ik.solve(roll["flange_pose"], q_start, frame="link7", first_feasible=True)
                except UnreachablePose:
                    continue
                safe, duration = self._safe_view_path(q_start, q)
                if safe:
                    voi = option["expected_entropy_drop_bits"] / (duration + _VIEW_OVERHEAD_S)
                    feasible.append((voi, duration, q, option))
                    break
            if len(feasible) == limit:
                break
        if not feasible:
            return q_start, None, trace
        voi, duration, q, option = max(feasible, key=lambda view: view[0])
        trace.update({
            key: value for key, value in option.items()
            if key not in ("position", "joints_rad", "T_base_cam")
        })
        trace.update(position=np.asarray(option["position"]).tolist(),
                     motion_duration_s=duration, voi_bits_per_s=voi)
        return q_start, q, trace

    def acquire_and_select(self, active_object_id, *, target_mask_override=None, whole_object_mask_override=None,
                           max_side_views=None, min_side_views=0, generator=None, nbv_mode=None,
                           ignore_blocker_ids: set[int] | None = None,
                           clear_slot_index=0) -> tuple[PerceptionGraspFeedback, GraspCandidate | None]:
        """Admit a pick from current evidence or acquire more views within the budget."""
        instance_id = _integer(active_object_id, "active_object_id")
        mode = self.config.nbv_mode if nbv_mode is None else nbv_mode
        if mode not in NBV_MODES:
            raise ValueError(f"Unknown nbv_mode {mode!r}")
        backend = self._generator(generator)
        is_primary = self.target_instance_id is None or instance_id == self.target_instance_id
        default_budget = self.config.max_side_views_target if is_primary else self.config.max_side_views_obstacle
        if mode == "fixed_3view":
            default_budget = max(0, 2-max(0, len(self.archive.frames)-1))
        budget = default_budget if max_side_views is None else min(default_budget, _integer(max_side_views, "max_side_views")) if mode == "fixed_3view" else _integer(max_side_views, "max_side_views")
        if not is_primary:
            budget = min(budget, self.config.max_side_views_obstacle)
        if mode == "single_view":
            budget = 0
        minimum = _integer(min_side_views, "min_side_views")
        if minimum > budget:
            raise ValueError("min_side_views cannot exceed the side-view budget")
        self.last_trace = dict(instance_id=instance_id, nbv_mode=mode, initial_capture=False, generation_calls=0,
                               view_collision_mode=self.config.view_collision_mode,
                               probe_rounds=[], views=[])
        times = dict.fromkeys(_TIME_FIELDS, 0.)
        if not self.archive.frames:
            start = perf_counter()
            self._capture("initial")
            times["perception"] += perf_counter()-start
            self.last_trace["initial_capture"] = True
        self._capture_view_anchor()

        # Preserve overrides attached to the first exposure while appending views.
        def keyed(value):
            if value is None or isinstance(value, Mapping):
                return value
            if len(self.archive.frames) != 1:
                raise ValueError("Use masks keyed by view label for multiple exposures")
            return {self.archive.frames[0].view_label: value}

        target_masks, whole_masks = keyed(target_mask_override), keyed(whole_object_mask_override)
        observation = self._observe(instance_id, target_masks, whole_masks, times)
        center_label = f"center_{instance_id}"
        used = 0
        if (budget and (self.config.center_view_first or not len(observation.target_points_base))
                and center_label not in {frame.view_label for frame in self.archive.frames}):
            trigger = "explicit" if self.config.center_view_first else "no_target_depth"
            if self._capture_center(observation, center_label, times, trigger):
                used += 1
                observation = self._observe(instance_id, target_masks, whole_masks, times)
            elif self.last_trace.get("center_view", {}).get("status") == "view_motion_veto":
                self.last_trace["stop_reason"] = "VIEW_MOTION_VETO"
                return PerceptionGraspFeedback(instance_id, "UNGRASPABLE", False, used,
                                               "VIEW_MOTION_VETO", time_breakdown_s=times), None
        probe_options = dict(instance_id=instance_id, clear_slot_index=clear_slot_index, ignore_blocker_ids=ignore_blocker_ids)
        memory = self._generate(backend, observation, times)
        result = self._probe(memory, observation, times, **probe_options)

        def finish(status, sufficient, reason=None, candidate=None):
            ratios = result.blocking_ratio if candidate is None and reason not in (
                "PREFLIGHT_BUDGET_EXHAUSTED", "VIEW_MOTION_VETO") else {}
            feedback = PerceptionGraspFeedback(instance_id, status, sufficient, used, reason, list(map(int, ratios)),
                                               ratios, times)
            stop = reason or _ADMITTED_STOP
            self.last_trace["stop_reason"] = stop
            if self.debug_log is not None:
                self.debug_log("L2 stop", dict(reason=stop, side_views_used=used, side_view_budget=budget,
                                               feedback=feedback.to_dict()))
            return feedback, candidate

        while True:
            stop = None
            if getattr(result, "preflight_budget_exhausted", False):
                # Collisions in a checked prefix are not evidence against the untested tail.
                stop = ("UNGRASPABLE", False, "PREFLIGHT_BUDGET_EXHAUSTED", None)
            elif result.all_blocked or (memory and result.candidate is None and result.preflight_blocked and not result.has_unknown):
                stop = ("UNGRASPABLE", True, "OBSTACLE_BLOCKED", None)
            elif result.candidate is not None and (mode != "fixed_3view" or used >= budget):
                stop = ("GRASPABLE", True, None, result.candidate)
            elif not len(observation.target_points_base):
                stop = ("LOST", False, "NO_TARGET_DEPTH", None)
            elif used >= budget:
                if memory and all(row.outcome in ("supported", "table_clearance") for row in result.rows):
                    reason = "IK_UNREACHABLE" if any(row.outcome == "supported" for row in result.rows) else "TABLE_CLEARANCE"
                    if result.trajectory_failures:
                        reason = "PREFLIGHT_FAILED"
                    stop = ("UNGRASPABLE", True, reason, None)
                else:
                    stop = ("UNGRASPABLE", False, "INSUFFICIENT_EVIDENCE", None)
            if stop is not None and (used >= minimum or not len(observation.target_points_base)):
                return finish(*stop)
            start = perf_counter()
            q_start, q_view, trace = self._select_view(observation, result, mode)
            times["nbv_select"] += perf_counter()-start
            self.last_trace["views"].append(trace)
            if stop is not None:
                trace["continued_past_stop_reason"] = stop[2] or _ADMITTED_STOP
            if q_view is None:
                if self.debug_log is not None:
                    self.debug_log("L2 NBV rejected", trace)
                return finish("UNGRASPABLE", False, "NO_SAFE_SIDE_VIEW")
            label_index = len(self.archive.frames)
            while (label := f"side_{label_index}") in {frame.view_label for frame in self.archive.frames}:
                label_index += 1
            trace["view_label"] = label
            if self.debug_log is not None:
                self.debug_log("L2 NBV move", dict(trace, view_label=label,
                                                   reason="FIXED_VIEW" if mode == "fixed_3view" else "VERIFY_OR_EXPLORE"))
            try:
                start = perf_counter()
                if not self._view_motion_allowed(q_view, trace):
                    times["side_motion"] += perf_counter()-start
                    return finish("UNGRASPABLE", False, "VIEW_MOTION_VETO")
                self.arm.move_joints(q_view, velocity=_VIEW_SPEED, acceleration=_VIEW_ACCELERATION)
                times["side_motion"] += perf_counter()-start
                start = perf_counter()
                self._capture(label)
                used += 1
                times["perception"] += perf_counter()-start
                if self.config.return_to_start_after_view:
                    start = perf_counter()
                    if not self._view_motion_allowed(q_start, trace):
                        times["side_motion"] += perf_counter()-start
                        return finish("UNGRASPABLE", False, "VIEW_MOTION_VETO")
                    self.arm.move_joints(q_start, velocity=_VIEW_SPEED, acceleration=_VIEW_ACCELERATION)
                    times["side_motion"] += perf_counter()-start
            except RuntimeError:
                return finish("UNGRASPABLE", False, "SIDE_MOTION_FAILED")
            previous = observation.target_points_base
            observation = self._observe(instance_id, target_masks, whole_masks, times)
            start = perf_counter()
            novelty = self._source_novelty(previous, observation.views[-1])
            times["perception"] += perf_counter()-start
            trace.update(novel_source_ratio=novelty, reused_candidates=len(memory))
            result = self._probe(memory, observation, times, **probe_options)
            regenerate = (novelty >= self.config.novel_source_ratio_threshold or result.all_falsified
                          or not memory or (result.candidate is None and not result.has_unknown)
                          or _accepts_evidence_views(backend))
            trace["regenerated"] = regenerate
            if self.debug_log is not None:
                self.debug_log("L2 NBV exposure", trace)
            if regenerate:
                new = self._generate(backend, observation, times)
                if new:
                    retained = [row.candidate for row in result.rows if row.outcome not in _FALSIFIED]
                    memory = self._merge(retained, new)
                    result = self._probe(memory, observation, times, **probe_options)
