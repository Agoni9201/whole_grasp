"""Object-independent wrist perception, grasp feedback, and next-best views."""

from collections.abc import Mapping
from dataclasses import dataclass
import math
from time import perf_counter

import mujoco as mj
import numpy as np
from scipy.spatial import cKDTree

from manipulator_grasp.utils.continuous_motion import ContinuousJointCurve
from sim_backend import NeroIK, SimNeroGraspArm, SimWristCamera, UnreachablePose

from .contracts import (
    NBV_MODES, FrameworkConfig, GraspCandidate, ObservationArchive, ObservationFrame, PerceptionGraspFeedback, _integer,
)
from .generators import GraspGenXAdapterGenerator, GraspGenXGenerator, HeuristicAntipodalGenerator
from ._grasp_probe import GraspProbe, deproject_pixels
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


@dataclass
class _ProbeRound:
    rows: list
    candidate: GraspCandidate | None
    endpoint_ik_checked: int
    blocking_ratio: dict[str, float]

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


class ActivePerceptionBridge:
    """Acquire a grasp hypothesis without executing it.

    Pass the primary target's instance ID to apply the separate target and
    obstacle budgets. With no primary ID, every instance uses the target budget.
    The caller owns an injected camera. Each call replaces `last_trace`.
    """

    def __init__(self, env, archive=None, *, config=None, camera=None, generator=None, target_instance_id=None,
                 debug_log=None):
        self.env = env
        self.archive = ObservationArchive.for_scene(env) if archive is None else archive
        self.config = FrameworkConfig() if config is None else config
        self.camera = camera
        self.generator = generator
        self.debug_log = debug_log
        self.target_instance_id = None if target_instance_id is None else _integer(target_instance_id, "target_instance_id")
        self.arm = SimNeroGraspArm(env)
        self.ik = NeroIK(env, global_seeds=3)
        self._view_data = mj.MjData(env.model)
        self._robot = {i for i in range(env.model.nbody) if env.model.body(i).name.startswith("nero_")}
        self.last_trace = {}
        self.last_blocking_ratio: dict[str, float] = {}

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
            with SimWristCamera(self.env, width=640, height=360) as camera:
                frame = camera.read()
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
        candidates = backend.generate(observation.target_points_base, observation.environment_points_base,
                                      self.env.table_plane_base, frame.T_base_camera, self.arm.get_joint_angles(),
                                      source_view_count=count)
        times["generation"] += perf_counter()-start
        self.last_trace["generation_calls"] += 1
        return sorted(candidates, key=lambda c: -c.score)[:_TOP_PROBES]

    def _endpoint_ik(self, tcp, seed):
        """Run only one DLS seed to the commanded grasp endpoint."""
        env = self.env
        world_flange = env.T_world_base @ tcp @ np.linalg.inv(env.T_link7_tcp)
        return self.ik._dls(world_flange, seed)

    def _probe(self, memory, observation, times, *, ignore_blocker_ids: set[int] | None = None):
        start = perf_counter()
        probe = GraspProbe(observation, self.env.table_plane_base, self.config, ignore_blocker_ids=ignore_blocker_ids)
        rows = [probe.evaluate(candidate) for candidate in memory]
        eligible = [row for row in rows if row.outcome == "supported"][:3]
        seed = self.arm.get_joint_angles()
        checked = 0
        best = None
        admitted = []
        for row in eligible:
            checked += 1
            if self._endpoint_ik(np.asarray(row.candidate.pose_base_tcp), seed) is not None:
                admitted.append(row.candidate)
                if best is None:
                    best = row.candidate
        self.last_admitted_candidates = admitted + [r.candidate for r in rows if r.outcome == "supported" and r.candidate not in admitted]
        ratio = probe.blocking_ratio(rows)
        result = _ProbeRound(rows, best, checked, ratio)
        self.last_blocking_ratio = dict(result.blocking_ratio)
        report = dict(candidate_count=len(rows), endpoint_ik_checked=checked, all_blocked=result.all_blocked,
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

    def _safe_view_path(self, start, goal):
        env, d = self.env, self._view_data
        curve = ContinuousJointCurve([start, goal], env.lower, env.upper, .3, _VIEW_SPEED, _VIEW_ACCELERATION)
        samples = max(2, math.ceil(curve.duration*_VIEW_SPEED/.018)+1)
        d.qpos[:] = env.data.qpos
        for q in curve.position(np.linspace(0, curve.duration, samples)):
            d.qpos[env.q_indices] = q
            mj.mj_kinematics(env.model, d)
            mj.mj_comPos(env.model, d)
            mj.mj_collision(env.model, d)
            for contact in d.contact:
                if contact.dist < 0 and any(int(i) in self._robot for i in env.model.geom_bodyid[contact.geom]):
                    return False
        return True

    def _view_ranking(self, observation, round_result, mode):
        frames = self.archive.frames
        points, environment, _ = observation
        if not len(points):
            return np.empty((0, 3)), []
        center = np.median(points, axis=0)
        positions = np.array([f.T_base_camera[:3, 3] for f in frames])
        direction = positions-center
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        current_position = self.env.T_base_camera_optical()[:3, 3]
        radius = float(np.clip(np.linalg.norm(positions[0]-center), .34, .44))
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
        fixed_azimuth = np.arctan2(*direction[0, [1, 0]]) + (1 if len(frames) == 1 else -1)*np.deg2rad(65.)
        records = []
        for azimuth in _active_spherical_azimuths(22.5):
            for tilt in (20., 30., 40.):
                position = _active_spherical_camera_position(center, radius, azimuth, tilt)
                ray = (position-center)/radius
                separation = float(np.min(np.arccos(np.clip(direction @ ray, -1, 1))))
                if separation < np.deg2rad(13.) or np.min(np.linalg.norm(positions-position, axis=1)) < .07:
                    continue
                pose = _look_at_camera_pose(position, center)
                visible = evidence.visible_validation_gain(pose, witnesses, normals, weights, nearby)
                novelty = math.sin(min(separation, math.pi/2)) if explore else 1.
                # The visibility helper normalizes by total voxel weight.
                entropy_bits = _VOXEL_PRIOR_ENTROPY_BITS * visible * novelty
                est_time_s = .8 + float(np.linalg.norm(position-current_position)) / .25
                voi_bits_per_s = float(entropy_bits / est_time_s)
                fixed_error = abs(np.arctan2(np.sin(azimuth-fixed_azimuth), np.cos(azimuth-fixed_azimuth)))
                fixed_cost = fixed_error+abs(tilt-30.)/30.
                records.append(dict(position=position, azimuth_deg=float(np.rad2deg(azimuth)), tilt_deg=tilt,
                                    utility=voi_bits_per_s, voi_bits_per_s=voi_bits_per_s,
                                    expected_entropy_drop_bits=entropy_bits, est_time_s=est_time_s,
                                    fixed_cost=float(fixed_cost)))
        return center, sorted(records, key=lambda r: r["fixed_cost"] if mode == "fixed_3view" else -r["utility"])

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
            if self._safe_view_path(q_start, q):
                return q_start, q, dict(position=position.tolist(), center=np.asarray(center, dtype=float).tolist(),
                                        roll_rad=float(roll["roll_rad"]))
        return q_start, None, dict(position=position.tolist(), center=np.asarray(center, dtype=float).tolist(),
                                   rejection="unreachable_or_collision")

    def _select_view(self, observation, round_result, mode):
        center, options = self._view_ranking(observation, round_result, mode)
        q_start = self.arm.get_joint_angles()
        camera_flange = np.linalg.inv(self.env.T_base_camera_optical()) @ self.env.T_base_link7()
        trace = dict(grid_size=len(_active_spherical_azimuths(22.5))*3, eligible_views=len(options),
                     lazy_ik_checked=0, lazy_ik_calls=0)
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
                if self._safe_view_path(q_start, q):
                    trace.update({key: value for key, value in option.items() if key != "position"})
                    trace["position"] = option["position"].tolist()
                    return q_start, q, trace
        return q_start, None, trace

    def acquire_and_select(self, active_object_id, *, target_mask_override=None, whole_object_mask_override=None,
                           max_side_views=None, generator=None, nbv_mode=None,
                           ignore_blocker_ids: set[int] | None = None) -> tuple[PerceptionGraspFeedback, GraspCandidate | None]:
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
        if mode == "single_view":
            budget = 0
        self.last_trace = dict(instance_id=instance_id, nbv_mode=mode, initial_capture=False, generation_calls=0,
                               probe_rounds=[], views=[])
        times = dict.fromkeys(_TIME_FIELDS, 0.)
        if not self.archive.frames:
            start = perf_counter()
            self._capture("initial")
            times["perception"] += perf_counter()-start
            self.last_trace["initial_capture"] = True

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
        if (self.config.center_view_first and len(observation.target_points_base)
                and target_masks is None and whole_masks is None
                and center_label not in {frame.view_label for frame in self.archive.frames}):
            center = np.median(observation.target_points_base, axis=0)
            start = perf_counter()
            _, q_center, center_trace = self._select_center_view(center)
            times["nbv_select"] += perf_counter()-start
            center_trace["view_label"] = center_label
            self.last_trace["center_view"] = center_trace
            if q_center is not None:
                if self.debug_log is not None:
                    self.debug_log("L2 center move", center_trace)
                try:
                    start = perf_counter()
                    self.arm.move_joints(q_center, velocity=_VIEW_SPEED, acceleration=_VIEW_ACCELERATION)
                    times["side_motion"] += perf_counter()-start
                    start = perf_counter()
                    self._capture(center_label)
                    times["perception"] += perf_counter()-start
                    observation = self._observe(instance_id, target_masks, whole_masks, times)
                except RuntimeError:
                    center_trace["status"] = "motion_failed"
            elif self.debug_log is not None:
                self.debug_log("L2 center skipped", center_trace)
        memory = self._generate(backend, observation, times)
        result = self._probe(memory, observation, times, ignore_blocker_ids=ignore_blocker_ids)
        used = 0

        def finish(status, sufficient, reason=None, candidate=None):
            ratios = result.blocking_ratio if candidate is None else {}
            feedback = PerceptionGraspFeedback(instance_id, status, sufficient, used, reason, list(map(int, ratios)),
                                               ratios, times)
            if self.debug_log is not None:
                stop = reason or "SUPPORTED_AND_ENDPOINT_IK"
                self.last_trace["stop_reason"] = stop
                self.debug_log("L2 stop", dict(reason=stop, side_views_used=used, side_view_budget=budget,
                                               feedback=feedback.to_dict()))
            return feedback, candidate

        while True:
            if result.all_blocked:
                return finish("UNGRASPABLE", True, "OBSTACLE_BLOCKED")
            if result.candidate is not None and (mode != "fixed_3view" or used >= budget):
                return finish("GRASPABLE", True, candidate=result.candidate)
            if not len(observation.target_points_base):
                return finish("LOST", False, "NO_TARGET_DEPTH")
            if used >= budget or (mode != "fixed_3view" and memory and not result.has_unknown):
                if memory and all(row.outcome in ("supported", "table_clearance") for row in result.rows):
                    reason = "IK_UNREACHABLE" if any(row.outcome == "supported" for row in result.rows) else "TABLE_CLEARANCE"
                    return finish("UNGRASPABLE", True, reason)
                return finish("UNGRASPABLE", False, "INSUFFICIENT_EVIDENCE")
            start = perf_counter()
            q_start, q_view, trace = self._select_view(observation, result, mode)
            times["nbv_select"] += perf_counter()-start
            self.last_trace["views"].append(trace)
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
                self.arm.move_joints(q_view, velocity=_VIEW_SPEED, acceleration=_VIEW_ACCELERATION)
                times["side_motion"] += perf_counter()-start
                start = perf_counter()
                self._capture(label)
                used += 1
                times["perception"] += perf_counter()-start
            except RuntimeError:
                return finish("UNGRASPABLE", False, "SIDE_MOTION_FAILED")
            finally:
                # The validated single joint segment is reversible, and the
                # grasp candidate is evaluated at the original observation pose.
                if self.archive.frames[-1].view_label == label:
                    start = perf_counter()
                    self.arm.move_joints(q_start, velocity=_VIEW_SPEED, acceleration=_VIEW_ACCELERATION)
                    times["side_motion"] += perf_counter()-start
            previous = observation.target_points_base
            observation = self._observe(instance_id, target_masks, whole_masks, times)
            start = perf_counter()
            novelty = self._source_novelty(previous, observation.views[-1])
            times["perception"] += perf_counter()-start
            trace.update(novel_source_ratio=novelty, reused_candidates=len(memory))
            result = self._probe(memory, observation, times, ignore_blocker_ids=ignore_blocker_ids)
            regenerate = (novelty >= self.config.novel_source_ratio_threshold or result.all_falsified)
            trace["regenerated"] = regenerate
            if self.debug_log is not None:
                self.debug_log("L2 NBV exposure", trace)
            if regenerate:
                new = self._generate(backend, observation, times)
                if new:
                    retained = [row.candidate for row in result.rows if row.outcome not in _FALSIFIED]
                    memory = self._merge(retained, new)
                    result = self._probe(memory, observation, times, ignore_blocker_ids=ignore_blocker_ids)
