"""Synchronized, observation-only state for a fixed-center NBV task."""

from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass, replace
from numbers import Integral
from threading import Lock

import numpy as np

from .camera_pose import validate_se3
from .sensor_model import update_from_depth_image
from .target_region import _bbox_slices, _index_bbox, _pinhole_with_size, build_target_region
from .task_gain import TaskGainReport, evaluate_task_gain
from .visibility import VisibilityConfig
from .voxel_map import SemanticLabel, VoxelMap


_MAP_ARRAYS = ("log_odds", "obs_count", "occ_count", "free_count", "semantic_label")
_VALID_DEPTH_RANGE = (0.10, 1.50)


@dataclass(frozen=True, slots=True)
class SessionConfig:
    initial_views: int = 1
    max_additional_views: int = 2
    max_total_views: int = 3
    repeat_executed_candidate: bool = False
    resolution_wh: tuple[int, int] = (160, 90)
    distance_model: str = "M3"
    visibility_model: str = "R1_soft"
    grasp_enabled: bool = True
    grasp_lambda: float = 1.5
    fallback_obb_padding: float = .025
    evaluation_roi_padding: float = .07
    visibility_config: VisibilityConfig = VisibilityConfig()
    normalize_gain_terms: bool = True
    grasp_weights: tuple[float, ...] = (1., 1., .8, .2)

    sampling: str = "tiered"
    tier_steps_px: tuple[int, int, int] = (5, 8, 16)
    aggregation: str = "noisy_or"
    noisy_or_kappa: float = .43
    noisy_or_cap: float = .60
    grasp_support_scale: float = 1.85
    device: str = "hybrid"

    def __post_init__(self):
        for name, minimum in (("initial_views", 1), ("max_additional_views", 0), ("max_total_views", 1)):
            value = getattr(self, name)
            if not isinstance(value, Integral) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.device not in ("hybrid", "cpu", "cuda", "auto"):
            raise ValueError("raycast.device must be hybrid, cpu, cuda or auto")
        if self.initial_views > self.max_total_views:
            raise ValueError("max_total_views must accommodate the initial views")
        if tuple(self.resolution_wh) != (160, 90):
            raise ValueError("active observation uses full 160×90 scoring")
        object.__setattr__(self, "resolution_wh", (160, 90))
        if not np.isfinite(self.grasp_lambda) or self.grasp_lambda < 0:
            raise ValueError("grasp_lambda must be finite and nonnegative")


@dataclass(frozen=True, slots=True)
class ObservationRecord:
    observation_index: int
    map_version: int
    candidate_id: int | None
    occupied_voxels: int
    free_voxels: int
    unobserved_voxels: int
    target_region_voxels: int
    eval_roi_voxels: int
    valid: bool
    reason: str


@dataclass(frozen=True, slots=True)
class ObservationScoreRecord:
    map_version: int
    valid_observation_count: int
    candidate_count: int
    best_candidate_id: int | None
    best_total_gain: float | None
    remaining_gain_ratio: float | None
    genx_calls: int


def _camera_intrinsics(intrinsics, depth_shape):
    height, width = depth_shape
    if isinstance(intrinsics, Mapping):
        intrinsics = {"width": width, "height": height, **intrinsics}
    fx, fy, cx, cy, image_w, image_h = _pinhole_with_size(intrinsics)
    if (image_h, image_w) != depth_shape:
        raise ValueError("intrinsics dimensions differ from depth_m")
    return dict(fx=fx, fy=fy, cx=cx, cy=cy, width=image_w, height=image_h)


def _merge_target_region(voxel_map, previous, current, padding):
    if previous is None:
        return current
    # Free rays can sculpt hypotheses without removing measured target surfaces.
    surface = previous.target_surface_mask | current.target_surface_mask
    below_table = voxel_map.table_below_mask()
    non_target = voxel_map.occupied_mask() & (voxel_map.semantic_label == SemanticLabel.NON_TARGET)
    region = (previous.target_region_mask | current.target_region_mask) & ~(voxel_map.free_mask() | non_target | below_table)
    region |= surface
    bbox = _index_bbox(region, int(np.ceil(np.nextafter(padding / voxel_map.resolution, -np.inf))))
    crop = _bbox_slices(bbox)
    roi = np.zeros(voxel_map.shape, dtype=bool)
    roi[crop] = ~(below_table[crop] | non_target[crop])
    return replace(current, target_surface_mask=surface, target_region_mask=region,
                   eval_roi_mask=roi, eval_bbox_ijk=bbox)


class ActiveObservationSession:
    """Accept registered real observations and rank virtual candidates without actuation.

    Mutating operations and scoring are serialized. Consumers should treat the
    exposed voxel map as read-only and submit real frames through record_observation.
    """

    def __init__(self, candidate_pool, config=SessionConfig(), *, genx_adapter=None, grasp_mapping_args=None,
                 device=None):
        self.candidate_pool = candidate_pool
        self.config = config
        self.voxel_map = VoxelMap.from_candidate_pool(candidate_pool)
        self.target_region = None
        self._genx_adapter = genx_adapter
        self._grasp_mapping_args = grasp_mapping_args
        self._device = config.device if device is None else device
        self._candidate_ids = frozenset(candidate.candidate_id for candidate in candidate_pool.candidates)
        self._executed_ids = set()
        self._observations = []
        self._observed_poses = []
        self._score_history = []
        self._initial_score = None
        self._reset_reasons = []
        self._valid_observation_count = 0
        self._intrinsics = None
        self._pose = None
        self._fused_points = None
        self._scene_key = object()
        self._lock = Lock()

    @property
    def center_base_m(self):
        return self.voxel_map.center_base_m

    @property
    def valid_observation_count(self):
        return self._valid_observation_count

    @property
    def executed_candidate_ids(self):
        return self._executed_ids.copy()

    @property
    def observations(self):
        return tuple(self._observations)

    @property
    def score_history(self):
        return tuple(self._score_history)

    @property
    def reset_reasons(self):
        return tuple(self._reset_reasons)

    @property
    def can_observe_more(self):
        if self._budget_full():
            return False
        if self.valid_observation_count < self.config.initial_views:
            return True
        return bool(self._candidate_ids if self.config.repeat_executed_candidate else self._candidate_ids - self._executed_ids)

    def _budget_full(self):
        count = self.valid_observation_count
        return count >= self.config.max_total_views or count >= self.config.initial_views + self.config.max_additional_views

    def _observation_record(self, candidate_id, valid, reason):
        voxel = self.voxel_map
        region = self.target_region
        record = ObservationRecord(
            len(self._observations) + 1, voxel.version, candidate_id,
            int(np.count_nonzero(voxel.occupied_mask())), int(np.count_nonzero(voxel.free_mask())),
            int(np.count_nonzero(voxel.unobserved_mask())),
            0 if region is None else int(np.count_nonzero(region.target_region_mask)),
            0 if region is None else int(np.count_nonzero(region.eval_roi_mask)), valid, reason,
        )
        self._observations.append(record)
        return record

    def record_observation(self, depth_m, intrinsics, T_base_cam, fused_target_points_base, *,
                           target_mask=None, non_target_mask=None, amodal_mask=None, T_scene=None,
                           candidate_id=None) -> ObservationRecord:
        """Commit a real depth frame after map integration and target rebuilding succeed.

        T_scene corrects the raw depth rays and their optical origin.
        fused_target_points_base must already be in the final registered base frame.
        """
        with self._lock:
            if self._budget_full():
                return self._observation_record(candidate_id, False, "observation_budget_exhausted")
            initial = self.valid_observation_count < self.config.initial_views
            if initial and candidate_id is not None:
                return self._observation_record(candidate_id, False, "initial_view_requires_no_candidate_id")
            if not initial and candidate_id not in self._candidate_ids:
                return self._observation_record(candidate_id, False, "additional_view_requires_valid_candidate_id")
            if not self.config.repeat_executed_candidate and candidate_id in self._executed_ids:
                return self._observation_record(candidate_id, False, "candidate_already_executed")

            try:
                depth = np.asarray(depth_m)
                if depth.ndim != 2:
                    raise ValueError("depth_m must be a two-dimensional image")
                lo, hi = _VALID_DEPTH_RANGE
                if not np.any(np.isfinite(depth) & (depth >= lo) & (depth <= hi)):
                    return self._observation_record(candidate_id, False, "no_valid_depth_pixels")
                points = np.array(fused_target_points_base, dtype=float, copy=True)
                if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 5 or not np.isfinite(points).all()):
                    return self._observation_record(candidate_id, False, "invalid_fused_target_points")
                intr = _camera_intrinsics(intrinsics, depth.shape)
                pose = validate_se3(T_base_cam, "T_base_cam").copy()
                correction = None if T_scene is None else validate_se3(T_scene, "T_scene")
                corrected_pose = pose if correction is None else correction @ pose
                if amodal_mask is not None and np.shape(amodal_mask) != depth.shape:
                    raise ValueError("amodal_mask must match depth_m")

                staged = copy(self.voxel_map)
                for name in _MAP_ARRAYS:
                    setattr(staged, name, getattr(self.voxel_map, name).copy())
                update_from_depth_image(staged, depth, intr, pose, target_mask=target_mask,
                                        non_target_mask=non_target_mask, T_reg=correction,
                                        valid_depth_range=_VALID_DEPTH_RANGE)
                if staged.version == self.voxel_map.version:
                    return self._observation_record(candidate_id, False, "no_depth_evidence_in_map")
                region = build_target_region(staged, points, corrected_pose, intr, amodal_mask,
                                             fallback_obb_padding=self.config.fallback_obb_padding,
                                             evaluation_roi_padding=self.config.evaluation_roi_padding)
                region = _merge_target_region(staged, self.target_region, region, self.config.evaluation_roi_padding)
            except (KeyError, TypeError, ValueError) as error:
                return self._observation_record(candidate_id, False, f"invalid_observation: {error}")

            for name in _MAP_ARRAYS:
                np.copyto(getattr(self.voxel_map, name), getattr(staged, name))
            self.voxel_map.version = staged.version
            self._intrinsics, self._pose, self._fused_points = intr, corrected_pose, points
            self._observed_poses.append(corrected_pose.copy())
            self.target_region = region
            self._valid_observation_count += 1
            if candidate_id is not None:
                self._executed_ids.add(candidate_id)
            return self._observation_record(candidate_id, True, "accepted")

    def score_remaining_candidates(self) -> TaskGainReport:
        """Score every remaining view. The budget gates recording, not diagnostic scoring."""
        with self._lock:
            if self.target_region is None:
                raise RuntimeError("no valid observation to score")
            remaining = tuple(candidate for candidate in self.candidate_pool.candidates
                              if self.config.repeat_executed_candidate or candidate.candidate_id not in self._executed_ids)
            adapter = self._genx_adapter if remaining else None
            count_before = 0 if adapter is None else adapter.call_count
            report = evaluate_task_gain(
                remaining, self.voxel_map, self.target_region, self._intrinsics,
                grasp_enabled=self.config.grasp_enabled, grasp_lambda=self.config.grasp_lambda,
                genx_adapter=adapter, observation_T_base_cam=self._pose, scene_key=self._scene_key,
                grasp_mapping_args=self._grasp_mapping_args, distance_model=self.config.distance_model,
                visibility_model=self.config.visibility_model, target_points_base=self._fused_points,
                observed_T_base_cams=tuple(self._observed_poses), visibility_config=self.config.visibility_config,
                normalize_gain_terms=self.config.normalize_gain_terms, grasp_weights=self.config.grasp_weights,
                sampling=self.config.sampling, tier_steps_px=self.config.tier_steps_px,
                aggregation=self.config.aggregation, noisy_or_kappa=self.config.noisy_or_kappa,
                noisy_or_cap=self.config.noisy_or_cap, grasp_support_scale=self.config.grasp_support_scale,
                resolution_wh=self.config.resolution_wh, device=self._device,
            )
            genx_calls = 0 if adapter is None else adapter.call_count - count_before
            best = report.ranked_scores[0] if report.ranked_scores else None
            key = (tuple(self._intrinsics.items()), report.distance_model, report.visibility_model,
                   report.resolution_wh, report.grasp_lambda, report.grasp_status == "ready")
            ratio = None
            if best is not None:
                if self._initial_score is None and self.valid_observation_count == 1:
                    self._initial_score = key, best.total_gain
                if self._initial_score is not None:
                    initial_key, baseline = self._initial_score
                    if key == initial_key and baseline > 0:
                        ratio = best.total_gain / baseline
            self._score_history.append(ObservationScoreRecord(
                self.voxel_map.version, self.valid_observation_count, len(remaining),
                None if best is None else best.candidate_id, None if best is None else best.total_gain, ratio, genx_calls,
            ))
            return report

    def erase_cleared_obstacle(self, region_mask_or_points, *, reason: str = "obstacle_cleared",
                               dilate_voxels: int = 1) -> int:
        """Locally erase cleared-obstacle voxels while preserving other evidence and target_region."""
        with self._lock:
            erased = self.voxel_map.erase_region(
                region_mask_or_points,
                dilate_voxels=dilate_voxels,
                non_target_only=True,
            )
            if self._genx_adapter is not None:
                self._genx_adapter.invalidate()
            self._reset_reasons.append(f"local_erase:{reason}")
            if self._budget_full():
                self._valid_observation_count = max(
                    self.config.initial_views,
                    min(self.config.max_total_views, self.config.initial_views + self.config.max_additional_views) - 1,
                )
            return erased

    def reset_after_scene_change(self, reason):
        """Clear evidence and budgets while preserving the fixed map geometry."""
        with self._lock:
            self.voxel_map.reset()
            self.target_region = None
            self._executed_ids.clear()
            self._observations.clear()
            self._observed_poses.clear()
            self._score_history.clear()
            self._initial_score = None
            self._valid_observation_count = 0
            self._intrinsics = self._pose = self._fused_points = None
            if self._genx_adapter is not None:
                self._genx_adapter.invalidate()
            self._reset_reasons.append(reason)
