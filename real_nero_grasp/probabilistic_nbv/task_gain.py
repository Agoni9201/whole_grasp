"""Score geometry and grasp uncertainty from one visibility pass per view."""

from dataclasses import dataclass, field, replace
from time import perf_counter

import numpy as np

from .distance_field import compute_distance_weights
from .entropy import effective_entropy
from .geometry_gain import evaluate_geometry_gain
from .grasp_region_mapping import IndexBox, map_grasp_regions
from .raycast import generate_virtual_camera_rays, transform_rays_to_base
from .target_region import _bbox_slices
from .visibility import VisibilityConfig, _VisibilityContext
from .voxel_map import SemanticLabel
from .timing import StepTimings


@dataclass(frozen=True, slots=True)
class CandidateTaskScore:
    candidate_id: int
    tilt_deg: float
    azimuth_deg: float
    radius_m: float
    total_gain: float
    geometry_gain: float
    grasp_gain: float
    weighted_grasp_gain: float
    grasp_share: float
    visible_roi_voxels: int
    rays_in_roi: int


@dataclass(frozen=True, slots=True)
class TaskGainReport:
    distance_model: str
    visibility_model: str
    grasp_enabled: bool
    grasp_lambda: float
    grasp_status: str
    grasp_reason: str
    grasp_candidate_count: int
    union_bbox_ijk: IndexBox
    resolution_wh: tuple[int, int]
    ranked_scores: tuple[CandidateTaskScore, ...]
    elapsed_s: float
    timing: dict = field(default_factory=dict)


def _resolve_grasp_region(voxel_map, grasp_region, grasp_snapshot, genx_adapter,
                          observation_T_base_cam, scene_key, grasp_mapping_args, timing):
    if sum(source is not None for source in (grasp_region, grasp_snapshot, genx_adapter)) > 1:
        raise ValueError("provide only one of grasp_region, grasp_snapshot or genx_adapter")
    if genx_adapter is not None:
        if observation_T_base_cam is None or scene_key is None:
            raise ValueError("genx_adapter requires observation_T_base_cam and scene_key")
        timing.phase("genx_potential")
        grasp_snapshot = genx_adapter.get_or_compute(voxel_map, observation_T_base_cam, scene_key=scene_key)
    timing.phase("grasp_snapshot_validation")
    if grasp_snapshot is not None:
        if not grasp_snapshot.ready:
            return None, "snapshot_not_ready", grasp_snapshot.reason
        if not grasp_snapshot.selected:
            return None, "no_grasp_candidates", grasp_snapshot.reason
        if grasp_snapshot.observation_version != voxel_map.version:
            return None, "stale_snapshot", "grasp snapshot version differs from voxel map version"
        timing.phase("grasp_region_mapping")
        grasp_region = map_grasp_regions(voxel_map, grasp_snapshot, args=grasp_mapping_args)
    if grasp_region is None:
        return None, "unavailable", "no grasp potential source supplied"
    if grasp_region.grasp_bbox_ijk is None or not grasp_region.mapped_candidate_count:
        return None, "empty_grasp_region", "no grasp region covers the map"
    if grasp_region.potential_grid.shape != voxel_map.shape or grasp_region.grasp_roi_mask.shape != voxel_map.shape:
        raise ValueError("grasp region arrays must match the voxel map shape")
    return grasp_region, "ready", "ok"


def _candidate_score(candidate, geometry_gain, grasp_gain, grasp_lambda, visible, rays):
    weighted = grasp_lambda * grasp_gain
    total = geometry_gain + weighted
    return CandidateTaskScore(candidate.candidate_id, candidate.tilt_deg, candidate.azimuth_deg, candidate.radius_m,
                              total, geometry_gain, grasp_gain, weighted, weighted / total if total else 0.0,
                              visible, rays)


def _joint_scores(candidates, voxel_map, target_region, intrinsics, grasp_region, grasp_lambda, options):
    timing = StepTimings()
    timing.phase("scoring_setup")
    bbox = tuple((min(a, c), max(b, d)) for (a, b), (c, d) in
                 zip(target_region.eval_bbox_ijk, grasp_region.grasp_bbox_ijk))
    crop = _bbox_slices(bbox)
    below_table = voxel_map.table_below_mask()[crop]
    union_mask = target_region.eval_roi_mask | grasp_region.grasp_roi_mask
    union_mask[crop] &= ~below_table
    union = replace(target_region, eval_bbox_ijk=bbox, eval_roi_mask=union_mask)

    distance = compute_distance_weights(options["distance_model"], voxel_map, target_region,
                                        target_points_base=options["target_points_base"], sigma_d=options["sigma_d"])
    model = distance.model
    entropy = effective_entropy(voxel_map, zero_gain_for_known_free=options["zero_gain_for_known_free"])[crop].copy()
    entropy[below_table] = 0.0
    geometry_values = (distance.weights[crop] * entropy).astype(np.float32)
    del distance
    known_obstacle = voxel_map.occupied_mask()[crop] & (voxel_map.semantic_label[crop] == SemanticLabel.NON_TARGET)
    geometry_values[known_obstacle] = 0.0
    grasp_values = np.where(grasp_region.grasp_roi_mask[crop], grasp_region.potential_grid[crop] * entropy, 0.0)
    grasp_values = grasp_values.astype(np.float32, copy=False)

    # The union of the effective masks is also the scope of R1_soft attenuation.
    config = options["visibility_config"]
    mode = options["visibility_model"]
    config = VisibilityConfig(model=mode) if config is None else replace(config, model=mode)
    rays = generate_virtual_camera_rays(intrinsics, options["resolution_wh"])
    context = _VisibilityContext(voxel_map, union, config, options["device"], blocking_mask=None)
    scores = []
    for candidate in candidates:
        timing.phase("ray_transform", candidate_id=candidate.candidate_id)
        origin, directions = transform_rays_to_base(candidate.T_base_cam, rays)
        timing.phase("visibility_raycast", candidate_id=candidate.candidate_id)
        visibility = context.compute(origin, directions, rays.cos_z, return_ray_statistics=False)
        timing.phase("gain_reduction", candidate_id=candidate.candidate_id)
        vis_local = visibility.visibility_local
        i_d = float(np.sum(geometry_values * vis_local, dtype=np.float64))
        i_g = float(np.sum(grasp_values * vis_local, dtype=np.float64))
        scores.append(_candidate_score(candidate, i_d, i_g, grasp_lambda, int(np.count_nonzero(vis_local)),
                                       visibility.rays_in_roi))
        del vis_local, visibility
    timing.phase("ranking")
    scores.sort(key=lambda score: (-score.total_gain, score.candidate_id))
    return model, config.model, bbox, rays.resolution_wh, tuple(scores), timing.finish()


def evaluate_task_gain(candidates, voxel_map, target_region, intrinsics, *, grasp_enabled=True, grasp_lambda=1.0,
                       grasp_region=None, grasp_snapshot=None, genx_adapter=None, observation_T_base_cam=None,
                       scene_key=None, grasp_mapping_args=None, distance_model="M3", visibility_model="R1_soft",
                       target_points_base=None, sigma_d=0.0284, zero_gain_for_known_free=True,
                       visibility_config=None, resolution_wh=(160, 90), device="cpu") -> TaskGainReport:
    """Rank views by I_D + grasp_lambda * I_G on one visibility traversal.

    An adapter, if supplied, is queried once using the real observation pose.
    Pass the same scene key on repeat calls to reuse its versioned result.
    When disabled or unavailable, use the stage 7 scoring path directly.
    """
    start = perf_counter()
    timing = StepTimings()
    timing.phase("validation")
    grasp_lambda = float(grasp_lambda)
    if not np.isfinite(grasp_lambda) or grasp_lambda < 0:
        raise ValueError("grasp_lambda must be finite and nonnegative")
    options = dict(distance_model=distance_model, visibility_model=visibility_model,
                   target_points_base=target_points_base, sigma_d=sigma_d,
                   zero_gain_for_known_free=zero_gain_for_known_free, visibility_config=visibility_config,
                   resolution_wh=resolution_wh, device=device)
    if not grasp_enabled or grasp_lambda == 0:
        region, status = None, "disabled"
        reason = "grasp_enabled is false" if not grasp_enabled else "grasp_lambda is zero"
    else:
        region, status, reason = _resolve_grasp_region(
            voxel_map, grasp_region, grasp_snapshot, genx_adapter, observation_T_base_cam, scene_key,
            grasp_mapping_args, timing
        )

    timing.phase("candidate_scoring")
    if region is None:
        geometry = evaluate_geometry_gain(candidates, voxel_map, target_region, intrinsics, **options)
        candidate_timing = geometry.timing
        timing.phase("score_conversion")
        model, mode, resolution = geometry.distance_model, geometry.visibility_model, geometry.resolution_wh
        bbox, count = target_region.eval_bbox_ijk, 0
        scores = tuple(_candidate_score(score, score.gain, 0.0, grasp_lambda,
                                        score.visible_roi_voxels, score.rays_in_roi)
                       for score in geometry.ranked_scores)
    else:
        model, mode, bbox, resolution, scores, candidate_timing = _joint_scores(
            candidates, voxel_map, target_region, intrinsics, region, grasp_lambda, options
        )
        count = region.mapped_candidate_count
    measured = timing.finish()
    measured["candidate_scoring"] = candidate_timing
    return TaskGainReport(model, mode, bool(grasp_enabled), grasp_lambda, status, reason, count, bbox,
                          resolution, scores, perf_counter() - start, measured)
