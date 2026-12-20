"""Stream geometry-only information gain over a pool of candidate views."""

from dataclasses import dataclass, field, replace
from time import perf_counter

import numpy as np

from .distance_field import compute_distance_weights
from .entropy import effective_entropy
from .raycast import generate_virtual_camera_rays, transform_rays_to_base
from .visibility import ViewFactors, VisibilityConfig, _VisibilityContext
from .voxel_map import SemanticLabel
from .timing import StepTimings


@dataclass(frozen=True, slots=True)
class CandidateGeometryScore:
    candidate_id: int
    tilt_deg: float
    azimuth_deg: float
    radius_m: float
    gain: float
    visible_roi_voxels: int
    rays_in_roi: int
    raw_geometry_gain: float
    normalized_geometry_gain: float
    target_visibility: float
    view_novelty: float


@dataclass(frozen=True, slots=True)
class GeometryGainReport:
    distance_model: str
    visibility_model: str
    resolution_wh: tuple[int, int]
    zero_gain_for_known_free: bool
    ranked_scores: tuple[CandidateGeometryScore, ...]
    elapsed_s: float
    timing: dict = field(default_factory=dict)


def _local_voxel_values(voxel_map, target_region, models, target_points_base, sigma_d, zero_gain_for_known_free):
    crop = tuple(slice(lo, hi) for lo, hi in target_region.eval_bbox_ijk)
    entropy = effective_entropy(voxel_map, zero_gain_for_known_free=zero_gain_for_known_free)[crop].copy()
    excluded = voxel_map.table_below_mask()[crop] | (
        voxel_map.occupied_mask()[crop] & (voxel_map.semantic_label[crop] == SemanticLabel.NON_TARGET)
    )
    entropy[excluded] = 0.0
    values_by_model = {}
    for model in models:
        field = compute_distance_weights(model, voxel_map, target_region,
                                         target_points_base=target_points_base, sigma_d=sigma_d)
        values_by_model[field.model] = (field.weights[crop] * entropy).astype(np.float32)
        del field
    return values_by_model


def evaluate_geometry_gain(candidates, voxel_map, target_region, intrinsics, *, distance_model="M3",
                           visibility_model="R1_soft", target_points_base=None, sigma_d=0.0284,
                           zero_gain_for_known_free=True, visibility_config=None,
                           resolution_wh=(160, 90), device="hybrid", observed_T_base_cams=(),
                           normalize_gain_terms=True, sampling="uniform", tier_steps_px=(5, 8, 16)) -> GeometryGainReport:
    """Rank one combination using the sum of weighted entropy times visibility."""
    reports = evaluate_distance_models_shared_visibility(
        candidates, voxel_map, target_region, intrinsics,
        distance_models=(distance_model,), visibility_model=visibility_model,
        target_points_base=target_points_base, sigma_d=sigma_d, zero_gain_for_known_free=zero_gain_for_known_free,
        visibility_config=visibility_config, resolution_wh=resolution_wh, device=device,
        observed_T_base_cams=observed_T_base_cams, normalize_gain_terms=normalize_gain_terms,
        sampling=sampling, tier_steps_px=tier_steps_px,
    )
    return next(iter(reports.values()))


def evaluate_distance_models_shared_visibility(
    candidates, voxel_map, target_region, intrinsics, *, distance_models=("M1", "M2", "M3"),
    visibility_model="R1_soft", target_points_base=None, sigma_d=0.0284, zero_gain_for_known_free=True,
    visibility_config=None, resolution_wh=(160, 90), device="hybrid",
    observed_T_base_cams=(), normalize_gain_terms=True, sampling="uniform", tier_steps_px=(5, 8, 16),
) -> dict[str, GeometryGainReport]:
    """Score each distance model on the same streamed visibility traversal.

    The explicit visibility_model selects the model. visibility_config supplies
    its other parameters. Report elapsed times reflect the entire shared run.
    """
    start = perf_counter()
    timing = StepTimings()
    timing.phase("scoring_setup")
    models = tuple(dict.fromkeys(model.upper() if isinstance(model, str) else model for model in distance_models))
    if not models:
        raise ValueError("at least one distance model is required")
    config = VisibilityConfig(model=visibility_model) if visibility_config is None else replace(
        visibility_config, model=visibility_model
    )
    rays = generate_virtual_camera_rays(intrinsics, resolution_wh, sampling=sampling, tier_steps_px=tier_steps_px)
    context = _VisibilityContext(voxel_map, target_region, config, device, blocking_mask=None)
    values_by_model = _local_voxel_values(voxel_map, target_region, models, target_points_base, sigma_d,
                                          zero_gain_for_known_free)
    factors = ViewFactors(context, target_region, target_points_base, intrinsics, observed_T_base_cams)
    for values in values_by_model.values():
        factors.adjust_geometry(values)
    scores_by_model = {model: [] for model in values_by_model}

    for candidate in candidates:
        timing.phase("ray_transform", candidate_id=candidate.candidate_id)
        origin, directions = transform_rays_to_base(candidate.T_base_cam, rays)
        timing.phase("visibility_raycast", candidate_id=candidate.candidate_id)
        visibility = context.compute(origin, directions, rays.cos_z, return_ray_statistics=False)
        timing.phase("target_visibility", candidate_id=candidate.candidate_id)
        probability, novelty = factors.evaluate(candidate.T_base_cam)
        timing.phase("gain_reduction", candidate_id=candidate.candidate_id)
        visible = int(np.count_nonzero(visibility.visibility_local))
        for model, values in values_by_model.items():
            raw = float(np.sum(values * visibility.visibility_local, dtype=np.float64))
            scores_by_model[model].append((candidate, raw, visible, visibility.rays_in_roi, probability, novelty))
        del visibility

    timing.phase("ranking")
    for model, rows in scores_by_model.items():
        peak = max((row[1] for row in rows), default=0.)
        scores = []
        for candidate, raw, visible, count, probability, novelty in rows:
            normalized = raw / peak if peak else 0.
            gain = probability ** config.target_visibility_power * novelty * (normalized if normalize_gain_terms else raw)
            scores.append(CandidateGeometryScore(
                candidate.candidate_id, candidate.tilt_deg, candidate.azimuth_deg, candidate.radius_m,
                gain, visible, count, raw, normalized, probability, novelty))
        scores_by_model[model] = scores
        scores.sort(key=lambda candidate: (-candidate.gain, candidate.candidate_id))
    elapsed = perf_counter() - start
    measured = timing.finish()
    measured["devices"] = context.devices
    return {
        model: GeometryGainReport(model, config.model, rays.resolution_wh, zero_gain_for_known_free,
                                  tuple(scores), elapsed, measured)
        for model, scores in scores_by_model.items()
    }
