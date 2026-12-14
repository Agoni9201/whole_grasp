"""Stream geometry-only information gain over a pool of candidate views."""

from dataclasses import dataclass, field, replace
from time import perf_counter

import numpy as np

from .distance_field import compute_distance_weights
from .entropy import effective_entropy
from .raycast import generate_virtual_camera_rays, transform_rays_to_base
from .visibility import VisibilityConfig, _VisibilityContext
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
                           resolution_wh=(160, 90), device="cpu") -> GeometryGainReport:
    """Rank one combination using the sum of weighted entropy times visibility."""
    reports = evaluate_distance_models_shared_visibility(
        candidates, voxel_map, target_region, intrinsics,
        distance_models=(distance_model,), visibility_model=visibility_model,
        target_points_base=target_points_base, sigma_d=sigma_d, zero_gain_for_known_free=zero_gain_for_known_free,
        visibility_config=visibility_config, resolution_wh=resolution_wh, device=device,
    )
    return next(iter(reports.values()))


def evaluate_distance_models_shared_visibility(
    candidates, voxel_map, target_region, intrinsics, *, distance_models=("M1", "M2", "M3"),
    visibility_model="R1_soft", target_points_base=None, sigma_d=0.0284, zero_gain_for_known_free=True,
    visibility_config=None, resolution_wh=(160, 90), device="cpu",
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
    rays = generate_virtual_camera_rays(intrinsics, resolution_wh)
    context = _VisibilityContext(voxel_map, target_region, config, device, blocking_mask=None)
    values_by_model = _local_voxel_values(voxel_map, target_region, models, target_points_base, sigma_d,
                                          zero_gain_for_known_free)
    scores_by_model = {model: [] for model in values_by_model}

    for candidate in candidates:
        timing.phase("ray_transform", candidate_id=candidate.candidate_id)
        origin, directions = transform_rays_to_base(candidate.T_base_cam, rays)
        timing.phase("visibility_raycast", candidate_id=candidate.candidate_id)
        visibility = context.compute(origin, directions, rays.cos_z, return_ray_statistics=False)
        timing.phase("gain_reduction", candidate_id=candidate.candidate_id)
        visible = int(np.count_nonzero(visibility.visibility_local))
        for model, values in values_by_model.items():
            gain = float(np.sum(values * visibility.visibility_local, dtype=np.float64))
            scores_by_model[model].append(CandidateGeometryScore(
                candidate_id=candidate.candidate_id,
                tilt_deg=candidate.tilt_deg,
                azimuth_deg=candidate.azimuth_deg,
                radius_m=candidate.radius_m,
                gain=gain,
                visible_roi_voxels=visible,
                rays_in_roi=visibility.rays_in_roi,
            ))
        del visibility

    timing.phase("ranking")
    for scores in scores_by_model.values():
        scores.sort(key=lambda candidate: (-candidate.gain, candidate.candidate_id))
    elapsed = perf_counter() - start
    measured = timing.finish()
    return {
        model: GeometryGainReport(model, config.model, rays.resolution_wh, zero_gain_for_known_free,
                                  tuple(scores), elapsed, measured)
        for model, scores in scores_by_model.items()
    }
