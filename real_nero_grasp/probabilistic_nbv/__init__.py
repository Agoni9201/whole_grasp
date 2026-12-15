"""Offline fixed-center observation candidates for probabilistic NBV."""

from .candidate_views import CandidatePool, ObservationCandidate, load_candidate_pool
from .four_state_bridge import FourStateSdfExport, FourStateVoxel, export_four_state_sdf
from .geometry_gain import (
    CandidateGeometryScore,
    GeometryGainReport,
    evaluate_distance_models_shared_visibility,
    evaluate_geometry_gain,
)
from .genx_potential import GenXPotentialAdapter, GraspPotentialCandidate, GraspPotentialSnapshot
from .grasp_region_mapping import GraspRegionMapResult, NeroGripperGeometry, load_nero_gripper_geometry, map_grasp_regions
from .task_gain import CandidateTaskScore, TaskGainReport, evaluate_task_gain
from .session import ActiveObservationSession, ObservationRecord, ObservationScoreRecord, SessionConfig
from .stop_condition import ObservationDecision, StopEvaluation, StopPolicyConfig, evaluate_stop_condition
from .view_optimizer import (
    CandidateCheckRecord,
    SafetyCheck,
    ValidatedTrajectory,
    ViewOptimizerConfig,
    ViewSafetyChecks,
    ViewSelectionResult,
    estimate_joint_path_duration_s,
    make_repository_view_checks,
    select_safe_next_view,
)
from .raycast import (
    BatchRaycastResult,
    BatchedDDA,
    DDAStep,
    RayBounds,
    VirtualCameraRays,
    batch_raycast_first_hit,
    compute_ray_bounds,
    generate_virtual_camera_rays,
    trace_single_ray_dda,
    transform_rays_to_base,
)
from .visibility import (
    RayVisibilityStatistics,
    VisibilityConfig,
    VisibilityResult,
    build_occlusion_mask,
    compute_view_visibility,
    compute_views_visibility,
)

__all__ = [
    "CandidatePool",
    "ObservationCandidate",
    "load_candidate_pool",
    "FourStateSdfExport",
    "FourStateVoxel",
    "export_four_state_sdf",
    "CandidateGeometryScore",
    "GeometryGainReport",
    "evaluate_distance_models_shared_visibility",
    "evaluate_geometry_gain",
    "GenXPotentialAdapter",
    "GraspPotentialCandidate",
    "GraspPotentialSnapshot",
    "GraspRegionMapResult",
    "NeroGripperGeometry",
    "load_nero_gripper_geometry",
    "map_grasp_regions",
    "CandidateTaskScore",
    "TaskGainReport",
    "evaluate_task_gain",
    "ActiveObservationSession",
    "ObservationRecord",
    "ObservationScoreRecord",
    "SessionConfig",
    "ObservationDecision",
    "StopEvaluation",
    "StopPolicyConfig",
    "evaluate_stop_condition",
    "CandidateCheckRecord",
    "SafetyCheck",
    "ValidatedTrajectory",
    "ViewOptimizerConfig",
    "ViewSafetyChecks",
    "ViewSelectionResult",
    "estimate_joint_path_duration_s",
    "make_repository_view_checks",
    "select_safe_next_view",
    "BatchRaycastResult",
    "BatchedDDA",
    "DDAStep",
    "RayBounds",
    "VirtualCameraRays",
    "batch_raycast_first_hit",
    "compute_ray_bounds",
    "generate_virtual_camera_rays",
    "trace_single_ray_dda",
    "transform_rays_to_base",
    "RayVisibilityStatistics",
    "VisibilityConfig",
    "VisibilityResult",
    "build_occlusion_mask",
    "compute_view_visibility",
    "compute_views_visibility",
]
