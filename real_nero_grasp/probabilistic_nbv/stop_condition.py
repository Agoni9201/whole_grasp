"""Observation stop policy with an independent safe-grasp gate."""

from dataclasses import dataclass
from enum import Enum
from math import isfinite
from numbers import Integral


class ObservationDecision(str, Enum):
    CONTINUE_OBSERVE = "continue_observe"
    PROCEED_TO_GRASP = "proceed_to_grasp"
    CALL_OBSTACLE_CLEAR = "call_obstacle_clear"
    SAFE_TERMINATE = "safe_terminate"


@dataclass(frozen=True, slots=True)
class StopPolicyConfig:
    adaptive_stop_enabled: bool = False
    max_total_views: int = 3
    obstacle_block_ratio_threshold: float = 0.60
    min_meaningful_gain: float = 0.0
    remaining_gain_ratio_reference: float = 0.05
    redundancy_ratio_reference: float = 0.90

    def __post_init__(self):
        if not isinstance(self.max_total_views, Integral) or isinstance(self.max_total_views, bool) or self.max_total_views < 1:
            raise ValueError("max_total_views must be a positive integer")
        for value in (self.obstacle_block_ratio_threshold, self.remaining_gain_ratio_reference,
                      self.redundancy_ratio_reference):
            if not 0 <= value <= 1:
                raise ValueError("ratio thresholds must be in [0, 1]")
        if not isfinite(self.min_meaningful_gain) or self.min_meaningful_gain < 0:
            raise ValueError("min_meaningful_gain must be finite and nonnegative")

    @classmethod
    def unified_adaptive(cls, **overrides) -> "StopPolicyConfig":
        """Unified adaptive stop preset that proceeds to grasp as soon as a safe grasp is ready."""
        params = {"adaptive_stop_enabled": True}
        params.update(overrides)
        return cls(**params)


@dataclass(frozen=True, slots=True)
class StopEvaluation:
    decision: ObservationDecision
    reason: str
    valid_observation_count: int
    safe_grasp_ready: bool
    obstacle_blocking: bool
    target_blocked_ray_ratio: float | None
    best_gain: float | None
    remaining_gain_ratio: float | None
    redundancy_ratio: float | None
    remaining_gain_ratio_reference: float
    redundancy_ratio_reference: float


def evaluate_stop_condition(valid_observation_count, selected_view, best_gain, *, safe_grasp_ready,
                            obstacle_blocking_confirmed=False, target_blocked_ray_ratio=None,
                            remaining_gain_ratio=None, redundancy_ratio=None,
                            config=StopPolicyConfig()) -> StopEvaluation:
    """Decide the next action; safe_grasp_ready is supplied by the final planner."""
    if not isinstance(safe_grasp_ready, bool) or not isinstance(obstacle_blocking_confirmed, bool):
        raise ValueError("grasp readiness and confirmed obstacle blocking must be explicit booleans")
    if (not isinstance(valid_observation_count, Integral) or isinstance(valid_observation_count, bool)
            or valid_observation_count < 0):
        raise ValueError("valid_observation_count must be a nonnegative integer")
    for ratio, name in ((target_blocked_ray_ratio, "target_blocked_ray_ratio"), (redundancy_ratio, "redundancy_ratio")):
        if ratio is not None and not 0 <= ratio <= 1:
            raise ValueError(f"{name} must be in [0, 1]")
    if remaining_gain_ratio is not None and (not isfinite(remaining_gain_ratio) or remaining_gain_ratio < 0):
        raise ValueError("remaining_gain_ratio must be finite and nonnegative")

    blocked = bool(obstacle_blocking_confirmed or (
        target_blocked_ray_ratio is not None and target_blocked_ray_ratio >= config.obstacle_block_ratio_threshold
    ))
    stop_reason = None
    if config.adaptive_stop_enabled and safe_grasp_ready:
        stop_reason = "adaptive_safe_grasp"
    elif valid_observation_count >= config.max_total_views:
        stop_reason = "observation_budget_exhausted"
    elif selected_view is None:
        stop_reason = "no_safe_executable_view"
    elif best_gain is None or not isfinite(best_gain) or best_gain <= config.min_meaningful_gain:
        stop_reason = "insufficient_view_gain"

    if stop_reason is None:
        decision, reason = ObservationDecision.CONTINUE_OBSERVE, "valuable_safe_view_available"
    elif safe_grasp_ready:
        decision, reason = ObservationDecision.PROCEED_TO_GRASP, stop_reason
    elif blocked:
        decision, reason = ObservationDecision.CALL_OBSTACLE_CLEAR, stop_reason
    else:
        decision, reason = ObservationDecision.SAFE_TERMINATE, stop_reason
    return StopEvaluation(decision, reason, int(valid_observation_count), bool(safe_grasp_ready), blocked,
                          target_blocked_ray_ratio, best_gain, remaining_gain_ratio, redundancy_ratio,
                          config.remaining_gain_ratio_reference, config.redundancy_ratio_reference)
