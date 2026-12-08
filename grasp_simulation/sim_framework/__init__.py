"""Three-layer closed-loop grasping framework (L3 VLM/Rule + L2 Adaptive NBV + L1 Unified Executor)."""

from .active_bridge import ActivePerceptionBridge
from .contracts import (
    FrameworkConfig, GraspCandidate, InstanceDepthEvidence, InstanceObservation,
    InstanceSummary, ObservationArchive, ObservationFrame, PerceptionGraspFeedback, VLMDecision,
)
from .executor import ExecutionResult, UnifiedExecutor
from .generators import (
    BaseGraspGenerator, GraspGenXAdapterGenerator, GraspGenXGenerator, HeuristicAntipodalGenerator,
)
from .state_machine import EpisodeResult, ThreeLayerController, run_three_layer_episode
from .vlm_arbiter import FastGate, VLMArbiter, build_instance_summaries, render_som_image

__all__ = [
    "ActivePerceptionBridge", "EpisodeResult", "FastGate", "FrameworkConfig",
    "GraspCandidate", "InstanceDepthEvidence", "InstanceObservation",
    "InstanceSummary", "ObservationArchive", "ObservationFrame", "PerceptionGraspFeedback",
    "ThreeLayerController", "VLMArbiter", "VLMDecision", "ExecutionResult", "UnifiedExecutor",
    "BaseGraspGenerator", "GraspGenXAdapterGenerator", "GraspGenXGenerator",
    "HeuristicAntipodalGenerator", "build_instance_summaries", "render_som_image",
    "run_three_layer_episode",
]
