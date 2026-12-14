"""Per-grasp planning timings and original candidate counts."""

from contextlib import contextmanager
from dataclasses import dataclass, field
import time


def _candidate_key(row):
    if row is None:
        return ("selected", 0)
    for field_name in ("feedback_memory_id", "training_candidate_id", "idx", "generator_index"):
        if row.get(field_name) is not None:
            return field_name, row[field_name]
    return "grasp", id(row.get("grasp", row))


@dataclass
class _StageTiming:
    seconds: float = 0.0
    calls: int = 0
    completed_calls: int = 0
    candidates: set = field(default_factory=set)

    def summary(self):
        return dict(seconds=self.seconds, calls=self.calls,
                    completed_calls=self.completed_calls, candidate_count=len(self.candidates))


class GraspPlanningTiming:
    def __init__(self, plan_label, planning_only):
        self.plan_label = plan_label
        self.planning_only = bool(planning_only)
        self.stages = {stage: _StageTiming() for stage in (
            "pose_refinement", "pregrasp_ik", "pregrasp_path", "pregrasp_waypoint_ik",
        )}
        self.current_candidate = None
        self.preflight_candidates = set()
        self.refinement_samples = 0
        self.refinement_worker_seconds = 0.0
        self.refinement_worker_reports = 0

    def refinement_result(self, groups):
        self.refinement_samples += sum(group["samples"] for group in groups)
        if all("geometry_seconds" in group for group in groups):
            self.refinement_worker_seconds += sum(group["geometry_seconds"] for group in groups)
            self.refinement_worker_reports += 1

    def summary(self):
        stages = {name: timing.summary() for name, timing in self.stages.items()}
        refinement = stages["pose_refinement"]
        refinement.update(
            samples=self.refinement_samples,
            worker_geometry_seconds=(
                self.refinement_worker_seconds
                if self.refinement_worker_reports == refinement["calls"] else None
            ),
        )
        candidates = self.preflight_candidates.union(
            *(stage.candidates for stage in self.stages.values())
        )
        path = stages["pregrasp_path"]
        waypoint = stages.pop("pregrasp_waypoint_ik")
        path.update(
            collision_check_seconds=path["seconds"],
            collision_check_calls=path["calls"],
            waypoint_ik_seconds=waypoint["seconds"],
            waypoint_ik_calls=waypoint["calls"],
        )
        for name in ("seconds", "calls", "completed_calls"):
            path[name] += waypoint[name]
        path["candidate_count"] = len(self.stages["pregrasp_path"].candidates
                                      | self.stages["pregrasp_waypoint_ik"].candidates)
        return dict(plan_label=self.plan_label, planning_only=self.planning_only,
                    candidate_count=len(candidates),
                    preflight_candidate_count=len(self.preflight_candidates), **stages)


@contextmanager
def planning_candidate(args, row, *, preflight=False):
    timing = getattr(args, "_grasp_planning_timing", None)
    if timing is None:
        yield
        return
    previous = timing.current_candidate
    timing.current_candidate = _candidate_key(row)
    if preflight:
        timing.preflight_candidates.add(timing.current_candidate)
    try:
        yield
    finally:
        timing.current_candidate = previous


def record_preflight_candidate(args, row):
    timing = getattr(args, "_grasp_planning_timing", None)
    if timing is not None:
        timing.preflight_candidates.add(_candidate_key(row))


@contextmanager
def measure(args, stage, *, rows=None):
    timing = getattr(args, "_grasp_planning_timing", None)
    if timing is None or stage is None:
        yield None
        return
    metric = timing.stages[stage]
    if rows is not None:
        metric.candidates.update(_candidate_key(row) for row in rows)
    elif timing.current_candidate is not None:
        metric.candidates.add(timing.current_candidate)
    metric.calls += 1
    started = time.perf_counter()
    try:
        yield timing
        metric.completed_calls += 1
    finally:
        metric.seconds += time.perf_counter() - started
