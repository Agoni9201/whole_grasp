"""Rank near-optimal NBV candidates behind three fail-closed planning checks."""

from dataclasses import dataclass, field, replace
from numbers import Integral
from time import perf_counter
from typing import Callable

import numpy as np

from ..trajectory_time_param import build_joint_trajectory
from .candidate_views import ObservationCandidate, _immutable_array
from .timing import StepTimings


@dataclass(frozen=True, slots=True)
class ViewOptimizerConfig:
    eta: float = 0.90
    joint_weights: tuple[float, ...] = (1.5, 1.5, 1.2, 1.2, 1.0, 0.8, 0.8)
    max_full_plannings_in_near_optimal: int = 2
    prioritize_gain: bool = False
    proxy_cost_norm: str = "l1"

    def __post_init__(self):
        if not 0 < self.eta <= 1:
            raise ValueError("eta must be in (0, 1]")
        if self.proxy_cost_norm not in ("l1", "l2"):
            raise ValueError("proxy_cost_norm must be l1 or l2")
        weights = _immutable_array(self.joint_weights, (7,))
        if np.any(weights <= 0):
            raise ValueError("joint weights must be positive")
        object.__setattr__(self, "joint_weights", tuple(weights))
        limit = self.max_full_plannings_in_near_optimal
        if not isinstance(limit, Integral) or isinstance(limit, bool) or limit < 1:
            raise ValueError("max_full_plannings_in_near_optimal must be a positive integer")


@dataclass(frozen=True, slots=True)
class SafetyCheck:
    passed: bool
    reason: str = ""


@dataclass(frozen=True, slots=True)
class ValidatedTrajectory:
    plan: object
    motion_time_s: float | None = None


@dataclass(frozen=True, slots=True)
class ViewSafetyChecks:
    ik_check_fn: Callable
    terminal_collision_fn: Callable
    trajectory_plan_fn: Callable
    timing: StepTimings | None = None


@dataclass(frozen=True, slots=True)
class CandidateCheckRecord:
    candidate_id: int
    total_gain: float
    status: str
    reason: str
    proxy_cost: float | None = None
    motion_time_s: float | None = None
    ik_validation_seconds: float | None = None
    terminal_collision_seconds: float | None = None
    trajectory_planning_seconds: float | None = None


@dataclass(frozen=True, slots=True, eq=False)
class ViewSelectionResult:
    selected: ObservationCandidate | None
    q_goal_rad: np.ndarray | None
    plan: object | None
    motion_time_s: float | None
    proxy_cost: float | None
    reference_gain: float | None
    checks: tuple[CandidateCheckRecord, ...]
    funnel_rounds: int
    reason: str
    timing: dict = field(default_factory=dict)


def _selection_timing(start, checks):
    elapsed = perf_counter() - start
    fields = ("ik_validation_seconds", "terminal_collision_seconds", "trajectory_planning_seconds")
    totals = {name: sum(getattr(check, name) or 0.0 for check in checks) for name in fields}
    return dict(total_seconds=elapsed, **totals, overhead_seconds=max(0.0, elapsed - sum(totals.values())))


def estimate_joint_path_duration_s(waypoints_rad, max_v_rad_s, max_a_rad_s2) -> float:
    """Use the repository's quintic joint timing for already validated waypoints."""
    return build_joint_trajectory(waypoints_rad, max_v_rad_s, max_a_rad_s2).duration_s


def _require_pass(check, default_reason):
    if isinstance(check, SafetyCheck):
        if check.passed is True:
            return
        raise ValueError(check.reason or default_reason)
    if not isinstance(check, (bool, np.bool_)) or not check:
        raise ValueError(default_reason)


def select_safe_next_view(ranked_scores, candidates, current_joints_rad, *, terminal_collision_fn,
                          trajectory_plan_fn, ik_check_fn=None, config=ViewOptimizerConfig()) -> ViewSelectionResult:
    """Select a directly reachable view using terminal-safe gain bands.

    The IK callback, when supplied, validates or replaces the stored joint pose.
    Terminal callbacks return True or SafetyCheck(True). Path callbacks return
    ValidatedTrajectory, or None on rejection. A raised check error rejects that
    candidate. All callbacks perform planning/checks only.
    """
    started = perf_counter()
    current = _immutable_array(current_joints_rad, (7,))
    by_id = {}
    for candidate in candidates:
        if candidate.candidate_id in by_id:
            raise ValueError(f"duplicate candidate id {candidate.candidate_id}")
        by_id[candidate.candidate_id] = candidate
    scores = tuple(ranked_scores)
    score_ids = {score.candidate_id for score in scores}
    if len(score_ids) != len(scores) or not score_ids <= by_id.keys():
        raise ValueError("scores must reference distinct known candidate ids")
    if any(not np.isfinite(score.total_gain) or score.total_gain < 0 for score in scores):
        raise ValueError("candidate gains must be finite and nonnegative")
    scores = sorted(scores, key=lambda score: (-score.total_gain, score.candidate_id))
    checked = {}
    rounds, cursor, reference = 0, 0, None
    weights = np.asarray(config.joint_weights)

    while cursor < len(scores):
        near = []
        reference = None
        while cursor < len(scores):
            score = scores[cursor]
            if reference is not None and score.total_gain < config.eta * reference:
                break
            cursor += 1
            candidate = by_id[score.candidate_id]
            audit = CandidateCheckRecord(candidate.candidate_id, score.total_gain, "", "")
            check_started = perf_counter()
            try:
                proposed = candidate.joints_rad if ik_check_fn is None else ik_check_fn(candidate, current)
                if proposed is None:
                    raise ValueError("IK returned no joint pose")
                goal = _immutable_array(proposed, (7,))
            except Exception as error:
                checked[candidate.candidate_id] = replace(
                    audit, status="ik_failed", reason=str(error) or type(error).__name__,
                    ik_validation_seconds=perf_counter() - check_started)
                continue
            audit = replace(audit, ik_validation_seconds=perf_counter() - check_started)
            check_started = perf_counter()
            try:
                _require_pass(terminal_collision_fn(candidate, goal), "terminal safety check did not pass")
            except Exception as error:
                checked[candidate.candidate_id] = replace(audit, status="terminal_collision",
                    reason=str(error) or type(error).__name__,
                    terminal_collision_seconds=perf_counter() - check_started)
                continue
            audit = replace(audit, terminal_collision_seconds=perf_counter() - check_started)
            if reference is None:
                reference = score.total_gain
            delta = weights * np.abs(goal - current)
            proxy = float(delta.sum() if config.proxy_cost_norm == "l1" else np.linalg.norm(delta))
            checked[candidate.candidate_id] = replace(audit, status="terminal_safe_not_planned",
                                                       reason="not reached in trajectory shortlist", proxy_cost=proxy)
            near.append((proxy, -score.total_gain, candidate.candidate_id, goal))
            # Scores are already ordered by gain then ID. In first-success mode
            # validate this route before doing even an IK check for the next one.
            if config.prioritize_gain and config.max_full_plannings_in_near_optimal == 1:
                break

        if not near:
            break
        rounds += 1
        successful = []
        def planning_order(entry):
            proxy, negative_gain, candidate_id, _ = entry
            return ((negative_gain, proxy, candidate_id) if config.prioritize_gain
                    else (proxy, negative_gain, candidate_id))

        for _, _, candidate_id, goal in sorted(near, key=planning_order):
            candidate = by_id[candidate_id]
            audit = checked[candidate_id]
            check_started = perf_counter()
            try:
                path = trajectory_plan_fn(candidate, current, goal)
                if not isinstance(path, ValidatedTrajectory) or path.plan is None or path.plan is False:
                    raise ValueError("no validated trajectory returned")
                duration = None if path.motion_time_s is None else float(path.motion_time_s)
                if duration is not None and (not np.isfinite(duration) or duration < 0):
                    raise ValueError("trajectory duration must be finite and nonnegative")
            except Exception as error:
                checked[candidate_id] = replace(
                    audit, status="trajectory_failed", reason=str(error) or type(error).__name__,
                    trajectory_planning_seconds=perf_counter() - check_started)
                continue
            checked[candidate_id] = replace(audit, status="trajectory_passed", reason="validated direct trajectory",
                motion_time_s=duration, trajectory_planning_seconds=perf_counter() - check_started)
            successful.append((candidate_id, goal, path.plan))
            if len(successful) >= config.max_full_plannings_in_near_optimal:
                break

        if successful:
            all_timed = all(checked[candidate_id].motion_time_s is not None for candidate_id, _, _ in successful)

            def cost(item):
                audit = checked[item[0]]
                motion = (audit.motion_time_s if all_timed else audit.proxy_cost, audit.proxy_cost)
                if config.prioritize_gain:
                    return (-audit.total_gain, *motion, audit.candidate_id)
                return (*motion, -audit.total_gain, audit.candidate_id)

            candidate_id, goal, plan = min(successful, key=cost)
            selected = checked[candidate_id]
            reason = "shortest_planned_motion_time" if all_timed else "smallest_joint_displacement_proxy"
            if config.prioritize_gain:
                reason = "highest_validated_observation_gain"
            checked[candidate_id] = replace(selected, status="selected", reason=reason)
            return ViewSelectionResult(by_id[candidate_id], goal, plan, selected.motion_time_s, selected.proxy_cost,
                reference, tuple(checked.values()), rounds, reason, _selection_timing(started, checked.values()))

    return ViewSelectionResult(None, None, None, None, None, reference, tuple(checked.values()), rounds,
        "no_safe_executable_view", _selection_timing(started, checked.values()))


def make_repository_view_checks(args, *, current_joints_rad, scene_points_base, target_points_base,
                                scene_capture_joints=None, ik_fallback_fn=None,
                                endpoint_self_collision_free_fn=None, trajectory_self_collision_free_fn=None,
                                observation_prism=None):
    """Adapt the repository planners, with optional custom self-collision checks."""
    from .. import active_motion, collision, ik_solver, motion_planning
    from ..transforms import _as_pose_list
    from .self_collision import check_endpoint_self_collision, check_trajectory_self_collision

    current = _immutable_array(current_joints_rad, (7,))
    executor = args.trajectory_executor
    if executor not in ("mit", "move_j"):
        raise ValueError("the joint-route adapter requires the mit or move_j executor")
    path_model = "linear" if executor == "mit" else "nero_async"
    prepared = None
    timing = StepTimings()

    def check_ik(candidate, q_start):
        solver = ik_solver._get_ik_solver(args)
        required = np.deg2rad(motion_planning._required_joint_limit_margin_deg(
            args, "active_direct_min_joint_limit_margin_deg"))
        goal_flange = candidate.T_base_flange

        def verify(joints):
            q = _immutable_array(joints, (7,))
            if ik_solver._joint_limit_margin(q, solver) + 1e-12 < required:
                raise ValueError("view joints do not meet the configured limit margin")
            _, achieved = collision._urdf_chain_geometry(q, args)
            angle_cos = (np.trace(achieved[:3, :3].T @ goal_flange[:3, :3]) - 1) * 0.5
            if (np.linalg.norm(achieved[:3, 3] - goal_flange[:3, 3]) > 0.003
                    or np.arccos(np.clip(angle_cos, -1, 1)) > np.deg2rad(1.0)):
                raise ValueError("view joints do not reproduce the requested flange pose")
            return q

        try:
            with timing.measure("stored_joint_fk_validation", candidate_id=candidate.candidate_id):
                return verify(candidate.joints_rad)
        except ValueError:
            if ik_fallback_fn is None:
                raise
            with timing.measure("ik_fallback", candidate_id=candidate.candidate_id):
                return verify(ik_fallback_fn(candidate, q_start))

    def prepare():
        nonlocal prepared
        if prepared is None:
            with timing.measure("collision_scene_prepare"):
                scene = active_motion._prepare_active_route_safety_scene(
                    current, scene_points_base, target_points_base, args, "nbv_observation",
                    scene_capture_joints=scene_capture_joints,
                )
            if not len(scene[1]):
                raise ValueError("no scene points for collision checks")
            prepared = scene
        return prepared

    def terminal(candidate, goal):
        if observation_prism is not None:
            with timing.measure("endpoint_workspace_collision", candidate_id=candidate.candidate_id):
                gap, part = observation_prism.clearance(goal)
            if gap < observation_prism.min_clearance_m:
                return SafetyCheck(False, f"observation workspace: {part} clearance {gap * 1000:.2f} mm")
        with timing.measure("endpoint_self_collision", candidate_id=candidate.candidate_id):
            if endpoint_self_collision_free_fn is None:
                checked = check_endpoint_self_collision(goal, args)
                self_check = SafetyCheck(checked.passed, checked.reason)
            else:
                self_check = endpoint_self_collision_free_fn(candidate, goal)
            _require_pass(self_check, "terminal self-collision check failed")
        context = motion_planning._motion_context(prepare()[2], "free_open")
        with timing.measure("endpoint_environment_collision", candidate_id=candidate.candidate_id):
            metrics = collision._motion_configuration_metrics(goal, context, args)
        margin = float(metrics["margin"])
        return SafetyCheck(np.isfinite(margin) and margin >= 0,
                           f"terminal margin={margin:.6g} m, source={metrics.get('source')}, primitive={metrics.get('primitive')}")

    def plan(candidate, q_start, goal):
        if not np.array_equal(current, q_start):
            raise ValueError("current joints changed; rebuild the view safety checks")
        scene = prepare()
        nodes = [np.deg2rad(q) for q in candidate.via_joints_deg] + [goal]
        stages = []
        previous = q_start
        with timing.measure("direct_route_plan", candidate_id=candidate.candidate_id):
            for index, node in enumerate(nodes):
                flange = candidate.T_base_flange
                if index < len(nodes) - 1:
                    _, flange = collision._urdf_chain_geometry(node, args)
                route = active_motion.plan_active_direct_route(
                    None, _as_pose_list(flange), previous, scene_points_base, target_points_base,
                    args, f"nbv_view_{candidate.candidate_id}_edge{index}", float("inf"), float("inf"),
                    goal_joints=node, prepare_active_route_safety_scene_hook=lambda *a, **kw: scene,
                )
                if not route.before_close:
                    raise ValueError("direct-route planner returned no observation stages")
                stages.extend(route.before_close)
                previous = stages[-1].joints
        route = replace(route, start_joints=q_start, before_close=tuple(stages))
        waypoints = [q_start, *(stage.joints for stage in route.before_close)]
        paths = [waypoints]
        if executor == "move_j":
            context = motion_planning._motion_context(scene[2], "free_open")
            for start, end in zip(waypoints, waypoints[1:]):
                with timing.measure("asynchronous_environment_path", candidate_id=candidate.candidate_id):
                    collision.validate_motion_joint_path(start, end, context, args,
                        f"nbv_view_{candidate.candidate_id}_async", path_model=path_model)
            # Each executor subdivision has its own asynchronous joint profile.
            residual_limit = float(getattr(args, "motion_runtime_joint_path_residual_deg", 8.0))
            if residual_limit > 0.0:
                split_path = [q_start]
                for start, end in zip(waypoints, waypoints[1:]):
                    bound = active_motion._independent_joint_progress_residual_deg(start, end)
                    count = max(1, int(np.ceil(bound / residual_limit)))
                    split_path.extend(start + (end - start) * (step / count) for step in range(1, count))
                    split_path.append(end)
                if len(split_path) > len(waypoints):
                    paths.append(split_path)
        if observation_prism is not None:
            with timing.measure("path_workspace_collision", candidate_id=candidate.candidate_id):
                for path in paths:
                    observation_prism.require_clear(path, use_async=executor == "move_j")
        if trajectory_self_collision_free_fn is not None:
            with timing.measure("path_self_collision", candidate_id=candidate.candidate_id):
                self_check = trajectory_self_collision_free_fn(candidate, route, path_model)
                _require_pass(self_check, "trajectory self-collision check failed")
        else:
            for path in paths:
                with timing.measure("path_self_collision", candidate_id=candidate.candidate_id):
                    checked = check_trajectory_self_collision(path, args, executor_mode=executor)
                    _require_pass(SafetyCheck(checked.passed, checked.reason), "trajectory self-collision check failed")
        duration = None
        if executor == "mit":
            with timing.measure("trajectory_time_parameterization", candidate_id=candidate.candidate_id):
                duration = estimate_joint_path_duration_s(waypoints, np.deg2rad(args.mit_max_joint_vel_deg_s),
                    np.deg2rad(args.mit_max_joint_accel_deg_s2))
        return ValidatedTrajectory(route, duration)

    return ViewSafetyChecks(check_ik, terminal, plan, timing)
