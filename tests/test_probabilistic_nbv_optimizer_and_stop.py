from types import SimpleNamespace

import numpy as np
import pytest

from real_nero_grasp import active_motion, collision, ik_solver, motion_planning
from real_nero_grasp.paths import PROJECT_ROOT
from real_nero_grasp.probabilistic_nbv import (
    CandidateTaskScore,
    ObservationDecision,
    SafetyCheck,
    StopPolicyConfig,
    ValidatedTrajectory,
    ViewOptimizerConfig,
    estimate_joint_path_duration_s,
    evaluate_stop_condition,
    load_candidate_pool,
    make_repository_view_checks,
    select_safe_next_view,
)
from real_nero_grasp.trajectory_time_param import build_joint_trajectory
from real_nero_grasp.types import GraspMotionPlan, PlanNotExecutable, UnsafeMotionTarget
from tools.real_nero_point_test import DEFAULT_INITIAL_JOINT_DEG


CURRENT = np.zeros(7)


def _views(specs):
    candidates, scores = [], []
    for candidate_id, (gain, first_joint) in enumerate(specs):
        candidates.append(SimpleNamespace(candidate_id=candidate_id, joints_rad=np.r_[first_joint, np.zeros(6)]))
        scores.append(CandidateTaskScore(candidate_id, 0., 0., 0.5, gain, gain, 0., 0., 0., 1, 1))
    return scores, candidates


def test_near_optimal_time_selection_and_eta_one():
    scores, candidates = _views([(100.0, 0.8), (94.0, 0.1), (85.0, 0.01)])
    attempts = []

    def plan(candidate, current, goal):
        attempts.append(candidate.candidate_id)
        return ValidatedTrajectory(object(), [4.5, 1.1, 0.5][candidate.candidate_id])

    opts = dict(terminal_collision_fn=lambda *a: True, trajectory_plan_fn=plan)
    near = select_safe_next_view(scores, candidates, CURRENT, **opts)
    assert attempts == [1, 0]
    assert near.selected is candidates[1] and near.motion_time_s == 1.1 and near.reference_gain == 100
    assert near.proxy_cost == pytest.approx(0.15)
    assert {r.candidate_id: r.status for r in near.checks} == {0: "trajectory_passed", 1: "selected"}
    attempts.clear()
    strict = select_safe_next_view(scores, candidates, CURRENT, config=ViewOptimizerConfig(eta=1.0), **opts)
    assert strict.selected is candidates[0] and strict.motion_time_s == 4.5 and attempts == [0]


def test_observation_priority_plans_highest_gain_first_and_uses_motion_to_break_ties():
    scores, candidates = _views([(110, 1.3), (100, 1.1), (100, 1.2), (98, 0.01)])
    attempted = []

    def plan(candidate, current, goal):
        attempted.append(candidate.candidate_id)
        if candidate.candidate_id == 0:
            raise UnsafeMotionTarget("blocked")
        return ValidatedTrajectory(object(), [0., 4., 3., 1.][candidate.candidate_id])

    result = select_safe_next_view(
        scores, candidates, CURRENT, terminal_collision_fn=lambda *a: True,
        trajectory_plan_fn=plan, config=ViewOptimizerConfig(prioritize_gain=True),
    )
    assert attempted == [0, 1, 2]
    assert result.selected is candidates[2] and result.reason == "highest_validated_observation_gain"


@pytest.mark.parametrize("failure", [None, "ik", "terminal", "path", "all"])
def test_first_success_mode_stops_at_first_complete_route(failure):
    config = ViewOptimizerConfig(prioritize_gain=True, max_full_plannings_in_near_optimal=1)
    scores, candidates = _views([(100., 1.3), (100., .1), (94., .05)])
    calls = []

    def check(stage, candidate):
        calls.append((candidate.candidate_id, stage))
        return not (stage == failure and candidate.candidate_id == 0 or
                    failure == "all" and stage == "path")

    result = select_safe_next_view(
        reversed(scores), candidates, CURRENT, config=config,
        ik_check_fn=lambda c, q: c.joints_rad if check("ik", c) else None,
        terminal_collision_fn=lambda c, q: check("terminal", c),
        trajectory_plan_fn=lambda c, q, goal: ValidatedTrajectory(object(), 1.)
        if check("path", c) else None,
    )
    stages = ["ik", "terminal", "path"]
    if failure == "all":
        assert result.selected is None
        assert calls == [(i, stage) for i in range(3) for stage in stages]
    else:
        winner = int(failure is not None)
        assert result.selected is candidates[winner]
        prefix = [(0, stage) for stage in stages[:stages.index(failure)+1]] if failure else []
        assert calls == prefix + [(winner, stage) for stage in stages]
        assert result.checks[-1].status == "selected"


def test_probabilistic_options_use_near_optimal_l1_selection():
    from real_nero_grasp.probabilistic_nbv.selector import _options
    _, _, config = _options(SimpleNamespace(active_view_strategy="probabilistic_nbv"))
    assert config.prioritize_gain is False
    assert config.max_full_plannings_in_near_optimal == 2
    assert config.eta == pytest.approx(0.90)
    assert config.proxy_cost_norm == "l1"
    scores, candidates = _views([(100., 1.3), (100., .1), (94., .05)])
    result = select_safe_next_view(
        reversed(scores), candidates, CURRENT, config=config,
        ik_check_fn=lambda c, q: c.joints_rad,
        terminal_collision_fn=lambda c, q: True,
        trajectory_plan_fn=lambda c, q, goal: ValidatedTrajectory(object(), None),
    )
    assert result.selected is candidates[2]
    assert result.reason == "smallest_joint_displacement_proxy"


def test_short_circuit_unsafe_candidates_and_expand_after_failed_band():
    scores, candidates = _views([(140, 0.1), (120, 0.2), (100, 0.1), (95, 0.2), (70, 0.7)])
    terminals, planned = [], []

    def ik(candidate, current):
        if candidate.candidate_id == 0:
            raise PlanNotExecutable("no joint solution")
        return candidate.joints_rad

    def terminal(candidate, goal):
        terminals.append(candidate.candidate_id)
        return SafetyCheck(candidate.candidate_id != 1, "near basket")

    def path(candidate, current, goal):
        planned.append(candidate.candidate_id)
        if candidate.candidate_id < 4:
            raise UnsafeMotionTarget("path intersects scene")
        return ValidatedTrajectory(object())

    result = select_safe_next_view(scores, candidates, CURRENT, ik_check_fn=ik,
                                   terminal_collision_fn=terminal, trajectory_plan_fn=path)
    assert terminals == [1, 2, 3, 4] and planned == [2, 3, 4]
    assert result.selected is candidates[4] and result.funnel_rounds == 2 and result.reference_gain == 70
    assert [r.status for r in result.checks] == ["ik_failed", "terminal_collision", "trajectory_failed",
                                                "trajectory_failed", "selected"]
    assert [r.reason for r in result.checks[:4]] == ["no joint solution", "near basket", "path intersects scene",
                                                     "path intersects scene"]
    assert result.motion_time_s is None and result.proxy_cost > 0
    failed = select_safe_next_view(scores, candidates, CURRENT, ik_check_fn=ik, terminal_collision_fn=terminal,
                                   trajectory_plan_fn=lambda *a: None)
    assert failed.selected is failed.plan is failed.motion_time_s is None
    assert len(failed.checks) == len(candidates) and all(r.reason for r in failed.checks)
    assert all(r.motion_time_s is None for r in failed.checks)


def test_success_budget_counts_successes_and_missing_times_use_proxy():
    scores, candidates = _views([(100, 0.4), (95, 0.1), (90, 0.01), (90, 0.7)])
    attempted = []

    def plan(candidate, current, goal):
        cid = candidate.candidate_id
        attempted.append(cid)
        if cid == 2:
            return None
        return ValidatedTrajectory(object(), 1.0 if cid == 0 else None)

    result = select_safe_next_view(scores, candidates, CURRENT, terminal_collision_fn=lambda *a: True,
                                   trajectory_plan_fn=plan)
    assert attempted == [2, 1, 0]  # One failure and then two successes.
    assert result.selected is candidates[1] and result.motion_time_s is None
    assert result.checks[-1].status == "terminal_safe_not_planned"


def test_repository_quintic_timing_for_all_75_archived_joint_paths():
    pool = load_candidate_pool(PROJECT_ROOT / "config/probabilistic_nbv.yaml")
    initial = np.deg2rad(DEFAULT_INITIAL_JOINT_DEG)
    v, a = np.deg2rad([30.0, 120.0])  # Repository MIT CLI defaults used for timing only.
    durations = []
    for c in pool.candidates:
        points = [initial, c.joints_rad]
        duration = estimate_joint_path_duration_s(points, v, a)
        assert duration == build_joint_trajectory(points, v, a).duration_s
        durations.append(duration)
    assert len(durations) == 75 and np.all(np.isfinite(durations)) and min(durations) > 0
    print(f"\nQuintic time parameterization: {len(durations)} archived joint edges, "
          f"range={min(durations):.3f}..{max(durations):.3f}s at 30deg/s, 120deg/s^2")


@pytest.mark.parametrize("executor, path_model", [("move_j", "nero_async"), ("mit", "linear")])
def test_repository_adapter_uses_fixed_joints_and_executor_specific_checks(executor, path_model, monkeypatch):
    from real_nero_grasp.probabilistic_nbv import self_collision

    points = np.array([[1.0, 1.0, 1.0]])
    goal = np.r_[np.deg2rad([55.0, 55.0]), np.zeros(5)]
    candidate = SimpleNamespace(candidate_id=1, joints_rad=goal, T_base_flange=np.eye(4), via_joints_deg=())
    scene = object()
    events = []
    args = SimpleNamespace(trajectory_executor=executor, active_side_max_joint_delta_deg=45.0,
                           active_side_max_joint_l2_deg=75.0, mit_max_joint_vel_deg_s=30.0,
                           mit_max_joint_accel_deg_s2=120.0)
    monkeypatch.setattr(active_motion, "_prepare_active_route_safety_scene", lambda *a, **k: (points, points, scene))
    monkeypatch.setattr(ik_solver, "_get_ik_solver", lambda _: object())
    monkeypatch.setattr(ik_solver, "_joint_limit_margin", lambda *a: 1.0)
    monkeypatch.setattr(motion_planning, "_required_joint_limit_margin_deg", lambda *a: 1.5)
    monkeypatch.setattr(collision, "_urdf_chain_geometry", lambda *a: (None, np.eye(4)))
    monkeypatch.setattr(motion_planning, "_motion_context", lambda *a: a)
    monkeypatch.setattr(collision, "_motion_configuration_metrics", lambda *a: dict(margin=0.02))
    monkeypatch.setattr(collision, "validate_motion_joint_path", lambda *a, **k: events.append(k["path_model"]))

    def plan(arm, goal_flange, current, *a, goal_joints, prepare_active_route_safety_scene_hook):
        assert arm is None and prepare_active_route_safety_scene_hook()[2] is scene
        assert np.rad2deg(np.linalg.norm(goal_joints - current)) > args.active_side_max_joint_l2_deg
        assert np.isposinf(a[-2]) and np.isposinf(a[-1])
        np.testing.assert_array_equal(goal_joints, goal)
        return GraspMotionPlan(current, (SimpleNamespace(joints=goal),), (), (), (), scene)

    def verify_self_collision(candidate, route, model):
        assert model == path_model
        return True

    monkeypatch.setattr(active_motion, "plan_active_direct_route", plan)
    default_calls = []

    def endpoint(q, active_args):
        assert active_args is args
        np.testing.assert_array_equal(q, goal)
        default_calls.append("endpoint")
        return self_collision.SelfCollisionResult(True, 0.01, ("link2", "link4"))

    def trajectory(waypoints, active_args, *, executor_mode):
        assert active_args is args and executor_mode == executor
        np.testing.assert_array_equal(waypoints, [CURRENT, goal])
        default_calls.append("trajectory")
        return self_collision.SelfCollisionResult(False, -0.01, ("link2", "link4"))

    monkeypatch.setattr(self_collision, "check_endpoint_self_collision", endpoint)
    monkeypatch.setattr(self_collision, "check_trajectory_self_collision", trajectory)
    default = make_repository_view_checks(args, current_joints_rad=CURRENT, scene_points_base=points,
                                          target_points_base=points)
    assert default.terminal_collision_fn(candidate, goal).passed
    with pytest.raises(ValueError, match="link2 / link4"):
        default.trajectory_plan_fn(candidate, CURRENT, goal)
    assert default_calls == ["endpoint", "trajectory"]
    events.clear()

    checked = make_repository_view_checks(args, current_joints_rad=CURRENT, scene_points_base=points,
                                          target_points_base=points, endpoint_self_collision_free_fn=lambda *a: True,
                                          trajectory_self_collision_free_fn=verify_self_collision)
    np.testing.assert_array_equal(checked.ik_check_fn(candidate, CURRENT), goal)
    assert checked.terminal_collision_fn(candidate, goal).passed
    result = checked.trajectory_plan_fn(candidate, CURRENT, goal)
    assert default_calls == ["endpoint", "trajectory"]
    if executor == "mit":
        assert not events and result.motion_time_s == estimate_joint_path_duration_s(
            [CURRENT, goal], np.deg2rad(30), np.deg2rad(120))
    else:
        assert events == ["nero_async"] and result.motion_time_s is None


def test_segmented_repository_route_rechecks_each_edge_from_measured_start(monkeypatch):
    start, via, goal = (np.deg2rad(np.full(7, angle)) for angle in (1, 10, 20))
    candidate = SimpleNamespace(candidate_id=2, via_joints_deg=(np.rad2deg(via),), T_base_flange=np.eye(4))
    args = SimpleNamespace(trajectory_executor="move_j")
    points = np.ones((1, 3))
    scene = object()
    checked_edges = []
    checked_prism = []

    def plan(arm, flange, initial, *args, goal_joints, **kwargs):
        checked_edges.append((initial.copy(), goal_joints.copy()))
        return GraspMotionPlan(initial, (SimpleNamespace(joints=goal_joints),), (), (), (), scene)

    monkeypatch.setattr(active_motion, "plan_active_direct_route", plan)
    monkeypatch.setattr(active_motion, "_prepare_active_route_safety_scene", lambda *a, **k: (points, points, scene))
    monkeypatch.setattr(collision, "_urdf_chain_geometry", lambda *a: (None, np.eye(4)))
    monkeypatch.setattr(collision, "validate_motion_joint_path", lambda *a, **k: None)
    prism = SimpleNamespace(require_clear=lambda nodes, **kw: checked_prism.append(np.array(nodes)))
    checks = make_repository_view_checks(
        args, current_joints_rad=start, scene_points_base=points, target_points_base=points,
        observation_prism=prism, trajectory_self_collision_free_fn=lambda *a: True,
    )
    result = checks.trajectory_plan_fn(candidate, start, goal).plan
    np.testing.assert_allclose(checked_edges, [(start, via), (via, goal)])
    np.testing.assert_allclose(checked_prism[0], [start, via, goal])
    np.testing.assert_allclose(result.start_joints, start)
    np.testing.assert_allclose([stage.joints for stage in result.before_close], [via, goal])


@pytest.mark.parametrize("count, view, gain, ready, blocked, ratio, adaptive, expected", [
    (1, True, 10, False, False, None, False, ObservationDecision.CONTINUE_OBSERVE),
    (1, True, 10, True, False, None, False, ObservationDecision.CONTINUE_OBSERVE),
    (1, True, 10, True, False, None, True, ObservationDecision.PROCEED_TO_GRASP),
    (3, True, 10, True, True, 0.8, False, ObservationDecision.PROCEED_TO_GRASP),
    (3, True, 10, False, False, 0.60, False, ObservationDecision.CALL_OBSTACLE_CLEAR),
    (3, True, 10, False, False, 0.59, False, ObservationDecision.SAFE_TERMINATE),
    (2, False, 10, True, False, None, False, ObservationDecision.PROCEED_TO_GRASP),
    (2, False, 10, False, True, None, False, ObservationDecision.CALL_OBSTACLE_CLEAR),
    (2, False, None, False, False, None, False, ObservationDecision.SAFE_TERMINATE),
    (2, True, 0, False, True, None, False, ObservationDecision.CALL_OBSTACLE_CLEAR),
    (2, True, 0, True, False, None, False, ObservationDecision.PROCEED_TO_GRASP),
    (2, True, float("nan"), False, False, None, False, ObservationDecision.SAFE_TERMINATE),
])
def test_stop_and_clear_full_decision_table(count, view, gain, ready, blocked, ratio, adaptive, expected):
    result = evaluate_stop_condition(count, object() if view else None, gain, safe_grasp_ready=ready,
                                     obstacle_blocking_confirmed=blocked, target_blocked_ray_ratio=ratio,
                                     remaining_gain_ratio=0.01, redundancy_ratio=0.97,
                                     config=StopPolicyConfig(adaptive_stop_enabled=adaptive))
    assert result.decision is expected
    assert ready or result.decision is not ObservationDecision.PROCEED_TO_GRASP
    assert (result.remaining_gain_ratio, result.redundancy_ratio) == (0.01, 0.97)
    assert (result.remaining_gain_ratio_reference, result.redundancy_ratio_reference) == (0.05, 0.90)


def test_stop_requires_explicit_grasp_readiness():
    with pytest.raises(ValueError, match="explicit booleans"):
        evaluate_stop_condition(3, None, 0.0, safe_grasp_ready="false")


def test_v121_yaml_proxy_uses_weighted_l1_with_wrist_discount():
    from real_nero_grasp.probabilistic_nbv.selector import _options
    _, session, optimizer = _options(SimpleNamespace())
    np.testing.assert_allclose(optimizer.joint_weights, [1.5, 1.5, 1.2, 1.2, 1., .8, .8])
    assert (session.fallback_obb_padding, session.evaluation_roi_padding) == (.025, .07)
    scores, candidates = _views([(1., .1)])
    candidates[0].joints_rad = np.array([.1, -.1, .1, -.1, .1, -.1, .1])
    result = select_safe_next_view(scores, candidates, CURRENT, config=optimizer,
                                   terminal_collision_fn=lambda *a: True,
                                   trajectory_plan_fn=lambda *a: ValidatedTrajectory(object(), 1.))
    assert result.proxy_cost == pytest.approx(.80)
