"""Offline joint sampling, path rejection and collision evidence regressions."""

from types import SimpleNamespace

import numpy as np
import pytest

from real_nero_grasp import collision
from real_nero_grasp.clear_collision import GraspCollisionEvidence
from real_nero_grasp.types import UnsafeMotionTarget


START = np.zeros(7)
GOAL = np.deg2rad([100, -37, 19, 0, 0, 0, 0])


def test_bisection_order_is_lazy_and_complete():
    order = collision._fail_fast_sample_order
    assert list(order(9)) == [8, 0, 4, 2, 6, 1, 3, 5, 7]
    assert list(order(8)) == [7, 0, 3, 1, 5, 2, 4, 6]
    for count in range(258):
        assert sorted(order(count)) == list(range(count))


def _measure(margins, *, phase="free_open", model="linear", release=None,
             feedback=None, require_scene=True):
    args = SimpleNamespace(_planning_stats={}, motion_path_sample_joint_deg=1.,
                           motion_path_require_scene=require_scene,
                           _preoffset_collision_feedback=feedback)
    ctx = SimpleNamespace(phase=phase, initial_support_release=release)
    visits = {}

    def evaluate(q, context, options, **kwargs):
        index = round(np.rad2deg(q[0]))
        assert index not in visits
        visits[index] = (q.tobytes(), kwargs)
        margin = margins.get(index, .1)
        return dict(margin=margin, nearest_clearance=margin + .001,
                    required_clearance=.001, source="environment",
                    primitive=f"part_{index}", nearest_point_base=q[:3].tolist(),
                    support_rise=index * .001)

    result = collision._motion_joint_path_metrics(
        START, GOAL, ctx, args, path_model=model, allow_runtime_start=True,
        motion_configuration_metrics_hook=evaluate,
    )
    assert result["samples"] == 101
    assert args._planning_stats["collision_configuration_evaluations"] == len(visits)
    return result, visits


@pytest.mark.parametrize("model", ["linear", "nero_async"])
@pytest.mark.parametrize("phase", ["free_open", "target_approach", "carrying"])
def test_safe_path_matches_sequential_grid_and_first_minimum(model, phase):
    # Endpoint and midpoint are visited before index 29, but all tie for minimum.
    margins = {29: 0., 50: 0., 100: 0.}
    ref, sequential = _measure(margins, phase=phase, model=model, feedback=object())
    result, visits = _measure(margins, phase=phase, model=model)
    assert list(sequential) == list(range(101))
    assert list(visits)[:3] == [100, 0, 50]
    assert visits == sequential
    for i, alpha in enumerate(np.linspace(0., 1., 101)):
        expected = (collision.nero_async_joint_sample(START, GOAL, alpha)
                    if model == "nero_async" else START + alpha * (GOAL - START))
        q_bytes, options = visits[i]
        assert q_bytes == expected.tobytes()
        assert options.get("runtime_open_finger_start", False) == (
            phase == "target_approach" and i == 0)
    assert result == ref
    assert result["sample_index"] == 29
    for key in ("margin", "nearest_clearance"):
        assert np.float64(result[key]).tobytes() == np.float64(ref[key]).tobytes()


@pytest.mark.parametrize("model", ["linear", "nero_async"])
@pytest.mark.parametrize("hit,expected", [(100, [100]), (0, [100, 0]), (50, [100, 0, 50])])
def test_first_collision_preserves_real_sample_and_point(model, hit, expected):
    result, visits = _measure({hit: -.003, 31: -.02}, model=model)
    assert list(visits) == expected
    assert result["sample_index"] == hit
    assert result["margin"] == -.003
    assert result["primitive"] == f"part_{hit}"
    assert result["nearest_point_base"] == np.frombuffer(visits[hit][0])[:3].tolist()


def test_feedback_and_support_keep_full_sequential_scan():
    release = SimpleNamespace(downward_tolerance=.001, strict_after_rise=.018)
    for options in (dict(release=release, phase="support_release"), dict(feedback=False)):
        result, visits = _measure({100: -.001, 30: -.005, 1: -.002}, **options)
        assert list(visits) == list(range(101))
        assert result["sample_index"] == 30
        if "release" in options:
            assert not visits[18][1]["support_strict_latched"]
            assert visits[19][1]["support_strict_latched"]
            assert result["final_support_rise"] == .1


@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_unavailable_required_scene_stops_even_after_finite_samples(bad):
    result, visits = _measure({50: bad})
    assert list(visits) == [100, 0, 50]
    assert result["sample_index"] == 50
    assert not np.isfinite(result["margin"])
    result, visits = _measure({100: bad, 29: .02}, require_scene=False)
    assert len(visits) == 101
    assert result["sample_index"] == 29


def test_validator_records_midpoint_in_grasp_collision_evidence(monkeypatch):
    evidence = GraspCollisionEvidence()
    args = SimpleNamespace(motion_path_max_joint_delta_deg=120., _planning_stats={},
                           _grasp_collision_evidence=evidence)
    context = SimpleNamespace(initial_support_release=None, min_tcp_z=None,
                              phase="target_approach")

    def evaluate(q, *args, **kwargs):
        mid = round(np.rad2deg(q[0])) == 50
        return dict(margin=-.002 if mid else .1, nearest_clearance=-.001 if mid else .101,
                    required_clearance=.001, source="environment", primitive="finger",
                    nearest_point_base=q[:3])

    monkeypatch.setattr(collision, "_motion_configuration_metrics", evaluate)
    with pytest.raises(UnsafeMotionTarget, match="sample 50"):
        collision.validate_motion_joint_path(
            START, GOAL, context, args, "target_candidate7_fast_grasp",
            table_guard_enabled_hook=lambda args: False,
        )
    assert args._planning_stats["collision_configuration_evaluations"] == 3
    contact, = evidence.contacts
    assert contact["sample"] == 50 and contact["primitive"] == "finger"
    assert contact["candidate_key"] == "target_candidate7"
    assert contact["point_base"] == (GOAL[:3] * .5).tolist()
