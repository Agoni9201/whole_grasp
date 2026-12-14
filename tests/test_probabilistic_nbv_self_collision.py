import json
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pytest

from real_nero_grasp import collision
from real_nero_grasp.cli import parse_args
from real_nero_grasp.paths import PROJECT_ROOT
from real_nero_grasp.probabilistic_nbv import load_candidate_pool
from real_nero_grasp.probabilistic_nbv import self_collision


ARCHIVE = PROJECT_ROOT / "artifacts/fixed_observation_ik_20261207"
FOLDED = np.array([0.15446, 1.69037, 0.02138, 2.11758, 2.56086, 0.57483, -1.22046])


@pytest.fixture(scope="module")
def configuration():
    with patch.object(sys, "argv", ["grasp", "--config", str(PROJECT_ROOT / "config/pipeline_orbbec.yaml")]):
        args = parse_args()
    pool = load_candidate_pool(PROJECT_ROOT / "config/probabilistic_nbv.yaml")
    return args, pool


def test_75_archived_endpoints_pass_self_collision(configuration):
    args, pool = configuration
    results = [self_collision.check_endpoint_self_collision(candidate.joints_rad, args)
               for candidate in pool.candidates]
    assert len(results) == 75
    gaps_mm = np.asarray([item.clearance_m for item in results]) * 1000
    nearest = int(np.argmin(gaps_mm))
    print(f"75 archived poses: min/median/max={gaps_mm.min():.3f}/"
          f"{np.median(gaps_mm):.3f}/{gaps_mm.max():.3f} mm; "
          f"closest ID={pool.candidates[nearest].candidate_id}, pair={results[nearest].pair}")
    assert all(result.passed for result in results)


@pytest.mark.parametrize("mode", ["mit", "move_j"])
def test_folded_arm_hits_base_before_reaching_goal(configuration, mode):
    args, _ = configuration
    start = np.zeros(7)
    assert self_collision.check_endpoint_self_collision(start, args).passed
    folded = self_collision.check_endpoint_self_collision(FOLDED, args)
    assert not folded.passed and folded.clearance_m < -0.020
    assert "base_link" in folded.pair[0] and "gripper_finger" in folded.pair[1]
    result = self_collision.check_trajectory_self_collision([start, FOLDED], args, executor_mode=mode)
    assert not result.passed and result.clearance_m < 0.005
    assert result.segment_index == 0 and 0 < result.segment_fraction < 1
    print(f"Folded pose {mode}: {folded.reason}; rejected at {result.reason}")


@pytest.mark.parametrize("mode", ["mit", "move_j"])
def test_path_samples_match_executor_and_include_ends(monkeypatch, mode):
    visited = []

    class Model:
        def __init__(self, args):
            pass

        def clearance(self, q):
            visited.append(q)
            return 0.02, ("link1", "link4")

    monkeypatch.setattr(self_collision, "_SelfCollisionModel", Model)
    start = np.zeros(7)
    end = np.array([0.1, 0.02, 0., -0.07, 0., 0., 0.])
    result = self_collision.check_trajectory_self_collision([start, end, start], None, executor_mode=mode)
    assert result.passed and result.sample_count == 9
    np.testing.assert_allclose(visited[0], start)
    np.testing.assert_allclose(visited[4], end)
    np.testing.assert_allclose(visited[-1], start)
    midpoint = collision.nero_async_joint_sample(start, end, 0.5) if mode == "move_j" else 0.5 * end
    np.testing.assert_allclose(visited[2], midpoint)
    assert np.max(np.abs(np.diff(visited, axis=0))) <= 0.03


def test_distances_cover_segment_crossings_and_oriented_camera_box():
    a = np.array([[-1, 0, 0], [0, -1, 0], [-1, 0, 3], [1, 0, 3]], dtype=float)
    b = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 3], [1, 0, 3]], dtype=float)
    np.testing.assert_allclose(self_collision._capsule_gaps(
        a, b, np.full(4, 0.1), np.array([0, 0, 2]), np.array([1, 2, 3])),
        [-0.2, 2.8, -0.2])
    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    box = collision._CollisionBox(np.zeros(3), rotation, np.array([0.2, 0.3, 0.4]), "camera")
    np.testing.assert_allclose(self_collision._box_capsule_gaps(
        box, a[[0, 2]], b[[0, 2]], np.array([0.1, 0.1])), [-0.1, 2.5])


@pytest.mark.parametrize("mode", ["mit", "move_j"])
def test_archive_trajectory_timing(configuration, mode):
    args, pool = configuration
    archive = json.loads((ARCHIVE / "fixed_view_motion_cache.json").read_text())
    start = np.deg2rad(archive["source_joint_angles_deg"])
    slots = np.linspace(0, len(pool.candidates) - 1, 8, dtype=int)
    samples, timing, gaps, passed = [], [], [], []
    for slot in slots:
        before = perf_counter()
        result = self_collision.check_trajectory_self_collision(
            [start, pool.candidates[slot].joints_rad], args, executor_mode=mode)
        timing.append(perf_counter() - before)
        samples.append(result.sample_count)
        gaps.append(result.clearance_m)
        passed.append(result.passed)
    print(f"{mode}: {sum(passed)}/{len(slots)} edges passed; mean={np.mean(timing)*1000:.2f} ms/edge; "
          f"samples={min(samples)}..{max(samples)}, minimum sampled gap={min(gaps)*1000:.3f} mm")
    assert all(passed)
