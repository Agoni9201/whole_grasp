from dataclasses import replace

import numpy as np
import pytest
from scipy.ndimage import binary_dilation
from scipy.spatial.transform import Rotation

from real_nero_grasp.paths import PROJECT_ROOT
from real_nero_grasp.probabilistic_nbv import (
    ActiveObservationSession,
    GenXPotentialAdapter,
    SessionConfig,
    load_candidate_pool,
)


INTRINSICS = dict(fx=85.0, fy=85.0, cx=47.5, cy=26.5, width=96, height=54)
ARRAYS = ("log_odds", "obs_count", "occ_count", "free_count", "semantic_label")


@pytest.fixture(scope="module")
def pool():
    return load_candidate_pool(PROJECT_ROOT / "config/probabilistic_nbv.yaml")


def _initial_pose(pool):
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[:3, 3] = pool.center_base_m + [0, 0, 0.52]
    return pose


def _box_depth(origin, rays, lower, upper):
    moving = rays != 0
    low = np.full_like(rays, -np.inf)
    high = np.full_like(rays, np.inf)
    np.divide(lower - origin, rays, out=low, where=moving)
    np.divide(upper - origin, rays, out=high, where=moving)
    enter = np.minimum(low, high).max(axis=-1)
    leave = np.maximum(low, high).min(axis=-1)
    parallel = np.all(moving | ((origin >= lower) & (origin <= upper)), axis=-1)
    return np.where((enter > 0) & (leave > enter) & parallel, enter, np.inf)


def _render(pool, pose, intr=INTRINSICS):
    """Render true synthetic optical depth of a tabletop, target and adjacent block."""
    rows, cols = np.indices((intr["height"], intr["width"]))
    rays_optical = np.stack(((cols - intr["cx"]) / intr["fx"], (rows - intr["cy"]) / intr["fy"],
                             np.ones_like(rows)), axis=-1)
    origin = pose[:3, 3]
    rays = rays_optical @ pose[:3, :3].T
    normal, d = pool.table_plane[:3], pool.table_plane[3]
    normal_speed = rays @ normal
    table = np.full(normal_speed.shape, np.inf)
    np.divide(-(origin @ normal + d), normal_speed, out=table, where=normal_speed < 0)
    center = pool.center_base_m
    target = _box_depth(origin, rays, center + [-0.053, -0.026, 0.004], center + [0.053, 0.026, 0.056])
    obstacle = _box_depth(origin, rays, center + [-0.076, 0.065, 0.004], center + [0.076, 0.085, 0.125])
    depth = np.minimum(np.minimum(table, target), obstacle)
    mask = np.isfinite(target) & (depth == target)
    non_target = np.isfinite(obstacle) & (depth == obstacle)
    points = origin + depth[mask, None] * rays[mask]
    assert len(points) >= 5
    return depth, points, mask, non_target


def _record(session, pose, *, candidate_id=None, previous=None, intr=INTRINSICS, pad=0):
    depth, points, mask, non_target = _render(session.candidate_pool, pose, intr)
    fused = points if previous is None else np.concatenate((previous, points))
    amodal = binary_dilation(mask, iterations=pad) if pad else mask
    record = session.record_observation(depth, intr, pose, fused, target_mask=mask, non_target_mask=non_target,
                                        amodal_mask=amodal, candidate_id=candidate_id)
    assert record.valid, record.reason
    return record, fused


def _map_state(voxel_map):
    return voxel_map.version, tuple(getattr(voxel_map, name).copy() for name in ARRAYS)


def _assert_map_state(voxel_map, state):
    version, arrays = state
    assert voxel_map.version == version
    for name, expected in zip(ARRAYS, arrays):
        np.testing.assert_array_equal(getattr(voxel_map, name), expected)


def _adapter(pool, get_camera):
    calls = []
    grasp = np.eye(4)
    grasp[:3, 3] = pool.center_base_m + [0.015, -0.015, 0.095]

    def infer(version):
        calls.append(version)
        return [{"raw_score": 0.82, "genx_tcp_pose_camera": np.linalg.solve(get_camera(), grasp)}]

    return GenXPotentialAdapter(infer, open_gripper_vertices=[[0, 0, 0]]), calls


def test_three_view_closed_loop_full_75_candidates_and_carving(pool):
    camera = _initial_pose(pool)
    adapter, calls = _adapter(pool, lambda: camera)
    session = ActiveObservationSession(pool, genx_adapter=adapter)
    voxel = session.voxel_map
    fixed_geometry = (session.center_base_m, voxel.bounds_min, voxel.bounds_max, voxel.table_plane)
    by_id = {candidate.candidate_id: candidate for candidate in pool.candidates}
    selected, records = [], []
    fused = None
    for round_index in range(3):
        record, fused = _record(session, camera, candidate_id=selected[-1] if selected else None,
                                previous=fused, pad=5 if round_index == 0 else 0)
        records.append(record)
        if round_index == 0:
            initial_hypothesis = session.target_region.target_region_mask & ~session.target_region.target_surface_mask
        before = _map_state(voxel)
        report = session.score_remaining_candidates()
        _assert_map_state(voxel, before)
        assert report.resolution_wh == (160, 90) and report.grasp_status == "ready"
        ids = {score.candidate_id for score in report.ranked_scores}
        assert len(ids) == 75 - round_index and ids.isdisjoint(selected)
        assert session.executed_candidate_ids == set(selected)
        assert calls == list(range(1, round_index + 2))
        audit = session.score_history[-1]
        assert audit.genx_calls == 1 and audit.remaining_gain_ratio is not None
        best = report.ranked_scores[0]
        print(f"\nRound {round_index + 1}: version={record.map_version}, executed={record.candidate_id}, "
              f"occupied={record.occupied_voxels}, free={record.free_voxels}, unknown={record.unobserved_voxels}, "
              f"target={record.target_region_voxels}, ROI={record.eval_roi_voxels}, scored={audit.candidate_count}, "
              f"best={best.candidate_id} ({best.tilt_deg:.3f}deg/{best.azimuth_deg:.3f}deg), "
              f"G={audit.best_total_gain:.6f}, remaining_ratio={audit.remaining_gain_ratio:.4f}, GenX={audit.genx_calls}")
        if round_index < 2:
            assert session.can_observe_more
            selected.append(best.candidate_id)
            camera = by_id[best.candidate_id].T_base_cam
        assert session.voxel_map is voxel
        assert (session.center_base_m, voxel.bounds_min, voxel.bounds_max, voxel.table_plane) == fixed_geometry

    assert [record.map_version for record in records] == [1, 2, 3]
    assert records[0].free_voxels < records[1].free_voxels < records[2].free_voxels
    carved = initial_hypothesis & voxel.free_mask() & ~session.target_region.target_region_mask
    assert carved.any()
    print(f"Carved initial hypothesis voxels={np.count_nonzero(carved)}, budget exhausted={not session.can_observe_more}")
    assert session.valid_observation_count == 3 and not session.can_observe_more
    before = _map_state(voxel)
    extra = session.record_observation(_render(pool, camera)[0], INTRINSICS, camera, fused,
                                       candidate_id=best.candidate_id)
    assert not extra.valid and extra.reason == "observation_budget_exhausted"
    _assert_map_state(voxel, before)


def test_rejects_missing_depth_and_target_and_rolls_back_incomplete_update(pool):
    session = ActiveObservationSession(pool)
    pose = _initial_pose(pool)
    _record(session, pose)
    depth, points, _, _ = _render(pool, pose)
    before = _map_state(session.voxel_map)
    existing = session.target_region
    candidate_id = pool.candidates[0].candidate_id
    cases = ((np.zeros_like(depth), points, "no_valid_depth_pixels"),
             (depth, np.empty((0, 3)), "invalid_fused_target_points"),
             (depth, np.vstack((points, [0, 0, np.nan])), "invalid_fused_target_points"),
             (depth, points + [2.0, 0, 0], "invalid_observation:"))
    for d, p, reason in cases:
        record = session.record_observation(d, INTRINSICS, pose, p, candidate_id=candidate_id)
        assert not record.valid and record.reason.startswith(reason)
        assert record.map_version == 1 and session.valid_observation_count == 1
        assert session.executed_candidate_ids == set() and session.target_region is existing
        _assert_map_state(session.voxel_map, before)
    assert [r.observation_index for r in session.observations] == list(range(1, 6))


def test_scene_registration_updates_depth_and_frustum_in_one_frame(pool):
    small = replace(pool, candidates=pool.candidates[:1])
    original = _initial_pose(pool)
    depth, points, mask, non_target = _render(pool, original)
    correction = np.eye(4)
    correction[:3, :3] = Rotation.from_euler("z", 8.0, degrees=True).as_matrix()
    correction[:3, 3] = [0.015, -0.03, 0.01]
    fused = points @ correction[:3, :3].T + correction[:3, 3]
    corrected_pose = correction @ original
    a, b = (ActiveObservationSession(small, SessionConfig(grasp_lambda=0.0)) for _ in range(2))
    kwargs = dict(target_mask=mask, non_target_mask=non_target, amodal_mask=mask)
    assert a.record_observation(depth, INTRINSICS, original, fused, T_scene=correction, **kwargs).valid
    assert b.record_observation(depth, INTRINSICS, corrected_pose, fused, **kwargs).valid
    np.testing.assert_allclose(a._observed_poses[-1], corrected_pose)
    _assert_map_state(a.voxel_map, _map_state(b.voxel_map))
    np.testing.assert_array_equal(a.target_region.target_region_mask, b.target_region.target_region_mask)
    assert a.score_remaining_candidates().ranked_scores == b.score_remaining_candidates().ranked_scores


def test_reset_clears_observations_and_genx_cache_but_keeps_geometry(pool, monkeypatch):
    small = replace(pool, candidates=pool.candidates[:2])
    pose = _initial_pose(pool)
    adapter, calls = _adapter(pool, lambda: pose)
    session = ActiveObservationSession(small, genx_adapter=adapter)
    invalidations = []
    invalidate = adapter.invalidate

    def track():
        invalidations.append(True)
        invalidate()

    monkeypatch.setattr(adapter, "invalidate", track)
    _record(session, pose)
    report = session.score_remaining_candidates()
    assert session.score_remaining_candidates().ranked_scores == report.ranked_scores
    assert calls == [1] and session.score_history[-1].genx_calls == 0
    _record(session, pose, candidate_id=small.candidates[0].candidate_id)
    fixed = session.voxel_map.bounds_min, session.voxel_map.table_plane, session.center_base_m
    session.reset_after_scene_change("obstacle_cleared")
    assert session._observed_poses == []
    voxel = session.voxel_map
    assert voxel.version == 3 and all(not getattr(voxel, key).any() for key in ARRAYS)
    assert (voxel.bounds_min, voxel.table_plane, session.center_base_m) == fixed
    assert session.reset_reasons == ("obstacle_cleared",) and invalidations == [True]
    assert session.target_region is None and session.valid_observation_count == 0
    assert session.can_observe_more and not session.executed_candidate_ids
    assert session.observations == session.score_history == ()
    with pytest.raises(RuntimeError, match="no valid observation"):
        session.score_remaining_candidates()
    assert _record(session, pose)[0].map_version == 4
    session.score_remaining_candidates()
    assert calls == [1, 4] and session.score_history[-1].remaining_gain_ratio == 1.0


@pytest.mark.parametrize("enabled, weight", [(True, 0.0), (False, 1.0)])
def test_geometry_only_closed_loop_skips_genx_and_gates_ratio_on_calibration(pool, enabled, weight):
    small = replace(pool, candidates=pool.candidates[:3])
    adapter = GenXPotentialAdapter(lambda _: pytest.fail("geometry-only run queried GenX"))
    session = ActiveObservationSession(small, SessionConfig(grasp_enabled=enabled, grasp_lambda=weight), genx_adapter=adapter)
    pose = _initial_pose(pool)
    _record(session, pose)
    report = session.score_remaining_candidates()
    first = report.ranked_scores[0].candidate_id
    assert session.score_history[-1].remaining_gain_ratio == 1.0
    changed = dict(INTRINSICS, fx=INTRINSICS["fx"] + 2.0)
    _record(session, pose, candidate_id=first, intr=changed)
    report = session.score_remaining_candidates()
    assert session.score_history[-1].remaining_gain_ratio is None
    second = report.ranked_scores[0].candidate_id
    assert first != second
    _record(session, pose, candidate_id=second, intr=changed)
    last = session.score_remaining_candidates()
    assert len(last.ranked_scores) == 1 and not session.can_observe_more
    assert all(s.grasp_gain == 0 and s.total_gain == pytest.approx(
        s.target_visibility**2 * s.view_novelty * s.normalized_geometry_gain) for s in last.ranked_scores)
    assert adapter.call_count == 0 and all(record.genx_calls == 0 for record in session.score_history)
    with pytest.raises(ValueError, match="full 160×90"):
        SessionConfig(resolution_wh=(80, 45))
