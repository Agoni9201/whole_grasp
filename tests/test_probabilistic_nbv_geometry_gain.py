import json
from dataclasses import replace
from types import SimpleNamespace
from weakref import ref

import cv2
import numpy as np
import pytest

from real_nero_grasp.paths import PROJECT_ROOT
from real_nero_grasp.probabilistic_nbv import (
    VisibilityConfig,
    evaluate_distance_models_shared_visibility,
    evaluate_geometry_gain,
    load_candidate_pool,
)
from real_nero_grasp.probabilistic_nbv.geometry_gain import _local_voxel_values
from real_nero_grasp.probabilistic_nbv.sensor_model import L_HIT, L_MISS, update_from_depth_image
from real_nero_grasp.probabilistic_nbv.target_region import TargetRegionResult, build_target_region
from real_nero_grasp.probabilistic_nbv.visibility import _VisibilityContext
from real_nero_grasp.probabilistic_nbv.voxel_map import SemanticLabel, VoxelMap


CONFIG = PROJECT_ROOT / "config/probabilistic_nbv.yaml"
SYNTHETIC_INTRINSICS = {"fx": 700, "fy": 700, "cx": 639.5, "cy": 359.5, "width": 1280, "height": 720}


@pytest.fixture(scope="module")
def candidate_pool():
    return load_candidate_pool(CONFIG)


def _candidate(pool, tilt, azimuth):
    return next(candidate for candidate in pool.candidates
                if (candidate.tilt_deg, candidate.azimuth_deg) == (tilt, azimuth))


def _mark_hit(voxel_map, cells, label):
    voxel_map.log_odds[cells] = L_HIT
    voxel_map.occ_count[cells] = voxel_map.obs_count[cells] = 1
    voxel_map.semantic_label[cells] = label


def _synthetic_tabletop(pool, with_wall):
    voxel_map = VoxelMap.from_candidate_pool(pool)
    cx, cy, cz = pool.center_base_m
    xs, ys, zs = [lo + (np.arange(count) + 0.5) * voxel_map.resolution
                  for lo, count in zip(voxel_map.bounds_min, voxel_map.shape)]
    # A flat observed top on a cuboid centered over the fixed sphere center.
    top_index = voxel_map.world_to_grid([cx, cy, cz + 0.045])[2]
    top = np.zeros(voxel_map.shape, dtype=bool)
    top[:, :, top_index] = (np.abs(xs[:, None] - cx) <= 0.070) & (np.abs(ys[None, :] - cy) <= 0.025)
    _mark_hit(voxel_map, top, SemanticLabel.TARGET)
    points = voxel_map.grid_to_world(np.argwhere(top))
    if with_wall:
        # Positive Y wall, close to the object's long side. The opposite side is open.
        wall = ((np.abs(xs[:, None, None] - cx) <= 0.175)
                & (ys[None, :, None] >= cy + 0.040) & (ys[None, :, None] <= cy + 0.050)
                & (zs[None, None, :] <= cz + 0.19) & ~voxel_map.table_below_mask())
        _mark_hit(voxel_map, wall, SemanticLabel.NON_TARGET)
    pose = pool.candidates[0].T_base_cam
    roi = build_target_region(voxel_map, points, pose, SYNTHETIC_INTRINSICS)
    return voxel_map, roi, points


@pytest.mark.parametrize("visibility_model", ["R1", "R1_soft", "R2"])
def test_all_nine_combinations_and_shared_visibility_scores(candidate_pool, visibility_model, monkeypatch):
    voxel_map, roi, points = _synthetic_tabletop(candidate_pool, with_wall=False)
    candidates = [_candidate(candidate_pool, 30, 90), _candidate(candidate_pool, 30, 270)]
    options = dict(visibility_model=visibility_model, target_points_base=points, resolution_wh=(16, 9),
                   visibility_config=VisibilityConfig(transmission_cutoff=0.0))
    original = _VisibilityContext.compute
    calls = []

    def track(context, *args, **kwargs):
        if calls:
            assert calls[-1]() is None  # Only one candidate's visibility may be live at a time.
        result = original(context, *args, **kwargs)
        calls.append(ref(result.visibility_local))
        return result

    monkeypatch.setattr(_VisibilityContext, "compute", track)
    combined = evaluate_distance_models_shared_visibility(iter(candidates), voxel_map, roi,
                                                          SYNTHETIC_INTRINSICS, **options)
    assert tuple(combined) == ("M1", "M2", "M3")
    assert len(calls) == len(candidates)
    assert calls[-1]() is None
    for model, report in combined.items():
        solo = evaluate_geometry_gain(candidates, voxel_map, roi, SYNTHETIC_INTRINSICS,
                                      distance_model=model, **options)
        assert report.distance_model == model and report.visibility_model == visibility_model
        assert report.resolution_wh == (16, 9) and report.zero_gain_for_known_free
        assert len(report.ranked_scores) == len(candidates)
        assert report.ranked_scores == solo.ranked_scores
        assert all(np.isfinite(score.gain) and score.gain > 0 for score in solo.ranked_scores)


def _print_score(prefix, score):
    print(f"{prefix} id={score.candidate_id:2d} tilt={score.tilt_deg:7.3f}deg azimuth={score.azimuth_deg:7.3f}deg "
          f"radius={score.radius_m:.5f}m gain={score.gain:.6f} visible_roi_voxels={score.visible_roi_voxels}")


def test_75_candidate_wall_scene_prefers_the_open_side(candidate_pool):
    voxel_map, roi, _ = _synthetic_tabletop(candidate_pool, with_wall=True)
    report = evaluate_geometry_gain(candidate_pool.candidates, voxel_map, roi, SYNTHETIC_INTRINSICS,
                                    resolution_wh=(80, 45))
    ranked = report.ranked_scores
    assert len(ranked) == 75 and report.distance_model == "M3" and report.visibility_model == "R1_soft"
    by_id = {score.candidate_id: score for score in ranked}
    blocked_pose = _candidate(candidate_pool, 35, 90)
    opposite_pose = _candidate(candidate_pool, 35, 270)
    blocked, opposite = (by_id[pose.candidate_id] for pose in (blocked_pose, opposite_pose))
    clear_map, _, _ = _synthetic_tabletop(candidate_pool, with_wall=False)
    # Hold the candidate poses and ROI fixed to isolate the wall's effect.
    control = evaluate_geometry_gain([blocked_pose, opposite_pose], clear_map, roi, SYNTHETIC_INTRINSICS,
                                     resolution_wh=(80, 45))
    control_by_id = {score.candidate_id: score for score in control.ranked_scores}
    print(f"\nSynthetic wall (+Y), 75 candidates at 80x45, elapsed={report.elapsed_s:.3f}s")
    _print_score("Best", ranked[0])
    _print_score("Blocked 35deg/90deg", blocked)
    _print_score("Open 35deg/270deg  ", opposite)
    _print_score("No wall 35deg/90deg", control_by_id[blocked.candidate_id])
    _print_score("No wall 35deg/270deg", control_by_id[opposite.candidate_id])
    assert 180 < ranked[0].azimuth_deg < 360
    assert opposite.gain > 0 and blocked.gain < 0.65 * opposite.gain
    # These runs have different candidate pools and hence different peak denominators.
    # Compare unnormalized gains under the same outer visibility modulation.
    def absolute_gain(score):
        return score.raw_geometry_gain * score.target_visibility**2 * score.view_novelty

    assert absolute_gain(blocked) < 0.70 * absolute_gain(control_by_id[blocked.candidate_id])
    assert absolute_gain(opposite) > 0.85 * absolute_gain(control_by_id[opposite.candidate_id])


def _manual_roi(voxel_map, bbox):
    mask = np.zeros(voxel_map.shape, dtype=bool)
    mask[tuple(slice(lo, hi) for lo, hi in bbox)] = True
    empty = np.zeros_like(mask)
    return TargetRegionResult(empty, empty, mask, bbox, "obb_fallback", "synthetic_test", None)


def _downward_candidate(candidate_id, x):
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[:3, 3] = [x, 0.0, 0.27]
    return SimpleNamespace(candidate_id=candidate_id, tilt_deg=0.0, azimuth_deg=0.0,
                           radius_m=0.27, T_base_cam=pose)


def test_known_free_zeroing_stops_repeat_air_from_winning():
    voxel_map = VoxelMap([0, 0, 0], [0, 0, 1, 0])
    voxel_map.log_odds[:80] = L_MISS
    voxel_map.free_count[:80] = voxel_map.obs_count[:80] = 1
    roi = _manual_roi(voxel_map, ((46, 114), (65, 95), (2, 50)))
    air, unknown = _downward_candidate(0, -0.11), _downward_candidate(1, 0.11)
    intrinsics = {"fx": 150, "fy": 150, "cx": 31.5, "cy": 17.5, "width": 64, "height": 36}
    options = dict(distance_model="M1", resolution_wh=(32, 18), normalize_gain_terms=False)
    raw = evaluate_geometry_gain([air, unknown], voxel_map, roi, intrinsics,
                                 zero_gain_for_known_free=False, **options)
    filtered = evaluate_geometry_gain([air, unknown], voxel_map, roi, intrinsics, **options)
    assert raw.ranked_scores[0].candidate_id == air.candidate_id
    assert filtered.ranked_scores[0].candidate_id == unknown.candidate_id
    assert filtered.ranked_scores[0].gain == raw.ranked_scores[1].gain > 0
    assert filtered.ranked_scores[1].gain == 0 < raw.ranked_scores[0].gain
    assert filtered.ranked_scores[1].visible_roi_voxels > 0
    print(f"\nKnown-free ablation: air={raw.ranked_scores[0].gain:.6f} -> 0.000000, "
          f"unknown={filtered.ranked_scores[0].gain:.6f}, ranking changed")


def test_gain_excludes_nontarget_and_below_table_even_in_broad_roi():
    voxel_map = VoxelMap([0, 0, 0], [0.1, 0, 1, -0.01])
    roi = _manual_roi(voxel_map, ((80, 82), (80, 81), (0, 10)))
    obstacle, real_target = (80, 80, 7), (81, 80, 7)
    _mark_hit(voxel_map, obstacle, SemanticLabel.NON_TARGET)
    _mark_hit(voxel_map, real_target, SemanticLabel.TARGET)
    values = _local_voxel_values(voxel_map, roi, ["M1"], None, 0.0284, True)["M1"]
    assert voxel_map.table_below_mask()[80, 80, 0] and values[0, 0, 0] == 0
    assert voxel_map.occupied_mask()[obstacle] and values[0, 0, 7] == 0
    assert voxel_map.occupied_mask()[real_target] and values[1, 0, 7] > 0


def test_equal_geometry_gains_rank_by_candidate_id(candidate_pool):
    voxel_map, roi, _ = _synthetic_tabletop(candidate_pool, with_wall=False)
    pose = candidate_pool.candidates[0]
    report = evaluate_geometry_gain([replace(pose, candidate_id=200), replace(pose, candidate_id=100)],
                                    voxel_map, roi, SYNTHETIC_INTRINSICS, resolution_wh=(16, 9))
    first, second = report.ranked_scores
    assert first.gain == second.gain > 0
    assert [first.candidate_id, second.candidate_id] == [100, 200]


def test_real_orbbec_75_candidate_m3_r1_soft_ranking(candidate_pool):
    capture = PROJECT_ROOT / "logs/2026-12-03_18-37-11_178828_p1787822/2026-12-03_18-37-23_971717"
    depth_path, mask_path, meta_path = [capture / name for name in (
        "depth_m.npy", "selected_target_mask.png", "capture_meta.json",
    )]
    if not all(path.is_file() for path in (depth_path, mask_path, meta_path)):
        pytest.skip("local Orbbec capture archive is unavailable")
    depth = np.load(depth_path, allow_pickle=False)
    visible = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0
    meta = json.loads(meta_path.read_text())
    intrinsics = {**meta["intrinsics"], "width": meta["width"], "height": meta["height"]}
    assert depth.shape == visible.shape == (720, 1280)
    capture_pose = _candidate(candidate_pool, 20, 0).T_base_cam
    voxel_map = VoxelMap.from_candidate_pool(candidate_pool)
    update_from_depth_image(voxel_map, depth, intrinsics, capture_pose, target_mask=visible, non_target_mask=~visible)

    rows, cols = np.nonzero(visible & np.isfinite(depth) & (depth >= 0.10) & (depth <= 1.50))
    z = depth[rows, cols]
    camera_points = np.column_stack(((cols - intrinsics["cx"]) * z / intrinsics["fx"],
                                     (rows - intrinsics["cy"]) * z / intrinsics["fy"], z))
    points = camera_points @ capture_pose[:3, :3].T + capture_pose[:3, 3]
    roi = build_target_region(voxel_map, points, capture_pose, intrinsics, amodal_mask=visible)
    report = evaluate_geometry_gain(candidate_pool.candidates, voxel_map, roi, intrinsics,
                                    distance_model="M3", visibility_model="R1_soft", resolution_wh=(160, 90))
    ranked = report.ranked_scores
    assert len(ranked) == 75 and roi.source == "amodal_frustum"
    assert all(np.isfinite(score.gain) and score.gain >= 0 for score in ranked)
    assert ranked[0].gain > ranked[-1].gain
    print(f"\nOrbbec M3-R1_soft CPU 75 candidates x 160x90, elapsed={report.elapsed_s:.3f}s")
    for i, score in enumerate(ranked[:5], start=1):
        _print_score(f"Top {i}", score)
    for i, score in enumerate(reversed(ranked[-5:]), start=1):
        _print_score(f"Bottom {i}", score)
