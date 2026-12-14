import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from real_nero_grasp.graspgenx_integration import canonical_to_tcp, open_gripper_vertices_tcp
from real_nero_grasp.paths import PROJECT_ROOT
from real_nero_grasp.probabilistic_nbv import GenXPotentialAdapter, load_candidate_pool
from real_nero_grasp.probabilistic_nbv.sensor_model import L_HIT, update_from_depth_image, update_from_registered_points
from real_nero_grasp.probabilistic_nbv.voxel_map import SemanticLabel, VoxelMap
from tools.real_nero_point_test import DEFAULT_TCP_OFFSET


TEST_VERTICES = [[0, 0, 0], [0, 0, 0.005]]
CAPTURE = PROJECT_ROOT / "logs/2026-12-03_18-37-11_178828_p1787822/2026-12-03_18-37-23_971717"


def _row(index, score, point=(0.10, -0.10, 0.10)):
    pose = np.eye(4)
    pose[:3, 3] = point
    return {"generator_index": index, "raw_score": score, "genx_tcp_pose_camera": pose}


def _map(plane=(0, 0, 1, 0)):
    return VoxelMap([0, 0, 0], plane)


def test_75_queries_infer_once_then_map_update_and_invalidation_recompute():
    voxel_map = _map()
    calls = []

    def infer(version):
        calls.append(version)
        return [_row(1, 0.70)]

    adapter = GenXPotentialAdapter(infer, open_gripper_vertices=TEST_VERTICES)
    first = adapter.get_or_compute(voxel_map, np.eye(4), scene_key="target")
    for _ in range(74):
        assert adapter.get_or_compute(voxel_map, np.eye(4), scene_key="target") is first
    assert calls == [0] and first.observation_version == 0 and first.call_count == adapter.call_count == 1
    assert first.ready

    update_from_registered_points(voxel_map, [[0.0, 0.0, 0.10]], [0.0, 0.0, 0.40])
    second = adapter.get_or_compute(voxel_map, np.eye(4), scene_key="target")
    assert second.ready and second.observation_version == 1 and second.call_count == adapter.call_count == 2
    assert calls == [0, 1]
    adapter.invalidate()
    third = adapter.get_or_compute(voxel_map, np.eye(4), scene_key="target")
    assert third is not second and third.call_count == 3 and calls == [0, 1, 1]


def test_concurrent_callers_share_snapshot_and_scene_key_separates_results():
    voxel_map = _map()
    adapter = GenXPotentialAdapter(lambda version: [_row(1, 0.6)], open_gripper_vertices=TEST_VERTICES)
    with ThreadPoolExecutor(max_workers=8) as pool:
        snapshots = list(pool.map(lambda _: adapter.get_or_compute(voxel_map, np.eye(4), scene_key="same"), range(16)))
    assert adapter.call_count == 1 and all(snapshot is snapshots[0] for snapshot in snapshots)
    other = adapter.get_or_compute(voxel_map, np.eye(4), scene_key="other")
    assert other is not snapshots[0] and adapter.call_count == 2
    assert adapter.get_or_compute(voxel_map, np.eye(4), scene_key="same") is snapshots[0]


def test_filter_25_high_scores_before_topk_and_admit_35_unknown_paths():
    voxel_map = _map((0.1, 0, 1, 0))
    # Its open vertices clear the tilted plane at grasp, but fail at pregrasp.
    near_table = [0.10, 0.0, -0.017]
    assert voxel_map.table_plane.signed_height(near_table) > -0.010
    assert voxel_map.table_plane.signed_height(np.asarray(near_table) - [0.05, 0, 0]) < -0.010

    obstacle_center = voxel_map.grid_to_world([95, 101, 21])
    swept = obstacle_center + [0.025, 0, 0]
    obstacle = tuple(voxel_map.world_to_grid(obstacle_center))
    assert obstacle not in [tuple(voxel_map.world_to_grid(x)) for x in (swept, swept - [0.05, 0, 0])]
    voxel_map.log_odds[obstacle] = L_HIT
    voxel_map.occ_count[obstacle] = voxel_map.obs_count[obstacle] = 1
    voxel_map.semantic_label[obstacle] = SemanticLabel.NON_TARGET

    rows = [_row(i, 0.95, near_table if i < 12 else swept) for i in range(25)]
    rows.extend(_row(i, float(value)) for i, value in enumerate(np.linspace(0.35, 0.75, 35), start=25))
    # The admitted trajectories are in unobserved space. Occupied TARGET is not a blocker.
    unknown = tuple(voxel_map.world_to_grid([0.10, -0.10, 0.10]))
    assert voxel_map.unobserved_mask()[unknown]
    known_target = tuple(voxel_map.world_to_grid([0.075, -0.10, 0.10]))
    voxel_map.log_odds[known_target] = L_HIT
    voxel_map.occ_count[known_target] = voxel_map.obs_count[known_target] = 1
    voxel_map.semantic_label[known_target] = SemanticLabel.TARGET
    arrays = (voxel_map.log_odds, voxel_map.obs_count, voxel_map.semantic_label)
    before = [array.copy() for array in arrays]
    adapter = GenXPotentialAdapter(lambda version: rows, open_gripper_vertices=TEST_VERTICES)
    snapshot = adapter.get_or_compute(voxel_map, np.eye(4), scene_key="synthetic_wall")
    assert snapshot.ready and snapshot.reason == "ok" and snapshot.raw_count == 60
    assert snapshot.filtered_count == len(snapshot.selected) == 35
    assert [candidate.candidate_index for candidate in snapshot.selected] == list(range(59, 24, -1))
    assert all(candidate.passed_known_obstacle_filter for candidate in snapshot.selected)
    assert [candidate.score for candidate in snapshot.selected] == sorted(
        (row["raw_score"] for row in rows[25:]), reverse=True
    )
    for original, current in zip(before, arrays):
        np.testing.assert_array_equal(original, current)


def test_table_band_is_ignored_but_an_elevated_non_target_voxel_blocks():
    voxel_map = _map((0, 0.1, 1, -0.05))
    plane = voxel_map.table_plane
    table_cell = (100, 60, 13)
    surface = voxel_map.grid_to_world(table_cell)
    surface[2] = plane.z_at(surface[:2])
    assert tuple(voxel_map.world_to_grid(surface)) == table_cell
    start = surface - [0, 0, 0.003 / plane.normal[2]]
    obstacle = surface + [0, 0.02, 0.0]
    obstacle[2] = plane.z_at(obstacle[:2]) + 0.015 / plane.normal[2]
    obstacle_cell = tuple(voxel_map.world_to_grid(obstacle))
    obstacle_height = plane.signed_height(voxel_map.grid_to_world(obstacle_cell))
    assert obstacle_height == pytest.approx(0.015, abs=0.0025)
    vertices = [np.zeros(3), surface - start, obstacle - start]
    rows = [_row(1, 0.8, start)]

    def mark_non_target(cell):
        voxel_map.log_odds[cell] = L_HIT
        voxel_map.occ_count[cell] = voxel_map.obs_count[cell] = 1
        voxel_map.semantic_label[cell] = SemanticLabel.NON_TARGET

    mark_non_target(table_cell)
    adapter = GenXPotentialAdapter(lambda _: rows, open_gripper_vertices=vertices)
    result = adapter.get_or_compute(voxel_map, np.eye(4), scene_key="table_band")
    assert result.ready and result.selected[0].table_clearance_m == pytest.approx(-0.003)
    assert voxel_map.occupied_mask()[table_cell]
    assert voxel_map.semantic_label[table_cell] == SemanticLabel.NON_TARGET

    mark_non_target(obstacle_cell)
    adapter.invalidate()
    blocked = adapter.get_or_compute(voxel_map, np.eye(4), scene_key="table_band")
    assert blocked.filtered_count == 0 and blocked.reason == "no_candidates_passed_geometry"

    # A voxel exactly at the configured cutoff is outside the obstacle filter.
    custom = GenXPotentialAdapter(lambda _: rows, open_gripper_vertices=vertices,
                                  table_obstacle_min_height_m=obstacle_height)
    assert custom.get_or_compute(voxel_map, np.eye(4), scene_key="table_band").ready
    strict = GenXPotentialAdapter(lambda _: rows, open_gripper_vertices=vertices,
                                  table_margin_m=0.005, table_obstacle_min_height_m=obstacle_height)
    assert not strict.get_or_compute(voxel_map, np.eye(4), scene_key="table_band").ready


def test_canonical_and_tcp_inputs_use_configured_opening_pregrasp_and_top40():
    voxel_map = _map()
    args = SimpleNamespace(tcp_offset=DEFAULT_TCP_OFFSET, tool_approach_axis="x", tcp_gripper_width_axis="z",
                           gripper_open_width=0.085, pregrasp_offset=0.06)
    T_base_cam = np.eye(4)
    T_base_cam[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    T_base_cam[:3, 3] = [0.05, -0.03, 0.17]
    tcp_camera = _row(0, 0.75)["genx_tcp_pose_camera"]
    asset_camera = tcp_camera @ np.linalg.inv(canonical_to_tcp(args))
    baseline = {"index": 0, "score": 0.75, "pose_camera": asset_camera, "opening_m": 0.085}
    rows = [_row(i, 0.75) for i in reversed(range(1, 43))] + [baseline]
    payload = {"source": "GraspGenX diffusion, nero_2f_85", "training_raw_candidates": rows, "candidates": [rows[0]]}
    adapter = GenXPotentialAdapter(lambda version: payload, args=args, open_gripper_vertices=TEST_VERTICES)
    snapshot = adapter.get_or_compute(voxel_map, T_base_cam, scene_key="proposal_only")
    assert snapshot.ready and snapshot.raw_count == snapshot.filtered_count == 43
    assert [candidate.candidate_index for candidate in snapshot.selected] == list(range(40))
    for candidate in snapshot.selected[:2]:
        expected = T_base_cam @ tcp_camera
        np.testing.assert_allclose(candidate.T_base_tcp, expected, atol=1e-8, rtol=0)
        expected[:3, 3] -= [0.0, 0.06, 0.0]
        np.testing.assert_allclose(candidate.T_base_pregrasp_tcp, expected, atol=1e-8, rtol=0)
        assert candidate.opening_m == 0.085
        with pytest.raises(ValueError):
            candidate.T_base_tcp.setflags(write=True)


def test_invalid_confidence_is_rejected_without_rescaling_and_floor_is_inclusive():
    voxel_map = _map()
    rows = [_row(i, score) for i, score in enumerate([-0.1, 1.1, float("nan"), float("inf"), 0.29, 0.30, 1.0])]
    rows[2]["score"] = 0.99  # An invalid raw confidence cannot be replaced by another field.
    adapter = GenXPotentialAdapter(lambda version: rows, open_gripper_vertices=TEST_VERTICES)
    snapshot = adapter.get_or_compute(voxel_map, np.eye(4), scene_key="score_limits")
    assert snapshot.ready and snapshot.filtered_count == 7
    assert [(c.candidate_index, c.score) for c in snapshot.selected] == [(6, 1.0), (5, 0.30)]


def test_missing_empty_invalid_and_failed_inference_are_explicitly_cached():
    voxel_map = _map()

    def fail(version):
        raise RuntimeError("model offline")

    for infer, expected, calls in (
        (None, "inference_unavailable", 0),
        (lambda version: None, "no_inference_candidates", 1),
        (lambda version: [_row(1, float("nan"))], "no_valid_scores", 1),
        (lambda version: [_row(1, 0.29)], "no_candidates_above_score_threshold", 1),
        (fail, "inference_failed:RuntimeError: model offline", 1),
    ):
        adapter = GenXPotentialAdapter(infer, open_gripper_vertices=TEST_VERTICES)
        snapshot = adapter.get_or_compute(voxel_map, np.eye(4), scene_key="failure")
        assert not snapshot.ready and snapshot.selected == ()
        assert snapshot.reason == expected and snapshot.call_count == calls
        assert adapter.get_or_compute(voxel_map, np.eye(4), scene_key="failure") is snapshot
        assert adapter.call_count == calls


def test_observation_change_during_inference_does_not_cache_a_stale_result():
    voxel_map = _map()

    def infer(version):
        if version == 0:
            voxel_map.reset()
        return [_row(1, 0.70)]

    adapter = GenXPotentialAdapter(infer, open_gripper_vertices=TEST_VERTICES)
    stale = adapter.get_or_compute(voxel_map, np.eye(4), scene_key="changing_map")
    assert not stale.ready and stale.reason == "observation_changed_during_computation"
    fresh = adapter.get_or_compute(voxel_map, np.eye(4), scene_key="changing_map")
    assert fresh.ready and fresh.observation_version == 1 and fresh.call_count == 2


def test_real_grasp_candidates_json_with_candidate_pose_and_cad():
    paths = [CAPTURE / name for name in ("grasp_candidates.json", "depth_m.npy", "capture_meta.json", "selected_target_mask.png")]
    if not all(path.is_file() for path in paths):
        pytest.skip("local GraspGenX and Orbbec capture archive is unavailable")
    rows_path, depth_path, meta_path, mask_path = paths
    rows = json.loads(rows_path.read_text())
    depth = np.load(depth_path, allow_pickle=False)
    meta = json.loads(meta_path.read_text())
    target_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0
    assert len(rows) == 2 and all(row["generator"] == "graspgenx" for row in rows)

    pool = load_candidate_pool(PROJECT_ROOT / "config/probabilistic_nbv.yaml")
    camera_pose = next(c.T_base_cam for c in pool.candidates if (c.tilt_deg, c.azimuth_deg) == (20, 0))
    voxel_map = VoxelMap.from_candidate_pool(pool)
    update_from_depth_image(voxel_map, depth, meta["intrinsics"], camera_pose,
                            target_mask=target_mask, non_target_mask=~target_mask)
    args = SimpleNamespace(tcp_offset=DEFAULT_TCP_OFFSET, tool_approach_axis="x", tcp_gripper_width_axis="z",
                           gripper_open_width=rows[0]["physical_aperture_opening"])
    vertices = open_gripper_vertices_tcp(args)
    config = yaml.safe_load((PROJECT_ROOT / "config/probabilistic_nbv.yaml").read_text())["grasp_potential"]
    assert (config["table_margin_m"], config["table_obstacle_min_height_m"]) == (-0.010, 0.010)
    adapter = GenXPotentialAdapter(lambda version: rows, args=args, open_gripper_vertices=vertices,
                                   table_margin_m=config["table_margin_m"],
                                   table_obstacle_min_height_m=config["table_obstacle_min_height_m"])
    snapshot = adapter.get_or_compute(voxel_map, camera_pose, scene_key="orbbec_20_0")
    hits = sum(adapter.get_or_compute(voxel_map, camera_pose, scene_key="orbbec_20_0") is snapshot for _ in range(74))
    scores = [candidate.score for candidate in snapshot.selected]
    highest = f"{max(scores):.6f}" if scores else "N/A"
    lowest = f"{min(scores):.6f}" if scores else "N/A"
    print(f"\nGraspGenX archived 20deg/0deg replay: raw={snapshot.raw_count}, geometry_pass={snapshot.filtered_count}, "
          f"top40={len(scores)}, highest={highest}, lowest={lowest}, reason={snapshot.reason}, "
          f"inference_calls={adapter.call_count}, cache_hits={hits}/74, cad_vertices={len(vertices):,}")
    assert adapter.call_count == 1 and hits == 74 and snapshot.raw_count == len(rows)
    assert not snapshot.ready and snapshot.reason == "no_candidates_passed_geometry"
    for row in rows:
        pose = camera_pose @ np.asarray(row["genx_tcp_pose_camera"])
        clearance = voxel_map.table_plane.signed_height(vertices @ pose[:3, :3].T + pose[:3, 3]).min()
        print(f"  generator_index={row['generator_index']} raw_confidence={row['raw_score']:.6f} "
              f"grasp_table_clearance={clearance * 1000:.2f}mm")
        assert clearance < config["table_margin_m"]


def test_logged_generation_pose_reproduces_native_table_clearance():
    scene_path = CAPTURE.parent / "scene_0001/scene_meta.json"
    request_path = CAPTURE / "feedback/round_1/graspgenx/request.json"
    rows_path = CAPTURE / "grasp_candidates.json"
    if not all(path.is_file() for path in (scene_path, request_path, rows_path)):
        pytest.skip("optional archived generation transforms are unavailable")
    scene, request, rows = (json.loads(path.read_text()) for path in (scene_path, request_path, rows_path))
    # The tilted tabletop was the worker frame. The output poses had already
    # been restored to the camera frame associated with the generation call.
    camera_pose = np.asarray(request["T_base_camera"]) @ np.linalg.inv(scene["genx_model"]["T_camera_model_frame"])
    table_only_map = _map(request["physical_table_plane_base"])
    args = SimpleNamespace(pregrasp_offset=request["pregrasp_offset"], gripper_open_width=request["opening_m"])
    adapter = GenXPotentialAdapter(lambda version: rows, args=args, table_margin=request["table_margin"])
    snapshot = adapter.get_or_compute(table_only_map, camera_pose, scene_key="logged_pose_table_only")
    assert snapshot.ready and snapshot.filtered_count == len(snapshot.selected) == len(rows)
    for candidate, row in zip(snapshot.selected, sorted(rows, key=lambda row: -row["raw_score"])):
        assert candidate.score == row["raw_score"]
        assert candidate.table_clearance_m == pytest.approx(row["genx_table_clearance_m"], abs=1e-6)
        print(f"  Original generation pose, table only: generator_index={candidate.candidate_index} "
              f"clearance={candidate.table_clearance_m * 1000:.2f}mm")
