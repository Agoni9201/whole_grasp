import json
from collections import Counter
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest
import yaml

from real_nero_grasp.paths import PROJECT_ROOT
from real_nero_grasp.probabilistic_nbv import load_candidate_pool
from real_nero_grasp.probabilistic_nbv.camera_pose import (
    flange_and_camera_poses_from_joints,
    flange_pose_from_camera_pose,
    load_handeye_transform,
    validate_observation_pose,
    validate_se3,
)


CONFIG_PATH = PROJECT_ROOT / "config/probabilistic_nbv.yaml"
EXCLUDED_EXACT = {(20, 180), (45, 112.5), (55, 112.5), (60, 112.5), (75, 0), (75, 112.5)}
EXCLUDED_NEIGHBOR = {(30, 180), (45, 135)}


@pytest.fixture(scope="module")
def config():
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def pool():
    return load_candidate_pool(CONFIG_PATH)


@pytest.fixture(scope="module")
def archives(config):
    records = []
    for source in ("exact_json", "neighbor_json"):
        records.append(json.loads((PROJECT_ROOT / config["sources"][source]).read_text(encoding="utf-8")))
    return tuple(records)


def test_default_pool_enforces_archived_margins(pool, archives):
    exact, neighbor = archives
    exact_witnesses = {
        (row["tilt_deg"], row["azimuth_deg"]): row["witness"]
        for row in exact["results"] if row["witness"] is not None
    }
    assert len(exact_witnesses) == 71
    below_margin = {
        key for key, witness in exact_witnesses.items()
        if witness["prism_clearance_mm"] < 5 or witness["joint_limit_margin_deg"] < 1.5
    }
    assert below_margin == EXCLUDED_EXACT
    assert len(pool.candidates) == 75
    assert Counter(c.source for c in pool.candidates) == {"exact": 65, "neighbor_margin": 10}

    angles = [(c.source_tilt_deg, c.source_azimuth_deg) for c in pool.candidates]
    assert set(angles).isdisjoint(EXCLUDED_EXACT | EXCLUDED_NEIGHBOR)
    for row in neighbor["results"]:
        if (row["source_tilt_deg"], row["source_azimuth_deg"]) in EXCLUDED_NEIGHBOR:
            assert row["nearest_found"]["prism_clearance_mm"] < 0.06
            assert row["nearest_found_with_5mm_and_1p5deg_margin"]["direction_change_deg"] > 10.0
    assert angles == sorted(set(angles))
    assert [c.candidate_id for c in pool.candidates] == list(range(75))
    for candidate in pool.candidates:
        assert candidate.prism_clearance_mm >= 5.0
        assert candidate.joint_limit_margin_deg >= 1.5
        assert candidate.direction_change_deg <= 10.0
        assert candidate.tilt_deg < 90.0
    assert pool.layer_counts() == {
        20: {"exact": 14, "neighbor_margin": 0},
        30: {"exact": 10, "neighbor_margin": 4},
        35: {"exact": 10, "neighbor_margin": 2},
        45: {"exact": 9, "neighbor_margin": 0},
        55: {"exact": 8, "neighbor_margin": 1},
        60: {"exact": 8, "neighbor_margin": 1},
        75: {"exact": 6, "neighbor_margin": 2},
    }


def test_live_pool_has_85_unique_scoring_candidates_and_keeps_collision_evidence(config):
    from types import SimpleNamespace

    from real_nero_grasp.probabilistic_nbv.observation_prism import ObservationPrism
    from real_nero_grasp.probabilistic_nbv.voxel_map import VoxelMap
    from tools.real_nero_point_test import DEFAULT_TCP_OFFSET

    pool = load_candidate_pool(config, for_selection=True)
    assert len(pool.candidates) == 85
    keys = [(c.source_tilt_deg, c.source_azimuth_deg) for c in pool.candidates]
    assert keys == sorted(set(keys))
    np.testing.assert_allclose(pool.center_base_m, [-0.43570960, -0.02063844, 0.00431693], atol=1e-8)
    np.testing.assert_allclose(pool.protected_size_xyz_m, [0.40, 0.45, 0.25])
    assert VoxelMap.from_candidate_pool(pool).shape == (80, 160, 50)

    penetration = {(c.source_tilt_deg, c.source_azimuth_deg): c.prism_clearance_mm
                   for c in pool.candidates if c.offline_path_status == "endpoint_collision"}
    assert penetration == pytest.approx({(30, 247.5): -3.33775, (40, 112.5): -7.61154})
    assert all(c.via_joints_deg for c in pool.candidates if c.offline_path_status == "segmented")
    args = SimpleNamespace(
        ik_urdf=PROJECT_ROOT / config["sources"]["urdf"], ik_base_link="base_link", ik_tip_link="link7",
        camera_collision_geometry="gemini_335_boxes", tcp_offset=DEFAULT_TCP_OFFSET,
        tcp_gripper_width_axis="z", tool_approach_axis="x",
        gripper_open_width=.100, gripper_hardware_max_width=.100,
        calib_json=PROJECT_ROOT / config["sources"]["handeye_json"], handeye_convention="flange_camera_xyzw",
    )
    guard = ObservationPrism(pool, args)
    for candidate in pool.candidates:
        clearance, _ = guard.clearance(candidate.joints_rad)
        nominal = (candidate.source_tilt_deg, candidate.source_azimuth_deg)
        if nominal in penetration:
            assert clearance * 1000 == pytest.approx(penetration[nominal], abs=0.01)
        else:
            assert clearance >= guard.min_clearance_m


def test_all_81_archived_poses_pass_urdf_fk_cross_check(pool, archives):
    exact, neighbor = archives
    recorded_poses = [
        (row["tilt_deg"], row["azimuth_deg"], row["witness"])
        for row in exact["results"] if row["witness"] is not None
    ]
    field = "nearest_found_with_5mm_and_1p5deg_margin"
    for row in neighbor["results"]:
        pose = row.get(field)
        if pose is not None and pose["direction_change_deg"] <= 10.0:
            recorded_poses.append((row["source_tilt_deg"], row["source_azimuth_deg"], pose))
    assert len(recorded_poses) == 81

    for source_tilt, source_azimuth, pose in recorded_poses:
        T_base_flange, T_base_cam = flange_and_camera_poses_from_joints(pose["joints_deg"], pool.T_flange_cam)
        for T in (T_base_flange, T_base_cam):
            np.testing.assert_allclose(T[3], [0, 0, 0, 1], atol=1e-6, rtol=0)
            np.testing.assert_allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-6, rtol=0)
            assert np.linalg.det(T[:3, :3]) == pytest.approx(1.0, abs=1e-6)
        np.testing.assert_allclose(T_base_flange @ pool.T_flange_cam, T_base_cam, atol=1e-6, rtol=0)
        on_sphere = T_base_cam[:3, 3] - pool.center_base_m
        radius = pose["radius_cm"] / 100
        assert abs(np.linalg.norm(on_sphere) - radius) < 0.001
        assert np.linalg.norm(T_base_cam[:3, 3] - pose["position_m"]) < 0.001
        to_center = -on_sphere / np.linalg.norm(on_sphere)
        cosine = np.dot(to_center, T_base_cam[:3, 2])
        assert np.rad2deg(np.arccos(np.clip(cosine, -1, 1))) < 0.1
        validate_observation_pose(T_base_cam, pool.center_base_m, pose["position_m"], radius,
                                  pose.get("tilt_deg", source_tilt), pose.get("azimuth_deg", source_azimuth),
                                  pose["roll_deg"])


def test_pool_se3_and_inverse_transform(pool):
    for candidate in pool.candidates:
        validate_se3(candidate.T_base_cam)
        validate_se3(candidate.T_base_flange)
        np.testing.assert_allclose(candidate.T_base_flange @ pool.T_flange_cam,
                                   candidate.T_base_cam, atol=1e-6, rtol=0)
        np.testing.assert_allclose(flange_pose_from_camera_pose(candidate.T_base_cam, pool.T_flange_cam),
                                   candidate.T_base_flange, atol=1e-6, rtol=0)


def test_min_radius_only_removes_37_46_cm_candidate(config, pool):
    filtered = load_candidate_pool({**config, "filters": {**config["filters"], "min_radius_m": 0.40}})
    removed = [c for c in pool.candidates if c.radius_m < 0.40]
    assert len(removed) == 1
    assert removed[0].radius_m == pytest.approx(0.374608, abs=1e-6)
    assert (removed[0].source_tilt_deg, removed[0].source_azimuth_deg) == (75, 270)
    assert [c.candidate_id for c in filtered.candidates] == [
        c.candidate_id for c in pool.candidates if c.radius_m >= 0.40
    ]


def test_max_radius_and_inverted_bounds(config, pool):
    filtered = load_candidate_pool({**config, "filters": {**config["filters"], "max_radius_m": 0.40}})
    assert [c.candidate_id for c in filtered.candidates] == [
        c.candidate_id for c in pool.candidates if c.radius_m <= 0.40
    ]
    with pytest.raises(ValueError, match="min_radius_m must be <= max_radius_m"):
        load_candidate_pool({**config, "filters": {"min_radius_m": 0.50, "max_radius_m": 0.40}})


def test_candidate_and_pool_are_immutable(pool):
    candidate = pool.candidates[0]
    with pytest.raises(FrozenInstanceError):
        candidate.roll_deg = 0
    assert candidate.joints_deg.shape == candidate.joints_rad.shape == (7,)
    np.testing.assert_allclose(candidate.joints_rad, np.deg2rad(candidate.joints_deg))
    for array in (candidate.joints_deg, candidate.joints_rad, candidate.T_base_cam,
                  candidate.T_base_flange, pool.center_base_m, pool.table_plane, pool.T_flange_cam):
        assert not array.flags.writeable
        with pytest.raises(ValueError):
            array.setflags(write=True)


def test_handeye_rejects_wrong_direction_and_nonrigid_matrix(config, monkeypatch):
    source = PROJECT_ROOT / config["sources"]["handeye_json"]
    record = json.loads(source.read_text(encoding="utf-8"))
    monkeypatch.setattr(Path, "read_text", lambda self, **kwargs: json.dumps(record))
    record["transform"] = "flange_to_camera"
    with pytest.raises(ValueError, match="camera_to_flange"):
        load_handeye_transform(source)
    record["transform"] = "camera_to_flange"
    record["matrix_4x4"][0][0] *= 2
    with pytest.raises(ValueError, match=r"SE\(3\)"):
        load_handeye_transform(source)
