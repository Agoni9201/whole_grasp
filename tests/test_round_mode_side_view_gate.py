"""Capture gating for novel side faces with accurately registered overlap."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from real_nero_grasp import pointcloud_fusion as fusion


@pytest.fixture
def gate():
    args = SimpleNamespace(
        _active_fusion_target_shape_profile={"round_confidence": 1.0},
        active_round_table_registration=True,
        active_scene_table_registration=True,
        active_fusion_translation_calib=False,
        active_reg_voxel=0.0025,
        active_reg_min_pairs=60,
        active_reg_icp_min_overlap_ratio=0.08,
        active_reg_max_median=0.008,
        active_reg_max_p95=0.020,
        active_round_fusion_max_center_delta=0.040,
        active_round_fusion_max_p95=0.040,
        active_round_fusion_max_median=0.015,
        active_round_fusion_min_inlier_1cm=0.20,
    )

    def run(*, center_delta=0.017, overlap_changes=None, after_changes=None,
            table_enabled=True, table_reason="accepted", table_applied=True,
            scenes=True, round_mode=True):
        args.active_round_table_registration = table_enabled
        args._active_fusion_target_shape_profile["round_confidence"] = float(round_mode)
        reference = np.zeros((400, 3))
        side = reference + [0.0, 0.0, -center_delta]
        after = {"median": 0.025, "p95": 0.047, "inlier@1cm": 0.27}
        after.update(after_changes or {})
        overlap = {"pairs": 290, "overlap_ratio": 0.63, "median": 0.001,
                   "p95": 0.0018, "novel_source_ratio": 0.73}
        overlap.update(overlap_changes or {})
        with patch.object(fusion, "_round_table_plane_correction", return_value=(
            np.eye(4), {"applied": table_applied, "reason": table_reason},
        )):
            return fusion._active_side_capture_overlap_ok(
                reference, side, args, "cube_side",
                reference_scene_base_cloud=reference if scenes else None,
                side_scene_base_cloud=side if scenes else None,
                points_from_cloud_hook=lambda cloud: cloud,
                downsample_points_hook=lambda points, _voxel: points,
                nn_stats_hook=lambda *_: after,
                mutual_overlap_stats_hook=lambda *_: overlap,
            )

    return run


@pytest.mark.parametrize("center_delta,pairs,median,p95", [
    (0.010, 276, 0.0008, 0.0016),
    (0.017, 306, 0.0011, 0.0018),
])
def test_tall_cube_precise_overlap_accepts_novel_sides(gate, center_delta, pairs, median, p95):
    assert gate(center_delta=center_delta, overlap_changes={
        "pairs": pairs, "median": median, "p95": p95,
    })


@pytest.mark.parametrize("field,value", [
    ("pairs", 31), ("overlap_ratio", 0.079),
    ("median", 0.0081), ("p95", 0.0201),
    ("median", float("nan")), ("median", float("inf")),
    ("median", float("-inf")), ("p95", float("nan")),
    ("p95", float("inf")), ("p95", float("-inf")),
])
def test_overlap_must_meet_every_strict_registration_criterion(gate, field, value):
    assert not gate(overlap_changes={field: value})


def test_overlap_and_center_thresholds_are_inclusive(gate):
    assert gate(center_delta=0.040, overlap_changes={
        "pairs": 60, "overlap_ratio": 0.08, "median": 0.008, "p95": 0.020,
    })


@pytest.mark.parametrize("all_p95", [0.030, 0.047])
def test_excessive_center_delta_rejects_both_acceptance_paths(gate, all_p95):
    assert not gate(center_delta=0.0401, after_changes={"p95": all_p95})


@pytest.mark.parametrize("reason,applied", [
    ("table_fit_failed", False),
    ("table_residual_outside_envelope", False),
    ("not_accepted", True),
    (None, True),
])
def test_overlap_acceptance_requires_explicit_table_acceptance(gate, reason, applied):
    assert not gate(table_reason=reason, table_applied=applied)


def test_enabled_table_registration_with_missing_scenes_rejects_overlap_path(gate):
    assert not gate(scenes=False)


def test_disabled_table_registration_allows_precise_overlap_without_scenes(gate):
    assert gate(table_enabled=False, scenes=False)


@pytest.mark.parametrize("median,inlier", [(0.015, 0.0), (0.025, 0.20)])
def test_original_all_point_acceptance_is_preserved(gate, median, inlier):
    assert gate(scenes=False, overlap_changes={"pairs": 0}, after_changes={
        "median": median, "p95": 0.040, "inlier@1cm": inlier,
    })


@pytest.mark.parametrize("pairs,expected", [(290, True), (59, True), (32, True), (31, False)])
def test_non_round_overlap_gate_uses_visible_surface_support(gate, pairs, expected):
    assert gate(round_mode=False, overlap_changes={"pairs": pairs}) is expected
