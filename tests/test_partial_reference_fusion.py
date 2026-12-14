"""Keep measured side surfaces when the reference sees only a small top cap."""

import json
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from real_nero_grasp import pointcloud_fusion as fusion


@pytest.fixture
def case():
    args = SimpleNamespace(
        active_fusion_register=True, active_reg_apply_to_scene=True,
        active_scene_table_registration=True, active_round_table_registration=True,
        active_round_static_xyyaw_registration=False,
        active_fusion_translation_calib=True, active_fusion_rigid_icp=True,
        active_reg_voxel=.0025, active_reg_min_pairs=60,
        active_reg_icp_overlap_thr=.018, active_reg_icp_min_overlap_ratio=.08,
        active_reg_max_median=.008, active_reg_max_p95=.020,
        active_fusion_diagnostics=True, active_fusion_reject_delta=.015,
        active_fusion_warn_delta=.015, active_fusion_reject_bad_views=True,
        active_fusion_reject_axis_mismatch=True, active_fusion_reject_axis_deg=35.,
        active_fusion_overlap_max_median=.008, active_fusion_overlap_max_p95=.020,
        _active_fusion_target_shape_profile={"round_confidence": .27})
    ref = np.zeros((181, 3)) + [0., 0., .156]
    side = np.zeros((1200, 3)) + [0., 0., .100]
    overlap = dict(pairs=18, overlap_ratio=18/181, median=.0014, p95=.0139,
                   **{"inlier@1cm": .9}, novel_source_ratio=.985)
    after = dict(median=.062, p95=.1384, **{"inlier@1cm": .05})
    return args, ref, side, overlap, after


def check_capture_and_fusion(tmp_path, case, table=None):
    args, ref, side, overlap, after = case
    table = table or dict(applied=True, reason="accepted")
    transforms = []

    def transform(cloud, T):
        transforms.append(T.copy())
        return fusion._apply_T_points(cloud, T)

    def stats(cloud):
        return dict(n=len(cloud), median=np.median(cloud, axis=0), extent=np.ptp(cloud, axis=0),
                    pca_axis=np.array([1., 0., 0.]) if len(cloud)==len(ref) else np.array([0., 0., 1.]))

    with mock.patch.object(fusion, "_round_table_plane_correction", return_value=(np.eye(4), table)), \
         mock.patch.object(fusion, "_mutual_overlap_stats", return_value=overlap), \
         mock.patch.object(fusion, "_small_translation_registration") as translation, \
         mock.patch.object(fusion, "_rigid_icp_registration") as icp:
        captured = fusion._active_side_capture_overlap_ok(
            ref, side, args, "side", reference_scene_base_cloud=ref, side_scene_base_cloud=side,
            points_from_cloud_hook=lambda c: c, downsample_points_hook=lambda p, v: p,
            nn_stats_hook=lambda *_: after)
        targets, _, registered = fusion.register_active_fusion_views(
            ["center", "side"], [ref, side], [ref, side], np.eye(4), tmp_path, args,
            points_from_cloud_hook=lambda c: c, downsample_points_hook=lambda p, v: p,
            nn_stats_hook=lambda *_: after, transform_cloud_hook=transform,
            save_cloud_hook=lambda *_: None)
        diagnostic = fusion.diagnose_active_fusion(
            ["center", "side"], targets, np.eye(4), tmp_path, args,
            cloud_stats_hook=stats, points_from_cloud_hook=lambda c: c,
            downsample_points_hook=lambda p, v: p, transform_cloud_hook=transform,
            save_cloud_hook=lambda *_: None)
        translation.assert_not_called()
        icp.assert_not_called()
    report = json.loads((tmp_path/"active_fusion_registration.json").read_text())
    return captured, registered, diagnostic, targets, report


@pytest.mark.parametrize("pairs,p95", [(20, .0092), (18, .0139)])
def test_logged_stick_evidence_passes_every_gate_without_pulling_side_to_cap(tmp_path, case, pairs, p95):
    args, ref, side, overlap, _ = case
    overlap.update(pairs=pairs, overlap_ratio=pairs/len(ref), p95=p95)
    captured, registered, diagnostic, targets, report = check_capture_and_fusion(tmp_path, case)
    assert captured and registered==diagnostic==[True, True]
    np.testing.assert_allclose(targets[1], side)
    view = report["views"][0]
    assert view["required_overlap_pairs"]==15 and view["partial_reference"]
    assert view["translation"]["reason"]=="partial_reference_no_local_registration"


@pytest.mark.parametrize("changes", [dict(pairs=11), dict(overlap_ratio=.079),
    dict(median=.0081), dict(p95=.0201), dict(median=float("nan")), dict(p95=float("inf"))])
def test_sparse_overlap_still_rejects_unsupported_or_misaligned_view(tmp_path, case, changes):
    case[3].update(changes)
    captured, registered, _, _, _ = check_capture_and_fusion(tmp_path, case)
    assert not captured and registered==[True, False]


def test_sparse_pair_allowance_requires_verified_table(tmp_path, case):
    captured, registered, _, _, report = check_capture_and_fusion(
        tmp_path, case, table=dict(applied=False, reason="table_fit_failed"))
    assert not captured and registered==[True, False]
    assert report["views"][0]["required_overlap_pairs"]==60


def test_sparse_round_reference_can_shift_center_when_table_and_overlap_agree(tmp_path, case):
    case[0]._active_fusion_target_shape_profile["round_confidence"]=.8
    captured, registered, diagnostic, _, _ = check_capture_and_fusion(tmp_path, case)
    assert captured and registered==diagnostic==[True, True]


def test_sparse_pair_allowance_can_be_disabled(tmp_path, case):
    case[0].active_fusion_partial_reference=False
    case[0].active_fusion_translation_calib=False
    case[0].active_fusion_rigid_icp=False
    captured, registered, _, _, _ = check_capture_and_fusion(tmp_path, case)
    assert not captured and registered==[True, False]


@pytest.mark.parametrize("shift,expected", [(0., True), (.06, False)])
def test_actual_mutual_geometry_keeps_cylinder_wall_but_rejects_shifted_wall(case, shift, expected):
    args=case[0]
    args.active_fusion_translation_calib=False
    x,y=np.meshgrid(np.arange(-.015,.0151,.002),np.arange(-.015,.0151,.002))
    disc=x*x+y*y<=.015**2
    reference=np.column_stack([x[disc],y[disc],np.full(disc.sum(),.16)])
    angle,z=np.meshgrid(np.linspace(-np.pi/2,np.pi/2,32),np.linspace(.01,.16,61))
    side=np.column_stack([.015*np.cos(angle).ravel()+shift,.015*np.sin(angle).ravel(),z.ravel()])
    overlap=fusion._mutual_overlap_stats(side,reference,.018)
    if expected:
        assert overlap["pairs"]<60 and fusion._nn_stats(side,reference)["p95"]>.10
    with mock.patch.object(fusion,"_round_table_plane_correction",return_value=(
        np.eye(4),dict(applied=True,reason="accepted"))):
        keep=fusion._active_side_capture_overlap_ok(reference,side,args,"cylinder",
            reference_scene_base_cloud=reference,side_scene_base_cloud=side,
            points_from_cloud_hook=lambda c:c,downsample_points_hook=lambda p,v:p)
    assert keep is expected


@pytest.mark.parametrize("whole_p95,overlap_p95", [(.0423, .0070), (.0420, .0030)])
def test_bell_pepper_precise_overlap_passes_capture_and_final_fusion(tmp_path, case, whole_p95, overlap_p95):
    args, _, _, overlap, after = case
    args._active_fusion_target_shape_profile["round_confidence"]=.77
    args.active_fusion_translation_calib=False
    args.active_fusion_rigid_icp=False
    args.active_fusion_reject_axis_mismatch=False
    ref=np.zeros((1200, 3))
    side=np.zeros((1800, 3)) + [0., 0., -.0298]
    overlap.update(pairs=430, overlap_ratio=.356, median=.0014, p95=overlap_p95)
    after.update(median=.0041, p95=whole_p95)
    captured, registered, diagnostic, _, _ = check_capture_and_fusion(
        tmp_path, (args, ref, side, overlap, after))
    assert captured and registered==diagnostic==[True, True]
