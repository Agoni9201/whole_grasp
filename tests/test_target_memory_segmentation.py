import json
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from real_nero_grasp import perception
from real_nero_grasp.depth_processing import depth_to_xyz_image
from real_nero_grasp.target_appearance import remember_target
from real_nero_grasp.target_memory_segmentation import segment_target_from_memory


@pytest.fixture
def scene():
    intr = SimpleNamespace(fx=200., fy=200., cx=80., cy=50.)
    args = SimpleNamespace(min_depth=.05, max_depth=1.5, min_target_points=64,
                           active_project_radius=.08, active_target_reselect="yolo",
                           active_yolo_fallback="abort", active_strict_target_identity=True,
                           yolo_conf=.25, active_yolo_conf=.05, occlusion_guided_grasp=False)
    mask = np.zeros((100, 160), bool)
    mask[30:70, 55:105] = True

    def frame(region, color=(20, 200, 240), background=(10, 15, 20), target_depth=.4, background_depth=.65):
        image = np.full((*mask.shape, 3), background, dtype=np.uint8)
        image[region] = color
        depth = np.full(mask.shape, background_depth, np.float32)
        depth[region] = target_depth
        return image, depth_to_xyz_image(depth, intr)

    bgr, xyz = frame(mask)
    memory = remember_target(bgr, xyz, mask, {"label": "box"}, args, T_base_camera=np.eye(4))
    return args, intr, mask, memory, frame


def test_recovers_new_pixels_without_any_detector_mask_after_camera_motion(scene):
    args, intr, original, memory, frame = scene
    current = np.zeros_like(original)
    current[25:75, 60:120] = True
    image, xyz = frame(current)
    pose = np.eye(4)
    pose[0, 3] = -.020
    recovered, report = segment_target_from_memory([memory], image, xyz, pose, intr, args)
    assert report["accepted"]
    assert not np.any(recovered & ~current)
    assert np.count_nonzero(recovered & ~original) > 300
    assert np.count_nonzero(recovered) > .8 * np.count_nonzero(current)


@pytest.mark.parametrize("failure", ["depthless", "occluded", "wrong_color", "distant", "outside_image"])
def test_rejects_missing_or_unverified_target(scene, failure):
    args, intr, region, memory, frame = scene
    pose = np.eye(4)
    options = {}
    if failure == "depthless":
        options["target_depth"] = np.nan
    elif failure == "occluded":
        options["target_depth"] = .30
    elif failure == "wrong_color":
        options["color"] = (230, 20, 20)
    elif failure == "distant":
        region = np.roll(region, 65, axis=1)
    else:
        pose[0, 3] = 1.
    image, xyz = frame(region, **options)
    recovered, report = segment_target_from_memory([memory], image, xyz, pose, intr, args)
    assert recovered is None and not report["accepted"]


def test_nearby_table_of_same_color_is_not_absorbed(scene):
    args, intr, region, _, frame = scene
    image, xyz = frame(region, background=(20, 200, 240), background_depth=.44)
    pose = np.diag([1., -1., -1., 1.])
    memory = remember_target(image, xyz, region, {"label": "box"}, args, T_base_camera=pose)
    recovered, report = segment_target_from_memory([memory], image, xyz, pose, intr, args)
    assert report["accepted"] and "table_plane_base" in report
    assert not np.any(recovered & ~region)


def test_equally_supported_disconnected_regions_remain_ambiguous(scene):
    args, intr, region, memory, frame = scene
    current = region.copy()
    current[:, 77:83] = False
    image, xyz = frame(current)
    recovered, report = segment_target_from_memory([memory], image, xyz, np.eye(4), intr, args)
    assert recovered is None
    assert report["reason"] == "multiple similarly supported memory regions"


def test_unbounded_same_color_background_is_not_accepted_as_a_target_patch(scene):
    args, intr, region, memory, frame = scene
    image, xyz = frame(region, background=(20, 200, 240), background_depth=.4)
    recovered, report = segment_target_from_memory([memory], image, xyz, np.eye(4), intr, args)
    assert recovered is None and not report["accepted"]


def test_multiple_reference_views_contribute_color_memory(scene):
    args, intr, region, first, frame = scene
    image, xyz = frame(region, color=(180, 50, 40))
    center = remember_target(image, xyz, region, {"label": "box"}, args, T_base_camera=np.eye(4))
    recovered, report = segment_target_from_memory([first, center], image, xyz, np.eye(4), intr, args)
    assert recovered is not None and report["references"] == 2


@pytest.mark.parametrize("enabled", [True, False])
def test_zero_yolo_candidates_use_measured_memory_region_before_abort(scene, tmp_path, enabled):
    args, intr, region, memory, frame = scene
    args.active_memory_segmentation = enabled
    args._pointcloud_diagnostic_dir = tmp_path / "diagnostics"
    image, xyz = frame(region)
    cloud = SimpleNamespace(points=xyz[region])
    infer = mock.Mock(return_value=([], None))
    projected = mock.Mock(side_effect=AssertionError("unverified sphere fallback must not run"))

    def capture():
        return perception.capture_active_projected_target_cloud(
            args, {"label": "box"}, np.eye(4), memory.center_xyz, "active_side1",
            memory_references=(memory,),
            capture_rgbd_xyz_frame_hook=lambda _: (image, xyz, intr, str(tmp_path)),
            infer_yolo_instances_hook=infer, mask_from_projected_target_center_hook=projected,
            apply_near_field_filter_hook=lambda value, *_a, **_kw: value,
            refine_xyz_inside_visible_mask_hook=lambda value, *_a, **_kw: value,
            cloud_from_mask_hook=lambda *_: cloud, scene_cloud_from_xyz_hook=lambda *_: cloud,
            obstacle_cloud_from_non_target_mask_hook=lambda *_: cloud,
        )

    if enabled:
        result = capture()
        assert result[5]["active_memory_segmentation"]
        assert result[5]["label"] == "box"
        report = json.loads((tmp_path / "active_target_memory_segmentation_report.json").read_text())
        assert report["accepted"]
        assert (tmp_path / "selected_target_mask.png").is_file()
        evidence = args._pointcloud_diagnostic_dir / "views" / tmp_path.name
        assert (evidence / "active_target_memory_mask.png").is_file()
        assert json.loads((evidence / "active_target_memory_segmentation_report.json").read_text()) == report
    else:
        with pytest.raises(RuntimeError, match="could not re-identify"):
            capture()
    projected.assert_not_called()
    infer.assert_called_once()


def test_recovered_center_is_not_promoted_into_identity_memory(scene, tmp_path):
    args, intr, region, memory, frame = scene
    image, xyz = frame(region)
    cloud = SimpleNamespace(points=xyz[region])
    perception.capture_active_projected_target_cloud(
        args, {"label": "box"}, np.eye(4), memory.center_xyz, "active_center",
        memory_references=(memory,),
        capture_rgbd_xyz_frame_hook=lambda _: (image, xyz, intr, str(tmp_path)),
        infer_yolo_instances_hook=lambda *_a, **_kw: ([], None),
        apply_near_field_filter_hook=lambda value, *_a, **_kw: value,
        refine_xyz_inside_visible_mask_hook=lambda value, *_a, **_kw: value,
        cloud_from_mask_hook=lambda *_: cloud, scene_cloud_from_xyz_hook=lambda *_: cloud,
        obstacle_cloud_from_non_target_mask_hook=lambda *_: cloud,
    )
    assert args._active_center_appearance_reference is None


@pytest.mark.parametrize("view_label", ["active_center", "active_side1", "active_side2"])
def test_live_runtime_hook_forwards_memory_into_zero_candidate_recovery(scene, tmp_path, view_label):
    from real_nero_grasp import runtime

    args, intr, region, memory, frame = scene
    image, xyz = frame(region)
    cloud = SimpleNamespace(points=xyz[region])
    with ExitStack() as stack:
        stack.enter_context(mock.patch.object(runtime, "capture_rgbd_xyz_frame",
                                              return_value=(image, xyz, intr, str(tmp_path))))
        detector = stack.enter_context(mock.patch.object(runtime, "infer_yolo_instances", return_value=([], None)))
        for name in ("apply_camera_near_field_ghost_filter", "refine_xyz_inside_visible_mask"):
            stack.enter_context(mock.patch.object(runtime, name, side_effect=lambda value, *_a, **_kw: value))
        for name in ("cloud_from_mask", "scene_cloud_from_xyz", "obstacle_cloud_from_non_target_mask"):
            stack.enter_context(mock.patch.object(runtime, name, return_value=cloud))
        # Exercise the exact facade selected by the real active-view workflow,
        # rather than bypassing it through perception's lower-level function.
        hook = runtime._active_view_hooks().capture_active_projected_target_cloud
        result = hook(args, {"label": "box"}, np.eye(4), memory.center_xyz, view_label,
                      appearance_reference=memory, memory_references=(memory,))
    detector.assert_called_once()
    assert result[5]["active_memory_segmentation"]
    assert result[5]["memory_reference_count"] == 1
    assert (tmp_path / "active_target_memory_segmentation_report.json").is_file()
