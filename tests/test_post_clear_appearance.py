import json
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np
import pytest

from real_nero_grasp import perception
from real_nero_grasp.target_appearance import match_target, remember_target
from real_nero_grasp.types import TargetIdentityNotVerified


SHAPE = (80, 144)
COLOR = (20, 200, 240)


def scene_xyz():
    y, x = np.indices(SHAPE, dtype=np.float32)
    return np.stack((x * 0.002, y * 0.002, np.full(SHAPE, 0.35, dtype=np.float32)), axis=-1)


def ellipse(center, axes=(14, 5)):
    mask = np.zeros(SHAPE, dtype=np.uint8)
    cv2.ellipse(mask, center, axes, 0, 0, 360, 1, thickness=-1)
    return mask.astype(bool)


def image_with(*objects):
    image = np.zeros((*SHAPE, 3), dtype=np.uint8)
    for mask, color in objects:
        image[mask] = color
    return image


def instance(mask, label="banana", score=0.90):
    return {"mask": mask, "label": label, "score": score}


@pytest.fixture
def reference(tmp_path):
    args = SimpleNamespace(
        target_class="banana", select_target=False, target_index=None,
        manual_click_only=False, target_prompt=False, yolo_conf=0.25, active_yolo_conf=0.05,
        min_depth=0.1, max_depth=1.0, min_target_points=64, active_project_radius=0.08,
    )
    xyz = scene_xyz()
    mask = ellipse((36, 38))
    before = image_with((mask, COLOR))
    memory = remember_target(before, xyz, mask, instance(mask), args, tmp_path)
    assert memory is not None
    return args, xyz, mask, memory


def test_recapture_falls_back_to_appearance_and_preserves_command_label(reference, tmp_path):
    args, xyz, old, memory = reference
    target = ellipse((43, 38), (21, 5))
    distractor = ellipse((37, 61))
    frame = image_with((target, COLOR), (distractor, (20, 20, 200)))
    proposed = [instance(distractor, "apple", 0.95), instance(target, "carrot", 0.12)]
    passes = []

    def infer(_frame, config, **_kwargs):
        passes.append((config.target_class, config.yolo_conf))
        return (proposed if config.target_class is None else []), None

    def capture(config):
        return perception.select_target_mask(frame, xyz, config, str(tmp_path), infer_yolo_instances_hook=infer)

    mask, selected = perception.recapture_original_target_after_clear(
        args, old, instance(old), appearance_reference=memory, prefer_fresh_segmentation=True,
        capture_target_cloud_with_retries_hook=capture,
    )
    np.testing.assert_array_equal(mask, target)
    assert selected["label"] == selected["class_label"] == "banana"
    assert selected["observed_label"] == "carrot"
    assert selected["post_clear_appearance_match"]
    assert passes == [("banana", 0.25), (None, 0.05)]
    assert args.target_class == "banana" and args.yolo_conf == 0.25
    assert not hasattr(args, "_post_clear_reference_appearance")
    assert not hasattr(args, "_post_clear_observed_label")
    report = json.loads((tmp_path / "post_clear_appearance_report.json").read_text())
    assert [row["label"] for row in report["candidates"] if row.get("selected")] == ["carrot"]


def test_semantic_match_runs_before_appearance_fallback(reference, tmp_path):
    args, xyz, old, memory = reference
    infer = mock.Mock(return_value=([instance(old)], None))
    before = image_with((old, COLOR))

    def capture(config):
        return perception.select_target_mask(before, xyz, config, str(tmp_path), infer_yolo_instances_hook=infer)

    _, selected = perception.recapture_original_target_after_clear(
        args, old, instance(old), appearance_reference=memory, capture_target_cloud_with_retries_hook=capture,
    )
    infer.assert_called_once()
    assert not selected.get("post_clear_appearance_match")


def test_successful_clear_uses_unique_fresh_segmentation_after_target_moves(reference, tmp_path):
    args, xyz, old, memory = reference
    moved = ellipse((72, 40))
    assert not np.any(old & moved)
    frame = image_with((moved, COLOR))
    infer = mock.Mock(return_value=([instance(moved)], None))

    def capture(config):
        return perception.select_target_mask(frame, xyz, config, str(tmp_path), infer_yolo_instances_hook=infer)

    assert perception.recapture_original_target_after_clear(
        args, old, instance(old), capture_target_cloud_with_retries_hook=capture,
    ) is None
    infer.reset_mock()
    with mock.patch.object(perception, "match_target") as appearance_match:
        mask, selected = perception.recapture_original_target_after_clear(
            args, old, instance(old), appearance_reference=memory, prefer_fresh_segmentation=True,
            capture_target_cloud_with_retries_hook=capture,
        )
    np.testing.assert_array_equal(mask, moved)
    assert selected["label"] == "banana"
    infer.assert_called_once()
    appearance_match.assert_not_called()
    assert not hasattr(args, "_post_clear_prefer_fresh_segmentation")


def test_appearance_fallback_stops_when_two_instances_are_similar(reference, tmp_path):
    args, xyz, old, memory = reference
    first = ellipse((36, 24))
    second = ellipse((36, 52))
    frame = image_with((first, COLOR), (second, COLOR))
    args._post_clear_reference_mask = old
    args._post_clear_reference_label = "banana"
    args._post_clear_reference_appearance = memory
    infer = mock.Mock(side_effect=[([], None), ([instance(first, "apple"), instance(second, "carrot")], None)])
    with pytest.raises(TargetIdentityNotVerified, match="ambiguous"):
        perception.select_target_mask(frame, xyz, args, str(tmp_path), infer_yolo_instances_hook=infer)


def test_successful_clear_uses_memory_to_disambiguate_same_class_segmentations(reference, tmp_path):
    args, xyz, old, memory = reference
    moved = ellipse((58, 38))
    distractor = ellipse((36, 61))
    frame = image_with((moved, COLOR), (distractor, (20, 20, 200)))
    proposals = [instance(distractor, "banana", 0.95), instance(moved, "banana", 0.90)]
    infer = mock.Mock(return_value=(proposals, None))

    def capture(config):
        return perception.select_target_mask(frame, xyz, config, str(tmp_path), infer_yolo_instances_hook=infer)

    mask, selected = perception.recapture_original_target_after_clear(
        args, old, instance(old), appearance_reference=memory, prefer_fresh_segmentation=True,
        capture_target_cloud_with_retries_hook=capture,
    )
    np.testing.assert_array_equal(mask, moved)
    assert selected["post_clear_appearance_match"]
    assert infer.call_count == 2


def test_appearance_match_rejects_distant_depthless_and_wrong_outline(reference):
    args, xyz, _, memory = reference
    distant = ellipse((120, 38))
    depthless = ellipse((36, 38))
    vertical = ellipse((42, 60), (4, 14))
    xyz[depthless] = np.nan
    frame = image_with(*((mask, COLOR) for mask in (distant, depthless, vertical)))
    mask, _, rows, _ = match_target(
        memory, frame, xyz, [instance(item) for item in (distant, depthless, vertical)], args,
        perception.mask_for_instance,
    )
    assert mask is None
    assert [row["reason"] for row in rows] == [
        "outside_reference_neighborhood", "insufficient_depth", "appearance_components_below_threshold",
    ]


@pytest.mark.parametrize("view_label", ["banana", "carrot"])
def test_center_tracking_accepts_recovered_identity_with_either_label(reference, tmp_path, view_label):
    args, xyz, old, memory = reference
    args.active_target_reselect = "yolo"
    args.active_strict_target_identity = True
    args.occlusion_guided_grasp = True
    image = image_with((old, COLOR))
    recovered = perception._with_recovered_target_identity(instance(old, "carrot", 0.12), "banana")
    cloud = SimpleNamespace(points=xyz[old])

    def infer(_image, config, **_kwargs):
        assert config.target_class is None
        return [instance(old, view_label)], None

    result = perception.capture_active_projected_target_cloud(
        args, recovered, np.eye(4), memory.center_xyz, "active_center",
        capture_rgbd_xyz_frame_hook=lambda _: (image, xyz, None, str(tmp_path)),
        infer_yolo_instances_hook=infer,
        apply_near_field_filter_hook=lambda xyz_img, *_a, **_k: xyz_img,
        refine_xyz_inside_visible_mask_hook=lambda xyz_img, *_a, **_k: xyz_img,
        cloud_from_mask_hook=lambda *_: cloud,
        scene_cloud_from_xyz_hook=lambda *_: cloud,
        obstacle_cloud_from_non_target_mask_hook=lambda *_: cloud,
    )
    assert result[5]["label"] == "banana"
    assert result[5]["observed_label"] == view_label
    assert args._occlusion_center_observation.instance is result[5]


@pytest.mark.parametrize("scenario", ["unique", "multiple", "ambiguous", "wrong_class", "box_only"])
def test_clear_observation_uses_3d_reference_only_to_disambiguate(reference, tmp_path, scenario):
    args, xyz, old_mask, memory = reference
    args.active_target_reselect = "yolo"
    args.active_strict_target_identity = True
    distant = instance(ellipse((108, 38)), "box")
    nearby = instance(old_mask, "box")
    shifted = instance(ellipse((36, 58)), "box")
    proposals, accepted, detail = {
        "unique": ([distant, instance(old_mask, "banana"), dict(shifted, label="game box")], distant, None),
        "multiple": ([distant, nearby], nearby, None),
        "ambiguous": ([shifted, instance(ellipse((36, 18)), "box")], None, "identity is ambiguous"),
        "wrong_class": ([instance(old_mask, "banana")], None, "no YOLO instance matched"),
        "box_only": ([dict(nearby, is_box_only=True)], None, "no YOLO instance matched"),
    }[scenario]
    frame = image_with(*((candidate["mask"], COLOR) for candidate in proposals))
    first = dict(nearby, label="clear_box", class_label="box", role="clear_obstacle")
    cloud = SimpleNamespace(points=np.zeros((1, 3)))

    def capture():
        return perception.capture_active_projected_target_cloud(
            args, first, np.eye(4), memory.center_xyz, "active_nbv_78", appearance_reference=memory,
            capture_rgbd_xyz_frame_hook=lambda _: (frame, xyz, None, str(tmp_path)),
            infer_yolo_instances_hook=lambda *_a, **_k: (proposals, None),
            apply_near_field_filter_hook=lambda value, *_a, **_k: value,
            refine_xyz_inside_visible_mask_hook=lambda value, *_a, **_k: value,
            cloud_from_mask_hook=lambda *_: cloud,
            scene_cloud_from_xyz_hook=lambda *_: cloud,
            obstacle_cloud_from_non_target_mask_hook=lambda *_: cloud,
        )

    if accepted is None:
        with pytest.raises(RuntimeError, match=detail):
            capture()
    else:
        assert capture()[5] is accepted


@pytest.mark.parametrize("target_visible", [True, False])
@pytest.mark.parametrize("capture_label", ["active_center", "active_side1", "active_side2"])
def test_active_view_recovers_initial_target_after_camera_motion(reference, tmp_path, target_visible, capture_label):
    args, xyz, initial_mask, _ = reference
    args.active_target_reselect = "yolo"
    args.active_yolo_fallback = "abort"
    args.occlusion_guided_grasp = False
    memory = remember_target(image_with((initial_mask, COLOR)), xyz, initial_mask,
                             instance(initial_mask), args, T_base_camera=np.eye(4))
    camera = np.eye(4)
    camera[0, 3] = -.060
    intr = SimpleNamespace(fx=175., fy=175., cx=0., cy=0.)
    expected = ellipse((66, 38))
    wrong = ellipse((127, 29))
    frame = image_with((wrong, COLOR))
    proposals = [instance(wrong, "banana", 0.97)]
    if target_visible:
        frame[expected] = (130, 25, 40)
        proposals.append(instance(expected, "carrot", 0.16))
    infer = mock.Mock(return_value=(proposals, None))
    cloud = SimpleNamespace(points=xyz[expected])

    def capture():
        return perception.capture_active_projected_target_cloud(
            args, instance(initial_mask), camera, memory.center_xyz, capture_label,
            appearance_reference=memory,
            capture_rgbd_xyz_frame_hook=lambda _: (frame, xyz, intr, str(tmp_path)),
            infer_yolo_instances_hook=infer,
            apply_near_field_filter_hook=lambda value, *_a, **_k: value,
            refine_xyz_inside_visible_mask_hook=lambda value, *_a, **_k: value,
            cloud_from_mask_hook=lambda *_: cloud,
            scene_cloud_from_xyz_hook=lambda *_: cloud,
            obstacle_cloud_from_non_target_mask_hook=lambda *_: cloud,
        )

    if target_visible:
        selected = capture()[5]
        np.testing.assert_array_equal(selected["mask"], expected)
        assert selected["label"] == "banana"
        assert selected["observed_label"] == "carrot"
        assert selected["active_appearance_match"]
    else:
        with pytest.raises(RuntimeError, match="refusing to fuse an unverified"):
            capture()
    infer.assert_called_once()
    assert infer.call_args.args[1].target_class is None
