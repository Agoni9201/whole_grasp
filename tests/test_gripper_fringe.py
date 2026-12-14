"""Free-space evidence must never confuse occlusion, holes or repeat captures."""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

from real_nero_grasp.gripper_fringe import (
    load_observation, filter_views, project, component_consensus_keep_mask,
)


def observation(folder, transform, depth=.5):
    folder.mkdir(parents=True)
    intr = dict(fx=60., fy=60., cx=40., cy=32.)
    (folder / "metadata.json").write_text(json.dumps(dict(intrinsics=intr, T_base_camera=transform.tolist())))
    (folder / "camera_self_mask_report.json").write_text(json.dumps(dict(validation_passed=True)))
    mask = np.zeros((64, 80), np.uint8)
    mask[40:, 65:] = 255
    cv2.imwrite(str(folder / "camera_self_mask.png"), mask)
    np.save(folder / "depth_m.npy", np.full(mask.shape, depth, np.float32))
    return load_observation(folder, transform, folder.name)


def set_surface(folder, obs, point, depth, *, hole=False):
    uv, _, _ = project(np.asarray([point]), obs)
    u, v = uv[0]
    image = np.load(folder / "depth_m.npy")
    image[v-3:v+4, u-3:u+4] = 0 if hole else depth
    np.save(folder / "depth_m.npy", image)
    return load_observation(folder, obs["transform"], folder.name)


@pytest.fixture
def inputs(tmp_path):
    transforms = [np.eye(4) for _ in range(4)]
    for T, shift in zip(transforms, [0., .06, -.06, .12]):
        T[0, 3] = shift
    folders = [tmp_path / str(i) for i in range(4)]
    observations = [observation(p, T) for p, T in zip(folders, transforms)]
    ghost = np.array([0., 0., .25])
    observations[0] = set_surface(folders[0], observations[0], ghost, .25)
    points = np.array([ghost, [0., -.10, .5]])
    return folders, observations, points, np.array([[-.2, .1, .5]])


def masks_for(observations, points, target, **kwargs):
    return filter_views([points] + [np.empty((0, 3)) for _ in observations[1:]],
                        observations, target, **kwargs)


def test_rejects_only_local_ghost_with_two_other_free_views(inputs):
    _, observations, points, target = inputs
    original = points.copy()
    masks, audit = masks_for(observations[:3], points, target)
    assert masks[0].tolist() == [False, True]
    assert audit["source_views"][0]["removed_points"] == 1
    np.testing.assert_array_equal(points, original)
    # A valid distant surface cannot be removed just because it projects near fingers.
    masks, _ = masks_for(observations, points, target, max_camera_depth=.20)
    assert masks[0].all()


@pytest.mark.parametrize("kind", ["occluded", "hole", "edge"])
def test_occlusion_missing_depth_and_silhouette_edges_are_unknown(inputs, kind):
    folders, observations, points, target = inputs
    if kind == "edge":
        uv, _, _ = project(points[:1], observations[1]);u, v = uv[0]
        depth = np.load(folders[1] / "depth_m.npy");depth[v, u] = .2
        np.save(folders[1] / "depth_m.npy", depth)
        observations[1] = load_observation(folders[1], observations[1]["transform"], "1")
    else:
        observations[1] = set_surface(folders[1], observations[1], points[0], .15, hole=kind == "hole")
    masks, _ = masks_for(observations[:3], points, target)
    assert masks[0].all()


def test_target_and_independently_supported_thin_surface_are_retained(inputs):
    folders, observations, points, target = inputs
    masks, _ = masks_for(observations, points, points[:1])
    assert masks[0].all()
    observations[1] = set_surface(folders[1], observations[1], points[0], .25)
    masks, _ = masks_for(observations, points, target)
    assert masks[0].all()  # Two supporting poses veto the two free-space votes.
    # Target-mask protection includes its eight-pixel border.
    target_mask = np.zeros((64, 80), np.uint8);target_mask[32, 46] = 255
    cv2.imwrite(str(folders[0] / "selected_target_mask.png"), target_mask)
    observations[0] = load_observation(folders[0], observations[0]["transform"], "0")
    masks, _ = masks_for(observations, points, target)
    assert masks[0].all()


def test_repeat_poses_unvalidated_masks_and_emptying_a_source_never_remove(inputs):
    folders, observations, points, target = inputs
    repeated = observations[1].copy()
    repeated["transform"] = observations[1]["transform"].copy()
    repeated["transform"][0, 3] += .005
    masks, audit = masks_for([observations[0], observations[1], repeated], points, target)
    assert masks[0].all() and len(audit["pose_groups"]) == 2
    (folders[0] / "camera_self_mask_report.json").write_text('{"validation_passed":false}')
    assert load_observation(folders[0], np.eye(4), "0") is None
    masks, _ = masks_for([None] + observations[1:], points, target)
    assert masks[0].all()
    masks, audit = masks_for(observations[:3], points[:1], target)
    assert masks[0].all() and audit["source_views"][0]["all_removal_refused"]


def test_invalid_filter_margin_is_rejected(inputs):
    _, observations, points, target = inputs
    for margin in [float("nan"), -.01, .005]:
        with pytest.raises(ValueError):
            masks_for(observations, points, target, free_depth_margin=margin)


def test_single_view_continuous_thin_rim_is_preserved(inputs):
    folders, observations, points, target = inputs
    rim = np.c_[np.linspace(-.03, .03, 15), np.zeros(15), np.full(15, .25)]
    for point in rim:
        observations[0] = set_surface(folders[0], observations[0], point, .25)
    masks, audit = masks_for(observations[:3], np.vstack([rim, points[1:]]), target)
    assert masks[0].all()
    assert audit["source_views"][0]["thin_structure_points"] == len(rim)


@pytest.mark.parametrize("fringe_limit", [100., .1])
@pytest.mark.parametrize("use_fused_target", [False, True])
def test_registered_scene_filters_before_fusion_preserves_raw_and_archives_evidence(tmp_path, monkeypatch, fringe_limit, use_fused_target):
    from real_nero_grasp.visualization import get_o3d
    o3d = get_o3d()
    from real_nero_grasp.table_reference import build_table_reference
    x, y = np.meshgrid(np.linspace(-.6, -.4, 30), np.linspace(-.1, .1, 30))
    table = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    target = np.array([[-.5 + dx, 0., .025] for dx in np.linspace(-.01, .01, 6)])
    ghost = np.array([[-.45 + dx, .03 + dy, .25] for dx in [-.004, 0, .004] for dy in [-.004, 0, .004]])
    hashes = {}
    initial_T = None
    for name, camera_x in zip(["initial", "center", "side1"], [-.56, -.5, -.44]):
        folder = tmp_path / "multiview_raw" / name
        T = np.eye(4);T[:3, :3] = np.diag([1., -1., -1.]);T[:3, 3] = [camera_x, 0, .5]
        obs = observation(folder, T)
        if name == "center":
            for point in ghost:
                obs = set_surface(folder, obs, point, .25)
        if name == "initial":
            initial_T = T
        metadata = json.loads((folder / "metadata.json").read_text())
        metadata.update(view_label=name, capture_source_dir=str(folder))
        (folder / "metadata.json").write_text(json.dumps(metadata))
        obstacles = np.vstack([table, ghost]) if name == "center" else table
        for kind, pts in [("scene", np.vstack([obstacles, target])), ("obstacle", obstacles), ("target", target)]:
            cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts));cloud.paint_uniform_color([.2, .4, .6])
            file = folder / f"{kind}_base.ply";o3d.io.write_point_cloud(str(file), cloud)
            hashes[file] = hashlib.sha256(file.read_bytes()).hexdigest()
    args = NS(active_view=True, active_side_view_count=1, table_z=0., motion_self_filter=False,
              motion_gripper_fringe_filter=True, motion_compact_noise_filter=True,
              motion_gripper_fringe_distance_px=fringe_limit,
              grasp_movable_contact_classes=["potato"], scene_voxel_size=.004,
              save_dir=str(tmp_path), _pointcloud_diagnostic_dir=str(tmp_path / "diagnostics"))
    output = tmp_path / "table_reference"
    fused_options = {}
    if use_fused_target:
        fused_options = dict(planning_target_camera=(target - initial_T[:3, 3]) @ initial_T[:3, :3],
                             planning_target_colors=np.tile([.7, .2, .1], (len(target), 1)))
    report_path = build_table_reference(args, tmp_path, initial_T, output, **fused_options)
    report = json.loads(Path(report_path).read_text())
    assert sum(row["obstacle_removed_points"] for row in report["gripper_fringe_filter"]["source_views"]) == 9
    if fringe_limit < 1.:
        assert report["gripper_fringe_filter"]["multiview_residual"]["removed_points"] > 0
        assert sum(row["residual_additional_removed_points"] for row in report["gripper_fringe_filter"]["source_views"]) == 18
    with np.load(output / "gripper_fringe_removed.npz") as data:
        assert len(data["center"]) == 9
    with np.load(output / "registered_scene.npz") as data:
        assert data["map_hard_environment_base"][:, 2].max() < .01
        assert data["map_movable_contact_base"].shape[1] == 3
        assert len(data["map_view_support"]) == len(data["map_voxel_keys"])
        if use_fused_target:
            np.testing.assert_allclose(data["map_target_base"], target, atol=1e-7)
            expected_camera = fused_options["planning_target_camera"]
            for p, rgb in zip(expected_camera, fused_options["planning_target_colors"]):
                distances = np.linalg.norm(data["scene_points"] - p, axis=1)
                closest = distances.argmin()
                assert distances[closest] < 1e-7
                np.testing.assert_allclose(data["scene_colors"][closest], rgb, atol=1e-7)
    for path, digest in hashes.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    archived = tmp_path / "diagnostics" / "fusion_registered" / tmp_path.name
    assert {p.name for p in archived.iterdir()} == {"table_reference_report.json", "registered_scene.npz", "gripper_fringe_removed.npz"}
    from real_nero_grasp import planning_process
    from real_nero_grasp.table_reference import prepare_table_referenced_scene
    def worker_reply(operation, payload, parent_args):
        assert operation == "physical_table_reference"
        assert "_pointcloud_diagnostic_dir" not in payload["config"]
        np.testing.assert_array_equal(payload["planning_target_camera"], target)
        assert "planning_target_colors" in payload
        return dict(ok=True, report=report_path)
    monkeypatch.setattr(planning_process, "checked_request", worker_reply)
    args._pointcloud_diagnostic_dir = str(tmp_path / "parent_diagnostics")
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(target))
    prepared = prepare_table_referenced_scene(args, cloud, cloud, initial_T, tmp_path)
    assert len(prepared[-1].hard_environment_base) > 0
    assert (tmp_path / "parent_diagnostics" / "fusion_registered" / tmp_path.name / "registered_scene.npz").is_file()
    from tools.render_pointcloud_diagnostics import registered_payload
    import base64
    group = registered_payload(archived, 10000)
    stage = group["stages"][-1]
    assert stage["count"] == 9
    rows = np.frombuffer(base64.b64decode(stage["data"]), dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
    with np.load(output / "registered_scene.npz") as data:
        T = data["T_base_camera"]
    np.testing.assert_allclose(rows["xyz"] @ T[:3, :3].T + T[:3, 3], ghost, atol=1e-7)


def test_cli_filter_requires_registration_and_valid_margins(monkeypatch):
    from real_nero_grasp.cli import parse_args
    base = ["runner", "--calib-json", "unused.json", "--motion-gripper-fringe-filter"]
    monkeypatch.setattr(sys, "argv", base)
    with pytest.raises(SystemExit):
        parse_args()
    valid = base + ["--active-view", "--grasp-table-reference-z", "0"]
    monkeypatch.setattr(sys, "argv", valid)
    assert parse_args().motion_gripper_fringe_filter
    monkeypatch.setattr(sys, "argv", valid + ["--motion-gripper-fringe-free-depth-margin", ".005"])
    with pytest.raises(SystemExit):
        parse_args()


def compact_component(inputs):
    folders, observations, _, target = inputs
    x, y = np.meshgrid(np.arange(5) * .006 - .012, np.arange(5) * .006 - .012)
    ghost = np.c_[x.ravel(), y.ravel(), np.full(x.size, .25)]
    source_depth = np.load(folders[0] / "depth_m.npy")
    source_depth[23:42, 30:51] = .25
    np.save(folders[0] / "depth_m.npy", source_depth)
    observations[0] = load_observation(folders[0], observations[0]["transform"], "0")
    points = np.vstack([ghost, [.3, .2, 0.]])
    fringe = np.r_[np.ones(len(ghost), bool), False]
    return folders, observations, points, target, fringe


def test_compact_consensus_closes_unknown_edge_after_majority_two_view_evidence(inputs):
    folders, observations, points, target, fringe = compact_component(inputs)
    # One entire edge row is a depth hole in one view, so pointwise rejection
    # leaves five points even though 80% of the detached patch is contradicted.
    uv, _, _ = project(points[:25], observations[1])
    depth = np.load(folders[1] / "depth_m.npy")
    u, v = uv[-5:].T;depth[v, u] = 0.
    np.save(folders[1] / "depth_m.npy", depth)
    observations[1] = load_observation(folders[1], observations[1]["transform"], "1")
    original = points.copy()
    strict, _ = masks_for(observations[:3], points, target)
    assert strict[0][:25].sum() == 5
    masks, audit = masks_for(observations[:3], points, target, table_plane=[0., 0., 1., 0.])
    assert not masks[0][:25].any() and masks[0][-1]
    assert audit["component_consensus"]["removed_components"] == 1
    assert audit["source_views"][0]["component_additional_removed_points"] == 5
    np.testing.assert_array_equal(points, original)


@pytest.mark.parametrize("kind", ["target", "low_table", "insufficient_free", "outside_fringe", "duplicate_poses"])
def test_component_cleanup_keeps_protected_or_unproven_surfaces(inputs, kind):
    _, observations, points, target, fringe = compact_component(inputs)
    plane = [0., 0., 1., 0.]
    if kind == "target":
        target = points[12:13]
    elif kind == "low_table":
        # Z alone is not a height above an inclined physical tabletop.
        plane = [0., .1, 1., -.24]
    elif kind == "insufficient_free":
        observations[1]["stable"][:] = False
    elif kind == "outside_fringe":
        fringe[:15] = False
    elif kind == "duplicate_poses":
        observations[2] = observations[1]
    keep, _ = component_consensus_keep_mask(points, observations[:3], target, plane, fringe)
    assert keep.all()


def test_component_cleanup_preserves_coherent_real_surface_even_with_two_free_views(inputs):
    folders, observations, points, target, fringe = compact_component(inputs)
    # A coherent edge has support in a second pose. Other poses may miss its
    # silhouette, but a supported part must protect this real compact object.
    uv, _, _ = project(points[20:25], observations[1]);u, v = uv.T
    depth = np.load(folders[1] / "depth_m.npy")
    depth[v[0]-1:v[0]+2, u.min()-1:u.max()+2] = .25
    np.save(folders[1] / "depth_m.npy", depth)
    observations[1] = load_observation(folders[1], observations[1]["transform"], "1")
    keep, audit = component_consensus_keep_mask(points, observations, target, [0., 0., 1., 0.], fringe)
    assert keep.all()
    assert any(row.get("reason") == "coherent_multiview_surface" for row in audit["components"])


def test_component_cleanup_never_severs_table_connected_or_linear_structure(inputs):
    _, observations, points, target, fringe = compact_component(inputs)
    bridge = np.c_[np.zeros(14), np.zeros(14), np.linspace(.02, .25, 14)]
    connected = np.vstack([points, bridge])
    keep, audit = component_consensus_keep_mask(connected, observations[:3], target,
        [0., 0., 1., 0.], np.r_[fringe, np.ones(len(bridge), bool)])
    assert keep.all()
    assert any(row.get("reason") == "table_connected_or_low_surface" for row in audit["components"])
    wire = np.c_[np.linspace(-.06, .06, 21), np.zeros(21), np.full(21, .25)]
    keep, audit = component_consensus_keep_mask(np.vstack([wire, points[-1:]]), observations[:3],
        target, [0., 0., 1., 0.], np.r_[np.ones(len(wire), bool), False])
    assert keep.all()
    assert any(row.get("reason") == "continuous_thin_structure" for row in audit["components"])


def test_component_target_guard_uses_every_raw_point_not_only_voxel_representative(inputs):
    _, observations, _, _, _ = compact_component(inputs)
    x, y = np.meshgrid(np.arange(5) * .006 - .023, np.arange(5) * .006 - .023)
    patch = np.c_[x.ravel(), y.ravel(), np.full(x.size, .251)]
    inside_same_cell = np.array([[.004, .004, .254]])
    target = np.array([[.018, .004, .254]])
    points = np.vstack([patch, inside_same_cell, [.3, .2, 0.]])
    keep, audit = component_consensus_keep_mask(points, observations[:3], target,
        [0., 0., 1., 0.], np.r_[np.ones(len(points)-1, bool), False])
    assert keep.all()
    assert any(row.get("reason") == "near_target" for row in audit["components"])


def test_component_cleanup_refuses_empty_map_and_respects_configured_depth_margin(inputs):
    _, observations, points, target, fringe = compact_component(inputs)
    keep, audit = component_consensus_keep_mask(points[:25], observations[:3], target,
        [0., 0., 1., 0.], fringe[:25])
    assert keep.all() and audit["all_removal_refused"]
    keep, _ = component_consensus_keep_mask(points, observations[:3], target,
        [0., 0., 1., 0.], fringe, free_depth_margin=.30)
    assert keep.all()
