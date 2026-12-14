from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from real_nero_grasp.table_reference import fit_table_reference


def test_movable_contact_tags_follow_registered_depth_and_keep_mixed_voxels(tmp_path):
    import cv2
    from real_nero_grasp.table_reference import _registered_movable_occupancy, _tag_movable_contact_points
    from real_nero_grasp.types import DynamicEnvironmentMap

    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[4, 4] = 255
    cv2.imwrite(str(tmp_path / "movable_contact_mask.png"), mask)
    np.save(tmp_path / "depth_m.npy", np.full((8, 8), 0.3, dtype=np.float32))
    registration = np.eye(4)
    registration[:3, 3] = [.02, -.01, .01]
    metadata = dict(T_base_camera=np.eye(4).tolist(), intrinsics=dict(fx=100, fy=100, cx=4, cy=4))
    points = np.array([[.001, .001, .301], [.014, .001, .301], [.001, .001, .33]]) + registration[:3, 3]
    tags = _tag_movable_contact_points(points, tmp_path, metadata, registration, .005)
    np.testing.assert_array_equal(tags, [255, 0, 0])
    environment = DynamicEnvironmentMap(points[:2], points[2:])
    views = [(points, tags)]
    np.testing.assert_allclose(_registered_movable_occupancy(environment, views, 0), points[:1])
    assert not len(_registered_movable_occupancy(environment, views, .308))
    weak_view = (points[:1] + .0001, np.array([127], dtype=np.uint8))
    assert not len(_registered_movable_occupancy(environment, [weak_view], 0))
    np.testing.assert_allclose(_registered_movable_occupancy(environment, [*views, weak_view], 0), points[:1])
    views.append((points[:1] + .0001, np.zeros(1, dtype=np.uint8)))
    assert not len(_registered_movable_occupancy(environment, views, 0))


def scene(tilt_deg=3., height=.020):
    x, y = np.meshgrid(np.linspace(-.70, -.30, 45), np.linspace(-.20, .20, 40))
    table = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    obstacle = np.array([[-.50, 0, .03], [-.46, .02, .06]])
    rotation = Rotation.from_euler("xy", [tilt_deg, .5], degrees=True).as_matrix()
    points = np.vstack([table, obstacle]) @ rotation.T + [0, 0, height]
    return points, len(table)


@pytest.mark.parametrize("tilt_deg", [3., 5.1])
def test_confirmed_plane_corrects_scene_rigidly_without_deleting_obstacles(tilt_deg):
    points, table_count = scene(tilt_deg)
    transform, report = fit_table_reference(points, [-.5, 0], 0.)
    corrected = points @ transform[:3, :3].T + transform[:3, 3]
    assert corrected.shape == points.shape
    np.testing.assert_allclose(corrected[:table_count, 2], 0, atol=1e-6)
    np.testing.assert_allclose(corrected[table_count:, 2], [.03, .06], atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(corrected[0] - corrected[-1]),
                               np.linalg.norm(points[0] - points[-1]), atol=1e-12)
    assert report["points_deleted_by_registration"] == 0
    assert report["physical_reference_z_m"] == 0.
    assert report["plane_fit_rms_m"] < 1e-6
    assert report["inlier_ratio"] > .99
    assert report["max_correction_tilt_deg"] == 6.


@pytest.mark.parametrize('reference_z', [-.008,.015])
def test_nonzero_physical_reference_is_not_silently_replaced_with_zero(reference_z):
    points, count = scene(height=.010)
    transform, _ = fit_table_reference(points, [-.5, 0], reference_z)
    corrected = points @ transform[:3, :3].T + transform[:3, 3]
    np.testing.assert_allclose(corrected[:count, 2], reference_z, atol=1e-6)


@pytest.mark.parametrize("tilt,height,reason", [(6.1, .020, "tilt"), (9., .020, "tilt"), (0., .050, "envelope")])
def test_unsupported_table_geometry_is_rejected(tilt, height, reason):
    with pytest.raises(ValueError, match=reason):
        fit_table_reference(scene(tilt, height)[0], [-.5, 0], 0.)


def test_insufficient_or_narrow_plane_is_rejected():
    with pytest.raises(ValueError, match="Insufficient"):
        fit_table_reference(np.zeros((10, 3)), [0, 0], 0.)
    narrow = np.c_[np.linspace(-.7, -.3, 1000), np.zeros(1000), np.zeros(1000)]
    # Avoid RANSAC on perfectly collinear points by giving a 2 mm wide strip.
    narrow[:, 1] = np.sin(np.arange(1000)) * .001
    with pytest.raises(ValueError, match="too narrow"):
        fit_table_reference(narrow, [-.5, 0], 0.)


@pytest.mark.parametrize("rows,clutter_count,accepted", [
    (25, 600, True),   # 500 inliers, below 60%
    (12, 160, True),   # 240 inliers, exactly 60%
    (12, 250, False),  # 240 inliers, below 60%
])
def test_table_support_accepts_inlier_count_or_ratio(rows, clutter_count, accepted):
    x, y = np.meshgrid(np.linspace(-.20, .20, 20), np.linspace(-.20, .20, rows))
    table = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    clutter = np.random.default_rng(37).uniform(
        [-.20, -.20, .025], [.20, .20, .090], size=(clutter_count, 3)
    )
    points = np.vstack([table, clutter])
    if not accepted:
        with pytest.raises(ValueError, match="insufficient table support"):
            fit_table_reference(points, [0., 0.], 0.)
        return
    _, report = fit_table_reference(points, [0., 0.], 0.)
    assert report["inliers"] == len(table)
    assert report["inlier_ratio"] == pytest.approx(len(table) / len(points))


def test_table_reference_is_opt_in_cli(monkeypatch):
    from real_nero_grasp.cli import parse_args
    monkeypatch.setattr("sys.argv", ["runner", "--calib-json", "unused.json"])
    assert parse_args().grasp_table_reference_z is None


@pytest.mark.parametrize("extra, expected", [
    ([], (-.008, None)),
    (["--active-view", "--table-workspace-crop"], (-.008, -.008)),
    (["--active-view", "--table-workspace-crop", "--table-z", "0"], (0., 0.)),
])
def test_orbbec_table_height_shared_by_workspace_and_guard(monkeypatch, extra, expected):
    from real_nero_grasp.cli import parse_args
    monkeypatch.setattr("sys.argv", ["runner", "--config", "config/pipeline_orbbec.yaml", *extra])
    args = parse_args()
    assert (args.table_z, args.grasp_table_reference_z) == expected


def test_reference_requires_active_centered_observations(tmp_path):
    from real_nero_grasp.table_reference import build_table_reference
    with pytest.raises(ValueError, match="target-centered"):
        build_table_reference(SimpleNamespace(active_view=False),
                              tmp_path, np.eye(4), tmp_path / "output")


def test_multiview_requires_side_archives_instead_of_silently_using_center_only(tmp_path):
    import json
    from real_nero_grasp.table_reference import build_table_reference
    for name in ("initial", "center"):
        folder = tmp_path / "multiview_raw" / name
        folder.mkdir(parents=True)
        (folder / "metadata.json").write_text(json.dumps(dict(view_label=name)))
    args = SimpleNamespace(active_view=True, active_side_view_count=1,
                           grasp_table_reference_z=0., table_z=0.)
    with pytest.raises(ValueError, match="archived side"):
        build_table_reference(args, tmp_path, np.eye(4), tmp_path / "output")


@pytest.mark.parametrize("strategy,side_labels", [
    ("probabilistic_nbv", ()),
    ("probabilistic_nbv", ("nbv_4", "nbv_7")),
    ("sim_evidence_nbv", ()),
    ("sim_evidence_nbv", ("nbv_4", "nbv_7")),
    ("sim_evidence_nbv", ("center", "side1")),
])
def test_direct_observations_use_initial_as_the_physical_table_anchor(tmp_path, monkeypatch, side_labels, strategy):
    import json
    import open3d as o3d
    from real_nero_grasp.cli import parse_args
    from real_nero_grasp.multiview_archive import save_unfused_view, update_unfused_view
    from real_nero_grasp.planning_process import close_planning_process
    from real_nero_grasp.table_reference import prepare_table_referenced_scene
    from real_nero_grasp.types import PlanNotExecutable

    monkeypatch.setattr("sys.argv", ["runner", "--calib-json", "unused.json", "--active-view",
                                    "--active-view-strategy", strategy])
    args = parse_args()
    args.grasp_table_reference_z = args.table_z = 0.
    args.grasp_required_view_count = 1 + len(side_labels)
    args.save_dir = str(tmp_path / "run")
    tx, ty = np.meshgrid(np.linspace(-.70, -.30, 45), np.linspace(-.20, .20, 40))
    table = np.c_[tx.ravel(), ty.ravel(), np.zeros(tx.size)]
    target = np.c_[np.linspace(-.52, -.48, 200), np.sin(np.arange(200))*.01,
                   .025 + np.cos(np.arange(200))*.005]
    camera = np.eye(4)
    camera[:3, 3] = [-.45, .03, .50]

    def cloud(points):
        return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points - camera[:3, 3]))

    for index, name in enumerate(("initial", *side_labels)):
        offset = np.array([0, 0, .018 + .002 * index])
        obstacle = table + offset
        target_i = target + offset
        archive = save_unfused_view(
            tmp_path / "capture", name, cloud(target_i), cloud(np.vstack([obstacle, target_i])),
            camera, obstacle_cloud=cloud(obstacle), args=args,
        )
        assert archive is not None
        update_unfused_view(archive, fusion_used=True)
    local_target = cloud(target + [0, 0, .018])
    previews = []
    args._nbv_workspace_preview = ((tmp_path / "capture").resolve(), lambda *data: previews.append(data))
    close_planning_process()
    try:
        prepared = prepare_table_referenced_scene(
            args, local_target, cloud(table), camera, tmp_path / "capture")
        _, _, registered_camera, _, _, environment = prepared
        np.testing.assert_allclose(registered_camera[:3, 3], camera[:3, 3] - [0, 0, .018], atol=1e-6)
        assert tuple(name.split("_capture_")[0] for name in environment.source_view_names) == (
            "initial", *side_labels)
        report = json.loads((tmp_path / "capture/table_reference/table_reference_report.json").read_text())
        assert report["anchor_view"] == "initial"
        assert all(row["anchor_applied"] for row in report["views"][1:])
        preview, = previews
        assert preview[0] is prepared[0] and preview[1] is prepared[4]
        np.testing.assert_array_equal(preview[2], registered_camera)
        assert not hasattr(args, "_nbv_workspace_preview")
        if not side_labels:
            args.grasp_required_view_count = 3
            with pytest.raises(PlanNotExecutable, match="needs 3 accepted views"):
                prepare_table_referenced_scene(args, local_target, cloud(table), camera, tmp_path / "capture")
    finally:
        close_planning_process()


def test_legacy_table_reference_still_requires_center(tmp_path):
    import json
    from real_nero_grasp.table_reference import build_table_reference

    archive = tmp_path / "multiview_raw" / "initial"
    archive.mkdir(parents=True)
    (archive / "metadata.json").write_text(json.dumps({"view_label": "initial", "archive_status": "complete"}))
    args = SimpleNamespace(active_view=True, active_view_strategy="legacy", table_z=0., grasp_table_reference_z=0.)
    with pytest.raises(ValueError, match="needs initial and centered raw archives"):
        build_table_reference(args, tmp_path, np.eye(4), tmp_path / "output")


@pytest.mark.parametrize("side_labels,side_height,expected_error", [
    ((), .034, None), (("side1",), .034, None),
    (("side1", "side1"), .034, None),
    (("side1",), .060, "Table height correction"),
])
def test_worker_registers_target_and_all_obstacles_and_preserves_raw_archives(
    tmp_path, monkeypatch, side_labels, side_height, expected_error,
):
    import hashlib
    import json
    import open3d as o3d
    from real_nero_grasp import planning_process
    from real_nero_grasp.cli import parse_args
    from real_nero_grasp.table_reference import prepare_table_referenced_scene
    monkeypatch.setattr("sys.argv", ["runner", "--calib-json", "unused.json"])
    args = parse_args()
    args.active_view, args.active_side_view_count = True, int(bool(side_labels))
    args.grasp_table_reference_z = args.table_z = 0.
    args.save_dir = str(tmp_path / "run")
    tx, ty = np.meshgrid(np.linspace(-.70, -.30, 45), np.linspace(-.20, .20, 40))
    table = np.c_[tx.ravel(), ty.ravel(), np.zeros(tx.size)]
    gx, gy, gz = np.meshgrid(np.linspace(-.43, -.40, 8), np.linspace(.08, .11, 8),
                             np.linspace(.04, .07, 8))
    cube = np.c_[gx.ravel(), gy.ravel(), gz.ravel()]
    target = np.c_[np.linspace(-.52, -.48, 200), np.sin(np.arange(200))*.01,
                   .025 + np.cos(np.arange(200))*.005]
    original_files = []
    source_target = source_scene = None
    def cloud(points):
        return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    observations = [("initial", 1., .015), ("center", 5.1, .022)]
    observations += [(name, 3.5 - i, side_height + .002 * i) for i, name in enumerate(side_labels)]
    for index, (name, angle, offset) in enumerate(observations):
        folder = tmp_path / "capture" / "multiview_raw" / f"{name}_{index}"
        folder.mkdir(parents=True)
        metadata = folder / "metadata.json"
        metadata.write_text(json.dumps(dict(
            view_label=name,
            status=dict(fusion_used=name != "initial" and not (len(side_labels) > 1 and index == len(observations) - 1)),
        )))
        original_files.append((metadata, hashlib.sha256(metadata.read_bytes()).hexdigest()))
        rotation = Rotation.from_euler("x", angle, degrees=True).as_matrix()
        view_cube = cube + ([.01 * (index - 2), -.10, .020 * (index - 1)]
                            if name.startswith("side") else [0, 0, 0])
        for kind, truth in (("scene", np.vstack([table, view_cube, target])),
                             ("target", target), ("obstacle", np.vstack([table, view_cube]))):
            points = truth @ rotation.T + [0, 0, offset]
            path = folder / f"{kind}_base.ply"
            o3d.io.write_point_cloud(str(path), cloud(points))
            original_files.append((path, hashlib.sha256(path.read_bytes()).hexdigest()))
            if name == "center":
                if kind == "target": source_target = cloud(points)
                if kind == "scene": source_scene = cloud(points)
    # The caller's fused target already passed its own view gates. Its local
    # coordinates and side-view contribution must survive absolute registration.
    expected_z = target[:, 2]
    if side_labels:
        source_target += cloud(np.asarray(source_target.points)[:40] + [.01, 0, 0])
        expected_z = np.r_[expected_z, target[:40, 2]]
    local_target = np.asarray(source_target.points).copy()
    planning_process.close_planning_process()
    try:
        if expected_error:
            from real_nero_grasp.types import PlanNotExecutable
            with pytest.raises(PlanNotExecutable, match=expected_error):
                prepare_table_referenced_scene(args, source_target, source_scene, np.eye(4), tmp_path / "capture")
            return
        result = prepare_table_referenced_scene(args, source_target, source_scene, np.eye(4), tmp_path / "capture")
        target_out, _, transform, motion_scene, _, environment = result
        assert target_out is source_target
        measured_target = np.asarray(target_out.points) @ transform[:3, :3].T + transform[:3, 3]
        np.testing.assert_array_equal(np.asarray(target_out.points), local_target)
        np.testing.assert_allclose(measured_target[:, 2], expected_z, atol=1e-6)
        assert len(motion_scene.points) == len(observations) * (len(table) + len(cube) + len(target))
        assert environment.source_view_names[:2] == ("initial", "center")
        assert len(set(environment.source_view_names)) == len(observations)
        assert np.max(environment.hard_environment_base[:, 2]) > .065  # the cube remains
        if side_labels:
            assert np.max(environment.hard_environment_base[:, 2]) > .085  # side-only obstacle remains
        if len(side_labels) > 1:
            assert np.max(environment.hard_environment_base[:, 2]) > .105  # rejected retry's obstacle remains
        for path, digest in original_files:
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        assert (tmp_path / "capture/table_reference/table_reference_report.json").is_file()
        report = json.loads((tmp_path / "capture/table_reference/table_reference_report.json").read_text())
        for view in report["views"][2:]:
            assert view["center_anchor_applied"]
            assert view["height_at_target_m"] > .030
            assert abs(view["residual_height_before_m"]) < .015
    finally:
        planning_process.close_planning_process()
