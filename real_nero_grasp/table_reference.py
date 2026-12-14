"""Register a centered grasp scene to a caller-confirmed physical table plane.

This is opt-in observation registration. Robot FK, hand-eye files and collision
clearances stay independent of the correction. No points are removed as table.
"""

import json
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
from .table_plane import TablePlane
from .table_workspace import (enabled as table_workspace_enabled, initialize as initialize_table_workspace,
                              keep_mask as table_workspace_keep_mask, validate_target as validate_workspace_target,
                              crop_cloud as crop_table_cloud)


def fit_table_reference(points, center_xy, reference_z, *, reference_plane=None, min_points=500,
                        max_tilt_deg=6., max_height_shift=.030):
    """Fit a tabletop supported by an absolute inlier count or a dominant share of the ROI."""
    import open3d as o3d
    points = np.asarray(points, float).reshape(-1, 3)
    center_xy = np.asarray(center_xy, float).reshape(2)
    reference_z = float(reference_z)
    if not np.isfinite(reference_z) or not np.isfinite(center_xy).all():
        raise ValueError("Physical table reference must be finite")
    reference_plane = reference_plane or TablePlane.from_table_z(reference_z)
    ref_height = float(reference_plane.z_at(center_xy))
    roi = (np.isfinite(points).all(axis=1)
           & (np.linalg.norm(points[:, :2] - center_xy, axis=1) < .30)
           & (np.abs(points[:, 2] - ref_height) < .10))
    local = points[roi]
    ransac_points = 3
    if len(local) < ransac_points:
        raise ValueError("Insufficient measured table points for physical reference")
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(local))
    o3d.utility.random.seed(0)
    plane, indices = cloud.segment_plane(.0025, ransac_points, 500)
    if len(indices) < ransac_points:
        raise ValueError("Insufficient measured table inliers for physical reference")
    n, d = np.array(plane[:3]), float(plane[3])
    if n[2] < 0:
        n, d = -n, -d
    tilt = float(np.rad2deg(np.arccos(np.clip(n @ reference_plane.normal, -1, 1))))
    if tilt > max_tilt_deg or n[2] <= 0:
        raise ValueError(f"Table normal tilt {tilt:.2f}deg exceeds {max_tilt_deg:.1f}deg")
    inlier_ratio = len(indices) / len(local)
    if len(indices) < min_points and inlier_ratio < .60:
        raise ValueError(
            f"Dominant plane has insufficient table support "
            f"({len(indices)}/{len(local)} inliers, {inlier_ratio:.1%}; "
            f"requires at least {min_points} inliers or 60%)"
        )
    inliers = local[indices]
    if np.linalg.eigvalsh(np.cov(inliers[:, :2], rowvar=False)).min() < .001:
        raise ValueError("Table support is too narrow to determine a stable plane")
    height = float(-(n[:2] @ center_xy + d) / n[2])
    if abs(height - ref_height) > max_height_shift:
        raise ValueError(f"Table height correction {(ref_height-height)*1000:.1f}mm exceeds envelope")
    axis = np.cross(n, reference_plane.normal)
    skew = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]],
                     [-axis[1], axis[0], 0]])
    rotation = np.eye(3) + skew + skew @ skew / (1. + n @ reference_plane.normal)
    source_pivot = np.r_[center_xy, height]
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = np.r_[center_xy, ref_height] - rotation @ source_pivot
    report = dict(plane=[*n.tolist(), d], roi_points=len(local), inliers=len(indices),
                  inlier_ratio=inlier_ratio,
                  plane_fit_rms_m=float(np.sqrt(np.mean((inliers @ n + d) ** 2))),
                  max_correction_tilt_deg=float(max_tilt_deg),
                  max_correction_height_shift_m=float(max_height_shift),
                  tilt_deg=tilt, height_at_target_m=height, physical_reference_z_m=ref_height,
                  reference_plane=reference_plane.to_list(),
                  T_registration=transform.tolist(), points_deleted_by_registration=0)
    return transform, report


def _tag_movable_contact_points(points, folder, metadata, registration, depth_tolerance):
    """Assign observed obstacle samples to an instance using the original RGB-D pixels."""
    import cv2

    mask_path = folder / "movable_contact_mask.png"
    depth_path = folder / "depth_m.npy"
    tagged = np.zeros(len(points), dtype=np.uint8)
    if not (mask_path.is_file() and depth_path.is_file() and metadata["intrinsics"]):
        return tagged
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    depth = np.load(depth_path, allow_pickle=False)
    if mask is None or mask.shape != depth.shape:
        return tagged
    intr = metadata["intrinsics"]
    T = registration @ np.asarray(metadata["T_base_camera"])
    camera = (points - T[:3, 3]) @ T[:3, :3]
    idx = np.flatnonzero(camera[:, 2] > 0)
    z = camera[idx, 2]
    u, v = np.rint(camera[idx, :2] / z[:, None] * [intr["fx"], intr["fy"]]
                   + [intr["cx"], intr["cy"]]).astype(int).T
    in_frame = (0 <= u) & (u < mask.shape[1]) & (0 <= v) & (v < mask.shape[0])
    u, v = u[in_frame], v[in_frame]
    measured = depth[v, u]
    depth_matches = (measured > 0) & (np.abs(measured - z[in_frame]) <= depth_tolerance)
    tagged[idx[in_frame]] = np.where(depth_matches, mask[v, u], 0)
    return tagged


def _registered_movable_occupancy(environment, views, reference):
    # Match occupancy indexing. A weak label needs a strong observation of
    # the same voxel. Any measured sample without a movable label keeps the guard.
    size = environment.voxel_size
    guarded, movable = set(), set()
    for points, tags in views:
        keys = np.floor(points.astype(np.float32).astype(np.float64) / size + 1e-5).astype(np.int64)
        above_table = (reference.signed_height(points) > size if isinstance(reference, TablePlane)
                       else points[:, 2] > reference + size)
        guarded.update(map(tuple, keys[~above_table | (tags == 0)]))
        movable.update(map(tuple, keys[above_table & (tags == 255)]))
    movable.difference_update(guarded)
    points = np.vstack([environment.hard_environment_base, environment.uncertain_environment_base])
    keys = np.floor(points.astype(np.float64) / size + 1e-5).astype(np.int64)
    return points[np.fromiter((tuple(key) in movable for key in keys), dtype=bool, count=len(keys))]


def _archive_fringe_diagnostics(args, output_dir, capture_name):
    root = getattr(args, "_pointcloud_diagnostic_dir", None)
    if not bool(getattr(args, "motion_gripper_fringe_filter", False)) or root is None:
        return
    import shutil
    destination = Path(root) / "fusion_registered" / capture_name
    try:
        destination.mkdir(parents=True, exist_ok=True)
        for filename in ("table_reference_report.json", "registered_scene.npz", "gripper_fringe_removed.npz"):
            shutil.copyfile(Path(output_dir) / filename, destination / filename)
    except OSError as exc:
        print(f"[cloud][diagnostics][warn] registered fringe audit not archived: {exc}")


def build_table_reference(args, capture_dir, T_base_camera, output_dir, *,
                          planning_target_camera=None, planning_target_colors=None):
    """Numerical worker entry: preserve raw archives and register ALL safety views."""
    import open3d as o3d
    from .pointcloud_fusion import fuse_dynamic_environment_clouds
    if not bool(getattr(args, "active_view", False)):
        raise ValueError("Physical table reference requires target-centered active observations")
    ref_plane = TablePlane.from_args(args)
    reference = float(ref_plane.z_at([0., 0.]))
    if getattr(args, "table_plane", None) is None and not np.isclose(float(args.table_z), reference, atol=1e-6):
        raise ValueError("Confirmed physical reference must match the configured table guard height")
    capture_dir, output_dir = Path(capture_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    entries = [(path.parent, json.loads(path.read_text()))
               for path in sorted((capture_dir / "multiview_raw").glob("*/metadata.json"))]
    strategy = getattr(args, "active_view_strategy", "legacy")
    # A clear object's extra observations may still come from the legacy
    # observer. Under sim_evidence_nbv, those views supplement the initial anchor.
    sim_evidence = strategy == "sim_evidence_nbv"
    direct = sim_evidence or (
        strategy == "probabilistic_nbv" and all(meta["view_label"] != "center" for _, meta in entries)
    )
    anchor_name = "initial" if direct else "center"
    anchors, sides = {}, []
    accepted_sides = 0
    for folder, meta in entries:
        name = meta["view_label"]
        if direct and meta.get("archive_status") != "complete":
            raise ValueError(f"Incomplete physical table reference archive: {name}")
        if name == "initial" or (name == "center" and not sim_evidence):
            if name in anchors:
                raise ValueError(f"Ambiguous archived view: {name}")
            anchors[name] = folder
        elif (direct and name.startswith("nbv_") and name[4:].isdigit()) or (
            not direct and name.startswith("side")
        ) or (
            sim_evidence and (name == "center" or name.startswith("side"))
        ):
            # A rejected side capture may be retried with the same label.
            # Keep every capture's obstacles, including rejected target views.
            sides.append((name, folder))
            accepted_sides += int(bool(meta.get("status", {}).get("fusion_used", False)))
        else:
            raise ValueError(f"Unsupported table reference observation label: {name}")
    if direct:
        if "initial" not in anchors:
            raise ValueError("Physical table reference needs the initial raw archive")
        required = int(getattr(args, "grasp_required_view_count", 0))
        if 1 + accepted_sides < required:
            raise ValueError(f"Physical table reference needs {required} accepted views; "
                             f"found {1 + accepted_sides} raw archives used for fusion")
        anchor_names = ("initial",)
    else:
        if set(anchors) != {"initial", "center"}:
            raise ValueError("Physical table reference needs initial and centered raw archives")
        if (int(args.active_side_view_count) > 0 and not sides
                and not (getattr(args, 'active_grasp_feedback', False)
                         and getattr(args, 'feedback_min_sides', 1) == 0)):
            raise ValueError("Physical multiview table reference needs archived side observations")
        anchor_names = ("initial", "center")
    views = [(name, anchors[name]) for name in anchor_names]
    views.extend((f"{name}_capture_{index}", folder)
                 for index, (name, folder) in enumerate(sides, start=1))
    scenes, obstacles, targets, corrections, reports = [], [], [], {}, []
    display_targets = []
    observation_metadata = []
    movable_views = []
    movable_classes = getattr(args, "grasp_movable_contact_classes", ())
    for name, folder in views:
        metadata = json.loads((folder / "metadata.json").read_text())
        clouds = [o3d.io.read_point_cloud(str(folder / f"{kind}_base.ply"))
                  for kind in ("scene", "obstacle", "target")]
        if any(not len(cloud.points) for cloud in clouds):
            raise ValueError(f"Missing/nonempty raw clouds required for view {name}")
        target = np.asarray(clouds[2].points).copy()
        if table_workspace_enabled(args) and getattr(args, "table_workspace_state", None) is None:
            initialize_table_workspace(clouds[0].points, target, args, source=name)
        before = float(np.median(target[:, 2]))
        self_removed = {}
        if bool(getattr(args, "motion_self_filter", True)) and metadata.get("capture_joints") is not None:
            from .collision import filter_motion_robot_self_points
            # The archive contains camera-masked observations, not the later
            # per-view 3D self-filtered map. Apply that same filter BEFORE
            # registration, with this capture's physical joint configuration.
            for index, kind in ((0, "scene"), (1, "obstacle")):
                keep = filter_motion_robot_self_points(
                    np.asarray(clouds[index].points), metadata["capture_joints"], args,
                    f"table_reference_{name}_{kind}", return_keep_mask=True)
                self_removed[kind] = int(np.count_nonzero(~keep))
                clouds[index] = clouds[index].select_by_index(np.flatnonzero(keep).tolist())
                if not len(clouds[index].points):
                    raise ValueError(f"Self filtering removed all {kind} points for {name}")
        side_view = name not in anchor_names
        anchor = corrections[anchor_name] if side_view else np.eye(4)
        for cloud in clouds:
            cloud.transform(anchor)
        fit_options = (
            dict(max_tilt_deg=float(getattr(args, "active_table_reg_max_tilt_deg", 5.)),
                 max_height_shift=float(getattr(args, "active_table_reg_max_height_shift", .015)))
            if side_view else {}
        )
        correction, report = fit_table_reference(
            clouds[1].points, np.median(np.asarray(clouds[2].points), axis=0)[:2],
            reference, reference_plane=ref_plane, **fit_options)
        for cloud in clouds:
            cloud.transform(correction)
        workspace_counts = {}
        if table_workspace_enabled(args):
            for index, kind in enumerate(("scene", "obstacle", "target")):
                points = np.asarray(clouds[index].points)
                keep = table_workspace_keep_mask(points, args, registered=True)
                if kind == "target":
                    validate_workspace_target(points, keep, args)
                if not keep.any():
                    raise ValueError(f"Table workspace removed all registered {kind} in {name}")
                workspace_counts[kind] = dict(input=len(points), kept=int(keep.sum()))
                clouds[index] = clouds[index].select_by_index(np.flatnonzero(keep).tolist())
        # The reference observation establishes the absolute table frame. Side observations
        # are bounded by their remaining error in that frame, not by applying
        # the absolute center budget to the sum of both corrections.
        residual_plane = np.asarray(report["plane"], dtype=float)
        raw_normal = anchor[:3, :3].T @ residual_plane[:3]
        raw_d = float(residual_plane[3] + residual_plane[:3] @ anchor[:3, 3])
        report.update(
            anchor_view=anchor_name,
            anchor_applied=side_view,
            anchor_transform=anchor.tolist(),
            residual_tilt_before_deg=report["tilt_deg"],
            residual_height_before_m=report["height_at_target_m"],
            plane=[*raw_normal.tolist(), raw_d],
            tilt_deg=float(np.rad2deg(np.arccos(np.clip(raw_normal @ ref_plane.normal, -1, 1)))),
            height_at_target_m=float(-(raw_normal[:2] @ np.median(target, axis=0)[:2] + raw_d) / raw_normal[2]),
            T_registration=(correction @ anchor).tolist(),
        )
        if not direct:
            report.update(center_anchor_applied=side_view, center_anchor_transform=anchor.tolist())
        scenes.append(clouds[0]); obstacles.append(clouds[1]); targets.append(np.asarray(clouds[2].points))
        display_targets.append(o3d.geometry.PointCloud(clouds[2]))
        corrections[name] = correction @ anchor
        report.update(view=name, source=str(folder), capture_source_dir=metadata.get("capture_source_dir"),
                      plane_fit_source="non_target_obstacle_cloud",
                      table_workspace_crop=workspace_counts,
                      robot_self_removed=self_removed,
                      robot_self_filter_applied=bool(self_removed),
                      target_median_z_before_m=before,
                      target_median_z_after_m=float(np.median(targets[-1][:, 2])))
        if movable_classes:
            points = np.asarray(clouds[1].points)
            movable = _tag_movable_contact_points(
                points, folder, metadata, corrections[name], float(args.scene_voxel_size))
            movable_views.append((points, movable))
            report["movable_contact_observations"] = int(np.count_nonzero(movable))
        reports.append(report)
        observation_metadata.append(metadata)
        print(f"[table-reference] {name}: measured_table={report['height_at_target_m']*1000:.1f}mm "
              f"reference={reference*1000:.1f}mm tilt_before={report['tilt_deg']:.2f}deg correction=applied; "
              f"anchor={anchor_name} anchor_applied={side_view} residual_height={report['residual_height_before_m']*1000:.1f}mm "
              f"residual_tilt={report['residual_tilt_before_deg']:.2f}deg; "
              f"fit_support={report['inlier_ratio']:.3f} rms={report['plane_fit_rms_m']*1000:.2f}mm; "
              "target and full obstacle cloud registered together")
    registered_camera = corrections[anchor_name] @ np.asarray(T_base_camera, float)
    if planning_target_camera is not None:
        current_target = np.asarray(planning_target_camera, dtype=float).reshape(-1, 3)
        if not len(current_target) or not np.isfinite(current_target).all():
            raise ValueError("Residual cleanup requires a finite nonempty current planning target")
        current_target = current_target @ registered_camera[:3, :3].T + registered_camera[:3, 3]
        current_target_colors = (np.empty((0, 3)) if planning_target_colors is None
                                 else np.asarray(planning_target_colors, dtype=float).reshape(-1, 3))
        if len(current_target_colors) not in (0, len(current_target)) or not np.isfinite(current_target_colors).all():
            raise ValueError("Current planning target colors must match its points")
        protection_source = "current_fused_planning_target"
    else:
        # Numerical callers without a fused target can use the verified anchor,
        # never a union that gives stale initial/failed-side targets immunity.
        current_target = targets[anchor_names.index(anchor_name)]
        protection_source = f"registered_{anchor_name}_target"
    fringe_report = dict(enabled=bool(getattr(args, "motion_gripper_fringe_filter", False)))
    if fringe_report["enabled"]:
        from .gripper_fringe import load_observation, filter_views
        observations = [load_observation(
            folder, corrections[name] @ np.asarray(metadata["T_base_camera"]), name,
            min_depth=float(getattr(args, "min_depth", .05)),
            max_depth=float(getattr(args, "max_depth", 1.5)))
            for (name, folder), metadata in zip(views, observation_metadata)]
        # Filter the original source rows of both consumers before occupancy
        # fusion, so removed returns cannot reappear in display/legacy routes.
        source_points = [np.vstack([np.asarray(scene.points), np.asarray(obstacle.points)])
                         for scene, obstacle in zip(scenes, obstacles)]
        masks, audit = filter_views(
            source_points, observations, np.vstack(targets),
            fringe_px=float(getattr(args, "motion_gripper_fringe_distance_px", 100.)),
            max_camera_depth=float(getattr(args, "motion_gripper_fringe_max_depth", .350)),
            free_depth_margin=float(getattr(args, "motion_gripper_fringe_free_depth_margin", .030)),
            table_plane=ref_plane.to_list(),
            multiview_residual=bool(getattr(args, "motion_multiview_residual_filter", True)),
            residual_target_base=current_target)
        fringe_report.update(audit)
        fringe_report["residual_target_protection_source"] = protection_source
        fringe_report["residual_protected_target_points"] = len(current_target)
        removed_arrays = {}
        for index, (mask, row) in enumerate(zip(masks, audit["source_views"])):
            split = len(scenes[index].points)
            scene_keep, obstacle_keep = mask[:split], mask[split:]
            name, _ = views[index]
            row.update(view=name, scene_removed_points=int((~scene_keep).sum()),
                       obstacle_removed_points=int((~obstacle_keep).sum()))
            removed_arrays[name] = np.asarray(obstacles[index].points)[~obstacle_keep]
            scenes[index] = scenes[index].select_by_index(np.flatnonzero(scene_keep).tolist())
            obstacles[index] = obstacles[index].select_by_index(np.flatnonzero(obstacle_keep).tolist())
            if movable_classes:
                points, tags = movable_views[index]
                movable_views[index] = points[obstacle_keep], tags[obstacle_keep]
        fringe_report["registered_observations"] = [dict(
            view=name, T_base_camera=(corrections[name] @ np.asarray(metadata["T_base_camera"])).tolist(),
            capture_source_dir=metadata.get("capture_source_dir"))
            for (name, _), metadata in zip(views, observation_metadata)]
        np.savez_compressed(output_dir / "gripper_fringe_removed.npz", **removed_arrays)
        print("[table-reference][gripper-fringe] "
              f"pose_groups={len(audit['pose_groups'])} "
              f"removed_obstacle_points={sum(row['obstacle_removed_points'] for row in audit['source_views'])} "
              f"component_rejected={audit['component_consensus']['removed_components']} "
              f"component_additional_source_rows={sum(row.get('component_additional_removed_points', 0) for row in audit['source_views'])} "
              f"multiview_residual_additional_rows={sum(row.get('residual_additional_removed_points', 0) for row in audit['source_views'])} "
              "target/table/structure_guards=on")
    if table_workspace_enabled(args):
        args.table_workspace_registered = True
    environment = fuse_dynamic_environment_clouds(
        [name for name, _ in views], obstacles, args,
        target_base=current_target if planning_target_camera is not None else np.vstack(targets),
        target_center_base=np.median(targets[0], axis=0),
        map_id="physical_table_reference", generation=2)
    if movable_classes:
        movable = _registered_movable_occupancy(environment, movable_views, ref_plane)
        environment = replace(environment, movable_contact_base=movable)
        print(f"[table-reference][movable-contact] eligible_voxels={len(movable)} classes={list(movable_classes)}")
    world_scene = o3d.geometry.PointCloud()
    world_obstacles = o3d.geometry.PointCloud()
    for scene, obstacle in zip(scenes, obstacles):
        world_scene += scene
        world_obstacles += obstacle
    if (bool(getattr(args, "motion_compact_noise_filter", False))
            or table_workspace_enabled(args) or fringe_report["enabled"]):
        # Display and legacy consumers must see the same occupancy as planning.
        # Raw per-view XYZ/RGB archives are kept untouched for later review.
        from scipy.spatial import cKDTree
        raw_points = np.asarray(world_obstacles.points)
        raw_colors = np.asarray(world_obstacles.colors)
        occupancy = np.vstack([environment.hard_environment_base, environment.uncertain_environment_base])
        colors = raw_colors[cKDTree(raw_points).query(occupancy)[1]] if len(raw_colors) else None
        world_obstacles = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(occupancy.astype(float)))
        if colors is not None:
            world_obstacles.colors = o3d.utility.Vector3dVector(colors)
        world_scene = o3d.geometry.PointCloud(world_obstacles)
        if planning_target_camera is not None:
            # Display the same current target used by the planner instead of
            # reintroducing old raw target positions into the cleaned preview.
            current_cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(current_target))
            if len(current_target_colors):
                current_cloud.colors = o3d.utility.Vector3dVector(current_target_colors)
            else:
                # Legacy numerical callers can omit colors. Keep the preview
                # colored using measured source RGB rather than dropping all
                # environment colors when combining point clouds.
                raw_target = np.vstack([np.asarray(cloud.points) for cloud in display_targets])
                raw_colors = np.vstack([np.asarray(cloud.colors) for cloud in display_targets])
                if len(raw_colors) == len(raw_target):
                    current_cloud.colors = o3d.utility.Vector3dVector(raw_colors[cKDTree(raw_target).query(current_target)[1]])
            world_scene += current_cloud
        else:
            for target in display_targets:
                world_scene += target
    world_scene.transform(np.linalg.inv(registered_camera))
    world_obstacles.transform(np.linalg.inv(registered_camera))
    arrays = dict(T_base_camera=registered_camera,
                  scene_points=np.asarray(world_scene.points), scene_colors=np.asarray(world_scene.colors),
                  environment_points=np.asarray(world_obstacles.points),
                  environment_colors=np.asarray(world_obstacles.colors))
    map_metadata = {}
    for field in fields(environment):
        value = getattr(environment, field.name)
        if isinstance(value, np.ndarray):
            arrays["map_" + field.name] = value
        else:
            map_metadata[field.name] = value
    np.savez_compressed(output_dir / "registered_scene.npz", **arrays)
    report = dict(reference_is_caller_confirmed=True, physical_table_z_m=reference,
                  physical_table_plane_base=ref_plane.to_list(),
                  table_workspace_state=getattr(args, "table_workspace_state", None),
                  scope=f"{anchor_name}-aligned single/multiview target; all captured obstacle views registered",
                  anchor_view=anchor_name,
                  target_fusion_preserved=True,
                  handeye_file_changed=False, collision_clearance_changed=False,
                  movable_contact_classes=list(movable_classes),
                  movable_contact_voxels=0 if environment.movable_contact_base is None else len(environment.movable_contact_base),
                  original_camera_transform=np.asarray(T_base_camera).tolist(),
                  registered_virtual_camera_transform=registered_camera.tolist(),
                  gripper_fringe_filter=fringe_report,
                  views=reports, environment_map_metadata=map_metadata)
    report_path = output_dir / "table_reference_report.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    _archive_fringe_diagnostics(args, output_dir, capture_dir.name)
    return str(report_path)


def prepare_table_referenced_scene(args, target, scene, T_base_camera, out_dir):
    from .planning_process import checked_request, config_snapshot, planning_health_check
    from .types import DynamicEnvironmentMap, PlanNotExecutable
    from .visualization import get_o3d
    output = Path(out_dir) / "table_reference"
    output.mkdir(parents=True, exist_ok=True)
    result = checked_request("physical_table_reference", dict(
        config=config_snapshot(args), capture_dir=str(getattr(args, "_probabilistic_nbv_capture_dir", out_dir)),
        T_base_camera=np.asarray(T_base_camera, float), output_dir=str(output),
        planning_target_camera=np.asarray(target.points, float).copy(),
        planning_target_colors=np.asarray(target.colors, float).copy()), args)
    if not result["ok"]:
        raise PlanNotExecutable(result["reason"])
    report = json.loads(Path(result["report"]).read_text())
    # The numerical worker's config snapshot deliberately omits private
    # diagnostic paths. Archive in the parent before compact cleanup runs.
    _archive_fringe_diagnostics(args, output, Path(out_dir).name)
    if table_workspace_enabled(args):
        args.table_workspace_state = report["table_workspace_state"]
        args.table_workspace_registered = True
    o3d = get_o3d()
    with np.load(output / "registered_scene.npz", allow_pickle=False) as data:
        def cloud(key):
            value = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(data[key + "_points"]))
            if len(data[key + "_colors"]):
                value.colors = o3d.utility.Vector3dVector(data[key + "_colors"])
            return value
        motion_scene, motion_environment = cloud("scene"), cloud("environment")
        metadata = report["environment_map_metadata"]
        metadata.update({key[4:]: data[key] for key in data.files if key.startswith("map_")})
        environment_map = DynamicEnvironmentMap(**metadata)
        registered_camera = data["T_base_camera"].copy()
    args._grasp_table_reference_report = result["report"]
    grasp_evidence = getattr(args, "_grasp_collision_evidence", None)
    if grasp_evidence is not None:
        grasp_evidence.table_reference_report = result["report"]
    state = getattr(args, "_experiment_log_state", None)
    if state is not None:
        state["artifacts"]["table_reference_report"] = result["report"]
    # Preserve the already center-aligned target fusion (including its view
    # rejection and filtering). Apply the center's absolute correction once via
    # its virtual camera mapping; every raw safety view is corrected separately.
    if table_workspace_enabled(args):
        points = np.asarray(target.points)
        points_base = points @ registered_camera[:3, :3].T + registered_camera[:3, 3]
        validate_workspace_target(points_base, table_workspace_keep_mask(points_base, args, registered=True), args)
        target = crop_table_cloud(target, registered_camera, args, registered=True)
    display_scene = motion_scene if (
        bool(getattr(args, "motion_compact_noise_filter", False)) or table_workspace_enabled(args)
        or bool(getattr(args, "motion_gripper_fringe_filter", False))) else scene
    pending_preview = getattr(args, "_nbv_workspace_preview", None)
    if pending_preview is not None and Path(out_dir).resolve() == pending_preview[0]:
        del args._nbv_workspace_preview
        pending_preview[1](target, motion_environment, registered_camera, report)
        planning_health_check(args, "registered workspace preview")
    return target, display_scene, registered_camera, motion_scene, motion_environment, environment_map
