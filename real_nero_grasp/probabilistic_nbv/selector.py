"""Direct probabilistic observation, using the legacy capture and fusion hooks."""

import csv
import json
import time
from collections.abc import Mapping
from copy import copy
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import yaml

from .. import active_view as legacy
from ..depth_processing import depth_to_xyz_image
from ..paths import PROJECT_ROOT
from ..planning_process import PlanningProcessError, planning_health_check
from ..pointcloud_fusion import _make_cloud_from_points_colors, filter_active_scene_cloud
from ..table_plane import TablePlane
from ..table_workspace import enabled as table_workspace_enabled, keep_mask as table_workspace_keep_mask
from ..types import (
    ActiveCenterObservation,
    ActiveViewResult,
    MotionNotReached,
    MotionPreflightRejected,
    SafetyStopTriggered,
)
from .camera_pose import validate_se3
from .candidate_views import load_candidate_pool
from .genx_potential import GenXPotentialAdapter
from .session import ActiveObservationSession, ObservationScoreRecord, SessionConfig
from .stop_condition import ObservationDecision, StopPolicyConfig, evaluate_stop_condition
from .timing import StepTimings
from .visibility import VisibilityConfig
from .view_optimizer import ViewOptimizerConfig, make_repository_view_checks, select_safe_next_view


DEFAULT_CONFIG = PROJECT_ROOT / "config/probabilistic_nbv.yaml"


class ProbabilisticObservationStopped(SafetyStopTriggered):
    """End the live workflow when its legacy result has no no-motion abort signal."""


class _RegistrationRejected(ValueError):
    """The legacy per-view checks rejected this attempted fusion."""


@dataclass(frozen=True)
class _CapturedView:
    name: str
    directory: Path
    target: object
    scene: object
    obstacles: object
    pose: np.ndarray
    joints: np.ndarray
    depth: np.ndarray
    intrinsics: dict
    mask: np.ndarray
    instance: dict
    bgr: object
    camera_intrinsics: object
    raw_scene: object = None


@dataclass(frozen=True)
class _MotionCapture:
    name: str
    scene_base: object
    environment_base: object


def _options(args):
    path = getattr(args, "probabilistic_nbv_config", DEFAULT_CONFIG)
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    scoring = config.get("scoring", {})
    grasp = config.get("grasp_potential", {})
    selection = config.get("selection", {})

    def override(name, configured, default):
        cli = getattr(args, f"probabilistic_nbv_{name}", None)
        if cli is not None:
            return cli
        return default if configured is None else configured

    region = config.get("target_region", {})
    raycast = config.get("raycast", {})
    weights = scoring.get("grasp_weights", {})
    session = SessionConfig(
        device=raycast.get("device", "hybrid"),
        sampling=raycast.get("sampling", "tiered"),
        tier_steps_px=tuple(raycast.get("tier_steps_px", (5, 8, 16))),
        aggregation=grasp.get("aggregation", "noisy_or"),
        noisy_or_kappa=grasp.get("noisy_or_kappa", .43),
        noisy_or_cap=grasp.get("noisy_or_cap", .60),
        grasp_support_scale=grasp.get("grasp_support_scale", 1.85),
        fallback_obb_padding=region.get("fallback_obb_padding", .025),
        evaluation_roi_padding=region.get("evaluation_roi_padding", .07),
        normalize_gain_terms=scoring.get("normalize_gain_terms", True),
        grasp_weights=tuple(weights.get(key, default) for key, default in zip(
            ("left_contact", "right_contact", "closing", "approach"), SessionConfig().grasp_weights)),
        visibility_config=VisibilityConfig(
            unknown_transmittance=raycast.get("unknown_transmittance", .92),
            target_underneath_transmittance=raycast.get("target_underneath_transmittance", .55),
            target_underneath_gain_weight=scoring.get("target_underneath_gain_weight", 1.4),
            obstacle_shadow_weight=scoring.get("obstacle_shadow_weight", .40),
            target_visibility_power=scoring.get("target_visibility_power", 2.),
            initial_novelty_saturation_deg=scoring.get("initial_novelty_saturation_deg", 25.),
            side_novelty_saturation_deg=scoring.get("side_novelty_saturation_deg", 45.),
            grazing_decay_start_deg=scoring.get("grazing_decay_start_deg", 55.),
            grazing_decay_end_deg=scoring.get("grazing_decay_end_deg", 75.),
            grazing_min_weight=scoring.get("grazing_min_weight", 1.0)),
        distance_model=override("distance_model", scoring.get("distance_model"), "M3"),
        visibility_model=override("visibility_model", config.get("raycast", {}).get("model"), "R1_soft"),
        grasp_enabled=grasp.get("enabled", True),
        grasp_lambda=float(override("grasp_lambda", grasp.get("grasp_potential_weight"), 1.5)),
    )
    is_sim_evidence = getattr(args, "active_view_strategy", None) == "sim_evidence_nbv"
    max_near_opt = int(selection.get("max_full_plannings_in_near_optimal", 2))
    prioritize_gain = bool(selection.get("prioritize_gain", is_sim_evidence))
    optimizer = ViewOptimizerConfig(
        max_full_plannings_in_near_optimal=max_near_opt,
        joint_weights=selection.get("joint_weights", ViewOptimizerConfig().joint_weights),
        proxy_cost_norm=selection.get("proxy_cost_norm", "l1"),
        eta=float(override("eta", selection.get("eta"), 0.90)),
        prioritize_gain=prioritize_gain,
    )
    return config, session, optimizer


def _read_view(name, target, scene, obstacles, pose, joints, directory, instance, args,
               *, bgr=None, intr=None, rgbd=None, raw_scene=None):
    directory = Path(directory)
    fill_path = None
    if rgbd is None and Path(getattr(args, "_last_capture_out_dir", "") or ".") == directory:
        xyz = getattr(args, "_last_capture_xyz_img", None)
        if xyz is not None:
            rgbd = {"depth": np.asarray(xyz)[:, :, 2],
                    "target_mask": getattr(args, "_last_target_mask", None)}
            intr = getattr(args, "_last_capture_intr", intr)
            bgr = getattr(args, "_last_capture_bgr", bgr)
            fill_path = directory / "target_depth_small_hole_fill.png"
    if rgbd is None:
        import cv2

        metadata = json.loads((directory / "capture_meta.json").read_text(encoding="utf-8"))
        if metadata.get("depth_unit", "metre") != "metre":
            raise ValueError("recorded capture depth is not in metres")
        depth = np.load(directory / "depth_m.npy", allow_pickle=False)
        mask = cv2.imread(str(directory / "selected_target_mask.png"), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError("missing measured target mask")
        self_mask_path = directory / "camera_self_mask.png"
        if self_mask_path.is_file():
            self_mask = cv2.imread(str(self_mask_path), cv2.IMREAD_GRAYSCALE)
            if self_mask is None or self_mask.shape != depth.shape:
                raise ValueError("invalid capture self mask")
            depth[self_mask > 0] = 0
        rgbd = {"depth": depth, "target_mask": mask, "intrinsics": metadata["intrinsics"]}
    depth = np.asarray(rgbd["depth"], dtype=np.float32)
    mask = np.asarray(rgbd["target_mask"], dtype=bool)
    if depth.ndim != 2 or depth.shape != mask.shape or not mask.any():
        raise ValueError("missing or mismatched measured RGB-D target mask")
    if fill_path is not None and fill_path.is_file():
        import cv2

        filled = cv2.imread(str(fill_path), cv2.IMREAD_GRAYSCALE)
        if filled is None or filled.shape != depth.shape:
            raise ValueError("invalid initial capture depth-fill mask")
        depth = np.where(filled > 0, 0.0, depth)
    pinhole = rgbd.get("intrinsics")
    if pinhole is None:
        pinhole = intr if isinstance(intr, dict) else vars(intr)
    intrinsics = {name: float(pinhole[name]) for name in ("fx", "fy", "cx", "cy")}
    intrinsics.update(width=depth.shape[1], height=depth.shape[0])
    return _CapturedView(name, directory, target, scene, obstacles, validate_se3(pose, name).copy(),
                         joints.copy(), depth, intrinsics, mask, instance, bgr, intr, raw_scene)


def _current_joints(arm):
    joints = np.asarray(arm.get_joint_angles(), dtype=float)
    if joints.shape != (7,) or not np.isfinite(joints).all():
        raise ValueError("invalid measured arm joints")
    return joints.copy()


def _target_amodal(view, args, output):
    """Resolve an Amodal result for this capture and this selected instance."""
    if not isinstance(view.instance, Mapping):
        return None, None
    instance = view.instance
    label = instance.get("label")

    def read_evidence(evidence):
        if (not isinstance(evidence, Mapping) or evidence.get("valid") is False
                or evidence.get("label", label) != label):
            return None, None
        mask = np.asarray(evidence.get("amodal_mask"))
        ratio = evidence.get("occlusion_ratio")
        ratio = float(ratio) if isinstance(ratio, (int, float)) and 0 <= ratio <= 1 else None
        if (mask.shape != view.depth.shape or mask.dtype.kind not in "buif"
                or not np.isfinite(mask).all() or not np.any(mask > 0)):
            return None, ratio
        mask = mask > 0
        if not (mask & view.mask).any():
            return None, None
        if ratio is None:
            ratio = float(np.count_nonzero(mask & ~view.mask) / np.count_nonzero(mask))
        return mask, ratio

    supplied_mask, supplied_ratio = read_evidence(instance)
    if supplied_mask is not None:
        return supplied_mask, supplied_ratio
    evidence = instance.get("target_occlusion")
    mask, ratio = read_evidence(evidence)
    if mask is not None:
        return mask, ratio
    # The legacy clear report is frame-local but retains metrics only.
    report_path = view.directory / "clear_obstacle_report.json"
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            report = {}
        if isinstance(report, Mapping) and report.get("target_label") == label:
            evidence = report.get("target_occlusion")
            _, ratio = read_evidence(evidence)
    if (view.bgr is None or not getattr(args, "amodal_weights", None)
            or (isinstance(evidence, Mapping) and evidence.get("valid") is False)):
        return None, ratio if ratio is not None else supplied_ratio

    # Recover the bitmap with the same legacy matcher. Put its diagnostics in
    # this NBV run, since a clearing assessment may already have saved overlays.
    from ..runtime import infer_target_amodal_occlusion

    output.mkdir()
    matched = infer_target_amodal_occlusion(view.bgr, view.mask, instance, args, str(output))
    mask, fresh_ratio = read_evidence(matched)
    return mask, fresh_ratio if fresh_ratio is not None else ratio


def _record(session, view, points_base, *, amodal_mask=None, correction=None, candidate_id=None):
    return session.record_observation(
        view.depth, view.intrinsics, view.pose, points_base,
        target_mask=view.mask, non_target_mask=~view.mask, amodal_mask=amodal_mask,
        T_scene=correction, candidate_id=candidate_id,
    )


def _motion_capture(view, args, hooks):
    scene = hooks.active_motion_capture_base(
        view.scene, view.pose, view.joints, args, f"nbv_{view.name}_scene")
    if not len(hooks.points_from_cloud(scene)):
        raise ValueError(f"empty motion-safety scene from {view.name}")
    if view.obstacles is None:
        target = hooks.transform_cloud(view.target, view.pose)
        environment = legacy._exclude_target_band_from_environment(scene, target, args)
    else:
        environment = hooks.active_motion_capture_base(
            view.obstacles, view.pose, view.joints, args, f"nbv_{view.name}_environment")
    return _MotionCapture(view.name, scene, environment)


def _merge_scene(clouds, reference_inverse, args, hooks, *, filter_outliers=False):
    return hooks.transform_cloud(hooks.merge_clouds(
        clouds, args.scene_voxel_size, filter_outliers=filter_outliers,
        outlier_neighbors=int(args.outlier_neighbors), outlier_std_ratio=float(args.outlier_std_ratio),
    ), reference_inverse)


def _workspace_preview_scene(views, corrections, reference, pool, args, hooks, *, target_cloud,
                             registered_environment=None):
    """Fuse the valid RGB-D samples at finer spacing for display only."""
    plane = TablePlane.from_plane(pool.table_plane)
    half_xy = pool.map_size_xyz_m[:2] * .5
    make_cloud = getattr(hooks, "make_cloud_from_points_colors", None) or _make_cloud_from_points_colors
    use_registered_workspace = registered_environment is not None and table_workspace_enabled(args)
    clouds = {}
    for view in views:
        bgr = None if view.bgr is None else np.asarray(view.bgr)
        has_rgbd = bgr is not None and bgr.shape == (*view.depth.shape, 3)
        if has_rgbd:
            xyz = depth_to_xyz_image(view.depth, SimpleNamespace(**view.intrinsics))
            valid = ((view.depth > float(args.min_depth)) & (view.depth < float(args.max_depth))
                     & np.isfinite(xyz).all(axis=2))
            camera_points = xyz[valid]
        else:
            raw = view.raw_scene if view.raw_scene is not None else view.scene
            camera_points = np.asarray(raw.points)
        correction = corrections.get(view.name)
        registered_pose = view.pose if correction is None else correction @ view.pose
        points = camera_points @ registered_pose[:3, :3].T + registered_pose[:3, 3]
        height = plane.signed_height(points)
        keep = (height >= -.020) & (height <= pool.map_size_xyz_m[2])
        if use_registered_workspace:
            keep &= table_workspace_keep_mask(points, args, registered=True)
        else:
            keep &= np.all(np.abs(points[:, :2] - pool.center_base_m[:2]) <= half_xy, axis=1)
        if not np.any(keep):
            continue
        if has_rgbd:
            rgb = bgr[valid][keep, ::-1].astype(np.float32) / 255.0
            cropped = make_cloud(camera_points[keep], rgb)
        else:
            cropped = raw.select_by_index(np.flatnonzero(keep).tolist())
        cloud = hooks.active_motion_capture_base(
            cropped, view.pose, view.joints, args, f"nbv_{view.name}_preview")
        if correction is not None:
            cloud = hooks.transform_cloud(cloud, correction)
        if len(cloud.points):
            clouds[view.name] = cloud
    if not clouds:
        return None
    preview_args = copy(args)
    preview_args.scene_voxel_size = min(float(args.scene_voxel_size), .002)
    merged = _merge_scene(list(clouds.values()), np.linalg.inv(reference), preview_args, hooks)
    preview_args.active_motion_noise_views = {name: np.asarray(cloud.points) for name, cloud in clouds.items()}
    preview = filter_active_scene_cloud(merged, target_cloud, reference, preview_args, "nbv_workspace_preview")
    print(f"[active][preview] workspace: {len(preview.points)}/{len(merged.points)} measured points retained")
    if registered_environment is not None:
        # Use the final archive only for table cells not covered by the dense preview.
        dense_base = hooks.points_from_cloud(preview) @ reference[:3, :3].T + reference[:3, 3]
        old_base = hooks.points_from_cloud(registered_environment) @ reference[:3, :3].T + reference[:3, 3]
        near_table_m = .008
        dense_xy = dense_base[np.abs(plane.signed_height(dense_base)) <= near_table_m, :2]
        old_rows = np.flatnonzero(np.abs(plane.signed_height(old_base)) <= near_table_m)
        if len(old_rows):
            xy = np.vstack([dense_xy, old_base[old_rows, :2]])
            keys = np.floor(xy / .004).astype(np.int64)
            cells, indices = np.unique(keys, axis=0, return_inverse=True)
            covered = np.zeros(len(cells), dtype=bool)
            covered[indices[:len(dense_xy)]] = True
            missing = old_rows[~covered[indices[len(dense_xy):]]]
            if len(missing):
                archive_table = registered_environment.select_by_index(missing.tolist())
                preview = hooks.merge_clouds([preview, archive_table], 0., filter_outliers=False)
            print(f"[active][preview] added {len(missing)} registered table points in uncovered cells")
    return preview


def _registered_workspace_preview(target, environment, reference, report, *, views, pool, args, hooks):
    corrections = {}
    for row in report["views"]:
        source = row.get("capture_source_dir")
        if source is None:
            metadata = json.loads((Path(row["source"]) / "metadata.json").read_text())
            source = metadata.get("capture_source_dir")
        if source:
            corrections[Path(source).resolve()] = np.asarray(row["T_registration"], dtype=float)
    registered = {view.name: corrections[view.directory.resolve()] for view in views
                  if view.directory.resolve() in corrections}
    preview = _workspace_preview_scene(
        [view for view in views if view.name in registered], registered, reference, pool, args, hooks,
        target_cloud=target, registered_environment=environment)
    hooks.preview_fused_cloud(target, preview if preview is not None else environment, args)


def _with_motion_evidence(result, motion_views, target_points_base, args, hooks):
    """Retain complete raw safety captures, including rejected target views."""
    reference = result.T_base_camera
    inverse = np.linalg.inv(reference)
    obstacles = [view.environment_base for view in motion_views]
    motion_scene = _merge_scene([view.scene_base for view in motion_views], inverse, args, hooks)
    motion_scene = filter_active_scene_cloud(motion_scene, result.target_cloud, reference, args, "nbv_safety")
    environment_map, environment = legacy._build_dynamic_motion_environment(
        [view.name for view in motion_views], obstacles, args, inverse, hooks=hooks,
        target_base=target_points_base, map_id="probabilistic_nbv_environment",
        target_center_base=np.median(target_points_base, axis=0),
    )
    if environment is None and environment_map is None:
        environment = _merge_scene(obstacles, inverse, args, hooks)
    if environment is not None:
        environment = filter_active_scene_cloud(
            environment, result.target_cloud, reference, args, "nbv_environment")
    return replace(result, motion_scene_cloud=motion_scene, motion_environment_cloud=environment,
                   motion_environment_map=environment_map)


def _fuse(views, motion_views, args, hooks, directory, *, timing=None, round_index=None):
    """Apply legacy alignment and fusion to the candidate set of target views."""
    def phase(step):
        if timing is not None:
            timing.phase(step, round=round_index)

    phase("capture_overlap_check")
    names = [view.name for view in views]
    transform = hooks.transform_cloud
    targets_raw = [transform(view.target, view.pose) for view in views]
    motion_by_name = {view.name: view.scene_base for view in motion_views}
    sampled_scene = [motion_by_name[name] for name in names]
    if not hooks.active_side_capture_overlap_ok(
        targets_raw[0], targets_raw[-1], args, names[-1],
        reference_scene_base_cloud=sampled_scene[0], side_scene_base_cloud=sampled_scene[-1],
    ):
        raise ValueError(f"legacy capture overlap gate rejected {names[-1]}")
    reference = views[0].pose
    reference_inverse = np.linalg.inv(reference)
    corrections = {}
    phase("point_cloud_registration")
    targets, scenes, registered = hooks.register_active_fusion_views(
        names, targets_raw, sampled_scene, reference, directory, args,
        background_transforms=corrections,
    )
    phase("fusion_diagnostics")
    diagnosed = hooks.diagnose_active_fusion(names, targets, reference, directory, args)
    if any(len(items) != len(views) for items in (targets, scenes, registered, diagnosed)):
        raise ValueError("legacy fusion returned inconsistent per-view results")
    rejected = [name for name, reg, diag in zip(names, registered, diagnosed) if not (reg and diag)]
    if rejected:
        raise _RegistrationRejected(f"legacy registration or capture diagnostics rejected {rejected}")
    corrected_poses = [validate_se3(corrections.get(view.name, np.eye(4)), view.name) @ view.pose
                       for view in views]
    phase("target_cloud_fusion")
    _, target = legacy._fuse_active_target_clouds(
        targets, args, reference_inverse, camera_origins_base=[p[:3, 3] for p in corrected_poses],
        merge_clouds_impl=hooks.merge_clouds, transform_cloud_impl=transform, hooks=hooks,
    )
    phase("scene_cloud_fusion_filter")
    scene = _merge_scene(scenes, reference_inverse, args, hooks,
                         filter_outliers=bool(args.fusion_scene_outlier_filter))
    scene = filter_active_scene_cloud(scene, target, reference, args, "nbv_display")
    scene = hooks.crop_scene_cloud_near_target(scene, target, args, label="nbv_fused_scene")
    raw_target_points = np.vstack([hooks.points_from_cloud(cloud) for cloud in targets_raw])
    result = ActiveViewResult(target, scene, reference, used_multiview=True,
                              kept_view_count=len(views), reason="fused")
    phase("environment_map_fusion")
    return _with_motion_evidence(result, motion_views, raw_target_points, args, hooks), corrections


def _archive_table_view(root, args, name, target, scene, obstacles, pose, joints, directory, intr, instance,
                        *, target_mask=None):
    """Use the existing per-view archive format for physical table validation."""
    if getattr(args, "grasp_table_reference_z", None) is None:
        return None
    if obstacles is None or not len(obstacles.points):
        raise ValueError(f"physical table reference requires measured non-target points for {name}")
    archive = legacy.save_unfused_view(
        root, name, target, scene, pose, obstacle_cloud=obstacles, capture_dir=directory,
        capture_joints=joints, intrinsics=intr, instance=instance, args=args, target_mask=target_mask,
    )
    if archive is None:
        raise ValueError(f"could not save physical table reference inputs for {name}")
    return archive


def _selected_capture(arm, args, hooks, first, current, selection, appearance, *,
                      archive_root, timing=None, round_index=None):
    name = f"nbv_{selection.selected.candidate_id}"
    def phase(step):
        if timing is not None:
            timing.phase(step, round=round_index, candidate_id=selection.selected.candidate_id)

    phase("camera_settle_wait")
    legacy._wait_for_active_capture_settle(args, name)
    phase("capture_pose_read")
    pose = hooks.T_base_camera_from_flange(arm, args)
    joints = _current_joints(arm)
    target_base = hooks.points_from_cloud(hooks.transform_cloud(current.target_cloud, current.T_base_camera))
    capture_args = copy(args)
    # The legacy projected capture already exposes measured RGB-D for NBV.
    capture_args.active_nbv_local_windows = True
    capture_args._active_nbv_rgbd = None
    capture_options = {} if appearance is None else {"appearance_reference": appearance}
    phase("rgbd_capture_and_target_identification")
    bgr, target, scene, obstacles, directory, instance, intr = hooks.capture_active_projected_target_cloud(
        capture_args, first.instance, pose, np.median(target_base, axis=0), f"active_{name}",
        **capture_options,
    )
    if first.instance.get("role") == "clear_obstacle":
        expected = str(first.instance["class_label"]).casefold().strip()
        observed = instance.get("observed_label") or instance.get("class_label") or instance.get("label")
        if not observed or str(observed).casefold().strip() != expected:
            raise ValueError(f"{name} did not verify selected clear target {expected!r}: observed {observed!r}")
    phase("raw_capture_archive")
    archive = _archive_table_view(archive_root, args, name, target, scene, obstacles,
                                  pose, joints, directory, intr, instance)
    phase("capture_crop_and_depth_prepare")
    raw_scene = scene
    target, scene, obstacles = legacy.crop_table_capture(target, scene, obstacles, pose, args, name)
    view = _read_view(name, target, scene, obstacles, pose, joints, directory, instance,
                      capture_args, bgr=bgr, intr=intr, rgbd=capture_args._active_nbv_rgbd, raw_scene=raw_scene)
    return view, archive


def _probe_row_evidence_check(row, observations, measured_target_base, args):
    """Verify observation completeness (bilateral contact + closing-corridor visibility).

    Mirrors simulation _grasp_probe: even without obstacles, a single view with
    self-occluded depth shadows or missing opposing contact points must not
    early-stop as safe_grasp_ready.
    """
    min_side_points = max(int(getattr(args, "recommended_grasp_contact_side_points", 25)), 1)
    max_sweep_unknown = float(getattr(args, "nbv_probe_max_sweep_unknown_fraction", 0.25))

    selected_sign = row.get("tcp_width_sign", None)
    variants = row.get("physical_aperture_variants", ())
    matched_variant = None
    for variant in variants:
        if not variant.get("ok", False):
            continue
        if selected_sign is not None and abs(float(variant.get("width_sign", 0.0)) - float(selected_sign)) >= 0.5:
            continue
        matched_variant = variant
        break
    if matched_variant is not None:
        left_pts = matched_variant.get("left_contact_points", None)
        right_pts = matched_variant.get("right_contact_points", None)
        if left_pts is not None and right_pts is not None:
            if min(int(left_pts), int(right_pts)) < min_side_points:
                return False, dict(
                    reason="insufficient_bilateral_contact",
                    left_contact_points=int(left_pts),
                    right_contact_points=int(right_pts),
                    required_side_points=min_side_points,
                )

    grasp_tcp = row.get("_workflow_grasp_tcp", None)
    if observations and grasp_tcp is not None:
        from ..perception_evidence import contact_evidence
        from ..transforms import _make_T_from_pose

        T_base_tcp = _make_T_from_pose(grasp_tcp)
        measured = (
            np.empty((0, 3), dtype=float)
            if measured_target_base is None
            else np.asarray(measured_target_base, dtype=float).reshape(-1, 3)
        )
        opening = min(
            float(getattr(args, "gripper_open_width", 0.100)),
            float(getattr(args, "gripper_hardware_max_width", 0.100)),
        )
        ev = contact_evidence(
            T_base_tcp,
            measured,
            np.empty((0, 3), dtype=float),
            observations,
            opening=opening,
            finger_back=float(getattr(args, "motion_path_open_finger_back", 0.065)),
            finger_front=float(getattr(args, "motion_path_open_finger_front", 0.005)),
            finger_radius=float(getattr(args, "motion_path_open_finger_radius", 0.007)),
            band=float(getattr(args, "recommended_grasp_contact_band", 0.006)),
        )
        sweep_unknown = float(ev["sweep_unknown_fraction"])
        if not np.isfinite(sweep_unknown) or sweep_unknown > max_sweep_unknown + 1e-12:
            return False, dict(
                reason="corridor_unknown_too_high",
                sweep_unknown_fraction=sweep_unknown,
                max_sweep_unknown_fraction=max_sweep_unknown,
            )
        return True, dict(
            reason="evidence_complete",
            sweep_unknown_fraction=sweep_unknown,
            max_sweep_unknown_fraction=max_sweep_unknown,
        )

    return True, dict(reason="evidence_complete_no_depth_history")


def _probe_grasp(arm, args, hooks, result, first, directory, *, observations=(), measured_target_base=None):
    probe = getattr(hooks, "nbv_grasp_ready", None)
    if probe is not None:
        return probe(arm, args, result, first, directory) is True
    from ..runtime import plan_and_maybe_execute_grasp

    # Use the legacy planner's own complete path preflight. Isolate review,
    # logging and manual acquisition state from the downstream final attempt.
    probe_args = copy(args)
    probe_args.execute = False
    probe_args._experiment_log_state = None
    probe_args._genx_training_run = probe_args._genx_training_scene = None
    probe_args.graspgenx_manual_collect = False
    probe_args.preview_graspnet_cloud = probe_args.preview_final_grasp = False
    probe_args.feedback_fast_probe = False
    probe_args.grasp_target_valid_plans = min(max(int(getattr(args, "grasp_target_valid_plans", 1)), 1), 2)
    probe_args._probabilistic_nbv_capture_dir = str(first.directory)
    directory.mkdir()
    snapshot = plan_and_maybe_execute_grasp(
        arm, probe_args, result.target_cloud, result.scene_cloud, result.T_base_camera,
        first.bgr, first.camera_intrinsics, str(directory), first.instance,
        plan_label="nbv_grasp_readiness", planning_only=True,
        motion_scene_cloud=result.motion_scene_cloud,
        motion_environment_cloud=result.motion_environment_cloud,
        motion_environment_map=result.motion_environment_map,
    )
    feasible = [
        row for row in getattr(snapshot, "rows", ())
        if bool(row.get("workflow_preflight_ok")) and row.get("_workflow_motion_plan") is not None
    ]
    if not feasible:
        print("[active][probabilistic][probe] feasible=0 -> continue_observe")
        return False
    diagnostics = []
    for row in feasible:
        ok, detail = _probe_row_evidence_check(row, observations, measured_target_base, probe_args)
        diagnostics.append((row.get("idx"), ok, detail))
        if ok:
            sw = detail.get("sweep_unknown_fraction")
            sw_txt = "n/a" if sw is None else f"{sw:.3f}"
            print(
                f"[active][probabilistic][probe] feasible={len(feasible)} "
                f"evidence_complete=True idx={row.get('idx')} sweep_unknown={sw_txt} -> adaptive_safe_grasp"
            )
            return True
    summary = "; ".join(f"idx={idx}:{det.get('reason')}" for idx, _, det in diagnostics)
    print(
        f"[active][probabilistic][probe] feasible={len(feasible)} "
        f"evidence_complete=False ({summary}) -> continue_observe"
    )
    return False


def _blocking_obstacle(args, hooks, view, directory, *, simulation_evidence=False):
    if not getattr(args, "enable_clear_obstacle", False):
        return False
    verify = getattr(hooks, "nbv_obstacle_blocking", None)
    if verify is not None:
        return verify(args, view, directory) is True
    # A rejected observation route alone cannot establish a blocked grasp.
    # Only the formal planner supplies collision evidence for real clearing.
    return False


def _clear(arm, args, hooks, result, view):
    clear = getattr(hooks, "nbv_clear_obstacle", None)
    if clear is not None:
        return clear(arm, args, result, view) is True
    from ..runtime import _workflow_hooks
    from ..workflow import _clear_from_verified_center

    # The legacy entry recaptures the remembered target at the current
    # verified observation pose. No center motion is requested here.
    observation = ActiveCenterObservation(view.instance, view.mask.astype(np.uint8))
    _, cleared = _clear_from_verified_center(
        _workflow_hooks(args), arm, args, replace(result, center_observation=observation))
    return cleared


def _assessment(session, selected, best_gain, config, *, safe=False, blocked=False, ratio=None):
    return evaluate_stop_condition(
        session.valid_observation_count, selected, best_gain,
        safe_grasp_ready=safe, obstacle_blocking_confirmed=blocked, remaining_gain_ratio=ratio,
        config=config,
    )


def _write_timing_csv(directory, audit):
    """Export nested timer scopes without presenting them as additive stages."""
    columns = ("scope", "round", "candidate_id", "step", "seconds", "start_offset_s", "end_offset_s", "error_type")
    with (directory / "timing_steps.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()

        def rows(scope, report, round_index=None):
            for row in report.get("steps", ()):
                writer.writerow({"scope": scope, "round": round_index, **row})

        rows("workflow", audit["timing"])
        for index, info in enumerate(audit["rounds"], 1):
            score = info.get("scoring_timing", {})
            rows("scoring", score, index)
            rows("scoring.candidates", score.get("candidate_scoring", {}), index)
            rows("feasibility.details", info.get("feasibility_detail_timing", {}), index)
            rows("confirmation_path_recheck", info.get("confirmation_recheck_timing", {}), index)
            for check in info.get("planning_checks", ()):
                for key in ("ik_validation_seconds", "terminal_collision_seconds", "trajectory_planning_seconds"):
                    if check.get(key) is not None:
                        writer.writerow(dict(scope="feasibility.candidates", round=index,
                            candidate_id=check["candidate_id"], step=key, seconds=check[key]))


def _print_round_timing(index, info):
    score, checks = info.get("scoring_timing", {}), info.get("feasibility_timing", {})
    if not score and not checks:
        return
    parts = score.get("seconds_by_step", {})
    print(f"[active][probabilistic][timing] round={index} "
          f"scoring={score.get('total_seconds', 0.0):.3f}s "
          f"genx_potential={parts.get('genx_potential', 0.0):.3f}s "
          f"grasp_mapping={parts.get('grasp_region_mapping', 0.0):.3f}s "
          f"candidate_gain={parts.get('candidate_scoring', 0.0):.3f}s "
          f"feasibility={checks.get('total_seconds', 0.0):.3f}s "
          f"ik_validation={checks.get('ik_validation_seconds', 0.0):.3f}s "
          f"endpoint_collision={checks.get('terminal_collision_seconds', 0.0):.3f}s "
          f"trajectory={checks.get('trajectory_planning_seconds', 0.0):.3f}s")


def run_probabilistic_nbv_active_view(
    arm, args, target_cloud, scene_cloud, T_base_camera0, first_inst, out_dir,
    *, hooks, center_grasp=None, guard_workflow=False,
):
    """Run at most two direct observations and return the legacy result type.

    Live hooks or args may override the default geometric endpoint and
    trajectory self-collision checks.
    """
    strategy = getattr(args, "active_view_strategy", "probabilistic_nbv")
    simulation_evidence = strategy == "sim_evidence_nbv"
    clear_observation = isinstance(first_inst, dict) and first_inst.get("role") == "clear_obstacle"
    if not getattr(args, "active_view", False) or (clear_observation and not simulation_evidence):
        legacy_args = copy(args)
        legacy_args.active_view_strategy = "legacy"
        return legacy.run_optional_active_view(
            arm, legacy_args, target_cloud, scene_cloud, T_base_camera0, first_inst, out_dir,
            hooks=hooks, center_grasp=center_grasp,
        )

    from genx_adapter.experiment import PROFILES, SDF_MODELS
    use_four_state = getattr(args, "genx_adapter_model", None) in SDF_MODELS
    use_candidates = (simulation_evidence and not clear_observation
                      and getattr(args, "genx_adapter_model", None) in PROFILES)
    vars(args).pop("_nbv_workspace_preview", None)
    root = Path(out_dir)
    run_dir = root / f"{strategy}_{uuid4().hex}"
    run_dir.mkdir(parents=True)
    audit = {"strategy": strategy, "rounds": [], "observations": [], "stop_reason": "unhandled_error"}
    if clear_observation:
        audit.update(target_label=first_inst["class_label"], target_role="clear_obstacle")
    result = legacy._single_view_active_result(
        target_cloud, scene_cloud, T_base_camera0, "single_view",
        motion_environment_cloud=getattr(args, "_last_obstacle_cloud", None),
    )
    motion_sent = False
    stopped = True
    session = None
    rejected_registration = set()
    stage = "configuration"
    timing = StepTimings()
    timing.phase("configuration")
    try:
        config, session_config, optimizer_config = _options(args)
        if use_candidates:
            optimizer_config = replace(optimizer_config, eta=1.0)
        stop_policy = StopPolicyConfig(
            max_total_views=session_config.max_total_views,
            adaptive_stop_enabled=use_candidates or config.get("selection", {}).get("adaptive_stop_enabled", False),
        )
        if (getattr(args, "active_grasp_feedback", False)
                or getattr(args, "_force_active_center_relocalize", False)):
            raise ValueError("this workflow requires a verified center observation")
        if not getattr(args, "execute", False):
            audit.update(decision="dry_run", stop_reason="execute_disabled")
            return replace(result, reason="execute_disabled")

        if (not getattr(args, "active_path_guard", True)
                or not getattr(args, "motion_runtime_collision_guard", True)
                or not getattr(args, "grasp_motion_path_guard", True)
                or getattr(args, "motion_mode", None) != "ik_joint"):
            raise ValueError("joint-mode active, live collision and final grasp guards are required")
        timing.phase("candidate_pool_load")
        pool = load_candidate_pool(config, for_selection=True)
        audit.update(candidate_count=len(pool.candidates), center_base_m=pool.center_base_m.tolist(),
                     candidate_source=config["sources"].get("selection_json"))
        if pool.map_size_xyz_m is not None:
            audit["map_size_xyz_m"] = pool.map_size_xyz_m.tolist()
        if pool.protected_size_xyz_m is not None:
            audit["protected_size_xyz_m"] = pool.protected_size_xyz_m.tolist()
        timing.phase("calibration_and_table_validation")
        handeye = hooks.handeye_transform(args.calib_json, args.handeye_convention)
        if not np.allclose(handeye, pool.T_flange_cam, atol=1e-6, rtol=0):
            raise ValueError("live hand-eye calibration differs from the fixed candidate pool")
        if not np.allclose(TablePlane.from_args(args).to_list(), pool.table_plane, atol=1e-6, rtol=0):
            raise ValueError("live table plane differs from the fixed candidate pool")
        if (getattr(args, "grasp_table_reference_z", None) is not None
                and not getattr(args, "save_active_raw_views", True)):
            raise ValueError("physical table reference requires --save-active-raw-views")

        stage = "initial_observation"
        timing.phase("initial_capture_prepare")
        # Preserve experiment and clearance flags on args. Limit capture-local
        # table workspace and target-shape state to this observation workflow.
        view_args = copy(args)
        observation_prism = None
        if pool.protected_size_xyz_m is not None:
            from .observation_prism import ObservationPrism

            observation_prism = ObservationPrism(pool, view_args)
        if getattr(view_args, "trajectory_executor", None) == "move_j":
            # The self-collision check assumes each sampled edge starts at
            # its waypoint. Avoid dispatching the next edge before arrival.
            view_args.smooth_open_space_handoff = False
        if legacy.table_workspace_enabled(view_args):
            view_args.table_workspace_state = None
            view_args.table_workspace_registered = False
        target, scene, obstacles = legacy.crop_table_capture(
            target_cloud, scene_cloud, result.motion_environment_cloud,
            T_base_camera0, view_args, "initial")
        capture_source = args._last_capture_out_dir if clear_observation else out_dir
        first = _read_view("initial", target, scene, obstacles, T_base_camera0, _current_joints(arm),
                           capture_source, first_inst, args, raw_scene=scene_cloud)
        initial_archive = _archive_table_view(
            root, view_args, first.name, target_cloud, scene_cloud, result.motion_environment_cloud,
            first.pose, first.joints, first.directory, first.intrinsics, first.instance,
            target_mask=first.mask if clear_observation else None,
        )
        captures = [first]
        scene_corrections = {}
        last_capture = first
        sim_clear_enabled = simulation_evidence and getattr(args, "enable_clear_obstacle", False) and not clear_observation
        motion_views = []
        max_capture_attempts = max(int(getattr(args, "active_side_max_capture_attempts", 3)), 1)
        capture_attempts = 0
        result = replace(result, target_cloud=target, scene_cloud=scene,
                         motion_scene_cloud=scene, motion_environment_cloud=obstacles)
        points_base = hooks.points_from_cloud(hooks.transform_cloud(target, first.pose))
        view_args._active_fusion_target_shape_profile = legacy._active_target_shape_profile(
            points_base, target_label=first_inst.get("label") if isinstance(first_inst, dict) else None)
        appearance = None
        timing.phase("target_appearance_memory")
        xyz = getattr(args, "_last_capture_xyz_img", None)
        if (not clear_observation and first.bgr is not None and xyz is not None
                and getattr(args, "active_target_reselect", "yolo") == "yolo"):
            appearance = legacy.remember_target(first.bgr, xyz, first.mask, first.instance,
                                                args, T_base_camera=first.pose)

        grasp_pose = first.pose
        evidence_history = []
        if simulation_evidence:
            from ..perception_evidence import DepthEvidence
            from ..sim_view_evidence import rank_evidence_views

            evidence_history.append(DepthEvidence(first.name, first.pose, first.depth, first.mask, first.intrinsics))

        def infer(version):
            from ..graspgenx_integration import (
                adapter_options,
                adapter_scene_context,
                generate_graspgenx_candidates,
            )
            from .four_state_bridge import export_four_state_sdf

            inference_args = copy(view_args)
            inference_args._genx_training_scene = None
            cloud = hooks.transform_cloud(result.target_cloud, np.linalg.inv(grasp_pose) @ result.T_base_camera)
            extra = {}
            if adapter_options(inference_args) is not None:
                extra["adapter_context"] = adapter_scene_context(
                    arm,
                    inference_args,
                    result.target_cloud,
                    result.motion_scene_cloud if result.motion_scene_cloud is not None else result.scene_cloud,
                    result.T_base_camera,
                    result.motion_environment_cloud,
                    result.motion_environment_map,
                )
                if use_four_state and session is not None and len(points_base):
                    extra["four_state_sdf"] = export_four_state_sdf(session.voxel_map, points_base)
            return generate_graspgenx_candidates(
                cloud, grasp_pose, inference_args, run_dir / (f"potential_{version}_{round_index}" if use_candidates else f"potential_{version}"),
                proposal_only=True, **extra,
            )

        adapter = None
        candidate_adapter = None
        if use_candidates:
            from ..experiment_policy import endpoint_screen, rank_views
            from ..graspgenx_integration import grasp_mesh_table_margin
            candidate_adapter = GenXPotentialAdapter(
                getattr(hooks, "nbv_infer_grasp_potential", None) or infer, args=args,
                table_margin_m=grasp_mesh_table_margin(args), min_normalized_score=0.,
                mapping_top_k=40)
            reachable = endpoint_screen(arm, args)
        if not simulation_evidence and session_config.grasp_enabled and session_config.grasp_lambda > 0.0:
            grasp_cfg = config.get("grasp_potential", {})
            adapter = GenXPotentialAdapter(
                getattr(hooks, "nbv_infer_grasp_potential", infer), args=args,
                table_margin_m=grasp_cfg.get("table_margin_m"),
                table_obstacle_min_height_m=grasp_cfg.get("table_obstacle_min_height_m", 0.010),
                min_normalized_score=grasp_cfg.get("min_normalized_score", 0.30),
                mapping_top_k=grasp_cfg.get("top_k", 40),
            )
        timing.phase("voxel_map_initialize")
        session = ActiveObservationSession(pool, session_config, genx_adapter=adapter, grasp_mapping_args=args)
        timing.phase("initial_amodal")
        amodal, occlusion = (None, None) if clear_observation else _target_amodal(first, args, run_dir / "amodal_initial")
        timing.phase("initial_map_update")
        record = _record(session, first, points_base, amodal_mask=amodal)
        audit["observations"].append(dict(
            asdict(record), capture_dir=str(first.directory), occlusion_ratio=occlusion,
            target_region_source=session.target_region.source if record.valid else None))
        if not record.valid:
            raise ValueError(record.reason)
        legacy.update_unfused_view(initial_archive, fusion_used=True)

        def verifier(name):
            return getattr(hooks, name, None) or getattr(args, name, None)

        report = None
        rejected_before_motion = set()
        while True:
            planning_health_check(args)
            stage = "score_and_plan"
            chosen = None
            best_gain = ratio = None
            if session.can_observe_more and capture_attempts >= max_capture_attempts:
                audit.update(decision="safe_terminate", stop_reason="side_capture_attempt_budget_exhausted")
                break
            round_info = {"map_version": session.voxel_map.version, "genx_calls": 0}
            audit["rounds"].append(round_info)
            round_index = len(audit["rounds"])
            timing.phase("round_setup", round=round_index)
            if session.can_observe_more:
                if simulation_evidence:
                    current = _current_joints(arm)
                    timing.phase("view_scoring", round=round_index)
                    started = time.perf_counter()
                    executed = session.executed_candidate_ids
                    remaining = (candidate for candidate in pool.candidates if candidate.candidate_id not in executed)
                    measured_scene = hooks.points_from_cloud(hooks.transform_cloud(
                        result.scene_cloud, result.T_base_camera))
                    ranked = rank_evidence_views(remaining, points_base, measured_scene, evidence_history,
                                                 pool.table_plane, current)
                    status, reason, calls = "geometric_probes", "simulation_evidence_nbv", 0
                    if candidate_adapter is not None and ranked:
                        prior = candidate_adapter.call_count
                        snapshot = candidate_adapter.get_or_compute(
                            session.voxel_map, grasp_pose, scene_key=(len(captures), tuple(current)))
                        calls = candidate_adapter.call_count - prior
                        vis_cfg = session_config.visibility_config
                        ranked, detail = rank_views(
                            ranked, pool.candidates, snapshot, points_base, measured_scene,
                            evidence_history, current, reachable,
                            grazing_start_deg=vis_cfg.grazing_decay_start_deg,
                            grazing_end_deg=vis_cfg.grazing_decay_end_deg,
                            grazing_min_weight=vis_cfg.grazing_min_weight,
                        )
                        reason = detail["reason"]
                        status = "candidate" if reason == "candidate_evidence" else "geometric_probes"
                        round_info["candidate_evidence"] = detail
                    best = ranked[0] if ranked else None
                    score_info = ObservationScoreRecord(
                        session.voxel_map.version, session.valid_observation_count, len(ranked),
                        best.candidate_id if best else None, best.total_gain if best else None, None, calls)
                    round_info.update(asdict(score_info), grasp_status=status, grasp_reason=reason,
                                      scoring_timing={"total_seconds": time.perf_counter() - started},
                                      view_scores=[asdict(row) for row in ranked])
                else:
                    reuse_scores = report is not None
                    if not reuse_scores:
                        timing.phase("view_scoring", round=round_index)
                        report = session.score_remaining_candidates()
                        round_info["scoring_timing"] = report.timing
                    else:
                        round_info["scoring_timing"] = dict(total_seconds=0.0, reused=True)
                    score_info = session.score_history[-1]
                    ratio = score_info.remaining_gain_ratio
                    round_info.update(asdict(score_info), grasp_status=report.grasp_status,
                                      grasp_reason=report.grasp_reason)
                    if reuse_scores:
                        round_info.update(genx_calls=0, reused_view_scores=True)
                    round_info.update(scoring_device_mode=session_config.device,
                                      scoring_devices=report.timing["candidate_scoring"]["devices"],
                                      grasp_support_rho=report.grasp_support_rho,
                                      effective_grasp_weight=report.effective_grasp_weight,
                                      total_candidate_score=report.total_candidate_score,
                                      sampling=session_config.sampling, tier_steps_px=session_config.tier_steps_px)
                    ranked = report.ranked_scores
                    round_info["ranked_scores"] = [asdict(row) for row in ranked]
                timing.phase("feasibility_prepare", round=round_index)
                eligible_scores = tuple(score for score in ranked
                                        if score.candidate_id not in rejected_before_motion
                                        and score.candidate_id not in rejected_registration
                                        and (not simulation_evidence or score.total_gain > 0.0))
                round_info["eligible_candidate_count"] = len(eligible_scores)
                if not simulation_evidence:
                    current = _current_joints(arm)
                safety_scene = hooks.points_from_cloud(hooks.transform_cloud(
                    result.motion_scene_cloud, result.T_base_camera))
                check_inputs = dict(
                    scene_points_base=safety_scene,
                    target_points_base=points_base, scene_capture_joints=last_capture.joints,
                    endpoint_self_collision_free_fn=verifier("nbv_endpoint_self_collision_free"),
                    trajectory_self_collision_free_fn=verifier("nbv_trajectory_self_collision_free"),
                )
                if observation_prism is not None:
                    check_inputs["observation_prism"] = observation_prism
                checks = make_repository_view_checks(view_args, current_joints_rad=current, **check_inputs)
                timing.phase("feasibility_checks", round=round_index)
                chosen = select_safe_next_view(
                    eligible_scores, pool.candidates, current, ik_check_fn=checks.ik_check_fn,
                    terminal_collision_fn=checks.terminal_collision_fn,
                    trajectory_plan_fn=checks.trajectory_plan_fn, config=optimizer_config,
                )
                round_info["feasibility_timing"] = chosen.timing
                if checks.timing is not None:
                    round_info["feasibility_detail_timing"] = checks.timing.finish()
                timing.phase("observation_assessment", round=round_index)
                planning_health_check(args)
                round_info.update(
                    selection_reason=chosen.reason, planning_checks=[asdict(c) for c in chosen.checks],
                    motion_time_s=chosen.motion_time_s, proxy_cost=chosen.proxy_cost)
                if chosen.selected is not None:
                    score = next(r for r in ranked if r.candidate_id == chosen.selected.candidate_id)
                    best_gain = score.total_gain
                    round_info.update(selected_candidate_id=score.candidate_id, score=asdict(score))

            selected = chosen.selected if chosen is not None else None
            decision = _assessment(session, selected, best_gain, stop_policy, ratio=ratio)
            observation_stopped = decision.decision is not ObservationDecision.CONTINUE_OBSERVE
            if observation_stopped and last_capture is not captures[-1]:
                # The capture at this pose was rejected. The prior accepted
                # target is still valid for ranking, but its image is stale here.
                round_info["decision"] = ObservationDecision.SAFE_TERMINATE.value
                audit.update(decision=ObservationDecision.SAFE_TERMINATE.value, stop_reason=decision.reason)
                break
            budget_used = decision.reason == "observation_budget_exhausted"
            clear_enabled = bool(getattr(args, "enable_clear_obstacle", False))
            high_occlusion = occlusion is not None and occlusion >= stop_policy.obstacle_block_ratio_threshold
            may_clear = clear_enabled and observation_stopped and (
                not budget_used or high_occlusion
            )
            if simulation_evidence:
                # With the full view budget, let the existing final planner try
                # the target once before deciding whether to clear.
                may_clear = sim_clear_enabled and observation_stopped and not budget_used
            minimum_views = max(int(getattr(args, "grasp_required_view_count", 0)),
                                2 if getattr(args, "_force_active_multiview", False) else 1)
            enough_views = session.valid_observation_count >= minimum_views
            # With sufficient observations the real workflow owns the sole
            # final preflight and its collision evidence. Retain custom hooks.
            delegate_final = (clear_enabled and not clear_observation and enough_views
                              and observation_stopped and getattr(hooks, "nbv_clear_obstacle", None) is None)
            if delegate_final:
                may_clear = False
            final_experiment_view = use_candidates and budget_used and enough_views
            probe = (not delegate_final and not final_experiment_view
                     and not clear_observation and enough_views
                     and (stop_policy.adaptive_stop_enabled or may_clear))
            stage = "grasp_readiness"
            timing.phase("grasp_readiness", round=round_index)
            safe = False
            if probe:
                probe_args = copy(view_args)
                folder = f"grasp_readiness_{session.voxel_map.version}"
                if use_four_state:
                    from .four_state_bridge import export_four_state_sdf
                    probe_args._probabilistic_nbv_four_state_sdf = export_four_state_sdf(
                        session.voxel_map, points_base)
                    folder += f"_{round_index}"
                if simulation_evidence:
                    probe_observations = tuple(evidence_history)
                else:
                    from ..perception_evidence import DepthEvidence
                    probe_observations = tuple(
                        DepthEvidence(
                            view.name,
                            scene_corrections[view.name] @ view.pose if view.name in scene_corrections else view.pose,
                            view.depth,
                            view.mask,
                            view.intrinsics,
                        )
                        for view in captures
                        if view.depth is not None and view.mask is not None and view.intrinsics is not None
                    )
                safe = _probe_grasp(
                    arm, probe_args, hooks, result, first, run_dir / folder,
                    observations=probe_observations, measured_target_base=points_base,
                )
            stage = "clear_assessment"
            timing.phase("clear_and_stop_assessment", round=round_index)
            blocked = may_clear and not safe and _blocking_obstacle(
                args, hooks, captures[-1], run_dir / "clear_assessment", simulation_evidence=simulation_evidence)
            decision = _assessment(session, selected, best_gain, stop_policy, safe=safe, blocked=blocked, ratio=ratio)
            delegated = delegate_final or enough_views and (
                observation_stopped if clear_observation else
                budget_used and (final_experiment_view or not stop_policy.adaptive_stop_enabled) and not may_clear
            )
            if delegated:
                # The enclosing workflow performs the final safety planning.
                decision = replace(decision, decision=ObservationDecision.PROCEED_TO_GRASP)
            round_info.update(decision=decision.decision.value, safe_grasp_ready=safe if probe else None,
                              grasp_preflight="delegated_to_workflow" if delegated else ("performed" if probe else "skipped"))
            if decision.decision is not ObservationDecision.CONTINUE_OBSERVE:
                audit.update(decision=decision.decision.value, stop_reason=decision.reason)
                if decision.decision is ObservationDecision.PROCEED_TO_GRASP:
                    stage = "preview"
                    preview_scene = result.scene_cloud
                    workspace = getattr(args, "preview_active_clouds", False) and pool.map_size_xyz_m is not None
                    if workspace and getattr(args, "grasp_table_reference_z", None) is not None:
                        args._nbv_workspace_preview = (root.resolve(), partial(
                            _registered_workspace_preview, views=tuple(captures), pool=pool, args=args, hooks=hooks))
                        audit["workspace_preview"] = "deferred_to_physical_table_reference"
                    else:
                        if workspace:
                            timing.phase("fused_preview_prepare", round=round_index)
                            workspace_scene = _workspace_preview_scene(
                                captures, scene_corrections, result.T_base_camera, pool, view_args, hooks,
                                target_cloud=result.target_cloud)
                            if workspace_scene is not None:
                                preview_scene = workspace_scene
                        timing.phase("fused_preview_wait", round=round_index)
                        hooks.preview_fused_cloud(result.target_cloud, preview_scene, args)
                    planning_health_check(args)
                    stopped = False
                elif decision.decision is ObservationDecision.CALL_OBSTACLE_CLEAR:
                    if simulation_evidence:
                        # Return the last verified view for the workflow's
                        # existing recapture, clear and restart sequence.
                        audit["stop_reason"] = "sim_evidence_clear_pending"
                        result = replace(result, center_observation=ActiveCenterObservation(
                            last_capture.instance, last_capture.mask.astype(np.uint8)))
                        break
                    stage = "obstacle_clear"
                    timing.phase("obstacle_clear", round=round_index)
                    prior_motion = bool(getattr(args, "_workflow_motion_sent", False))
                    try:
                        cleared = _clear(arm, args, hooks, result, captures[-1])
                    finally:
                        motion_sent = motion_sent or (bool(getattr(args, "_workflow_motion_sent", False))
                                                      and not prior_motion)
                    if cleared:
                        motion_sent = True
                        session.reset_after_scene_change("obstacle_cleared")
                        audit["map_reset_reason"] = "obstacle_cleared"
                    # The enclosing workflow still owns the pre-clear RGB-D
                    # and instance. Do not hand it a stale grasp scene.
                    audit["stop_reason"] = "scene_changed_recapture_required" if cleared else "obstacle_clear_failed"
                break

            stage = "confirmation"
            timing.phase("operator_confirmation_wait", round=round_index)
            strategy_label = "sim evidence NBV" if simulation_evidence else "probabilistic NBV"
            label = f"{strategy_label} direct observation {chosen.selected.candidate_id}"
            if not (getattr(args, "yes", False) or getattr(args, "yes_active_view", False)
                    or hooks.confirm_motion(label)):
                audit.update(decision="safe_terminate", stop_reason="view_declined")
                break
            timing.phase("confirmation_joint_feedback", round=round_index)
            confirmed_joints = _current_joints(arm)
            delta_deg = np.rad2deg(confirmed_joints - current)
            max_delta_deg = float(np.max(np.abs(delta_deg)))
            allowed_deg = float(getattr(view_args, "motion_stage_start_joint_match_deg", 2.0))
            if not np.isfinite(allowed_deg) or allowed_deg < 0:
                raise ValueError("motion_stage_start_joint_match_deg must be finite and nonnegative")
            start_check = dict(
                planned_joints_deg=np.rad2deg(current).tolist(),
                confirmed_joints_deg=np.rad2deg(confirmed_joints).tolist(),
                delta_deg=delta_deg.tolist(), max_abs_delta_deg=max_delta_deg, tolerance_deg=allowed_deg,
                status="unchanged",
            )
            round_info["confirmation_start_check"] = start_check
            if max_delta_deg > allowed_deg:
                start_check["status"] = "outside_tolerance"
                raise MotionNotReached(
                    f"measured start joints changed by {max_delta_deg:.3f}deg, "
                    f"exceeding the existing {allowed_deg:.3f}deg start tolerance")
            if max_delta_deg > 0:
                stage = "confirmation_path_recheck"
                timing.phase("confirmation_path_recheck", round=round_index)
                start_check["status"] = "revalidation_failed"
                confirmed_checks = make_repository_view_checks(
                    view_args, current_joints_rad=confirmed_joints, **check_inputs)
                try:
                    checked = confirmed_checks.trajectory_plan_fn(chosen.selected, confirmed_joints, chosen.q_goal_rad)
                finally:
                    if confirmed_checks.timing is not None:
                        round_info["confirmation_recheck_timing"] = confirmed_checks.timing.finish()
                if checked is None or checked.plan is None:
                    raise ValueError("selected observation route failed revalidation")
                planning_health_check(args)
                chosen = replace(chosen, plan=checked.plan, motion_time_s=checked.motion_time_s)
                round_info["motion_time_s"] = checked.motion_time_s
                start_check["status"] = "revalidated"
                print(f"[active][probabilistic] start changed by {max_delta_deg:.3f}deg; "
                      f"view {chosen.selected.candidate_id} route revalidated")
            stage = "execution"
            timing.phase("observation_motion", round=round_index, candidate_id=chosen.selected.candidate_id)
            try:
                legacy._execute_active_route(
                    arm, chosen.plan, view_args, f"nbv_{chosen.selected.candidate_id}",
                    hooks.execute_prevalidated_stages,
                )
            except MotionPreflightRejected as exc:
                motion_sent = motion_sent or exc.motion_sent
                round_info["execution"] = dict(
                    status="live_preflight_rejected", motion_sent=exc.motion_sent, reason=str(exc),
                )
                if (exc.motion_sent or getattr(arm, "_safety_stop_latched", False)
                        or not legacy._active_center_joint_state_is_verified(
                            arm, last_capture.joints, view_args, f"{label} rejected live preflight")):
                    raise
                rejected_before_motion.add(chosen.selected.candidate_id)
                round_info["execution"]["status"] = "skipped_before_motion"
                print(f"[active][probabilistic] view {chosen.selected.candidate_id} rejected before motion; "
                      f"try next candidate: {exc}")
                continue
            except Exception:
                motion_sent = True  # An execution fault may follow a dispatched command.
                raise
            motion_sent = True
            round_info["execution"] = dict(status="reached", motion_sent=True)
            stage = "capture"
            timing.phase("capture_setup", round=round_index)
            capture_attempts += 1
            new_view, archive = _selected_capture(
                arm, view_args, hooks, first, result, chosen, appearance,
                archive_root=root, timing=timing, round_index=round_index)
            last_capture = new_view
            stage = "motion_scene_update"
            timing.phase("motion_scene_update", round=round_index)
            if not motion_views:
                motion_views.append(_motion_capture(first, view_args, hooks))
            motion_views.append(_motion_capture(new_view, view_args, hooks))
            stage = "registration"
            timing.phase("registration_and_fusion", round=round_index)
            candidate_dir = run_dir / new_view.name
            candidate_dir.mkdir()
            try:
                fused, corrections = _fuse(
                    [*captures, new_view], motion_views, view_args, hooks, candidate_dir,
                    timing=timing, round_index=round_index)
            except _RegistrationRejected as exc:
                legacy.update_unfused_view(archive, fusion_used=False, reject_reason=str(exc))
                round_info["registration"] = dict(
                    status="rejected", reason=str(exc), capture_dir=str(new_view.directory))
                if getattr(arm, "_safety_stop_latched", False):
                    raise
                stage = "motion_scene_update"
                timing.phase("rejected_capture_environment_update", round=round_index)
                result = _with_motion_evidence(result, motion_views, points_base, view_args, hooks)
                rejected_registration.add(chosen.selected.candidate_id)
                print(f"[active][probabilistic] skip {new_view.name}: {exc}")
                continue
            correction = corrections.get(new_view.name)
            round_info["registration"] = dict(status="accepted", capture_dir=str(new_view.directory))
            fused_points = hooks.points_from_cloud(hooks.transform_cloud(fused.target_cloud, fused.T_base_camera))
            stage = "map_update"
            timing.phase("amodal_update", round=round_index)
            amodal, new_occlusion = (None, None) if clear_observation else _target_amodal(new_view, args, candidate_dir / "amodal")
            timing.phase("voxel_map_update", round=round_index)
            record = _record(session, new_view, fused_points, amodal_mask=amodal, correction=correction,
                             candidate_id=chosen.selected.candidate_id)
            audit["observations"].append(dict(
                asdict(record), capture_dir=str(new_view.directory), occlusion_ratio=new_occlusion,
                target_region_source=session.target_region.source if record.valid else None))
            if not record.valid:
                legacy.update_unfused_view(archive, fusion_used=False, reject_reason=record.reason)
                raise ValueError(record.reason)
            legacy.update_unfused_view(archive, fusion_used=True)
            round_info["scene_correction"] = None if correction is None else correction.tolist()
            captures.append(new_view)
            if new_occlusion is not None:
                occlusion = new_occlusion
            result, points_base = fused, fused_points
            scene_corrections = corrections
            grasp_pose = new_view.pose if correction is None else correction @ new_view.pose
            if simulation_evidence:
                evidence_history.append(DepthEvidence(new_view.name, grasp_pose, new_view.depth,
                                                      new_view.mask, new_view.intrinsics))
            report = None
            rejected_before_motion.clear()
    except (SafetyStopTriggered, PlanningProcessError) as exc:
        audit.update(decision="safe_terminate", stop_reason=f"{stage}: {type(exc).__name__}: {exc}")
        raise
    except Exception as exc:
        audit.update(decision="safe_terminate", stop_reason=f"{stage}: {type(exc).__name__}: {exc}")
    finally:
        audit["timing"] = timing.finish()
        audit["timing_scope_note"] = "Nested scopes are inclusive; do not add child timings to parent totals."
        audit["map_version"] = None if session is None else session.voxel_map.version
        audit["executed_candidate_ids"] = [] if session is None else sorted(session.executed_candidate_ids)
        audit["rejected_registration_candidate_ids"] = sorted(rejected_registration)
        audit["motion_sent"] = motion_sent
        (run_dir / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        try:
            _write_timing_csv(run_dir, audit)
        except OSError as error:
            print(f"[active][probabilistic][timing][warn] CSV export failed: {error}")
        else:
            print(f"[active][probabilistic][timing] steps saved: {run_dir / 'timing_steps.csv'}")
        for index, info in enumerate(audit["rounds"], 1):
            _print_round_timing(index, info)

    if stopped:
        reason = audit["stop_reason"]
        print(f"[active][probabilistic][stop] {reason} ({run_dir / 'audit.json'})")
        if reason == "sim_evidence_clear_pending":
            return replace(result, motion_sent=motion_sent, restore_ok=True, reason=reason)
        if guard_workflow and not clear_observation and not motion_sent and (
            reason != "view_declined" or not getattr(args, "occlusion_guided_grasp", False)
        ):
            # Legacy accepts a single-view result without motion, even if
            # restore_ok=False. Keep this explicit stop out of grasp execution.
            raise ProbabilisticObservationStopped(reason)
        return replace(result, motion_sent=motion_sent, restore_ok=False, reason=reason)

    if getattr(view_args, "table_workspace_state", None) is not None:
        args.table_workspace_state = view_args.table_workspace_state
        args.table_workspace_registered = getattr(view_args, "table_workspace_registered", False)
    if getattr(args, "enable_clear_obstacle", False) and not clear_observation:
        result = replace(result, center_observation=ActiveCenterObservation(
            last_capture.instance, last_capture.mask.astype(np.uint8)))
    final_four_state_sdf = None
    final_voxel_map = None
    if use_four_state and session is not None:
        final_voxel_map = session.voxel_map
        if len(points_base):
            from .four_state_bridge import export_four_state_sdf
            final_four_state_sdf = export_four_state_sdf(session.voxel_map, points_base)
    return replace(
        result,
        motion_sent=motion_sent,
        restore_ok=True,
        reason="fused" if result.used_multiview else "single_view",
        probabilistic_nbv_four_state_sdf=final_four_state_sdf,
        probabilistic_nbv_voxel_map=final_voxel_map,
    )
