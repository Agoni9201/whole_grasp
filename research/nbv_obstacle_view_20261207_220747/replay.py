"""Read-only replay of the archived scene and GenX proposals; no robot/model calls."""

import json
import os
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from real_nero_grasp.probabilistic_nbv import evaluate_task_gain, load_candidate_pool
from real_nero_grasp.probabilistic_nbv.distance_field import compute_distance_weights
from real_nero_grasp.probabilistic_nbv.entropy import effective_entropy
from real_nero_grasp.probabilistic_nbv.genx_potential import GenXPotentialAdapter
from real_nero_grasp.probabilistic_nbv.grasp_region_mapping import map_grasp_regions
from real_nero_grasp.probabilistic_nbv.raycast import generate_virtual_camera_rays, transform_rays_to_base
from real_nero_grasp.probabilistic_nbv.session import ActiveObservationSession
from real_nero_grasp.probabilistic_nbv.visibility import VisibilityConfig, _VisibilityContext
from real_nero_grasp.probabilistic_nbv.voxel_map import SemanticLabel


def project(points, pose, intrinsics):
    camera = (points - pose[:3, 3]) @ pose[:3, :3]
    uv = camera[:, :2] / camera[:, 2, None]
    uv = uv * [intrinsics["fx"], intrinsics["fy"]] + [intrinsics["cx"], intrinsics["cy"]]
    return camera[:, 2], np.rint(uv).astype(int)


def depth_support(points, pose, intrinsics, depth):
    z, uv = project(points, pose, intrinsics)
    height, width = depth.shape
    inside = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    measured = np.full(len(points), np.nan)
    measured[inside] = depth[uv[inside, 1], uv[inside, 0]]
    valid = inside & np.isfinite(measured) & (measured > 0)
    blocked = valid & (z - measured > .02)
    return uv, valid, blocked, z - measured


def main():
    output = Path(__file__).resolve().parent
    root = Path("logs/probabilistic_nbv_real/banana/2026-12-07_22-07-47_204349_p292965")
    initial = root / "2026-12-07_22-08-00_073112"
    side = root / "2026-12-07_22-08-34_497774"
    nbv = next(initial.glob("probabilistic_nbv_*"))
    archive = next(path for path in (initial / "multiview_raw").glob("initial_*") if path.is_dir())
    metadata = json.loads((archive / "metadata.json").read_text())
    points = np.load(archive / "clouds.npz")["target_base_points"]
    pose = np.array(metadata["T_base_camera"])
    depth = np.load(archive / "depth_m.npy")
    mask = cv2.imread(str(archive / "selected_target_mask.png"), 0) > 0
    depth[cv2.imread(str(archive / "camera_self_mask.png"), 0) > 0] = 0
    pool = load_candidate_pool("config/probabilistic_nbv.yaml")
    session = ActiveObservationSession(pool)
    observation = session.record_observation(depth, metadata["intrinsics"], pose, points,
        target_mask=mask, non_target_mask=~mask)
    voxel, region = session.voxel_map, session.target_region
    audit = json.loads((nbv / "audit.json").read_text())
    for key, value in asdict(observation).items():
        assert audit["observations"][0][key] == value, (key, value, audit["observations"][0][key])

    worker = nbv / "potential_1/graspgenx"
    payload = json.loads((worker / "candidates.json").read_text())
    request = json.loads((worker / "request.json").read_text())
    # The tilted-table worker writes table-frame poses. Restore exactly the
    # camera-frame API used by generate_graspgenx_candidates(proposal_only=True).
    camera_from_worker = np.linalg.inv(pose) @ np.array(request["T_base_camera"])
    for key in ("candidates", "training_raw_candidates"):
        for row in payload[key]:
            row["pose_camera"] = (camera_from_worker @ np.array(row["pose_camera"])).tolist()
    args = SimpleNamespace(tcp_offset=(.165, 0., -.025, 0., 0., 0.), tool_approach_axis="x",
        tcp_gripper_width_axis="z", gripper_open_width=.1, gripper_hardware_max_width=.1)
    adapter = GenXPotentialAdapter(lambda version: payload, args=args, table_margin_m=-.010,
        table_obstacle_min_height_m=.010, min_normalized_score=.30, mapping_top_k=40)
    snapshot = adapter.get_or_compute(voxel, pose, scene_key="archived-proposals")
    # Reproduce the model used in the archived experiment.
    visibility_config = VisibilityConfig(model="R1_soft", non_target_support_columns=False)
    report = evaluate_task_gain(pool.candidates, voxel, region, metadata["intrinsics"],
        grasp_snapshot=snapshot, grasp_mapping_args=args, distance_model="M3", visibility_model="R1_soft",
        target_points_base=points, resolution_wh=(160, 90), device="cpu", visibility_config=visibility_config)
    replayed = next(score for score in report.ranked_scores if score.candidate_id == 70)
    saved = audit["rounds"][0]["score"]
    differences = {key: getattr(replayed, key) - saved[key]
                   for key in ("total_gain", "geometry_gain", "grasp_gain", "visible_roi_voxels")}
    assert all(abs(value) < 1e-7 for value in differences.values()), differences

    side_view = json.loads((root / "pointcloud_diagnostics/views" / side.name / "view.json").read_text())
    side_pose = np.array(side_view["T_base_camera"])
    side_depth = np.load(side / "depth_m.npy")
    uv, valid, blocked, gap = depth_support(points, side_pose, side_view["intrinsics"], side_depth)
    projection = dict(points=len(points), valid_measured_depth=int(valid.sum()),
        occluded_by_more_than_20mm=int(blocked.sum()),
        blocking_depth_gap_mm=np.percentile(gap[blocked] * 1000, [0, 10, 50, 90, 100]).tolist(),
        expected_target_pixel_bounds=[uv.min(axis=0).tolist(), uv.max(axis=0).tolist()])

    grasp = map_grasp_regions(voxel, snapshot, args=args)
    crop = tuple(slice(lo, hi) for lo, hi in report.union_bbox_ijk)
    union_mask = region.eval_roi_mask | grasp.grasp_roi_mask
    union_mask[crop] &= ~voxel.table_below_mask()[crop]
    union = replace(region, eval_bbox_ijk=report.union_bbox_ijk, eval_roi_mask=union_mask)
    context = _VisibilityContext(voxel, union, visibility_config, "cpu", None)
    rays = generate_virtual_camera_rays(metadata["intrinsics"], (160, 90))
    values = compute_distance_weights("M3", voxel, region).weights[crop]
    values *= effective_entropy(voxel, zero_gain_for_known_free=True)[crop]
    values[voxel.table_below_mask()[crop]] = 0
    values[voxel.occupied_mask()[crop] & (voxel.semantic_label[crop] == SemanticLabel.NON_TARGET)] = 0
    masks = {"known_target_surface": region.target_surface_mask[crop],
             "hypothesized_target_region": region.target_region_mask[crop],
             "unobserved": voxel.unobserved_mask()[crop]}
    visibility_details = []
    for candidate_id in (70, 62, 53, 23, 21, 7):
        candidate = next(view for view in pool.candidates if view.candidate_id == candidate_id)
        origin, directions = transform_rays_to_base(candidate.T_base_cam, rays)
        visibility = context.compute(origin, directions, rays.cos_z, False).visibility_local
        geometry = values * visibility
        detail = dict(candidate_id=candidate_id, by_region={name: dict(voxels=int(selected.sum()),
            visibility_above_001=int((visibility[selected] > .01).sum()),
            mean_visibility=float(visibility[selected].mean()),
            geometry_gain=float(geometry[selected].sum(dtype=np.float64))) for name, selected in masks.items()})
        if candidate_id == 70:
            indices = np.argwhere(geometry > 0)
            centers = voxel.grid_to_world(indices + np.asarray(report.union_bbox_ijk)[:, 0])
            _, valid_gain, blocked_gain, _ = depth_support(centers, side_pose, side_view["intrinsics"], side_depth)
            contributions = geometry[tuple(indices.T)]
            detail["gain_behind_actual_side_depth_by_20mm"] = float(contributions[blocked_gain].sum(dtype=np.float64))
            detail["gain_with_actual_side_depth"] = float(contributions[valid_gain].sum(dtype=np.float64))
            detail["total_geometry_gain"] = float(geometry.sum(dtype=np.float64))
            np.savez_compressed(output / "view70_gain.npz", gain=geometry, visibility=visibility,
                                bbox=np.asarray(report.union_bbox_ijk))
        visibility_details.append(detail)

    result = dict(run_id=root.name, original_observation_reproduced=True,
        original_score_reproduced=True, replay_score_difference=differences, saved_score=saved,
        observation=asdict(observation), target_projection=projection,
        fixed_pool_center_base=pool.center_base_m.tolist(), target_median_base=np.median(points, axis=0).tolist(),
        actual_camera_pose=side_pose.tolist(), ranked_scores=[asdict(score) for score in report.ranked_scores],
        visibility_details=visibility_details,
        limits="A saved-scene replay reproduces this score; only candidate 70 has a measured new RGB-D frame.")
    (output / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    # Replace the preliminary replay, whose grasp poses had not yet been
    # restored from the worker table frame, with the verified public-frame data.
    (output / "replayed_scores.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")

    os.environ.setdefault("MPLCONFIGDIR", "/tmp/whole-grasp-matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(16, 5), layout="constrained")
    axes[0].imshow(cv2.cvtColor(cv2.imread(str(initial / "color.png")), cv2.COLOR_BGR2RGB))
    axes[0].contour(mask, levels=[.5], colors=["yellow"], linewidths=.8)
    axes[0].set_title("Initial view: selected banana outline")
    axes[1].imshow(cv2.cvtColor(cv2.imread(str(side / "color.png")), cv2.COLOR_BGR2RGB))
    axes[1].scatter(uv[blocked, 0], uv[blocked, 1], s=2, c="#ff3b30", alpha=.35)
    axes[1].set_title("View 70: banana projected behind the box\n2,918 / 2,918 points blocked by >20 mm")
    for axis in axes:
        axis.set_axis_off()
    figure.savefig(output / "occlusion_evidence.png", dpi=150)
    plt.close(figure)
    print(json.dumps({"score": saved, "score_difference": differences,
        "projection": projection, "view70": visibility_details[0]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
