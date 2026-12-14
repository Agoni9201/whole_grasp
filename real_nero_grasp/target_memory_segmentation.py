"""Recover a measured RGB-D region without a detector-provided target mask."""

import cv2
import numpy as np
from scipy.spatial import cKDTree


def _measured_table_plane(base, valid, remembered):
    """Fit a supported near-horizontal background below the remembered target."""
    low, high = np.quantile(remembered, [.01, .99], axis=0)
    nearby = valid & np.all((base[:, :, :2] >= low[:2] - .12)
                           & (base[:, :, :2] <= high[:2] + .12), axis=2)
    nearby &= base[:, :, 2] < np.quantile(remembered[:, 2], .25)
    points = base[nearby]
    if len(points) < 200:
        return None
    points = points[np.linspace(0, len(points) - 1, min(6000, len(points)), dtype=int)]
    rng = np.random.default_rng(93)
    best = None
    best_count = 0
    for _ in range(80):
        sample = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        length = np.linalg.norm(normal)
        if length < 1e-8:
            continue
        normal /= length
        normal *= 1 if normal[2] >= 0. else -1
        if normal[2] < .95:
            continue
        offset = -normal @ sample[0]
        inliers = np.abs(points @ normal + offset) <= .003
        support = int(np.count_nonzero(inliers))
        if support > best_count:
            best_count, best = support, (normal, offset, inliers)
    if best is None or best_count < max(200, .50 * len(points)):
        return None
    normal, offset, inliers = best
    center = np.mean(points[inliers], axis=0)
    _, _, axes = np.linalg.svd(points[inliers] - center, full_matrices=False)
    normal = axes[-1]
    normal *= 1 if normal[2] >= 0. else -1
    offset = -normal @ center
    if normal[2] < .95 or np.median(remembered @ normal + offset) < .010:
        return None
    return np.r_[normal, offset]


def segment_target_from_memory(references, bgr, xyz_img, T_base_camera, intr, args):
    """Use frozen identity, projected seeds, color and depth boundaries together.

    Only measured pixels enter the result. The spatial envelope limits search;
    it never becomes the target mask by itself, and no memory points are fused.
    """
    report = {"accepted": False, "method": "memory_rgbd", "candidates": []}

    def reject(reason):
        report["reason"] = reason
        return None, report

    references = [ref for ref in references if ref is not None
                  and ref.T_base_camera is not None and ref.color_samples_lab is not None]
    if not references or intr is None:
        return reject("no calibrated image memory")
    if len({ref.label for ref in references}) != 1:
        return reject("memory labels disagree")
    xyz = np.asarray(xyz_img, dtype=np.float32)
    if xyz.shape != (*bgr.shape[:2], 3):
        return reject("RGB-D shape mismatch")
    T = np.asarray(T_base_camera, dtype=float).reshape(4, 4)
    if not np.isfinite(T).all():
        return reject("invalid camera pose")
    minimum = max(32, int(args.min_target_points))
    radius = float(getattr(args, "active_project_radius", .08))
    if not np.isfinite(radius) or radius <= 0.:
        return reject("invalid tracking radius")
    seed_distance = min(.020, radius)
    grow_distance = min(.040, radius)
    base_memories, colors = [], []
    for ref in references:
        points = np.asarray(ref.points_xyz)
        points = points[np.isfinite(points).all(axis=1)]
        points = points[np.linspace(0, len(points) - 1, min(len(points), 12000), dtype=int)]
        base_memories.append(points @ ref.T_base_camera[:3, :3].T + ref.T_base_camera[:3, 3])
        samples = np.asarray(ref.color_samples_lab, dtype=float)
        # Keep frequent colors, rather than isolated contamination pixels.
        _, inverse, counts = np.unique((samples / 12).astype(int), axis=0,
                                      return_inverse=True, return_counts=True)
        bins = np.argsort(counts)[::-1][:32]
        bins = bins[counts[bins] >= max(2, .005 * len(samples))]
        colors.extend(np.median(samples[inverse == index], axis=0) for index in bins)
    points_base = np.vstack(base_memories)
    if len(points_base) < minimum or not colors:
        return reject("insufficient remembered surface or color")
    lower, upper = np.quantile(points_base, [.01, .99], axis=0)
    envelope_padding = min(.030, radius)
    lower -= envelope_padding
    upper += envelope_padding
    valid = np.isfinite(xyz).all(axis=2) & (xyz[:, :, 2] > args.min_depth) & (xyz[:, :, 2] < args.max_depth)
    base = xyz @ T[:3, :3].T + T[:3, 3]
    table = _measured_table_plane(base, valid, points_base)
    if table is not None:
        valid &= base @ table[:3] + table[3] > .004
        report["table_plane_base"] = table.tolist()
        report["table_exclusion_m"] = .004
    spatial = valid & np.all((base >= lower) & (base <= upper), axis=2)
    indices = np.flatnonzero(spatial)
    if len(indices) < minimum:
        return reject("too little measured depth in memory neighborhood")
    distances, _ = cKDTree(points_base).query(base.reshape(-1, 3)[indices], workers=1)
    near = np.zeros(valid.shape, bool)
    near.flat[indices] = distances <= grow_distance
    close = np.zeros(valid.shape, bool)
    close.flat[indices] = distances <= seed_distance

    # Projection supplies identity seeds in the current camera, not a mask to
    # accept blindly through an occluder or missing depth.
    camera_points = (points_base - T[:3, 3]) @ T[:3, :3]
    camera_points = camera_points[camera_points[:, 2] > 0.]
    pixels = np.rint(camera_points[:, :2] / camera_points[:, 2, None]
                     * [intr.fx, intr.fy] + [intr.cx, intr.cy]).astype(int)
    height, width = valid.shape
    inside = np.all((pixels >= 0) & (pixels < [width, height]), axis=1)
    projected = np.zeros(valid.shape, np.uint8)
    projected[pixels[inside, 1], pixels[inside, 0]] = 1
    projected = cv2.dilate(projected, np.ones((7, 7), np.uint8)) > 0
    if np.count_nonzero(projected) < 12:
        return reject("remembered target is outside the image")

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(float)
    weights = np.array([.5, 1., 1.])
    color_distances, _ = cKDTree(np.asarray(colors) * weights).query(
        lab.reshape(-1, 3)[indices] * weights, workers=1)
    color = np.zeros(valid.shape, bool)
    strong_color = np.zeros(valid.shape, bool)
    color.flat[indices] = color_distances <= 24.
    strong_color.flat[indices] = color_distances <= 16.
    allowed = near & color

    # Cut actual depth jumps before connected-component growth. Adjacent image
    # pixels on an occluding object must not merge merely because colors agree.
    edges = np.zeros(valid.shape, bool)
    for axis in (0, 1):
        first = (slice(None, -1), slice(None)) if axis == 0 else (slice(None), slice(None, -1))
        second = (slice(1, None), slice(None)) if axis == 0 else (slice(None), slice(1, None))
        jump = valid[first] & valid[second] & (np.linalg.norm(xyz[first] - xyz[second], axis=2) > .010)
        edges[first] |= jump
        edges[second] |= jump
    interior = allowed & ~edges
    seeds = interior & close & projected & strong_color
    count, labels, stats, _ = cv2.connectedComponentsWithStats(interior.astype(np.uint8), 8)
    qualified = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < minimum:
            continue
        component = labels == label
        seed_count = int(np.count_nonzero(component & seeds))
        row = {"area": area, "seed_pixels": seed_count}
        report["candidates"].append(row)
        if seed_count < max(12, int(.03 * area)):
            row["reason"] = "insufficient_projected_color_depth_support"
            continue
        # Reject a color region clipped by the search envelope, rather than
        # treating a cut-out patch of a larger object as the remembered target.
        boundary = cv2.dilate(component.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        outside = boundary & valid & ~spatial
        if np.count_nonzero(outside) > max(8, .02 * area):
            row["reason"] = "region_runs_outside_memory_envelope"
            continue
        qualified.append((seed_count, component, row))
    qualified.sort(key=lambda item: item[0], reverse=True)
    if not qualified:
        return reject("no connected region with measured identity support")
    best_seeds, mask, details = qualified[0]
    if len(qualified) > 1 and qualified[1][0] >= .5 * best_seeds:
        return reject("multiple similarly supported memory regions")
    details["selected"] = True
    report.update(accepted=True, reason="projected_color_depth_region", references=len(references),
                  pixels=int(np.count_nonzero(mask)), seed_pixels=best_seeds,
                  seed_distance_m=seed_distance, grow_distance_m=grow_distance,
                  memory_labels=[ref.label for ref in references])
    return mask, report
