"""Appearance memory for recovering an identified target after a scene or view change."""

from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from .depth_processing import _mask_iou


MIN_COLOR_SIMILARITY = 0.55
MIN_CONTOUR_SIMILARITY = 0.45
MIN_APPEARANCE_SCORE = 0.68
MIN_SCORE_LEAD = 0.10


@dataclass(frozen=True)
class TargetAppearance:
    label: str
    mask: np.ndarray
    bounds: tuple
    center_xyz: np.ndarray
    color: tuple
    outline: np.ndarray
    points_xyz: np.ndarray
    T_base_camera: np.ndarray | None = None
    color_samples_lab: np.ndarray | None = None


def _measured_points(xyz_img, mask, args):
    points = xyz_img[mask]
    return points[
        np.isfinite(points).all(axis=1)
        & (points[:, 2] > args.min_depth)
        & (points[:, 2] < args.max_depth)
    ]


def _color_histograms(lab, mask):
    pixels = mask.astype(np.uint8)
    chroma = cv2.calcHist([lab], [1, 2], pixels, [8, 8], [0, 256, 0, 256])
    lightness = cv2.calcHist([lab], [0], pixels, [8], [0, 256])
    return tuple(hist / hist.sum() for hist in (chroma, lightness))


def _color_similarity(left, right):
    chroma, lightness = (float(np.minimum(a, b).sum()) for a, b in zip(left, right))
    # Neutral objects have little chroma contrast. Retain lightness for
    # distinguishing otherwise similar dark and light objects.
    neutral = all(histograms[0][3:5, 3:5].sum() >= 0.80 for histograms in (left, right))
    lightness_weight = 0.65 if neutral else 0.15
    return float(np.clip((1.0 - lightness_weight) * chroma + lightness_weight * lightness, 0.0, 1.0))


def _normalized_outline(mask):
    x, y, width, height = cv2.boundingRect(mask.astype(np.uint8))
    scale = 64 / max(width, height)
    normalized = cv2.resize(
        mask[y:y + height, x:x + width].astype(np.uint8),
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_NEAREST,
    )
    outline = np.zeros((64, 64), dtype=bool)
    h, w = normalized.shape
    top, left = (64 - h) // 2, (64 - w) // 2
    outline[top:top + h, left:left + w] = normalized > 0
    return outline, (x, y, width, height)


def remember_target(bgr, xyz_img, mask, inst, args, out_dir=None, *, T_base_camera=None):
    """Freeze the selected target's appearance and measured camera-frame surface."""
    label = str(inst.get("class_label", inst.get("label", ""))).strip()
    if (label.lower() in {"", "manual", "unknown", "target"}
            or inst.get("selection") == "click_sphere" or inst.get("is_box_only")
            or inst.get("clear_fallback_largest_visible")):
        return None
    mask = np.asarray(mask, dtype=bool).copy()
    if mask.shape != bgr.shape[:2] or np.count_nonzero(mask) < 32:
        return None
    points = _measured_points(xyz_img, mask, args)
    if len(points) < min(32, args.min_target_points):
        return None
    outline, bounds = _normalized_outline(mask)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    samples = lab[mask]
    samples = samples[np.linspace(0, len(samples) - 1, min(len(samples), 2048), dtype=int)].copy()
    appearance = TargetAppearance(
        label, mask, bounds, np.median(points, axis=0),
        _color_histograms(lab, mask), outline,
        points, None if T_base_camera is None else np.asarray(T_base_camera).copy(),
        samples,
    )
    if out_dir is None:
        return appearance
    x, y, width, height = bounds
    crop = bgr[y:y + height, x:x + width]
    folder = Path(out_dir)
    cv2.imwrite(str(folder / "pre_clear_target_color.png"), crop)
    cv2.imwrite(str(folder / "pre_clear_target_mask.png"), mask.astype(np.uint8) * 255)
    (folder / "pre_clear_target_memory.json").write_text(json.dumps({
        "label": label,
        "observed_label": str(inst.get("observed_label", inst.get("label", label))),
        "yolo_confidence": float(inst.get("score", 0.0)),
        "bounds_xywh": bounds,
        "center_camera_m": appearance.center_xyz.tolist(),
        "valid_depth_points": len(points),
    }, indent=2), encoding="utf-8")
    return appearance


def match_target(appearance, bgr, xyz_img, instances, args, mask_for_instance,
                 *, T_base_camera=None, intr=None):
    """Match a measured region, projecting the reference when the camera moved."""
    cross_view = T_base_camera is not None
    reference_mask, reference_center = appearance.mask, appearance.center_xyz
    reference_outline, reference_bounds = appearance.outline, appearance.bounds
    if cross_view:
        T = np.linalg.solve(T_base_camera, appearance.T_base_camera)
        reference_center = reference_center @ T[:3, :3].T + T[:3, 3]
        points = appearance.points_xyz @ T[:3, :3].T + T[:3, 3]
        points = points[points[:, 2] > 0]
        u, v = np.rint(points[:, :2] / points[:, 2, None] * [intr.fx, intr.fy]
                       + [intr.cx, intr.cy]).astype(int).T
        height, width = bgr.shape[:2]
        visible = (0 <= u) & (u < width) & (0 <= v) & (v < height)
        reference_mask = np.zeros((height, width), dtype=np.uint8)
        reference_mask[v[visible], u[visible]] = 1
        if np.count_nonzero(reference_mask) < 32:
            return None, None, [], "too little of the initial target projects into this view"
        reference_mask = cv2.dilate(reference_mask, np.ones((3, 3), dtype=np.uint8)) > 0
        reference_outline, reference_bounds = _normalized_outline(reference_mask)
    elif bgr.shape[:2] != reference_mask.shape:
        return None, None, [], "reference and recapture image sizes differ"
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    radius = float(getattr(args, "active_project_radius", 0.08))
    if not np.isfinite(radius) or radius <= 0:
        return None, None, [], "invalid target tracking radius"
    x, y, width, height = reference_bounds
    region = np.s_[y:y + height, x:x + width]
    reference_area = int(np.count_nonzero(reference_mask))
    rows, qualified = [], []
    for index, inst in enumerate(instances):
        if inst.get("is_box_only"):
            continue
        mask = np.asarray(mask_for_instance(inst, xyz_img, args), dtype=bool)
        if mask.shape != reference_mask.shape or np.count_nonzero(mask) < 32:
            continue
        points = _measured_points(xyz_img, mask, args)
        row = {
            "instance_index": index,
            "label": str(inst.get("label", "unknown")),
            "yolo_confidence": float(inst.get("score", 0.0)),
            "valid_depth_points": len(points),
        }
        rows.append(row)
        if len(points) < args.min_target_points:
            row["reason"] = "insufficient_depth"
            continue
        # Use a supported portion of the surface near the remembered point.
        # The centroid can move when previously occluded parts become visible.
        distance = float(np.quantile(np.linalg.norm(points - reference_center, axis=1), 0.10))
        row["distance_m"] = distance
        if distance > radius:
            row["reason"] = "outside_reference_neighborhood"
            continue
        color = _color_similarity(appearance.color, _color_histograms(lab, mask))
        outline, bounds = _normalized_outline(mask)
        contour = _mask_iou(reference_outline, outline)
        overlap = reference_mask & mask
        overlap_count = np.count_nonzero(overlap)
        if cross_view:
            coverage = overlap_count / reference_area
            row["projected_coverage"] = coverage
            # Reprojected depth is the primary evidence across viewpoints.
            # Color can change with view angle and exposure.
            score = 0.75 * coverage + 0.15 * contour + 0.10 * color
            matches = coverage >= MIN_CONTOUR_SIMILARITY and (
                contour >= MIN_CONTOUR_SIMILARITY or color >= MIN_COLOR_SIMILARITY)
        else:
            if overlap_count >= max(32, 0.30 * reference_area):
                color = max(color, _color_similarity(appearance.color, _color_histograms(lab, overlap)))
                contour = max(contour, _mask_iou(reference_mask[region], mask[region]))
            score = 0.55 * color + 0.35 * contour + 0.10 * (1.0 - distance / radius)
            matches = color >= MIN_COLOR_SIMILARITY and contour >= MIN_CONTOUR_SIMILARITY
        row.update(bounds_xywh=bounds, color=color, contour=contour, score=score)
        if not matches:
            row["reason"] = "appearance_components_below_threshold"
            continue
        qualified.append((score, mask, inst, row))

    qualified.sort(key=lambda item: item[0], reverse=True)
    if not qualified or (not cross_view and qualified[0][0] < MIN_APPEARANCE_SCORE):
        return None, None, rows, "no sufficiently similar instance"
    best, mask, inst, details = qualified[0]
    other = next((item for item in qualified[1:] if _mask_iou(mask, item[1]) < 0.85), None)
    if other is not None and best - other[0] < MIN_SCORE_LEAD:
        return None, None, rows, f"appearance is ambiguous: {best:.3f} versus {other[0]:.3f}"
    details["selected"] = True
    return mask, inst, rows, f"appearance score={best:.3f}"
