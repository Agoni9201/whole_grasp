"""Locate a receiving region from a stationary object's RGB detections.

This is image proximity, not a contact detector or camera-to-base calibration.
The operator must check the displayed region before B. Never track the object
through an armed/opening trial: the accepted region is frozen until reset.
"""
from __future__ import annotations

from pathlib import Path
import math
import os

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT/'models/food5_visible_v3_full_reviewed_corrected_best.pt'


def add_roi_arguments(parser):
    parser.add_argument('--roi-mode', choices=('auto', 'aruco', 'manual'), default='auto',
                        help='auto: YOLO target object; aruco: gripper ArUco marker; manual: R to draw')
    parser.add_argument('--roi-target-class', default='banana',
                        help='Held object class in the local YOLO model, default banana')
    parser.add_argument('--roi-yolo-weights', type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument('--aruco-dict', default='DICT_4X4_50',
                        help='OpenCV ArUco dictionary for --roi-mode aruco')
    parser.add_argument('--aruco-ids', nargs='+', type=int, default=None,
                        help='Optional allowed ArUco marker ID(s) for --roi-mode aruco')
    parser.add_argument('--aruco-expand', type=float, default=3.0,
                        help='ROI half-size multiplier relative to ArUco side length')


def roi_settings(args):
    mode = args.roi_mode
    if getattr(args, 'roi', None) is not None:
        mode = 'manual'  # An explicit region retains the existing R confirmation.
    target = args.roi_target_class.strip().lower()
    if not target:
        raise ValueError('roi-target-class must not be empty')
    weights = args.roi_yolo_weights.expanduser().resolve()
    if mode == 'auto' and not weights.is_file():
        raise ValueError(f'local ROI YOLO weights missing: {weights}')
    expand = float(getattr(args, 'aruco_expand', 3.0))
    aruco_dict = str(getattr(args, 'aruco_dict', 'DICT_4X4_50'))
    aruco_ids = getattr(args, 'aruco_ids', None)
    if mode == 'aruco':
        if not math.isfinite(expand) or expand <= 0.:
            raise ValueError('aruco-expand must be finite and positive')
        resolve_aruco_dictionary_names(aruco_dict)
    return dict(roi_mode=mode, roi_target_class=target, roi_yolo_weights=str(weights),
                aruco_dict=aruco_dict, aruco_ids=aruco_ids, aruco_expand=expand)


class ObjectRegionDetector:
    """Local YOLO only. CPU and one torch thread, in the camera-only worker."""

    def __init__(self, weights, target_class):
        path = Path(weights).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f'local ROI YOLO weights missing: {path}')
        os.environ.setdefault('YOLO_CONFIG_DIR', '/tmp/whole_grasp_handover_yolo')
        Path(os.environ['YOLO_CONFIG_DIR']).mkdir(parents=True, exist_ok=True)
        import torch
        from ultralytics import YOLO
        torch.set_num_threads(1)
        self.model = YOLO(str(path))
        self.target_class = target_class.strip().lower()
        names = self.model.names
        items = names.items() if isinstance(names, dict) else enumerate(names)
        self.class_ids = [int(k) for k, v in items if str(v).lower() == self.target_class]
        if len(self.class_ids) != 1:
            raise ValueError(f'ROI class {self.target_class!r} not uniquely present in model names {names}')

    def detect(self, bgr):
        result = self.model.predict(bgr, classes=self.class_ids, conf=.35,
                                    imgsz=640, device='cpu', verbose=False)[0]
        boxes = result.boxes
        if boxes is None:
            return []
        height, width = bgr.shape[:2]
        rects = boxes.xyxy.detach().cpu().numpy()
        scores = boxes.conf.detach().cpu().numpy()
        return [dict(box=[float(r[0]/width), float(r[1]/height),
                          float(r[2]/width), float(r[3]/height)],
                     confidence=float(score), class_name=self.target_class)
                for r, score in zip(rects, scores)]


def valid_box(box):
    try:
        return (len(box) == 4 and all(math.isfinite(v) for v in box)
                and 0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1
                and box[2]-box[0] >= .01 and box[3]-box[1] >= .01
                and (box[2]-box[0])*(box[3]-box[1]) <= .4)
    except (TypeError, ValueError):
        return False


def intersection_over_union(a, b):
    intersection = max(0., min(a[2], b[2])-max(a[0], b[0])) * max(0., min(a[3], b[3])-max(a[1], b[1]))
    return intersection / ((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection)


def expanded_region(box):
    """35% on each side, at least 4% of image width / 5% of height."""
    if not valid_box(box):
        raise ValueError('invalid target object box')
    dx = max(.04, .35*(box[2]-box[0]))
    dy = max(.05, .35*(box[3]-box[1]))
    return [max(0., box[0]-dx), max(0., box[1]-dy),
            min(1., box[2]+dx), min(1., box[3]+dy)]


class AutoObjectRegion:
    """Require three consistent unique detections over >=0.5 s; then freeze.

    The caller samples at <=4 Hz and only before arming. No image-center,
    previous-scene, largest-object or highest-confidence fallback is allowed.
    """

    interval = .25

    def __init__(self):
        self.reset()

    def reset(self):
        self.roi = self.anchor = self.first_box = self.previous_box = None
        self.first_at = self.last_at = None
        self.count = 0
        self.reason = 'AUTO ROI: waiting for one stable target object'

    def observe(self, detections, at):
        if self.roi is not None:
            return self.roi
        if not math.isfinite(at) or (self.last_at is not None and at <= self.last_at):
            self.reason = 'AUTO ROI: duplicate or invalid frame time'
            return None
        gap = self.last_at is not None and at-self.last_at > 1.
        self.last_at = at
        # Do not discard a bad second candidate and pretend uniqueness.
        if len(detections) != 1:
            self.count, self.first_at = 0, None
            self.reason = ('AUTO ROI: target missing; R for manual ROI' if not detections else
                           'AUTO ROI: multiple targets; R to select the held object')
            return None
        item = detections[0]
        box, confidence = item.get('box'), item.get('confidence', 0.)
        if not valid_box(box) or not math.isfinite(confidence) or confidence < .35:
            self.count, self.first_at = 0, None
            self.reason = 'AUTO ROI: target geometry/confidence invalid; R for manual ROI'
            return None
        consistent = (not gap and self.count and
                      intersection_over_union(self.first_box, box) >= .6 and
                      intersection_over_union(self.previous_box, box) >= .6)
        if not consistent:
            self.first_box, self.first_at, self.count = list(box), at, 0
        self.previous_box = list(box)
        self.count += 1
        self.reason = 'AUTO ROI: checking stable target; keep hands away'
        if self.count >= 3 and at-self.first_at >= .5:
            self.roi = expanded_region(box)
            self.anchor = dict(item, box=list(box), frame_monotonic=at,
                               stable_detections=self.count, stable_seconds=at-self.first_at)
            self.reason = 'AUTO ROI frozen: check held object inside green box, then hands OFF + B'
        return self.roi


def aruco_expanded_region(item, *, expand_scale=3.0, min_w=0.14, min_h=0.18):
    """Expand a gripper-mounted ArUco marker box proportionally into a 2D receiving ROI."""
    box = item.get('box')
    if not valid_box(box):
        raise ValueError('invalid ArUco marker box')
    scale = float(expand_scale)
    if not math.isfinite(scale) or scale <= 0.:
        raise ValueError('aruco expand_scale must be finite and positive')
    cx = 0.5 * (box[0] + box[2])
    cy = 0.5 * (box[1] + box[3])
    sx = float(item.get('side_norm_x', box[2] - box[0]))
    sy = float(item.get('side_norm_y', box[3] - box[1]))
    half_w = max(0.5 * float(min_w), scale * sx)
    half_h = max(0.5 * float(min_h), scale * sy)
    return [max(0., cx - half_w), max(0., cy - half_h),
            min(1., cx + half_w), min(1., cy + half_h)]


_ARUCO_ALL_DICTS = (
    'DICT_ARUCO_ORIGINAL',
    'DICT_4X4_50', 'DICT_4X4_100', 'DICT_4X4_250', 'DICT_4X4_1000',
    'DICT_5X5_50', 'DICT_5X5_100', 'DICT_5X5_250', 'DICT_5X5_1000',
    'DICT_6X6_50', 'DICT_6X6_100', 'DICT_6X6_250', 'DICT_6X6_1000',
    'DICT_7X7_50', 'DICT_7X7_100', 'DICT_7X7_250', 'DICT_7X7_1000',
)


def resolve_aruco_dictionary_names(name):
    import cv2
    key = str(name).strip()
    if key == 'ARUCO_ROS_ALL':
        return list(_ARUCO_ALL_DICTS)
    if not key.startswith('DICT_') or not hasattr(cv2.aruco, key):
        raise ValueError(f'unsupported ArUco dictionary: {name!r}')
    return [key]


class ArucoRegionDetector:
    """2D ArUco detector for calibration-free gripper-centered receiving ROI."""

    def __init__(self, aruco_dict='DICT_4X4_50', marker_ids=None):
        import cv2
        self.aruco_dict_name = str(aruco_dict)
        self.marker_ids = None if marker_ids is None else {int(m) for m in marker_ids}
        params = cv2.aruco.DetectorParameters()
        self._detectors = [
            (name, cv2.aruco.ArucoDetector(
                cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name)), params))
            for name in resolve_aruco_dictionary_names(self.aruco_dict_name)
        ]

    def detect(self, bgr):
        import cv2
        import numpy as np
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        height, width = gray.shape[:2]
        found = []
        seen_ids = set()
        for dict_name, detector in self._detectors:
            corners_list, ids, _ = detector.detectMarkers(gray)
            if ids is None or len(ids) == 0:
                continue
            for corners, raw_id in zip(corners_list, ids.reshape(-1)):
                mid = int(raw_id)
                if self.marker_ids is not None and mid not in self.marker_ids:
                    continue
                if mid in seen_ids:
                    continue
                pts = np.asarray(corners, dtype=float).reshape(4, 2)
                if not np.isfinite(pts).all():
                    continue
                edges = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
                side_px = float(np.mean(edges))
                if side_px < 6.0:
                    continue
                xmin = float(np.clip(np.min(pts[:, 0]) / width, 0., 1.))
                ymin = float(np.clip(np.min(pts[:, 1]) / height, 0., 1.))
                xmax = float(np.clip(np.max(pts[:, 0]) / width, 0., 1.))
                ymax = float(np.clip(np.max(pts[:, 1]) / height, 0., 1.))
                if xmax <= xmin or ymax <= ymin:
                    continue
                seen_ids.add(mid)
                found.append(dict(
                    box=[xmin, ymin, xmax, ymax],
                    confidence=1.0,
                    class_name=f'aruco_{mid}',
                    marker_id=mid,
                    aruco_dict=dict_name,
                    side_px=side_px,
                    side_norm_x=side_px / float(width),
                    side_norm_y=side_px / float(height),
                    corners_pixel=pts.tolist(),
                ))
        return found


class AutoArucoRegion:
    """Require three consistent gripper-ArUco detections over >=0.4 s; then freeze."""

    interval = .15

    def __init__(self, *, expand_scale=3.0, min_w=0.14, min_h=0.18):
        self.expand_scale = float(expand_scale)
        self.min_w = float(min_w)
        self.min_h = float(min_h)
        self.reset()

    def reset(self):
        self.roi = self.anchor = self.first_box = self.previous_box = None
        self.first_at = self.last_at = None
        self.count = 0
        self.reason = 'ARUCO ROI: waiting for stable gripper marker'

    def observe(self, detections, at):
        if self.roi is not None:
            return self.roi
        if not math.isfinite(at) or (self.last_at is not None and at <= self.last_at):
            self.reason = 'ARUCO ROI: duplicate or invalid frame time'
            return None
        gap = self.last_at is not None and at - self.last_at > 1.
        self.last_at = at
        if not detections:
            self.count, self.first_at = 0, None
            self.reason = 'ARUCO ROI: marker not visible; R for manual ROI'
            return None
        # When multiple allowed gripper markers are visible (e.g. left/right faces),
        # pick the largest (most frontal) marker deterministically.
        item = max(detections, key=lambda d: float(d.get('side_px', 0.)))
        box = item.get('box')
        if not valid_box(box):
            self.count, self.first_at = 0, None
            self.reason = 'ARUCO ROI: marker geometry invalid; R for manual ROI'
            return None
        consistent = (not gap and self.count and
                      intersection_over_union(self.first_box, box) >= .5 and
                      intersection_over_union(self.previous_box, box) >= .5)
        if not consistent:
            self.first_box, self.first_at, self.count = list(box), at, 0
        self.previous_box = list(box)
        self.count += 1
        self.reason = f'ARUCO ROI: locking marker id={item.get("marker_id")} ({self.count}/3)'
        if self.count >= 3 and at - self.first_at >= .4:
            self.roi = aruco_expanded_region(
                item, expand_scale=self.expand_scale, min_w=self.min_w, min_h=self.min_h)
            self.anchor = dict(item, box=list(box), frame_monotonic=at,
                               stable_detections=self.count, stable_seconds=at - self.first_at)
            self.reason = f'ARUCO ROI frozen (id={item.get("marker_id")}): R to override, C to reacquire'
        return self.roi
