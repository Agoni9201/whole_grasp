"""JSON contracts and calibrated, reusable RGB-D observations."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
import json
from numbers import Integral, Real
from typing import Literal, NamedTuple, get_args

import numpy as np

from sim_backend.env import as_transform
from sim_pipeline.revo_approach import APPROACHES
from sim_pipeline import common  # Registers the hardware perception package.
from real_nero_grasp.perception_evidence import DepthEvidence, representatives, transform


NBVMode = Literal["adaptive", "fixed_3view", "single_view", "geometry_nbv"]
NBV_MODES = get_args(NBVMode)


def _number(value, name, low=None, high=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if (low is not None and value < low) or (high is not None and value > high):
        raise ValueError(f"{name} is out of range")
    return float(value)


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return int(value)


def _choice(value, name, options):
    if value not in options:
        raise ValueError(f"{name} must be one of {options}")


def _string(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _boolean(value, name):
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")


def _json_value(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


class _JSONContract:
    def to_dict(self):
        return json.loads(self.to_json())

    def to_json(self):
        return json.dumps(asdict(self), default=_json_value, allow_nan=False)

    @classmethod
    def from_dict(cls, value):
        return cls(**value)

    @classmethod
    def from_json(cls, value):
        return cls.from_dict(json.loads(value))


@dataclass
class InstanceSummary(_JSONContract):
    instance_id: int
    body_name: str
    label: str
    z_max_base: float
    z_min_base: float
    center_base: list[float]
    depth_delta_m: float
    expanded_iou: float
    valid_points: int
    bbox_xyxy: list[int]

    def __post_init__(self):
        self.instance_id = _integer(self.instance_id, "instance_id")
        _string(self.body_name, "body_name")
        _string(self.label, "label")
        self.z_min_base = _number(self.z_min_base, "z_min_base")
        self.z_max_base = _number(self.z_max_base, "z_max_base", self.z_min_base)
        self.center_base = [_number(v, "center_base") for v in self.center_base]
        self.depth_delta_m = _number(self.depth_delta_m, "depth_delta_m")
        self.expanded_iou = _number(self.expanded_iou, "expanded_iou", 0, 1)
        self.valid_points = _integer(self.valid_points, "valid_points")
        self.bbox_xyxy = [_integer(v, "bbox_xyxy") for v in self.bbox_xyxy]
        if len(self.center_base) != 3 or len(self.bbox_xyxy) != 4:
            raise ValueError("Expected XYZ center and XYXY bounding box")
        x0, y0, x1, y1 = self.bbox_xyxy
        if x0 > x1 or y0 > y1:
            raise ValueError("Inverted XYXY bounding box")


@dataclass
class PerceptionGraspFeedback(_JSONContract):
    object_id: int
    status: Literal["GRASPABLE", "UNGRASPABLE", "LOST"]
    perception_sufficient: bool
    used_side_views: int = 0
    failure_reason: str | None = None
    blocking_instance_ids: list[int] = field(default_factory=list)
    blocking_ratio: dict[str, float] | float = 0.0
    time_breakdown_s: dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        self.object_id = _integer(self.object_id, "object_id")
        _choice(self.status, "status", ("GRASPABLE", "UNGRASPABLE", "LOST"))
        _boolean(self.perception_sufficient, "perception_sufficient")
        self.used_side_views = _integer(self.used_side_views, "used_side_views")
        if self.failure_reason is not None:
            _string(self.failure_reason, "failure_reason")
        self.blocking_instance_ids = [_integer(v, "blocking_instance_ids") for v in self.blocking_instance_ids]
        if isinstance(self.blocking_ratio, Mapping):
            for key in self.blocking_ratio:
                _string(key, "blocking_ratio instance ID")
            self.blocking_ratio = {k: _number(v, "blocking_ratio", 0, 1) for k, v in self.blocking_ratio.items()}
        else:
            self.blocking_ratio = _number(self.blocking_ratio, "blocking_ratio", 0, 1)
        for key in self.time_breakdown_s:
            _string(key, "timing key")
        self.time_breakdown_s = {k: _number(v, k, 0) for k, v in self.time_breakdown_s.items()}


@dataclass
class VLMDecision(_JSONContract):
    action: Literal["ATTEMPT_GRASP", "CLEAR_OBSTACLE", "ABORT"]
    candidate_queue: list[int]
    reason: str
    latency_s: float
    source: Literal["fast_gate", "vlm", "rule"]

    def __post_init__(self):
        _choice(self.action, "action", ("ATTEMPT_GRASP", "CLEAR_OBSTACLE", "ABORT"))
        self.candidate_queue = [_integer(v, "candidate_queue") for v in self.candidate_queue]
        _string(self.reason, "reason")
        self.latency_s = _number(self.latency_s, "latency_s", 0)
        _choice(self.source, "source", ("fast_gate", "vlm", "rule"))


@dataclass
class GraspCandidate(_JSONContract):
    candidate_id: str
    pose_base_asset: list[list[float]]
    pose_base_tcp: list[list[float]]
    score: float
    generator: str
    source_view_count: int
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        _string(self.candidate_id, "candidate_id")
        for name in ("pose_base_asset", "pose_base_tcp"):
            pose = np.asarray(getattr(self, name), dtype=float)
            if pose.shape != (4, 4):
                raise ValueError(f"{name} must be an SE(3) matrix")
            setattr(self, name, as_transform(pose).tolist())
        self.score = _number(self.score, "score")
        _string(self.generator, "generator")
        self.source_view_count = _integer(self.source_view_count, "source_view_count")
        if not isinstance(self.meta, Mapping) or any(not isinstance(k, str) for k in self.meta):
            raise ValueError("meta must map string keys to JSON values")
        self.meta = json.loads(json.dumps(self.meta, default=_json_value, allow_nan=False))


@dataclass
class FrameworkConfig(_JSONContract):
    fast_gate: bool = True
    vlm_mode: Literal["vlm", "rule", "no_clear"] = "vlm"
    nbv_mode: NBVMode = "adaptive"
    generator: Literal["heuristic", "graspgenx", "adapter"] = "heuristic"
    max_side_views_target: int = 2
    max_side_views_obstacle: int = 1
    clear_max_rounds: int = 3
    novel_source_ratio_threshold: float = .30
    supported_fraction_threshold: float = .75
    table_margin: float = -.015
    center_view_first: bool = False  # Explicitly prioritize a center exposure within the view budget.
    return_to_start_after_view: bool = False
    max_admitted_candidates: int = 1
    max_trajectory_preflights: int = 6
    max_archive_frames: int = 4
    view_collision_mode: Literal["oracle", "observed"] = "oracle"
    revo_contact_profile: str | None = None
    revo_opposition: bool = False
    revo_opposition_gate: bool = False
    approach_mode: str = "legacy"

    def __post_init__(self):
        _boolean(self.revo_opposition, "revo_opposition")
        _boolean(self.revo_opposition_gate, "revo_opposition_gate")
        if self.revo_opposition_gate and (self.revo_opposition or self.generator == "heuristic"):
            raise ValueError("Revo gate requires GenX with a separate ranking")
        _choice(self.approach_mode, "approach_mode", APPROACHES)
        if self.revo_opposition and (self.revo_contact_profile or self.generator == "heuristic"):
            raise ValueError("Revo opposition requires GenX without profile ranking")
        if self.revo_contact_profile is not None:
            _string(self.revo_contact_profile, "revo_contact_profile")
            if self.generator == "heuristic":
                raise ValueError("Revo contact ranking requires GenX candidates")
        _boolean(self.fast_gate, "fast_gate")
        _boolean(self.center_view_first, "center_view_first")
        _boolean(self.return_to_start_after_view, "return_to_start_after_view")
        _choice(self.vlm_mode, "vlm_mode", ("vlm", "rule", "no_clear"))
        _choice(self.nbv_mode, "nbv_mode", NBV_MODES)
        _choice(self.view_collision_mode, "view_collision_mode", ("oracle", "observed"))
        _choice(self.generator, "generator", ("heuristic", "graspgenx", "adapter"))
        for key in ("max_side_views_target", "max_side_views_obstacle", "clear_max_rounds"):
            setattr(self, key, _integer(getattr(self, key), key))
        for key in ("max_admitted_candidates", "max_trajectory_preflights", "max_archive_frames"):
            value = _integer(getattr(self, key), key)
            if value < 1:
                raise ValueError(f"{key} must be a positive integer")
            setattr(self, key, value)
        for key in ("novel_source_ratio_threshold", "supported_fraction_threshold"):
            setattr(self, key, _number(getattr(self, key), key, 0, 1))
        self.table_margin = _number(self.table_margin, "table_margin")


@dataclass(frozen=True)
class ObservationFrame:
    rgb: np.ndarray
    depth_m: np.ndarray
    K: np.ndarray
    T_base_camera: np.ndarray
    seg_body_ids: np.ndarray
    view_label: str
    timestamp: float

    def __post_init__(self):
        _string(self.view_label, "view_label")
        object.__setattr__(self, "timestamp", _number(self.timestamp, "timestamp", 0))
        for name in ("rgb", "depth_m", "K", "T_base_camera", "seg_body_ids"):
            value = np.array(getattr(self, name), copy=True)
            value.flags.writeable = False
            object.__setattr__(self, name, value)
        shape = self.depth_m.shape
        if (len(shape) != 2 or self.rgb.shape != (*shape, 3)
                or self.seg_body_ids.shape != shape or self.seg_body_ids.dtype.kind not in "iu"):
            raise ValueError("RGB, depth and integer segmentation must be pixel-aligned")
        if (self.K.shape != (3, 3) or not np.isfinite(self.K).all() or min(self.K[0, 0], self.K[1, 1]) <= 0
                or not np.allclose(self.K, [[self.K[0, 0], 0, self.K[0, 2]],
                                           [0, self.K[1, 1], self.K[1, 2]], [0, 0, 1]])):
            raise ValueError("Expected calibrated, rectified pinhole intrinsics")
        if self.T_base_camera.shape != (4, 4):
            raise ValueError("T_base_camera must be an SE(3) matrix")
        as_transform(self.T_base_camera)

    @classmethod
    def from_sim_frame(cls, frame, view_label):
        return cls(frame.rgb, frame.depth_m, frame.K, frame.T_base_camera,
                   frame.seg_body_ids, view_label, frame.hardware_ms / 1000.)


@dataclass
class InstanceDepthEvidence(DepthEvidence):
    whole_object_mask: np.ndarray
    non_target_instance_ids: np.ndarray  # Pixel body IDs, with -1 for unassigned pixels.


class InstanceObservation(NamedTuple):
    target_points_base: np.ndarray
    environment_points_base: np.ndarray
    views: list[InstanceDepthEvidence]


class ObservationArchive:
    """Rebuild instances from immutable exposures belonging to one physical scene."""

    def __init__(self, frames=(), *, instance_body_ids=None, environment_body_ids=None, voxel_size=.0025,
                 max_frames=None):
        self._frames = []
        self._ignored_body_ids: set[int] = set()
        self.voxel_size = _number(voxel_size, "voxel_size", np.finfo(float).eps)
        if max_frames is None:
            self.max_frames = None
        else:
            limit = _integer(max_frames, "max_frames")
            if limit < 1:
                raise ValueError("max_frames must be a positive integer")
            self.max_frames = limit
        self.instance_body_ids = self._body_ids(instance_body_ids)
        self.environment_body_ids = self._body_ids(environment_body_ids)
        for frame in frames:
            self.add_frame(frame)

    @classmethod
    def for_scene(cls, env, *, voxel_size=.0025, max_frames=None):
        """Use free bodies as instances and include the tabletop in the scene cloud."""
        instances = [env.model.body(name).id for name in env.object_names]
        return cls(instance_body_ids=instances, environment_body_ids=[*instances, env.model.body("table").id],
                   voxel_size=voxel_size, max_frames=max_frames)

    @staticmethod
    def _body_ids(ids):
        return None if ids is None else tuple(_integer(v, "body ID") for v in ids)

    @property
    def frames(self):
        return tuple(self._frames)

    @property
    def ignored_body_ids(self):
        return frozenset(self._ignored_body_ids)

    def ignore_body_ids(self, ids):
        validated = self._body_ids(ids)
        if validated is None:
            raise ValueError("Expected an iterable of body IDs")
        self._ignored_body_ids.update(validated)

    def add_frame(self, frame):
        if not isinstance(frame, ObservationFrame):
            raise TypeError("Expected an ObservationFrame")
        if any(stored.view_label == frame.view_label for stored in self._frames):
            raise ValueError(f"Duplicate view label {frame.view_label!r}")
        # A relabelled exposure is not a new measurement. Do this before FIFO
        # eviction so a replay cannot displace a genuinely different view.
        for stored in self._frames:
            if (stored.timestamp == frame.timestamp
                    and np.array_equal(stored.K, frame.K)
                    and np.array_equal(stored.T_base_camera, frame.T_base_camera)
                    and np.array_equal(stored.depth_m, frame.depth_m, equal_nan=True)
                    and np.array_equal(stored.seg_body_ids, frame.seg_body_ids)):
                return
        self._frames.append(frame)
        if self.max_frames is not None and len(self._frames) > self.max_frames:
            del self._frames[:-self.max_frames]

    def clear(self):
        self._frames.clear()
        self._ignored_body_ids.clear()

    def _overrides(self, value):
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            if len(self._frames) != 1:
                raise ValueError("Use masks keyed by view label for multiple exposures")
            return {self._frames[0].view_label: value}
        unknown = value.keys() - {f.view_label for f in self._frames}
        if unknown:
            raise ValueError(f"Mask overrides reference unknown views: {unknown}")
        return value

    def build_instance_observation_from_archive(self, instance_id, *, target_mask_override=None,
                                                whole_object_mask_override=None):
        """Fuse R_g and the scene outside M_o, preserving per-pixel blocker IDs.

        Masks may be keyed by view label or supplied as arrays for one exposure.
        Each omitted mask defaults to the segmentation of the requested body.
        """
        instance_id = _integer(instance_id, "instance_id")
        target_overrides = self._overrides(target_mask_override)
        whole_overrides = self._overrides(whole_object_mask_override)
        targets, environments, views = [], [], []
        ignored_ids = tuple(self._ignored_body_ids)
        for frame in self._frames:
            ids, z, label = frame.seg_body_ids, frame.depth_m, frame.view_label
            default = ids == instance_id
            target = np.array(target_overrides.get(label, default), dtype=bool, copy=True)
            whole = np.array(whole_overrides.get(label, default), dtype=bool, copy=True)
            if target.shape != z.shape or whole.shape != z.shape or np.any(target & ~whole):
                raise ValueError(f"Expected aligned masks with target mask inside whole-object mask for {label}")
            if ignored_ids:
                ignored = np.isin(ids, ignored_ids)
                if np.any(ignored):
                    dtype = z.dtype if z.dtype.kind == "f" else np.float64
                    z = np.array(z, dtype=dtype, copy=True)
                    z[ignored] = np.nan
                    z.flags.writeable = False
                    target[ignored] = False
                    whole[ignored] = False
            fx, fy, cx, cy = frame.K[0, 0], frame.K[1, 1], frame.K[0, 2], frame.K[1, 2]
            height, width = z.shape
            intrinsics = dict(fx=fx, fy=fy, cx=cx, cy=cy, width=width, height=height)
            valid = np.isfinite(z) & (z > .05) & (z < 3.)
            other = (ids >= 0) & (ids != instance_id) & ~whole
            instance_pixels = other if self.instance_body_ids is None else other & np.isin(ids, self.instance_body_ids)
            blocker_ids = np.where(valid & instance_pixels, ids.astype(np.int64), -1)
            views.append(InstanceDepthEvidence(label, frame.T_base_camera, z, target, intrinsics, whole, blocker_ids))

            environment = (ids >= 0) & ~whole
            if self.environment_body_ids is not None:
                environment &= np.isin(ids, self.environment_body_ids)
            v, u = np.nonzero(valid & (target | environment))
            d = z[v, u]
            xyz = transform(np.column_stack(((u - cx)*d/fx, (v - cy)*d/fy, d)), frame.T_base_camera)
            targets.append(xyz[target[v, u]])
            environments.append(xyz[environment[v, u]])

        def fuse(parts):
            points = np.vstack(parts) if parts else np.empty((0, 3))
            return points[representatives(points, self.voxel_size)]

        return InstanceObservation(fuse(targets), fuse(environments), views)
