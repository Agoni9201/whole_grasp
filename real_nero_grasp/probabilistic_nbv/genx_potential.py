"""Adapt one real observation's GraspGenX proposals into cached NBV evidence."""

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral, Real
from threading import Lock
from types import SimpleNamespace

import numpy as np

from tools.real_nero_point_test import DEFAULT_TCP_OFFSET

from ..grasp_geometry import _axis_vector
from ..graspgenx_integration import canonical_to_tcp, gripper_asset, open_gripper_vertices_tcp
from .camera_pose import validate_se3
from .candidate_views import _immutable_array
from .voxel_map import SemanticLabel


def _confidence(value):
    if (not isinstance(value, Real) or isinstance(value, (bool, np.bool_))
            or not 0.0 <= value <= 1.0):
        raise ValueError("raw GraspGenX confidence must be finite and in [0, 1]")
    return float(value)


@dataclass(frozen=True, slots=True, eq=False)
class GraspPotentialCandidate:
    candidate_index: int
    score: float
    T_base_tcp: np.ndarray
    T_base_pregrasp_tcp: np.ndarray
    opening_m: float
    table_clearance_m: float
    passed_known_obstacle_filter: bool

    def __post_init__(self):
        object.__setattr__(self, "score", _confidence(self.score))
        for name in ("T_base_tcp", "T_base_pregrasp_tcp"):
            pose = validate_se3(getattr(self, name), name)
            object.__setattr__(self, name, _immutable_array(pose, (4, 4)))


@dataclass(frozen=True, slots=True)
class GraspPotentialSnapshot:
    observation_version: int
    ready: bool
    reason: str
    raw_count: int
    filtered_count: int
    selected: tuple[GraspPotentialCandidate, ...]
    call_count: int


def _arg(args, name, default):
    return args.get(name, default) if isinstance(args, Mapping) else getattr(args, name, default)


def _proposal_rows(payload, asset_name):
    if payload is None:
        return ()
    if isinstance(payload, Mapping):
        source = payload.get("source")
        if isinstance(source, str) and source.startswith("GraspGenX diffusion, "):
            if source != f"GraspGenX diffusion, {asset_name}":
                raise ValueError("worker proposal asset differs from the configured open gripper")
        # proposal_only=True exposes the candidates before the sampler's top-k.
        payload = payload["training_raw_candidates"] if "training_raw_candidates" in payload else payload["candidates"]
    if isinstance(payload, (str, bytes, Mapping)):
        raise ValueError("expected an iterable of candidate records")
    return tuple(payload)


def _sweep_hits_obstacle(voxel_map, blocked, grasp_vertices, retreat):
    if blocked is None:
        return False
    lower = grasp_vertices.min(axis=0) + np.minimum(retreat, 0)
    upper = grasp_vertices.max(axis=0) + np.maximum(retreat, 0)
    lo, hi = voxel_map.world_to_grid([lower, upper])
    lo, hi = np.maximum(lo, 0), np.minimum(hi + 1, voxel_map.shape)
    if np.any(lo >= hi) or not blocked[tuple(slice(a, b) for a, b in zip(lo, hi))].any():
        return False

    # Sample both endpoints and keep the translation per sample at most half a voxel.
    segments = max(1, int(np.ceil(np.linalg.norm(retreat) / (0.5 * voxel_map.resolution))))
    for s in np.linspace(0.0, 1.0, segments + 1):
        ijk = voxel_map.world_to_grid(grasp_vertices + s * retreat)
        inside = ijk[voxel_map.in_bounds(ijk)]
        if blocked[tuple(inside.T)].any():
            return True
    return False


class GenXPotentialAdapter:
    """Filter and cache proposals for real observations, including failed inference.

    infer_fn(version) may return archived GraspGenX rows or the mapping from
    generate_graspgenx_candidates(..., proposal_only=True). The caller supplies
    the real camera pose corresponding to those rows. The adapter does not
    invoke a model itself or consume virtual camera poses.

    The table thresholds apply to observation guidance only.
    """

    def __init__(self, infer_fn=None, *, args=None, open_gripper_vertices=None, pregrasp_distance=None,
                 table_margin_m=None, table_obstacle_min_height_m=0.010,
                 min_normalized_score=0.30, mapping_top_k=40, table_margin=None):
        if infer_fn is not None and not callable(infer_fn):
            raise TypeError("infer_fn must be callable or None")
        if not isinstance(mapping_top_k, Integral) or mapping_top_k <= 0:
            raise ValueError("mapping_top_k must be a positive integer")
        if pregrasp_distance is None:
            pregrasp_distance = _arg(args, "pregrasp_distance", None)
        if pregrasp_distance is None:
            pregrasp_distance = _arg(args, "pregrasp_offset", 0.05)
        if table_margin_m is not None and table_margin is not None:
            raise ValueError("specify only one of table_margin_m and its legacy alias table_margin")
        if table_margin_m is None:
            table_margin_m = -0.010 if table_margin is None else table_margin
        distance, margin = float(pregrasp_distance), float(table_margin_m)
        obstacle_height = float(table_obstacle_min_height_m)
        if not np.isfinite([distance, margin, obstacle_height]).all() or distance < 0:
            raise ValueError("table thresholds must be finite and pregrasp_distance must be finite and nonnegative")

        # The repository CAD helper memoizes on args. Give it a private copy
        # of only the geometry parameters so caller state remains untouched.
        self._args = SimpleNamespace(
            tcp_offset=tuple(_arg(args, "tcp_offset", DEFAULT_TCP_OFFSET)),
            tool_approach_axis=_arg(args, "tool_approach_axis", "x"),
            tcp_gripper_width_axis=_arg(args, "tcp_gripper_width_axis", "z"),
            gripper_open_width=_arg(args, "gripper_open_width", 0.100),
            gripper_hardware_max_width=_arg(args, "gripper_hardware_max_width", 0.100),
        )
        self._asset_name, self._opening_m = gripper_asset(self._args)
        self._approach = _axis_vector(self._args.tool_approach_axis)
        self._infer_fn = infer_fn
        self._pregrasp_distance = distance
        self._table_margin = margin
        self._table_obstacle_min_height_m = obstacle_height
        self._min_score = _confidence(min_normalized_score)
        self._top_k = int(mapping_top_k)
        self._canonical_tcp = None
        self._vertices = None if open_gripper_vertices is None else self._validate_vertices(open_gripper_vertices)
        self._lock = Lock()
        self._map = None
        self._version = None
        self._snapshots = {}
        self._call_count = 0

    @staticmethod
    def _validate_vertices(vertices):
        vertices = np.asarray(vertices, dtype=float)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
            raise ValueError("open gripper CAD vertices must be a nonempty (N, 3) array")
        return _immutable_array(vertices, vertices.shape)

    @property
    def call_count(self):
        """Total inference callback invocations, including failed attempts."""
        return self._call_count

    def invalidate(self):
        """Discard cached snapshots while keeping CAD geometry and the call counter."""
        with self._lock:
            self._snapshots.clear()

    def get_or_compute(self, voxel_map, T_base_cam, *, scene_key) -> GraspPotentialSnapshot:
        """Use one successful or failed inference per (map version, scene key)."""
        with self._lock:
            version = voxel_map.version
            if self._map is not voxel_map or self._version != version:
                self._map, self._version = voxel_map, version
                self._snapshots.clear()
            key = (version, scene_key)
            if key in self._snapshots:
                return self._snapshots[key]
            pose = validate_se3(T_base_cam, "T_base_cam")
            result = self._compute(voxel_map, version, pose)
            if voxel_map.version != version:
                return self._snapshot(version, "observation_changed_during_computation", result.raw_count)
            self._snapshots[key] = result
            return result

    def _snapshot(self, version, reason, raw_count=0, filtered_count=0, selected=()):
        return GraspPotentialSnapshot(version, bool(selected), reason, raw_count, filtered_count,
                                      tuple(selected), self._call_count)

    def _camera_tcp(self, row):
        opening = row.get("opening_m", row.get("physical_aperture_opening", self._opening_m))
        if not np.isclose(float(opening), self._opening_m, atol=0.0005, rtol=0):
            raise ValueError("proposal opening does not match the configured CAD asset")
        if row.get("genx_tcp_pose_camera") is not None:
            return validate_se3(row["genx_tcp_pose_camera"], "genx_tcp_pose_camera")
        canonical = validate_se3(row["pose_camera"], "pose_camera")
        if self._canonical_tcp is None:
            self._canonical_tcp = canonical_to_tcp(self._args)
        return canonical @ self._canonical_tcp

    def _compute(self, voxel_map, version, T_base_cam):
        if self._infer_fn is None:
            return self._snapshot(version, "inference_unavailable")
        self._call_count += 1
        try:
            payload = self._infer_fn(version)
        except Exception as error:
            return self._snapshot(version, f"inference_failed:{type(error).__name__}: {error}")
        try:
            rows = _proposal_rows(payload, self._asset_name)
        except (KeyError, TypeError, ValueError) as error:
            return self._snapshot(version, f"invalid_inference_output: {error}")
        if not rows:
            return self._snapshot(version, "no_inference_candidates")
        if self._vertices is None:
            try:
                self._vertices = self._validate_vertices(open_gripper_vertices_tcp(self._args))
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                return self._snapshot(version, f"cad_unavailable: {error}", len(rows))

        plane = voxel_map.table_plane
        blocked = voxel_map.occupied_mask() & (voxel_map.semantic_label == SemanticLabel.NON_TARGET)
        obstacle_cells = np.nonzero(blocked)
        if obstacle_cells[0].size:
            centers = voxel_map.grid_to_world(np.column_stack(obstacle_cells))
            blocked[obstacle_cells] = plane.signed_height(centers) > self._table_obstacle_min_height_m
        blocked = blocked if blocked.any() else None
        selected = []
        geometry_count = 0
        valid_score_count = 0
        pose_count = 0
        pose_error = None
        for order, row in enumerate(rows):
            if not isinstance(row, Mapping):
                pose_error = "candidate row must be a mapping"
                continue
            index = next((row[key] for key in ("candidate_index", "generator_index", "index", "idx") if key in row), order)
            if not isinstance(index, Integral) or isinstance(index, (bool, np.bool_)) or index < 0:
                pose_error = "candidate index must be a nonnegative integer"
                continue
            try:
                T_tcp = validate_se3(T_base_cam @ self._camera_tcp(row), "T_base_tcp")
            except (KeyError, TypeError, ValueError, OSError) as error:
                pose_error = str(error)
                continue
            pose_count += 1
            retreat = -self._pregrasp_distance * (T_tcp[:3, :3] @ self._approach)
            vertices = self._vertices @ T_tcp[:3, :3].T + T_tcp[:3, 3]
            initial_clearance = float(np.min(plane.signed_height(vertices)))
            # Table signed height is affine under this fixed-orientation translation.
            clearance = initial_clearance + min(0.0, float(np.dot(plane.normal, retreat)))
            if clearance < self._table_margin or _sweep_hits_obstacle(voxel_map, blocked, vertices, retreat):
                continue
            geometry_count += 1
            try:
                score = _confidence(row.get("raw_score", row.get("score")))
            except ValueError:
                continue
            valid_score_count += 1
            if score < self._min_score:
                continue
            T_pregrasp = T_tcp.copy()
            T_pregrasp[:3, 3] += retreat
            selected.append(GraspPotentialCandidate(int(index), score, T_tcp, T_pregrasp,
                                                    self._opening_m, clearance, True))

        selected.sort(key=lambda candidate: (-candidate.score, candidate.candidate_index))
        if selected:
            reason = "ok"
        elif not pose_count:
            reason = f"no_valid_candidate_poses: {pose_error}"
        elif not geometry_count:
            reason = "no_candidates_passed_geometry"
        elif not valid_score_count:
            reason = "no_valid_scores"
        else:
            reason = "no_candidates_above_score_threshold"
        return self._snapshot(version, reason, len(rows), geometry_count, selected[:self._top_k])
