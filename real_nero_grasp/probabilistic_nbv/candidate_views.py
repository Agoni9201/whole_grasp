"""Read precomputed fixed-center observation poses and enforce their margins."""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from ..paths import DEFAULT_IK_URDF, PROJECT_ROOT
from .camera_pose import (
    flange_and_camera_poses_from_joints,
    load_handeye_transform,
    validate_observation_pose,
)


def _immutable_array(values, shape):
    array = np.asarray(values, dtype=float)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"expected a finite array with shape {shape}")
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(shape)


@dataclass(frozen=True, slots=True, eq=False)
class ObservationCandidate:
    candidate_id: int
    source: str
    source_tilt_deg: float
    source_azimuth_deg: float
    tilt_deg: float
    azimuth_deg: float
    radius_m: float
    roll_deg: float
    prism_clearance_mm: float
    joint_limit_margin_deg: float
    direction_change_deg: float
    joints_deg: np.ndarray = field(repr=False)
    joints_rad: np.ndarray = field(init=False, repr=False)
    T_base_cam: np.ndarray = field(repr=False)
    T_base_flange: np.ndarray = field(repr=False)
    offline_path_status: str | None = None
    via_joints_deg: tuple = field(default=(), repr=False)

    def __post_init__(self):
        joints = _immutable_array(self.joints_deg, (7,))
        object.__setattr__(self, "joints_deg", joints)
        object.__setattr__(self, "joints_rad", _immutable_array(np.deg2rad(joints), (7,)))
        object.__setattr__(self, "T_base_cam", _immutable_array(self.T_base_cam, (4, 4)))
        object.__setattr__(self, "T_base_flange", _immutable_array(self.T_base_flange, (4, 4)))
        object.__setattr__(self, "via_joints_deg", tuple(
            _immutable_array(waypoint, (7,)) for waypoint in self.via_joints_deg))


@dataclass(frozen=True, slots=True, eq=False)
class CandidatePool:
    center_base_m: np.ndarray = field(repr=False)
    table_plane: np.ndarray = field(repr=False)
    T_flange_cam: np.ndarray = field(repr=False)
    candidates: tuple[ObservationCandidate, ...]
    protected_size_xyz_m: np.ndarray | None = field(default=None, repr=False)
    map_size_xyz_m: np.ndarray | None = field(default=None, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "center_base_m", _immutable_array(self.center_base_m, (3,)))
        object.__setattr__(self, "table_plane", _immutable_array(self.table_plane, (4,)))
        object.__setattr__(self, "T_flange_cam", _immutable_array(self.T_flange_cam, (4, 4)))
        object.__setattr__(self, "candidates", tuple(self.candidates))
        for name in ("protected_size_xyz_m", "map_size_xyz_m"):
            dimensions = getattr(self, name)
            if dimensions is not None:
                size = _immutable_array(dimensions, (3,))
                if np.any(size <= 0):
                    raise ValueError(f"{name} dimensions must be positive")
                object.__setattr__(self, name, size)

    def layer_counts(self) -> dict[float, dict[str, int]]:
        """Count accepted candidates by original tilt layer and source."""
        counts = {}
        for candidate in self.candidates:
            initial = {"exact": 0, "neighbor_margin": 0} if self.protected_size_xyz_m is None else {}
            layer = counts.setdefault(candidate.source_tilt_deg, initial)
            layer[candidate.source] = layer.get(candidate.source, 0) + 1
        return counts


def _read_candidate_records(exact_results, neighbor_results):
    for entry in exact_results:
        if entry["witness"] is not None:
            angles = float(entry["tilt_deg"]), float(entry["azimuth_deg"])
            yield angles, "exact", entry["witness"]
    for entry in neighbor_results:
        # The primary nearest_found field includes solutions on the 0.05 mm boundary.
        witness = entry.get("nearest_found_with_5mm_and_1p5deg_margin")
        if witness is not None:
            angles = float(entry["source_tilt_deg"]), float(entry["source_azimuth_deg"])
            yield angles, "neighbor_margin", witness


def _number(value, label):
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{label}: expected a finite nonnegative number")
    return value


def _repo_path(value):
    return PROJECT_ROOT / value


def load_candidate_pool(config_path_or_dict, *, for_selection=False) -> CandidatePool:
    """Load a YAML path or config mapping with repository-relative source paths.

    Use the historical archives for replay, or the configured scoring pool
    for active selection. Scoring admission does not certify a motion path.
    """
    if isinstance(config_path_or_dict, Mapping):
        config = config_path_or_dict
    else:
        config = yaml.safe_load(Path(config_path_or_dict).read_text(encoding="utf-8"))
    sources = config["sources"]
    filters = config.get("filters", {})
    min_clearance = _number(filters.get("min_prism_clearance_mm", 5.0), "min_prism_clearance_mm")
    min_margin = _number(filters.get("min_joint_limit_margin_deg", 1.5), "min_joint_limit_margin_deg")
    max_change = _number(filters.get("max_direction_change_deg", 10.0), "max_direction_change_deg")
    low = filters.get("min_radius_m")
    high = filters.get("max_radius_m")
    min_radius = 0.0 if low is None else _number(low, "min_radius_m")
    max_radius = np.inf if high is None else _number(high, "max_radius_m")
    if min_radius > max_radius:
        raise ValueError("min_radius_m must be <= max_radius_m")

    selection_path = sources.get("selection_json") if for_selection else None
    protected_size = map_size = None
    if selection_path is not None:
        archive = json.loads(_repo_path(selection_path).read_text(encoding="utf-8"))
        protected_size = archive["protected_size_xyz_m"]
        map_size = archive["map_size_xyz_m"]
        records = [((float(row["tilt_deg"]), float(row["azimuth_deg"])), "fixed_grid", row)
                   for row in archive["candidates"] if row["selection_status"] == "passed"]
    else:
        archive = json.loads(_repo_path(sources["exact_json"]).read_text(encoding="utf-8"))
        neighbor = json.loads(_repo_path(sources["neighbor_json"]).read_text(encoding="utf-8"))
        if not np.allclose(archive["center_base_m"], neighbor["center_base_m"], atol=1e-9, rtol=0):
            raise ValueError("candidate archives disagree on center_base_m")
        records = _read_candidate_records(archive["results"], neighbor["results"])
    center = _immutable_array(archive["center_base_m"], (3,))
    table_plane = _immutable_array(archive["plane_base"], (4,))
    table_config = yaml.safe_load(_repo_path(sources["table_config"]).read_text(encoding="utf-8"))
    configured_plane = _immutable_array(table_config["grasp"]["table_plane"], (4,))
    if not np.allclose(table_plane, configured_plane, atol=1e-9, rtol=0):
        raise ValueError("candidate archive and table config disagree on the base-frame plane")
    T_flange_cam = load_handeye_transform(_repo_path(sources["handeye_json"]))
    urdf = _repo_path(sources.get("urdf", DEFAULT_IK_URDF))

    candidates = []
    accepted_angles = set()
    for source_angles, source, witness in sorted(records, key=lambda r: r[0]):
        clearance = float(witness["prism_clearance_mm"])
        if not np.isfinite(clearance):
            raise ValueError("prism_clearance_mm must be finite")
        offline_status = witness.get("offline_path_status") if source == "fixed_grid" else None
        if source == "fixed_grid" and offline_status not in {"direct", "segmented", "endpoint_collision"}:
            raise ValueError(f"invalid offline path status at {source_angles}")
        margin = _number(witness["joint_limit_margin_deg"], "joint_limit_margin_deg")
        change = _number(witness["direction_change_deg"], "direction_change_deg") if source == "neighbor_margin" else 0.0
        tilt = _number(witness.get("tilt_deg", source_angles[0]), "tilt_deg")
        if offline_status != "endpoint_collision" and clearance < min_clearance - 1e-9:
            continue
        if margin < min_margin - 1e-9 or change > max_change or tilt >= 90:
            continue
        if source_angles in accepted_angles:
            raise ValueError(f"duplicate accepted source angles: {source_angles}")
        accepted_angles.add(source_angles)  # Assign IDs before radius filtering.
        radius = _number(witness["radius_cm"], "radius_cm") / 100.0
        if not min_radius <= radius <= max_radius:
            continue
        azimuth = float(witness.get("azimuth_deg", source_angles[1]))
        roll = float(witness["roll_deg"])
        if not np.isfinite([azimuth, roll]).all() or radius <= 0:
            raise ValueError(f"invalid spherical pose for source angles {source_angles}")
        joints = witness["joints_deg"]
        T_base_flange, T_base_cam = flange_and_camera_poses_from_joints(joints, T_flange_cam, urdf)
        try:
            validate_observation_pose(T_base_cam, center, _immutable_array(witness["position_m"], (3,)),
                                      radius, tilt, azimuth, roll)
        except ValueError as error:
            raise ValueError(f"{source} candidate at source angles {source_angles}: {error}") from error
        candidates.append(ObservationCandidate(
            candidate_id=len(accepted_angles) - 1,
            source=source,
            source_tilt_deg=source_angles[0],
            source_azimuth_deg=source_angles[1],
            tilt_deg=tilt,
            azimuth_deg=azimuth,
            radius_m=radius,
            roll_deg=roll,
            prism_clearance_mm=clearance,
            joint_limit_margin_deg=margin,
            direction_change_deg=change,
            joints_deg=joints,
            T_base_cam=T_base_cam,
            T_base_flange=T_base_flange,
            offline_path_status=offline_status,
            via_joints_deg=witness.get("via_joints_deg", ()) if offline_status == "segmented" else (),
        ))
    return CandidatePool(center, table_plane, T_flange_cam, tuple(candidates), protected_size, map_size)
