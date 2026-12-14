"""M1 training scenes from the compact captures and their reviewed IK audit."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch

from .scripts.audit_compact import centered_points, load_chain, read_capture, read_pose


FEATURES = {
    "version": "m1-geometry-v1",
    "scene_fields": [["z_obj", 512], ["z_env", 17], ["z_table", 6], ["q_cur", 7], ["z_frame", 9]],
    "frame_position_scale_m": 1.0,
    "environment_radius_m": 0.35,
    "environment_min_height_m": 0.015,
    "octant_order": "index = 4*(dx>=0) + 2*(dy>=0) + (dz>=0)",
    "table": "[nx, ny, nz, plane_offset_m, signed_center_distance_m, clearance_m]",
    "frame": "[center_xyz_m / scale, rotation_col0_xyz, rotation_col1_xyz]",
    "joint_normalization": "2*(q-lower)/(upper-lower)-1",
}


@dataclass
class CaptureScene:
    scene_id: str
    object_class: str
    variant_ids: list[str]
    candidate_ids: list[str]
    points: torch.Tensor
    poses: torch.Tensor
    geometry: torch.Tensor
    meta: dict


def scene_geometry(environment, center_to_base, table_normal, table_offset, clearance, joints, limits):
    """Build positional conditions shared by training and a future sampler."""
    center_to_base = read_pose(center_to_base)
    n = np.asarray(table_normal)
    if n.shape != (3,) or not np.isclose(np.linalg.norm(n), 1.0) or n[2] <= 0:
        raise ValueError("expected an upward unit table normal")
    if not np.isfinite([table_offset, clearance]).all() or clearance < 0:
        raise ValueError("invalid table configuration")
    center = center_to_base[:3, 3]
    radius = FEATURES["environment_radius_m"]
    sectors = np.tile([0.0, 1.0], (8, 1))
    if environment is not None:
        relative = environment - center
        distances = np.linalg.norm(relative, axis=1)
        height = environment @ n - table_offset
        local = (distances <= radius) & (height > FEATURES["environment_min_height_m"])
        sign_index = (relative[local] >= 0) @ np.array([4, 2, 1])
        near = distances[local]
        for index in range(8):
            in_sector = sign_index == index
            if in_sector.any():
                sectors[index] = [in_sector.mean(), near[in_sector].min() / radius]
    env = np.r_[sectors.ravel(), float(environment is not None)]
    table = np.r_[n, table_offset, n @ center - table_offset, clearance]
    lower, upper = limits.T
    if joints.shape != (7,) or not np.isfinite(joints).all() or np.any((joints < lower) | (joints > upper)):
        raise ValueError("q_generation_start is invalid or exceeds the audited URDF limits")
    q = 2 * (joints - lower) / (upper - lower) - 1
    frame = np.r_[center / FEATURES["frame_position_scale_m"], center_to_base[:3, :2].T.ravel()]
    return torch.tensor(np.r_[env, table, q, frame], dtype=torch.float32)


def scene_inputs(files, whole_grasp):
    """Validate compact v3 scene arrays and construct the original M1 conditions."""
    meta = json.loads(files["scene_meta.json"])
    scene_id = meta["scene_id"]
    units = meta["units"]
    if (meta["schema_version"], meta["pose_frame"], units["length"], units["joints"]) != (
        3, "base_link", "m", "rad"
    ) or meta["gripper_reference"] != "GenX canonical asset root":
        raise ValueError(f"{scene_id}: incompatible coordinate convention")
    urdf_record = meta["configuration_files"]["ik_urdf"]
    urdf = whole_grasp / urdf_record["path"].split("/whole-grasp/", 1)[1]
    if sha256(urdf.read_bytes()).hexdigest() != urdf_record["sha256"]:
        raise ValueError(f"{scene_id}: IK URDF identity mismatch")
    config = meta["configuration"]
    chain = load_chain(urdf, config["ik_base_link"], config["ik_tip_link"])
    limits = np.array([[j[3], j[4]] for j in chain])
    scene_feature_config = {
        **FEATURES, "joint_names": [j[0] for j in chain],
        "joint_limits_rad": limits.tolist(), "ik_urdf_sha256": urdf_record["sha256"],
        "units": {"length": "m", "joints": "rad"},
    }
    point_clouds = {}
    for name in ("object_points", "environment_points"):
        points = np.load(BytesIO(files[f"{name}.npy"]), allow_pickle=False)
        if (points.shape != (meta[name]["count"], 3) or points.dtype != np.float32
                or not np.isfinite(points).all() or meta[name]["frame"] != "base_link"
                or sha256(points.tobytes()).hexdigest() != meta[name]["sha256"]):
            raise ValueError(f"{scene_id}: invalid or mismatched {name}")
        point_clouds[name] = points
    transform = read_pose(meta["T_base_genx_centered_camera"])
    q = meta["q_generation_start"]
    geometry = scene_geometry(point_clouds["environment_points"], transform, [0, 0, 1],
                              meta["table_height_m"], meta["required_table_clearance_m"],
                              np.asarray(q["value_rad"]), limits)
    return meta, point_clouds, geometry, scene_feature_config


def load_scenes(data_root: Path, audit: Path, whole_grasp: Path, *, split=None):
    manifest = None
    if data_root.is_file():
        manifest = json.loads(data_root.read_text())
        if manifest.get("format") != "genx_adapter_clean_v1":
            raise ValueError("unsupported training manifest")
        audit_path = (data_root.parent / manifest["audit"]).resolve()
        if audit.resolve() != audit_path or sha256(audit.read_bytes()).hexdigest() != manifest["audit_sha256"]:
            raise ValueError("training index differs from manifest")
        split = split or "train"
        if split not in {"train", "validation", "test", "all"}:
            raise ValueError("invalid dataset split")
        sources = manifest["scenes"]
    else:
        if split is not None:
            raise ValueError("legacy input has no split manifest")
        sources = [{"archive": path} for path in sorted(data_root.glob("*/scene_*.zip"))]
    audited = [json.loads(line) for line in audit.read_text().splitlines() if line.strip()]
    if len({row["variant_id"] for row in audited}) != len(audited):
        raise ValueError("duplicate training variant ID")
    if manifest and split != "all":
        audited = [row for row in audited if row["split"] == split]
    scenes = []
    consumed = set()
    feature_config = None
    seen_scenes = set()
    for source in sources:
        archive = (data_root.parent / source["archive"]).resolve() if manifest else source["archive"]
        files = read_capture(archive, source.get("prefix"))
        if manifest and any(sha256(value).hexdigest() != source["file_sha256"][key] for key, value in files.items()):
            raise ValueError("source compact files differ from manifest")
        meta = json.loads(files["scene_meta.json"])
        scene_id = meta["scene_id"]
        if scene_id in seen_scenes or (manifest and source["scene_id"] != scene_id):
            raise ValueError("duplicate or mismatched scene ID")
        seen_scenes.add(scene_id)
        rows = [r for r in audited if r["scene_id"] == scene_id]
        if not rows:
            continue
        if manifest and any(r["split"] != source["split"] or r["category"] != "A" for r in rows):
            raise ValueError("clean-target class or scene split differs from manifest")
        meta, point_clouds, geometry, current_features = scene_inputs(files, whole_grasp)
        if feature_config is not None and feature_config != current_features:
            raise ValueError("the captures use different joint metadata")
        feature_config = current_features
        transform = read_pose(meta["T_base_genx_centered_camera"])
        inverse = np.linalg.inv(transform)
        q = meta["q_generation_start"]
        raw_ids = {r["candidate_id"] for r in json.loads(files["raw_grasps.json"])}
        source_rows = {r["variant_id"]: r for r in json.loads(files["refined_grasps.json"])}
        poses = []
        for row in rows:
            variant = row["variant_id"]
            source = source_rows[variant]
            if (variant in consumed or source["candidate_id"] != row["candidate_id"]
                    or row["candidate_id"] not in raw_ids
                    or row["generation_state_ref"] != {"scene_id": scene_id, "field": "q_generation_start"}
                    or row["q_generation_start"] != q or not row["manual_refined"] or not row["ik_feasible"]
                    or row["ik_recheck"]["status"] != "pass"):
                raise ValueError(f"{variant}: invalid training lineage or IK evidence")
            clean = inverse @ read_pose(source["pose_base_asset"])
            if not np.allclose(clean, row["refined_pose_genx_centered_asset"], rtol=0, atol=1e-8):
                raise ValueError(f"{variant}: compact pose and audit pose disagree")
            consumed.add(variant)
            poses.append(clean)
        scenes.append(CaptureScene(
            scene_id, rows[0]["object_class"], [r["variant_id"] for r in rows],
            [r["candidate_id"] for r in rows],
            torch.from_numpy(centered_points(point_clouds["object_points"], transform))[None],
            torch.tensor(np.stack(poses), dtype=torch.float32), geometry, meta,
        ))
    if len(consumed) != len(audited) or not scenes:
        raise ValueError("some clean targets have no matching scene")
    if not manifest and (len(scenes) != 2 or len(audited) != 48):
        raise ValueError("legacy M1 input expects both scenes and all 48 targets")
    return scenes, feature_config
