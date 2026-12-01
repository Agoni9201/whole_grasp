"""Audit the supplied manual-visual compact captures and replay endpoint IK."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

POSITION_TOL_M = 1e-5
ROTATION_TOL_RAD = 1e-5


def pose(xyz, rpy):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    matrix[:3, 3] = xyz
    return matrix


def read_pose(value):
    matrix = np.asarray(value, dtype=np.float64)
    if (
        matrix.shape != (4, 4)
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8)
        or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-6)
        or not np.isclose(np.linalg.det(matrix[:3, :3]), 1, atol=1e-6)
    ):
        raise ValueError("invalid rigid transform")
    return matrix


def centered_points(base_points, centered_to_base):
    inverse = np.linalg.inv(centered_to_base)
    return (base_points @ inverse[:3, :3].T + inverse[:3, 3]).astype(np.float32)


def xml_pose(origin):
    return pose(*(np.fromstring(origin.attrib[k], sep=" ") for k in ("xyz", "rpy")))


def frame_error(actual, target):
    position = actual[:3, 3] - target[:3, 3]
    rotation = Rotation.from_matrix(target[:3, :3].T @ actual[:3, :3]).as_rotvec()
    return position, rotation


def error_norms(actual, target):
    pos, rot = frame_error(actual, target)
    return [float(np.linalg.norm(pos)), float(np.linalg.norm(rot))]


def load_chain(urdf, base, tip):
    joints = {j.find("child").attrib["link"]: j for j in ET.parse(urdf).findall("joint")}
    result = []
    while tip != base:
        joint = joints[tip]
        if joint.attrib["type"] != "revolute":
            raise ValueError("expected a bounded revolute Nero chain")
        limit = joint.find("limit").attrib
        axis = np.fromstring(joint.find("axis").attrib["xyz"], sep=" ")
        result.append((joint.attrib["name"], xml_pose(joint.find("origin")),
                       axis / np.linalg.norm(axis), float(limit["lower"]), float(limit["upper"])))
        tip = joint.find("parent").attrib["link"]
    chain = result[::-1]
    if [j[0] for j in chain] != [f"joint{i}" for i in range(1, 8)]:
        raise ValueError("unexpected Nero joint order")
    return chain


def fk(chain, q):
    transform = np.eye(4)
    for angle, (_, origin, axis, _, _) in zip(q, chain, strict=True):
        joint_rotation = np.eye(4)
        joint_rotation[:3, :3] = Rotation.from_rotvec(axis * angle).as_matrix()
        transform = transform @ origin @ joint_rotation
    return transform


def replay(chain, target, seed, seed_field):
    lower = np.array([j[3] for j in chain])
    upper = np.array([j[4] for j in chain])

    def residual(q):
        pos, rot = frame_error(fk(chain, q), target)
        return np.concatenate((pos, 0.3 * rot))

    if seed.shape != (7,) or not np.isfinite(seed).all() or np.any((seed < lower) | (seed > upper)):
        raise ValueError(f"{seed_field}: invalid IK seed")
    solution = least_squares(residual, seed, bounds=(lower, upper), method="trf",
                             max_nfev=300, ftol=1e-12, xtol=1e-12, gtol=1e-12)
    pos, rot = error_norms(fk(chain, solution.x), target)
    reached = pos <= POSITION_TOL_M and rot <= ROTATION_TOL_RAD
    return {
        "backend": "scipy.optimize.least_squares/trf; Nero URDF FK",
        "seed_field": seed_field,
        "seed_rad": seed.tolist(),
        "status": "pass" if reached else "not_reproduced",
        "solution_rad": solution.x.tolist() if reached else None,
        "position_error_m": pos,
        "rotation_error_rad": rot,
        "function_evaluations": solution.nfev,
        "minimum_joint_limit_margin_rad": float(np.min(np.minimum(solution.x - lower, upper - solution.x))),
        "max_delta_from_seed_rad": float(np.abs(solution.x - seed).max()),
    }


def read_capture(path, prefix=None):
    with ZipFile(path) as archive:
        if prefix is None and archive.testzip() is not None:
            raise ValueError(f"{path}: invalid archive CRC")
        names = ([prefix + name for name in ("scene_meta.json", "raw_grasps.json", "refined_grasps.json",
                                             "object_points.npy", "environment_points.npy")]
                 if prefix is not None else [name for name in archive.namelist() if not name.endswith("/")])
        files = {Path(name).name: archive.read(name) for name in names}
    required = {"scene_meta.json", "raw_grasps.json", "refined_grasps.json",
                "object_points.npy", "environment_points.npy"}
    if len(names) != len(required) or set(files) != required:
        raise ValueError(f"{path}: unexpected compact file names")
    return files


def audit_scene(archive, whole_grasp):
    files = read_capture(archive)
    meta, raw, refined = (json.loads(files[f"{name}.json"]) for name in
                          ("scene_meta", "raw_grasps", "refined_grasps"))
    config = meta["configuration"]
    if meta["schema_version"] != 3 or meta["pose_frame"] != "base_link":
        raise ValueError("unexpected compact schema or base frame")
    scene_id = meta["scene_id"]
    scene_result = json.loads(archive.with_name("experiment_result.json").read_text())
    archive_urdf = meta["configuration_files"]["ik_urdf"]
    urdf = whole_grasp / archive_urdf["path"].split("/whole-grasp/", 1)[1]
    if sha256(urdf.read_bytes()).hexdigest() != archive_urdf["sha256"]:
        raise ValueError("IK URDF hash differs from capture")
    chain = load_chain(urdf, config["ik_base_link"], config["ik_tip_link"])
    tcp_offset = config["tcp_offset"]
    link7_tcp = pose(tcp_offset[:3], tcp_offset[3:])
    asset_tcp = read_pose(meta["T_genx_asset_tcp"])
    centered_to_base = read_pose(meta["T_base_genx_centered_camera"])
    base_to_centered = np.linalg.inv(centered_to_base)
    camera_to_base = read_pose(meta["T_base_camera"])
    camera_origin = meta["genx_model"]["model_input_origin_camera_m"]
    camera_origin_error = float(np.max(np.abs(centered_to_base - camera_to_base @ pose(camera_origin, [0, 0, 0]))))
    if camera_origin_error > 1e-8:
        raise ValueError("centered camera transform disagrees with camera/origin metadata")

    gripper_root = whole_grasp / "third_party/GraspGenX/assets/x_grippers" / meta["gripper_model"]
    asset_origin = ET.parse(gripper_root / "gripper.urdf").find(
        "./joint[@name='world_to_gripper_flange']/origin")
    flange_origin = ET.parse(whole_grasp / "models/nero_with_gripper.urdf").find(
        "./joint[@name='gripper_flange_joint']/origin")
    recomputed_asset_tcp = xml_pose(asset_origin) @ np.linalg.inv(xml_pose(flange_origin)) @ link7_tcp
    asset_tcp_error = error_norms(recomputed_asset_tcp, asset_tcp)

    point_clouds = {}
    for name in ("object_points", "environment_points"):
        content = files[f"{name}.npy"]
        points = np.load(BytesIO(content), allow_pickle=False)
        if (points.shape != (meta[name]["count"], 3) or points.dtype != np.float32
                or not np.isfinite(points).all() or meta[name]["frame"] != "base_link"):
            raise ValueError(f"{scene_id}: invalid {name}")
        point_clouds[name] = {"shape": list(points.shape), "dtype": str(points.dtype),
                              "frame": meta[name]["frame"],
                              "array_sha256_matches": sha256(points.tobytes()).hexdigest() == meta[name]["sha256"],
                              "file_sha256_matches": sha256(content).hexdigest() == meta[name]["sha256"]}
        if name == "object_points":
            centered = centered_points(points, centered_to_base)
            point_clouds[name]["reconstructed_centered_array_sha256_matches"] = (
                sha256(centered.tobytes()).hexdigest() == meta[name]["model_centered_points_sha256"])
            point_clouds[name]["reconstructed_centered_mean_m"] = centered.mean(axis=0).tolist()

    raw_by_id = {row["candidate_id"]: row for row in raw}
    if len(raw_by_id) != len(raw) or len({r["variant_id"] for r in refined}) != len(refined):
        raise ValueError(f"{scene_id}: duplicate IDs")
    for row in raw:
        read_pose(row["pose_base_asset"])
        if row["generation_scene_id"] != scene_id or not 0 <= row["genx_score"] <= 1:
            raise ValueError(f"{row['candidate_id']}: invalid scene or score")
    passes = {}
    for pass_id in sorted({row["sampler_pass"] for row in raw}):
        group = [row for row in raw if row["sampler_pass"] == pass_id]
        kept = [row for row in group if row["retained_by_sampler_topk"]]
        dropped = [row for row in group if not row["retained_by_sampler_topk"]]
        passes[pass_id] = {"generated": len(group), "retained": len(kept),
                           "sample_indices_unique": len({r["sample_index"] for r in group}) == len(group),
                           "topk_consistent_with_score": min(r["genx_score"] for r in kept)
                           >= max(r["genx_score"] for r in dropped)}

    generation = meta["q_generation_start"]
    planning = meta["q_planning_start"]
    g_start = meta["genx_model"]["generation_started_monotonic"]
    if not (meta["generation_request_monotonic"] <= generation["read_started_monotonic"]
            <= generation["read_completed_monotonic"] <= g_start <= planning["read_started_monotonic"]
            <= planning["read_completed_monotonic"]):
        raise ValueError(f"{scene_id}: inconsistent generation/planning timestamps")

    records = []
    for row in refined:
        parent = raw_by_id[row["candidate_id"]]
        if (row["generation_scene_id"] != scene_id or row["planning_scene_id"] != scene_id
                or row["generation_state_ref"] != {"scene_id": scene_id, "field": "q_generation_start"}
                or row["method"] != "manual_visual" or not row["operator_visual_usable"]):
            raise ValueError(f"{row['variant_id']}: invalid manual label or lineage")
        if row["full_path"] != "not_checked" or row["physical_grasp_success"] is not None:
            raise ValueError(f"{row['variant_id']}: unexpected outcome for this manual audit")
        asset = read_pose(row["pose_base_asset"])
        tcp = read_pose(row["measured_pose_base_tcp"])
        target = tcp @ np.linalg.inv(link7_tcp)
        target_from_asset = asset @ asset_tcp @ np.linalg.inv(link7_tcp)
        target_frame_error = error_norms(target_from_asset, target)
        if max(target_frame_error) > 1e-8:
            raise ValueError(f"{row['variant_id']}: asset/TCP mismatch")
        pre_flange = read_pose(row["pregrasp_pose_base_flange"])
        pre_tcp = read_pose(row["pregrasp_pose_base_tcp"])
        primary = replay(chain, target, np.array(generation["value_rad"]), "q_generation_start")
        secondary = replay(chain, target, np.array(planning["value_rad"]), "q_planning_start")
        observed_fk_error = error_norms(fk(chain, row["measured_joints_rad"]), target)
        records.append({
            "scene_id": scene_id,
            "object_class": scene_result["target"]["selected_label"],
            "candidate_id": row["candidate_id"],
            "variant_id": row["variant_id"],
            "split_group": [scene_id, row["candidate_id"]],
            "sampler_pass": parent["sampler_pass"],
            "sample_index": parent["sample_index"],
            "original_genx_score": parent["genx_score"],
            "original_pose_base_asset": parent["pose_base_asset"],
            "refined_pose_base_asset": row["pose_base_asset"],
            "refined_pose_base_tcp": row["measured_pose_base_tcp"],
            "refined_pose_base_link7": target.tolist(),
            "refined_pose_genx_centered_asset": (base_to_centered @ asset).tolist(),
            "generation_state_ref": row["generation_state_ref"],
            "q_generation_start": generation,
            "q_planning_start": planning,
            "measured_joints_rad": row["measured_joints_rad"],
            "manual_refined": True,
            "ik_feasible": True,
            "ik_capture_status": row["ik"],
            "ik_recheck": primary,
            "ik_secondary_sensitivity_check": secondary,
            "ik_discrepancy": primary["status"] != "pass",
            "asset_tcp_error_m_rad": target_frame_error,
            "pregrasp_tcp_link7_error_m_rad": error_norms(pre_flange @ link7_tcp, pre_tcp),
            "observed_joint_fk_error_m_rad": observed_fk_error,
            "full_path_feasible": "unknown",
            "full_path_capture_status": row["full_path"],
            "runtime_executed": "unknown",
            "runtime_capture_scope": "run-level motion/jog evidence; no per-variant motion-event link",
            "runtime_pose_observed": True,
            "grasp_executed": row["executed"],
            "grasp_execution_started": row["execution_started"],
            "physical_success": "unknown",
            "physical_grasp_success_capture": row["physical_grasp_success"],
            "label_provenance": {
                "manual_refined": {"source": "operator; compact manual_visual", "confidence": "recorded"},
                "ik_feasible": {"source": "operator-confirmed original endpoint IK", "confidence":
                                "independently_rechecked" if primary["status"] == "pass" else "operator_confirmed"},
                "full_path_feasible": {"source": "compact full_path", "confidence": "unknown"},
                "physical_success": {"source": "compact physical_grasp_success", "confidence": "unknown"},
                "runtime_executed": {"source": "experiment_result stage events", "confidence": "run_level_only"},
            },
        })

    return records, {
        "archive": str(archive), "scene_id": scene_id,
        "object_class": scene_result["target"]["selected_label"],
        "raw": len(raw), "retained": sum(r["retained_by_sampler_topk"] for r in raw),
        "table": dict(Counter(r["table"] for r in raw)),
        "refined": len(records),
        "refined_per_candidate": dict(Counter(r["candidate_id"] for r in records)),
        "ik_recheck": dict(Counter(r["ik_recheck"]["status"] for r in records)),
        "secondary_ik_recheck": dict(Counter(r["ik_secondary_sensitivity_check"]["status"] for r in records)),
        "recording_errors": meta["recording_errors"], "point_clouds": point_clouds, "passes": passes,
        "camera_origin_matrix_max_error": camera_origin_error,
        "asset_tcp_asset_vs_capture_error_m_rad": asset_tcp_error,
        "timestamp_monotonic_s": {"request": meta["generation_request_monotonic"],
                                  "generation_q_read_done": generation["read_completed_monotonic"],
                                  "generation_started": g_start,
                                  "planning_q_read_done": planning["read_completed_monotonic"]},
        "generation_vs_planning_max_joint_delta_rad": float(np.max(np.abs(
            np.asarray(generation["value_rad"]) - np.asarray(planning["value_rad"])))),
        "run_outcome": scene_result["outcome"],
        "manual_jog_stage_events": sum("manual_jog" in r["stage"] for r in scene_result["stage_events"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--whole-grasp", type=Path, default=Path("whole-grasp"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records, scenes = [], []
    for archive in sorted(args.data.glob("*/scene_*.zip")):
        rows, scene = audit_scene(archive, args.whole_grasp)
        records.extend(rows)
        scenes.append(scene)
    if not records:
        parser.error("no manual records found")
    if len({r["scene_id"] for r in scenes}) != len(scenes):
        raise ValueError("duplicate scene ID across archives")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "M05_MANUAL_RECORDS.jsonl").open("w") as out:
        for row in records:
            out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    summary = {"scenes": scenes, "records": len(records),
               "ik_position_tolerance_m": POSITION_TOL_M, "ik_rotation_tolerance_rad": ROTATION_TOL_RAD,
               "ik_discrepancies": [r["variant_id"] for r in records if r["ik_discrepancy"]]}
    (args.output / "M05_SUMMARY.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    for scene in scenes:
        print(f"{scene['object_class']}: {scene['refined']} records; IK {scene['ik_recheck']}; "
              f"candidate groups {len(scene['refined_per_candidate'])}")


if __name__ == "__main__":
    main()
