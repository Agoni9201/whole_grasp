#!/usr/bin/env python3
"""Offline compact GenX checks and explicit physical labels; no robot driver."""
import argparse
import json
import hashlib
from collections import Counter
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from real_nero_grasp.genx_training_log import points32, transform, annotate_physical_result


def verify_scene(directory):
    directory = Path(directory)
    required = {"object_points.npy", "environment_points.npy", "scene_meta.json",
                "raw_grasps.json", "refined_grasps.json"}
    assert {p.name for p in directory.iterdir() if p.is_file()} == required, "scene must contain exactly five files"
    meta = json.loads((directory / "scene_meta.json").read_text())
    raw = json.loads((directory / "raw_grasps.json").read_text())
    refined = json.loads((directory / "refined_grasps.json").read_text())
    for name in ("object_points", "environment_points"):
        array = np.load(directory / f"{name}.npy", allow_pickle=False)
        assert array.dtype == np.float32
        points32(array)
        if meta[name]["available"]:
            assert len(array) == meta[name]["count"]
            assert hashlib.sha256(array.tobytes()).hexdigest() == meta[name]["sha256"]
    if meta["object_points"]["available"]:
        transform(meta["T_base_object_points"])
        if meta.get("schema_version", 1) >= 3:
            assert meta["object_points"]["frame"] == "base_link"
            assert meta["environment_points"]["frame"] == "base_link"
            assert np.allclose(meta["T_base_object_points"], np.eye(4), atol=1e-12, rtol=0)
            centered = transform(meta["T_base_genx_centered_camera"])
            local = np.eye(4)
            origin = np.asarray(meta["genx_model"]["model_input_origin_camera_m"])
            assert origin.shape == (3,) and np.isfinite(origin).all()
            local[:3, 3] = origin
            # Tilted-table captures use the registered table frame inside the sampler.
            model_frame = transform(meta["genx_model"].get("T_camera_model_frame", np.eye(4)))
            np.testing.assert_allclose(centered, transform(meta["T_base_camera"]) @ model_frame @ local,
                                       atol=1e-9, rtol=0)
    if "T_base_camera" in meta:
        transform(meta["T_base_camera"])
        transform(meta["T_genx_asset_tcp"])
    for name in ("q_planning_start", "q_generation_start"):
        item = meta.get(name)
        if item and item["status"] == "available":
            q = np.asarray(item["value_rad"])
            assert q.shape == (7,) and np.isfinite(q).all()
    assert meta["pose_frame"] == "base_link"
    assert meta["gripper_reference"] == "GenX canonical asset root"
    ids = {r["candidate_id"] for r in raw}
    assert len(ids) == len(raw)
    variants = {r["variant_id"]: r for r in refined}
    assert len(variants) == len(refined)
    for r in raw:
        transform(r["pose_base_asset"])
        assert hashlib.sha256(np.asarray(r["pose_base_asset"], dtype=np.float64).tobytes()).hexdigest() == r["original_pose_sha256"]
        assert all(v in variants and variants[v]["candidate_id"] == r["candidate_id"] for v in r["variants"])
    valid_status = {"pass", "fail", "not_validated", "timeout_or_budget", "error"}
    for r in raw + refined:
        assert r["validation_status"] in valid_status
        if r.get("full_path") == "pass":
            assert r["validation_status"] == "pass"
        assert r["physical_grasp_success"] in (None, True, False)
    for r in refined:
        assert r["candidate_id"] in ids
        parent = next(p for p in raw if p["candidate_id"] == r["candidate_id"])
        assert r["variant_id"] in parent["variants"]
        if r["pose_base_asset"] is not None:
            transform(r["pose_base_asset"])
        if r["physical_grasp_success"] is True:
            assert r["executed"]
    if meta.get("schema_version", 1) >= 2:
        states = meta["teacher_joint_states"]
        contexts = {c["context_id"]: c for c in meta["teacher_contexts"]}
        assert len(contexts) == len(meta["teacher_contexts"])
        for state in states.values():
            q = np.asarray(state["value_rad"])
            assert q.shape == (7,) and np.isfinite(q).all()
        for context in contexts.values():
            assert context["initial_q_ref"] in states
            transform(context["pregrasp_pose_base_tcp"])
            if context["generation_scene_id"] != meta["scene_id"]:
                assert context["generation_max_abs_delta_rad"] is None, "cannot compare a reused candidate to local generation q"
        for r in refined:
            parent = next(p for p in raw if p["candidate_id"] == r["candidate_id"])
            assert r["planning_scene_id"] == meta["scene_id"]
            assert r["generation_state_ref"]["scene_id"] == parent.get("generation_scene_id", meta["scene_id"])
            assert all(key in contexts for key in r["teacher_context_ids"])
            for key in ("pregrasp_pose_base_tcp", "pregrasp_pose_base_flange"):
                if r[key] is not None:
                    transform(r[key])
            for call in r["pregrasp_ik_calls"]:
                transform(call["pose_base_tcp"])
                transform(call["pose_base_flange"])
                assert call["seed_q_ref"] in states
                assert call["teacher_context_id"] is None or call["teacher_context_id"] in contexts
            for metrics in r["contact_metrics"]:
                for key in ("left_contact_depth_m", "right_contact_depth_m", "center_offset_m", "max_finger_penetration_m"):
                    assert metrics[key] is None or np.isfinite(metrics[key])
                clearance = metrics["minimum_finger_surface_clearance_m"]
                penetration = metrics["max_finger_penetration_m"]
                if clearance is None:
                    assert penetration is None
                else:
                    assert np.isclose(penetration, max(0., -clearance), atol=1e-12, rtol=0)
            if r["failure_category"] == "table_collision":
                assert r.get("table") == "fail"
            if r["failure_category"] == "pregrasp_ik":
                assert r["pregrasp_ik_calls"] and all(c["status"] == "fail" for c in r["pregrasp_ik_calls"])
        assert meta["passed_variant_ids"] == [r["variant_id"] for r in refined if r.get("full_path") == "pass"]
    size = sum(p.stat().st_size for p in directory.iterdir() if p.is_file())
    assert size == meta["storage_bytes"], "recorded bytes do not match actual files"
    return dict(scene=str(directory), training_complete=meta["training_complete"],
        object_points_frame=meta["object_points"]["frame"],
        schema_version=meta.get("schema_version", 1),
        teacher_context_complete=meta.get("teacher_context_complete"),
        teacher_contexts=len(meta.get("teacher_contexts", [])),
        failure_categories=dict(Counter(r["failure_category"] for r in refined if r.get("failure_category"))),
        object_points=int(len(np.load(directory / "object_points.npy", allow_pickle=False))),
        environment_points=int(len(np.load(directory / "environment_points.npy", allow_pickle=False))),
        raw_candidates=len(raw), refined_attempts=len(refined),
        raw_planning_pass=sum(r["validation_status"] == "pass" for r in raw),
        refined_planning_pass=sum(r["validation_status"] == "pass" for r in refined),
        executed=sum(r["executed"] for r in refined),
        physical_success=sum(r["physical_grasp_success"] is True for r in refined),
        physical_unknown=sum(r["executed"] and r["physical_grasp_success"] is None for r in refined),
        bytes=size, MiB=round(size / 1024**2, 4), recording_errors=meta["recording_errors"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="scene directory or a run/root containing scene directories")
    parser.add_argument("--record-physical-result", choices=("success", "failure", "unknown"),
        help="optional explicit annotation; use after the run, with independent observation")
    parser.add_argument("--observation-source", help="operator/video observation provenance; required for annotation")
    parser.add_argument("--variant-id", help="defaults to selected_variant_id in this scene")
    args = parser.parse_args()
    if args.record_physical_result:
        if not args.observation_source or not (args.path / "scene_meta.json").is_file():
            parser.error("physical annotation requires one scene directory and --observation-source")
        annotate_physical_result(args.path, args.record_physical_result,
                                 args.observation_source, args.variant_id)
    directories = ([args.path] if (args.path / "scene_meta.json").is_file() else
                   sorted(p.parent for p in args.path.rglob("scene_meta.json")))
    if not directories:
        parser.error("No compact scenes found")
    print(json.dumps([verify_scene(p) for p in directories], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
