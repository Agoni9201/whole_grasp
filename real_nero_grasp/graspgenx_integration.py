"""Fail-closed GraspGenX proposals mapped into the existing Nero workflow."""

import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

from .grasp_geometry import _axis_vector, _rotation_from_axis_constraints
from .paths import PROJECT_ROOT
from genx_adapter.experiment import PROFILES, check_result
from .table_plane import TablePlane


class GenXAdapterError(RuntimeError):
    """An Adapter input or worker failure that must end this workflow."""


ADAPTER_MODELS = ("B0", "B1", "B2", "B3_global", "B3_local", "Ours", *PROFILES)
GUIDED_MODELS = ("B1", "Ours", *PROFILES)


def adapter_options(args):
    model = getattr(args, "genx_adapter_model", "B0")
    if model not in ADAPTER_MODELS:
        raise ValueError(f"GenX Adapter model must be one of {', '.join(ADAPTER_MODELS)}")
    if model == "B0":
        return None
    if args.grasp_generator != "graspgenx" or args.phase == "servo":
        raise ValueError("GenX Adapter requires GraspGenX generation")
    if model == "B1":
        return dict(model="B1", lambda_position=0.0, lambda_rotation=0.0)
    pos = float(args.genx_adapter_lambda_position)
    rot = float(args.genx_adapter_lambda_rotation)
    if not np.isfinite([pos, rot]).all() or min(pos, rot) < 0:
        raise ValueError("GenX Adapter strengths must be finite and nonnegative")
    if model in PROFILES and not pos == rot == PROFILES[model].strength:
        raise ValueError(f"{model} requires both strengths set to {PROFILES[model].strength}")
    if pos == rot == 0 and model not in GUIDED_MODELS:
        return None
    return dict(model=model, lambda_position=pos, lambda_rotation=rot)


def adapter_scene_context(arm, args, target, scene, camera, obstacles, environment_map):
    from .genx_training_log import read_joint_snapshot
    from .runtime import prepare_motion_safety_scene

    def capture():
        state = read_joint_snapshot(arm, "worker_ready_before_generation")
        if state["status"] != "available":
            raise GenXAdapterError(f"Adapter joint feedback unavailable: {state['reason']}")
        try:
            safety_scene = prepare_motion_safety_scene(
                target, scene, camera, args, map_id="genx_adapter_input",
                motion_environment_cloud=obstacles, current_joints=np.asarray(state["value_rad"]),
                environment_map=environment_map,
            )
        except (RuntimeError, ValueError) as exc:
            raise GenXAdapterError(f"Adapter environment preparation failed: {exc}") from exc
        return state, safety_scene.environment_base

    return capture


def graspgenx_worker_launch(args, *worker_args):
    python = Path(args.graspgenx_python).expanduser().absolute()
    if not python.is_file():
        raise FileNotFoundError(f"GraspGenX worker Python missing: {python}")
    env = os.environ.copy()
    env.update(PYTHONNOUSERSITE="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    if getattr(args, "genx_adapter_model", None) in PROFILES:
        # The Nero worker resolves its own assets. Avoid upstream import-time downloads.
        root = PROJECT_ROOT / "third_party/GraspGenX"
        env.setdefault("GRASPGENX_GRIPPER_CFG_DIR", str(root))
        env["GRASPGENX_CHECKPOINT_DIR"] = str(root / "ext/graspgenx_checkpoints")
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    command = [str(python), str(PROJECT_ROOT / "tools/run_graspgenx_worker.py"), *worker_args]
    return command, env


def gripper_asset(args=None):
    opening = min(float(getattr(args, "gripper_open_width", .100)),
                  float(getattr(args, "gripper_hardware_max_width", .100)))
    for mm in (85, 100):
        if abs(opening - mm / 1000) < .0005:
            return f"nero_2f_{mm}", mm / 1000
    raise ValueError(f"[graspgenx] no validated asset for {opening*1000:.1f} mm opening")


def open_gripper_mesh(args=None):
    from .visualization import get_o3d
    name, _ = gripper_asset(args)
    path = PROJECT_ROOT / "third_party/GraspGenX/assets/x_grippers" / name / "coll_mesh.obj"
    mesh = get_o3d().io.read_triangle_mesh(str(path))
    if len(mesh.vertices) < 100 or len(mesh.triangles) < 100:
        raise RuntimeError(f"[graspgenx] Nero collision mesh missing or invalid: {path}")
    return mesh


def _joint_transform(origin):
    result = np.eye(4)
    result[:3, :3] = R.from_euler("xyz", [float(x) for x in origin.attrib["rpy"].split()]).as_matrix()
    result[:3, 3] = [float(x) for x in origin.attrib["xyz"].split()]
    return result


def canonical_to_tcp(args):
    """GenX asset root -> Nero link7 -> configured hardware TCP."""
    source = ET.parse(PROJECT_ROOT / "models/nero_with_gripper.urdf").getroot()
    name, _ = gripper_asset(args)
    asset = ET.parse(PROJECT_ROOT / "third_party/GraspGenX/assets/x_grippers" / name / "gripper.urdf").getroot()
    def joint(root, name):
        element = next(node for node in root.findall("joint") if node.attrib["name"] == name)
        return _joint_transform(element.find("origin"))
    T_canonical_flange = joint(asset, "world_to_gripper_flange")
    T_link7_flange = joint(source, "gripper_flange_joint")
    offset = np.asarray(args.tcp_offset, dtype=float).reshape(6)
    T_link7_tcp = np.eye(4)
    T_link7_tcp[:3, :3] = R.from_euler("xyz", offset[3:]).as_matrix()
    T_link7_tcp[:3, 3] = offset[:3]
    T_canonical_tcp = T_canonical_flange @ np.linalg.inv(T_link7_flange) @ T_link7_tcp
    if not np.isfinite(T_canonical_tcp).all():
        raise ValueError("nonfinite GenX to TCP transform")
    approach = T_canonical_tcp[:3, :3] @ _axis_vector(args.tool_approach_axis)
    width = T_canonical_tcp[:3, :3] @ _axis_vector(args.tcp_gripper_width_axis)
    # The custom GraspGenX asset assumes +Z approaches the object and +X spans its jaws.
    if np.dot(approach, [0, 0, 1]) < .995 or abs(np.dot(width, [1, 0, 0])) < .995:
        raise ValueError("configured Nero TCP axes do not match GraspGenX asset")
    return T_canonical_tcp


def _validate_pose(pose):
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("invalid GraspGenX pose")
    if not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-5):
        raise ValueError("invalid GraspGenX homogeneous row")
    if not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=.01) or np.linalg.det(pose[:3, :3]) < .99:
        raise ValueError("invalid GraspGenX rotation")
    return pose


def grasp_mesh_table_margin(args):
    trial = getattr(args, "grasp_contact_check_clearance", None)
    if trial is not None:
        return float(trial)
    path_margin = getattr(args, "graspgenx_table_path_margin", None)
    if path_margin is not None:
        return float(path_margin)
    table_margin = float(getattr(args, "graspgenx_table_margin", .005))
    if getattr(args, "graspgenx_manual_collect", False):
        return table_margin
    return max(table_margin, float(getattr(args, "motion_path_min_clearance", .005)))


def open_gripper_vertices_tcp(args):
    """Shared CAD geometry for endpoint and sampled configuration checks."""
    vertices = getattr(args, "_open_gripper_vertices_tcp", None)
    if vertices is None:
        inverse = np.linalg.inv(canonical_to_tcp(args))
        vertices = np.asarray(open_gripper_mesh(args).vertices, dtype=float)
        vertices = vertices @ inverse[:3, :3].T + inverse[:3, 3]
        args._open_gripper_vertices_tcp = vertices
    return vertices


def selected_mesh_table_clearance(pre_tcp, grasp_tcp, args):
    """Recheck the actual selected and recentered open mesh before execution."""
    from .transforms import _make_T_from_pose
    pre = _make_T_from_pose(pre_tcp)
    grasp = _make_T_from_pose(grasp_tcp)
    if not np.allclose(pre[:3, :3], grasp[:3, :3], atol=1e-4):
        raise RuntimeError("[grasp][mesh-table] final approach rotates gripper; endpoint table check insufficient")
    vertices = open_gripper_vertices_tcp(args)
    plane = TablePlane.from_args(args)
    minima = [float(np.min(plane.signed_height(vertices @ pose[:3, :3].T + pose[:3, 3])))
              for pose in (pre, grasp)]
    clearance = min(minima)
    if not np.isfinite(clearance) or clearance < float(args.graspgenx_table_margin):
        failure = RuntimeError(
            f"[grasp][mesh-table] open gripper CAD mesh vs table plane z={float(args.table_z):.4f}m: "
            f"modeled table clearance {clearance * 1000:.1f}mm "
            f"< required {float(args.graspgenx_table_margin) * 1000:.1f}mm"
        )
        # Attach the existing check's measured result; same guard, exception
        # type and message. Dataset code need not infer collisions from text.
        failure.training_table_check = dict(status="fail" if np.isfinite(clearance) else "error",
            clearance=float(clearance), required_margin=float(args.graspgenx_table_margin),
            source="gripper_mesh_table_clearance")
        raise failure
    return clearance


def generate_graspgenx_candidates(proposal_cloud, T_base_camera, args, out_dir, *,
                                 measured_target=None, runner=None, adapter_context=None,
                                 proposal_only=False, four_state_sdf=None):
    """Keep native-safe poses first, plus table-rejected poses for refinement only."""
    if args.topdown_grasp or args.fixed_rpy is not None or args.use_current_rpy or args.use_graspnet_depth_advance:
        raise ValueError("GraspGenX requires native orientation, no fixed RPY/topdown/depth override")
    from .graspgenx_evaluation import use_raw_candidates
    raw_candidates = use_raw_candidates(args)
    table_only = bool(getattr(args, "graspgenx_table_only", False))
    table_first = bool(getattr(args, "graspgenx_table_first", False)) and not proposal_only
    auto_advance = args.graspgenx_contact_advance == "auto" and not raw_candidates
    if auto_advance and measured_target is None and not proposal_only:
        raise ValueError("GraspGenX auto contact advance requires the measured target cloud")
    if (int(args.graspgenx_num_grasps) <= 0 or int(args.graspgenx_topk_per_pass) <= 0
            or not np.isfinite(float(args.graspgenx_timeout)) or float(args.graspgenx_timeout) <= 0
            or float(args.graspgenx_table_margin) < 0 or float(args.pregrasp_offset) < 0):
        raise ValueError("invalid GraspGenX candidate budget, timeout, table margin or pregrasp offset")
    asset_name, opening = gripper_asset(args)
    T_canonical_tcp = canonical_to_tcp(args)
    T_base_camera = _validate_pose(T_base_camera)
    folder = Path(out_dir) / "graspgenx"
    folder.mkdir(parents=True, exist_ok=True)
    command, env = graspgenx_worker_launch(args, "--request", str((folder / "request.json").resolve()))
    points = np.asarray(proposal_cloud.points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 100 or not np.isfinite(points).all():
        raise ValueError("GraspGenX requires at least 100 finite target points")
    plane = TablePlane.from_args(args)
    tilted = not plane.is_horizontal()
    T_worker_camera = plane.T_table_from_base() @ T_base_camera if tilted else np.eye(4)
    worker_points = points @ T_worker_camera[:3, :3].T + T_worker_camera[:3, 3] if tilted else points
    np.save(folder / "proposal_camera.npy", worker_points.astype(np.float32))
    output = folder / "candidates.json"
    output.unlink(missing_ok=True)
    request = {
        "gripper_name": asset_name,
        "opening_m": opening,
        "input_npy": str((folder / "proposal_camera.npy").resolve()),
        "output_json": str(output.resolve()),
        "T_base_camera": (plane.T_base_from_table() if tilted else T_base_camera).tolist(),
        "table_z": (0.0 if tilted else -plane.d) if getattr(args, "table_plane", None) is not None else float(args.table_z),
        "table_margin": float(args.graspgenx_table_margin)
            if getattr(args, "grasp_contact_check_clearance", None) is None
            else grasp_mesh_table_margin(args),
        "pregrasp_offset": (0.0 if getattr(args, "grasp_reverse_pregrasp_search", False)
                            else float(args.pregrasp_offset)),
        "num_grasps": int(args.graspgenx_num_grasps),
        "topk_per_pass": int(args.graspgenx_topk_per_pass),
        "seed": int(args.graspgenx_seed),
    }
    if table_first:
        request["table_first_two_pass"] = True
    if tilted:
        request["T_table_camera"] = np.eye(4).tolist()
        request["physical_table_plane_base"] = plane.to_list()
        request["physical_T_base_camera"] = T_base_camera.tolist()
    adapter = adapter_options(args)
    if adapter is not None:
        if adapter["model"] in PROFILES:
            request["physical_table_plane_base"] = plane.to_list()
            request["physical_T_base_camera"] = T_base_camera.tolist()
            request["grasp_reverse_pregrasp_search"] = bool(getattr(args, "grasp_reverse_pregrasp_search", False))
        if adapter_context is None:
            raise GenXAdapterError("Adapter requires a measured scene and joint feedback")
        request["adapter"] = dict(adapter, ik_urdf=str(Path(args.ik_urdf).resolve()),
                                  ik_base_link=args.ik_base_link, ik_tip_link=args.ik_tip_link,
                                  T_genx_asset_tcp=T_canonical_tcp.tolist())
        if four_state_sdf is not None:
            sdf_path = (folder / "four_state_sdf.npz").resolve()
            np.savez(
                sdf_path,
                distances=np.asarray(four_state_sdf.distances, dtype=np.float32),
                states=np.asarray(four_state_sdf.states, dtype=np.uint8),
                origin=np.asarray(four_state_sdf.origin, dtype=np.float64),
                base_to_voxel=np.asarray(four_state_sdf.base_to_voxel, dtype=np.float64),
                last_voxel=np.asarray(four_state_sdf.last_voxel, dtype=np.int64),
                basis=np.asarray(four_state_sdf.basis, dtype=np.float64),
                voxel_size_m=np.asarray(float(four_state_sdf.voxel_size_m), dtype=np.float64),
                table_plane=np.asarray(plane.to_list(), dtype=np.float64),
            )
            request["adapter"]["four_state_sdf_path"] = str(sdf_path)
    if proposal_only:
        request["inspect_all_candidates"] = True
    training_scene = None if table_only else getattr(args, "_genx_training_scene", None)
    if training_scene is not None:
        from .genx_training_log import emit
        emit(args, "configure", T_base_camera, request, T_canonical_tcp)
        request["training_object_path"] = str((folder / "model_points.npy").resolve())
    if training_scene is not None or adapter is not None:
        request["training_ready_path"] = str((folder / "generation_ready.json").resolve())
        request["training_release_path"] = str((folder / "generation_state.json").resolve())
        for key in ("training_object_path", "training_ready_path", "training_release_path"):
            if key in request:
                Path(request[key]).unlink(missing_ok=True)
    if not np.isfinite([request["table_z"], request["table_margin"], request["pregrasp_offset"]]).all():
        raise ValueError("invalid table/pregrasp settings")
    (folder / "request.json").write_text(json.dumps(request, indent=2) + "\n")
    try:
        with (folder / "worker.log").open("w") as log:
            preloaded = getattr(args, "_graspgenx_preload", None)
            if runner is None and preloaded is not None and not preloaded.used:
                preloaded.run(folder / "request.json", timeout=float(args.graspgenx_timeout),
                    log=log, scene=training_scene,
                    adapter_context=adapter_context if adapter is not None else None)
            elif (training_scene is not None or adapter is not None) and runner is None:
                from .genx_training_log import run_worker_with_state
                run_worker_with_state(command, scene=training_scene,
                    ready=request["training_ready_path"], release=request["training_release_path"],
                    adapter_context=adapter_context if adapter is not None else None,
                    timeout=float(args.graspgenx_timeout), stdout=log, stderr=subprocess.STDOUT, env=env)
            else:
                (subprocess.run if runner is None else runner)(command, check=True, timeout=float(args.graspgenx_timeout), stdout=log, stderr=subprocess.STDOUT, env=env)
    except (subprocess.SubprocessError, OSError) as exc:
        if adapter is not None:
            log_path = folder / "worker.log"
            lines = log_path.read_text(errors="replace").splitlines() if log_path.is_file() else []
            detail = lines[-1] if lines else str(exc)
            raise GenXAdapterError(f"Adapter {adapter['model']} worker failed: {detail}") from exc
        raise RuntimeError(f"[graspgenx] worker failed; see {folder / 'worker.log'}: {exc}") from exc
    if not output.is_file():
        raise RuntimeError("[graspgenx] worker produced no candidates.json")
    data = json.loads(output.read_text())
    if data.get("source") != f"GraspGenX diffusion, {asset_name}":
        raise RuntimeError("[graspgenx] unexpected worker output")
    if adapter and adapter["model"] in PROFILES:
        try:
            check_result(adapter["model"], data.get("adapter"))
        except (ValueError, KeyError, TypeError) as exc:
            raise GenXAdapterError("Experiment worker returned an incompatible result") from exc
    if table_first and len(data.get("table_first_passes", ())) != 2:
        raise RuntimeError("[graspgenx] table-first request did not return two sampling passes")
    if tilted:
        # Worker poses are in the table frame. Restore the public camera-frame API;
        # downstream T_base_camera then maps them back to physical base_link.
        T_camera_worker = np.linalg.inv(T_worker_camera)
        if "training_metadata" in data:
            data["training_metadata"]["T_camera_model_frame"] = T_camera_worker.tolist()
        for key in ("candidates", "training_raw_candidates"):
            for candidate in data.get(key, []):
                candidate["pose_camera"] = (T_camera_worker @ np.asarray(candidate["pose_camera"])).tolist()
    if training_scene is not None:
        emit(args, "generated", data, request["training_object_path"])
    if proposal_only:
        return data
    grasp_api = str(PROJECT_ROOT / "graspnet-baseline/graspnetAPI")
    if grasp_api not in sys.path:
        sys.path.insert(0, grasp_api)
    from graspnetAPI import Grasp
    native = [candidate for candidate in data["candidates"] if candidate["table_safe"]]
    handover_span = None
    experiment = adapter is not None and adapter["model"] in PROFILES and not raw_candidates
    if experiment:
        from .experiment_policy import rank_native
        cloud = points if measured_target is None else np.asarray(measured_target.points)
        target_base = cloud @ T_base_camera[:3, :3].T + T_base_camera[:3, 3]
        clear = getattr(args, "_experiment_clear", False)
        environment = None
        if clear:
            environment = np.load(folder / "adapter_environment_base.npy", allow_pickle=False)
        elif getattr(args, "handover_tiebreak", None) is not None:
            from .handover_preference import visible_span
            handover_span = visible_span(target_base)
        rank_native(native, target_base, plane.to_list(), T_base_camera, environment,
                    T_canonical_tcp, args)
        (folder / "experiment_rank.json").write_text(json.dumps([
            dict(index=r["index"], raw=r["score"], priority=r["experiment_priority"],
                 sweep_risk=r.get("experiment_sweep_risk")) for r in native], allow_nan=False))
        if not table_first:
            native = native[:int(args.manual_topk)]
    elif raw_candidates or table_first:
        native.sort(key=lambda candidate: -float(candidate["score"]))
    else:
        native = native[:int(args.manual_topk)]
    advance_mode = "auto" if auto_advance else "fixed"
    if raw_candidates:
        advance_mode = "disabled_table_only" if table_only else "disabled_manual_collection"
    deferred = []
    if getattr(args, "genx_adapter_collect", False):
        min_clr = float(getattr(args, "genx_adapter_collect_table_min_clearance", -0.015))
        deferred = sorted(
            (candidate for candidate in data["candidates"]
             if not candidate["table_safe"]
             and float(candidate.get("minimum_table_clearance_m", -1.0)) >= min_clr),
            key=lambda item: -float(item["score"]),
        )
        if not native and not deferred and data["candidates"]:
            deferred = sorted(
                data["candidates"],
                key=lambda item: (-float(item.get("minimum_table_clearance_m", -1.0)), -float(item["score"])),
            )[:5]
    elif getattr(args, "nero_grasp_refine", False) and not raw_candidates:
        # Keep every rejected pose as repair material. Search still uses the
        # existing parent/route/time budgets; proximity to the table constraint
        # determines repair priority, not the network confidence alone.
        deferred = sorted((candidate for candidate in data["candidates"] if not candidate["table_safe"]),
                          key=lambda item: (-item["minimum_table_clearance_m"], -item["score"]))
    rows = []
    for candidate in native + deferred:
        T_camera_canonical = _validate_pose(candidate["pose_camera"])
        T_camera_tcp = T_camera_canonical @ T_canonical_tcp
        # Keep the legacy grasp-frame accessor for logging/preview, but carry
        # the exact mapped TCP pose into grasp_to_tcp_poses below.
        approach = T_camera_tcp[:3, :3] @ _axis_vector(args.tool_approach_axis)
        width = T_camera_tcp[:3, :3] @ _axis_vector(args.tcp_gripper_width_axis)
        virtual_R = _rotation_from_axis_constraints(args.graspnet_approach_axis, approach, args.graspnet_width_axis, width)
        score = float(candidate["score"])
        grasp = Grasp(score, opening, 0.020, 0.0, virtual_R, T_camera_tcp[:3, 3], -1)
        grasp.nero_tcp_pose_camera = T_camera_tcp
        center = np.median(points, axis=0)
        center_dist = float(np.linalg.norm(T_camera_tcp[:3, 3] - center))
        rows.append({
            "idx": len(rows), "grasp": grasp,
            "translation": T_camera_tcp[:3, 3].copy(),
            "generator": "graspgenx", "generator_index": int(candidate["index"]),
            "generator_score": score, "raw_score": score,
            "width_source": f"fixed_nero_opening_{round(opening*1000)}mm_not_model_prediction",
            "center_dist": center_dist, "center_score": float(np.clip(1 - center_dist / .12, 0, 1)),
            "priority": score, "target_direction_applicable": False,
            "genx_table_clearance_m": float(candidate["minimum_table_clearance_m"]),
            "genx_native_table_safe": bool(candidate["table_safe"]),
            "genx_refinement_only": not bool(candidate["table_safe"]),
            "genx_pose_camera": T_camera_canonical.tolist(),
            "genx_tcp_pose_camera": T_camera_tcp.tolist(),
            "genx_contact_advance_m": 0.0 if auto_advance or raw_candidates else float(args.graspgenx_contact_advance),
            "genx_contact_advance_mode": advance_mode,
        })
        if "experiment_priority" in candidate:
            rows[-1].update(experiment_priority=candidate["experiment_priority"],
                            priority=candidate["experiment_priority"])
            if handover_span is not None:
                rows[-1]["_handover_span"] = handover_span
        if table_first:
            rows[-1]["genx_sampler_pass"] = int(candidate["sampler_pass"])
    if not rows:
        raise RuntimeError("[graspgenx] no candidate passed full open-mesh table clearance")
    if training_scene is not None:
        emit(args, "tag_rows", rows)
    if auto_advance:
        from .grasp_candidates import annotate_grasp_candidate_physical_aperture
        from .grasp_geometry import grasp_to_tcp_poses
        from .transforms import _make_T_from_pose
        vertices = open_gripper_vertices_tcp(args)
        margin = grasp_mesh_table_margin(args)
        pending = [row for row in rows if not row["genx_refinement_only"]]
        for row in rows:
            row["genx_contact_refine_ok"] = False
        # Native orientation and width stay fixed. Probe real target contact
        # plus actual recentered CAD clearance, then keep the first feasible
        # depth on a bounded 1 mm grid. No IK or exception-driven search here.
        for millimeters in range(16):
            if not pending:
                break
            advance = millimeters / 1000.0
            for row in pending:
                row["grasp"].nero_tcp_contact_advance = advance
            probes = annotate_grasp_candidate_physical_aperture(
                pending, measured_target, T_base_camera, None, args, verbose=False)
            unresolved = []
            for original, probe in zip(pending, probes):
                variant = next((item for item in probe["physical_aperture_variants"] if item["ok"]), None)
                if variant is None:
                    if training_scene is not None:
                        from .genx_training_log import geometry_trace
                        emit(args, "variant", original["generator_index"], dict(
                            geometry_trace(probe, T_base_camera, args, "auto_contact_advance", advance, False),
                            attempt_stage="auto_contact"))
                    unresolved.append(original)
                    continue
                pre, contact, _ = grasp_to_tcp_poses(
                    original["grasp"], T_base_camera, args, None,
                    width_sign=variant["width_sign"], width_shift=variant["tcp_width_shift"])
                endpoints = (
                    (contact,) if table_first and getattr(args, "grasp_reverse_pregrasp_search", False)
                    else (pre, contact)
                )
                poses = [_make_T_from_pose(pose) for pose in endpoints]
                clearance = min(float(np.min(TablePlane.from_args(args).signed_height(
                    vertices @ pose[:3, :3].T + pose[:3, 3]))) for pose in poses)
                if training_scene is not None:
                    from .genx_training_log import geometry_trace
                    emit(args, "variant", original["generator_index"], dict(
                        geometry_trace(probe, T_base_camera, args, "auto_contact_advance", advance, True, clearance),
                        attempt_stage="auto_contact"))
                if clearance < margin:
                    unresolved.append(original)
                    continue
                original.update(genx_contact_refine_ok=True, genx_contact_advance_m=advance,
                                genx_refined_table_clearance_m=clearance)
                print(f"[graspgenx][contact-refine] candidate={original['idx']} advance={millimeters}mm "
                      f"contact={variant['left_contact_inset']*1000:.1f}/{variant['right_contact_inset']*1000:.1f}mm "
                      f"CAD/table={clearance*1000:.1f}mm", flush=True)
            pending = unresolved
            if not pending:
                break
        for row in pending:
            row["grasp"].nero_tcp_contact_advance = 0.0
            print(f"[graspgenx][contact-refine] candidate={row['idx']} no contact+table solution "
                  "on 0..15mm grid; native pose retained as rejected diagnostic", flush=True)
    if table_only:
        policy = "table-only: unchanged poses, original scores, no repairs or Adapter collection"
    elif getattr(args, "genx_residual_collect", False):
        policy = "main-workflow residual collection: unchanged poses, table filter and original scores"
    elif raw_candidates:
        policy = "manual collection: original poses and scores, no automatic corrections"
    else:
        policy = "table-rejected poses cannot enter IK until repaired contact and CAD checks pass"
    print(f"[graspgenx] generated={len(data['candidates'])} native_table_safe={len(native)} "
          f"refinement_only={len(deferred)} retained={len(rows)}; "
          f"{policy}", flush=True)
    return [row["grasp"] for row in rows], rows
