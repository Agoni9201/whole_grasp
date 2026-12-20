"""Automatic GenX training records. No planner/control decisions live here.

Full mode adds five-file scenes alongside normal logs. Optional compact mode
uses temporary legacy artifacts for MGPC/reference/safety consumers, and only
retains the five-file scenes and small experiment outcome at finalization.
"""
from __future__ import annotations

import hashlib
import copy
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np


def capture_enabled(args):
    """The public observation flag survives numerical-worker config snapshots."""
    if getattr(args, "graspgenx_table_only", False):
        return False
    return bool(getattr(args, "genx_training_capture", False)
                or getattr(args, "_genx_training_run", None) is not None
                or getattr(args, "genx_training_log_mode", "full") == "compact")


def plain(value):
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(plain(value), stream, ensure_ascii=False, allow_nan=False,
                  separators=(",", ":"))
        stream.write("\n")
    os.replace(tmp, path)


def persist_scene(path, meta, raw, refined):
    """Common writer also used when an operator later supplies ground truth."""
    path = Path(path)
    meta["counts"] = dict(raw=len(raw), refined_attempts=len(refined),
        raw_planning_pass=sum(r.get("validation_status") == "pass" for r in raw),
        refined_planning_pass=sum(r.get("validation_status") == "pass" for r in refined),
        executed=sum(r["executed"] for r in refined),
        physical_success=sum(r["physical_grasp_success"] is True for r in refined),
        physical_unknown=sum(r["executed"] and r["physical_grasp_success"] is None for r in refined))
    meta["passed_variant_ids"] = [r["variant_id"] for r in refined if r.get("full_path") == "pass"]
    meta["counts"].update(
        pickup_path_pass=sum(r.get("pickup_path") == "pass" for r in refined),
        unselected_full_path_pass=sum(r.get("full_path") == "pass"
            and r["variant_id"] != meta.get("selected_variant_id") for r in refined))
    write_json(path / "raw_grasps.json", raw)
    write_json(path / "refined_grasps.json", refined)
    other_size = sum(p.stat().st_size for p in path.iterdir()
        if p.is_file() and p.name != "scene_meta.json")
    meta["storage_bytes"] = other_size
    for _ in range(8):
        size = len((json.dumps(plain(meta), ensure_ascii=False, allow_nan=False,
                    separators=(",", ":")) + "\n").encode("utf-8"))
        total = other_size + size
        if total == meta["storage_bytes"]:
            break
        meta["storage_bytes"] = total
    write_json(path / "scene_meta.json", meta)


def annotate_physical_result(path, result, source, variant_id=None):
    """Explicit offline observation, never inferred from a planning outcome."""
    path = Path(path)
    meta = json.loads((path / "scene_meta.json").read_text())
    raw = json.loads((path / "raw_grasps.json").read_text())
    refined = json.loads((path / "refined_grasps.json").read_text())
    variant_id = variant_id or meta.get("selected_variant_id")
    item = next((r for r in refined if r["variant_id"] == variant_id), None)
    if not source.strip() or item is None or not item["executed"]:
        raise ValueError("physical labels require an executed variant and a nonempty observation source")
    if result not in ("success", "failure", "unknown"):
        raise ValueError("physical result must be success/failure/unknown")
    item["physical_grasp_success"] = {"success": True, "failure": False, "unknown": None}[result]
    item["physical_observation"] = dict(source=source, recorded_unix_s=time.time())
    persist_scene(path, meta, raw, refined)


def points32(value):
    array = np.asarray(value, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != 3 or not np.isfinite(array).all():
        raise ValueError("training points must be finite Nx3")
    return np.ascontiguousarray(array)


def transform(value):
    matrix = np.asarray(value, dtype=np.float64)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1, atol=1e-4)):
        raise ValueError("training pose must be a finite rigid 4x4 transform")
    return matrix


def all_raw_candidates(outputs, retained):
    """Map raw poses to planner indices and reuse measured table results."""
    observed = []
    for pass_index, (poses, scores) in enumerate(outputs):
        for sample_index, (pose, score) in enumerate(zip(poses, scores)):
            observed.append(dict(pose_camera=transform(pose).tolist(), score=float(score),
                sampler_pass=pass_index, sample_index=sample_index, branch="diff",
                table_safe=None))
    used = set()
    for candidate in retained:
        match = next((i for i, row in enumerate(observed) if i not in used
            and np.allclose(row["pose_camera"], candidate["pose_camera"], rtol=0, atol=1e-9)
            and np.isclose(row["score"], candidate["score"], rtol=0, atol=1e-9)), None)
        if match is None:
            raise ValueError("cannot match retained grasp to original model output")
        observed[match].update(index=int(candidate["index"]), retained_by_sampler_topk=True)
        for key in ("table_safe", "minimum_table_clearance_m",
                    "grasp_mesh_min_z_m", "pregrasp_mesh_min_z_m"):
            observed[match][key] = candidate[key]
        used.add(match)
    next_index = max((int(r["index"]) for r in retained), default=-1) + 1
    for i, row in enumerate(observed):
        if i not in used:
            row.update(index=next_index, retained_by_sampler_topk=False)
            next_index += 1
    return sorted(observed, key=lambda row: row["index"])


def emit(args, method, *values, **kwargs):
    """A failed recorder must not replace a motion/safety exception or decision."""
    if getattr(args, "graspgenx_table_only", False):
        return None
    scene = getattr(args, "_genx_training_scene", None)
    if scene is None:
        return None
    try:
        return getattr(scene, method)(*values, **kwargs)
    except Exception as exc:
        message = f"{method}: {type(exc).__name__}: {exc}"
        scene.meta["recording_errors"].append(message)
        print(f"[genx-training][record-error] {message}")
        return None


def pose_from_row(row, camera, args):
    """Actual contact pose expressed as base->GenX ASSET, including recentering."""
    from .grasp_geometry import grasp_to_tcp_poses
    from .graspgenx_integration import canonical_to_tcp
    from .transforms import _make_T_from_pose
    # Preview fields can be inherited from a parent that was later changed.
    # Only the actual preflight contact cache is authoritative; otherwise
    # recompute from the current grasp without IK or path planning.
    contact = row.get("_workflow_grasp_tcp")
    if contact is None and row.get("physical_aperture_ok") is False:
        observed = next(iter(row.get("_training_geometry_poses", {}).values()), {})
        contact = observed.get("grasp_tcp")
    if contact is None:
        variants = row.get("physical_aperture_variants", [])
        variant = next((v for v in variants if v.get("ok")), {})
        _, contact, _ = grasp_to_tcp_poses(
            row["grasp"], camera, args,
            width_sign=row.get("tcp_width_sign", variant.get("width_sign", 1.)),
            width_shift=row.get("tcp_width_shift", variant.get("tcp_width_shift", 0.)))
    return transform(_make_T_from_pose(contact) @ np.linalg.inv(canonical_to_tcp(args)))


def contact_metrics(row):
    """Copy measurements already computed by aperture checks; never rerun them."""
    metrics = []
    for variant in row.get("physical_aperture_variants", ()):
        clearance = variant.get("absolute_min_finger_clearance")
        pose = row.get("_training_geometry_poses", {}).get(float(variant["width_sign"]), {})
        metrics.append(dict(width_sign=variant["width_sign"], ok=variant.get("ok"),
            left_contact_depth_m=variant.get("left_contact_inset"),
            right_contact_depth_m=variant.get("right_contact_inset"),
            required_contact_depth_m=variant.get("contact_inset_required"),
            center_offset_m=variant.get("tcp_width_shift"),
            centering_applied=pose.get("centering_applied"),
            minimum_finger_surface_clearance_m=clearance,
            max_finger_penetration_m=None if clearance is None else max(0., -float(clearance)),
            finger_clearances=plain(variant.get("finger_clearances", [])),
            failure_reason=None if variant.get("ok") else variant.get("reason")))
    return metrics


def failure_details(record, pregrasp_ik_calls=()):
    """Distinguish observed rejects without inferring collisions from IK failure."""
    status = record.get("validation_status")
    reason = record.get("failure_reason")
    if record.get("table") == "fail":
        return dict(failure_category="table_collision", failure_stage="table",
                    failure_evidence="recorded table guard result")
    if record.get("contact_geometry") == "fail":
        return dict(failure_category="contact_geometry", failure_stage="contact",
                    failure_evidence="physical_aperture result")
    if status in ("error", "timeout_or_budget"):
        return dict(failure_category=status, failure_stage="unknown",
                    failure_evidence="exception or explicit validation status")
    if status == "fail" or record.get("pickup_path") == "fail":
        from .grasp_planner import _grasp_plan_failure_stage
        stage = _grasp_plan_failure_stage(reason or "")
        observed = [item["status"] for item in pregrasp_ik_calls]
        pregrasp_ik_failed = (stage == "pregrasp" and observed
                            and all(value == "fail" for value in observed))
        return dict(failure_category="pregrasp_ik" if pregrasp_ik_failed else "path_failure",
                    failure_stage=stage, failure_evidence=("actual pregrasp solver rejected all observed calls"
                        if pregrasp_ik_failed else "guarded workflow rejected; see reason and subcheck statuses"))
    return dict(failure_category=None, failure_stage=None, failure_evidence=None)


def geometry_trace(row, camera, args, family, advance, contact_ok, clearance=None):
    """Called only for compact worker traces; does not run IK/collision again."""
    result = dict(method=family, advance_m=float(advance), contact_geometry=
                  "pass" if contact_ok else "fail", ik="not_checked",
                  collision="not_checked", full_path="not_checked",
                  validation_status="not_validated", table_clearance_m=clearance,
                  failure_reason=None if contact_ok else "measured contact geometry rejected")
    result["contact_metrics"] = contact_metrics(row)
    try:
        observations = row.get("_training_geometry_poses", {})
        variant = next((v for v in row.get("physical_aperture_variants", ()) if v.get("ok")),
                       next(iter(row.get("physical_aperture_variants", ())), {}))
        observed = observations.get(float(variant.get("width_sign", 1.)), {})
        if "grasp_tcp" in observed:
            from .transforms import _make_T_from_pose
            from .graspgenx_integration import canonical_to_tcp
            result["pose_base_asset"] = transform(_make_T_from_pose(observed["grasp_tcp"])
                @ np.linalg.inv(canonical_to_tcp(args))).tolist()
        else:
            result["pose_base_asset"] = pose_from_row(row, camera, args).tolist()
    except Exception as exc:
        result["pose_base_asset"] = None
        result["recording_error"] = str(exc)
    from .graspgenx_integration import grasp_mesh_table_margin
    result["table"] = "not_checked" if clearance is None else "pass"
    if clearance is not None and clearance < float(grasp_mesh_table_margin(args)):
        result.update(table="fail", collision="fail",
                      collision_failure_source="gripper_mesh_table_clearance")
        result["failure_reason"] = "CAD/table clearance rejected"
    result.update(failure_details(result))
    return result


def validation(row):
    """Use explicit observations, never interpret False defaults as tested fails."""
    reason = str(row.get("workflow_preflight_reason", ""))
    observed = row.get("_training_path_status", "not_validated")
    status = "error" if observed == "error" else "pass" if row.get("workflow_preflight_ok") else observed
    if status == "pass" and not row.get("workflow_preflight_ok"):
        status = "fail"  # e.g. requested joint hold failed after pickup path passed
    if status not in ("pass", "error") and any(s in reason.lower() for s in
            ("not preflighted", "planning budget", "target number")):
        status = "timeout_or_budget"
    if status == "fail" and any(s in reason.lower() for s in ("timeout", "timed out", "budget")):
        status = "timeout_or_budget"
    if status == "error":
        path = "error"
    elif status == "pass":
        path = "pass"
    elif status == "fail":
        path = "fail"
    elif status == "timeout_or_budget":
        path = "timeout_or_budget"
    else:
        path = "not_checked"
    # Complete validated paths entail IK and collision checks. Failed search
    # does not establish infeasibility of every IK branch or a collision.
    stages = dict(contact_geometry="not_checked", ik="not_checked",
                  collision="not_checked", full_path=path)
    if row.get("_training_open_route_only"):
        stages.update(open_path=path, full_path="not_checked")
    if "physical_aperture_ok" in row:
        stages["contact_geometry"] = "pass" if row["physical_aperture_ok"] else "fail"
    if status == "pass":
        stages.update(ik="pass", collision="pass")
    elif row.get("reachability_ok") is True and not row.get("reachability_deferred", False):
        stages["ik"] = "pass"
    elif row.get("_training_endpoint_ik_checked"):
        stages["ik"] = "fail" if row.get("reachability_ok") is False else "unknown"
    elif status in ("fail", "timeout_or_budget"):
        stages.update(ik="unknown", collision="unknown")
    margins = []
    plan = row.get("_workflow_motion_plan")
    if plan is not None:
        for group in ("before_close", "after_close", "after_release", "empty_recovery"):
            for stage in getattr(plan, group, ()):
                value = getattr(stage, "path_clearance_margin", None)
                if value is not None and np.isfinite(value):
                    margins.append(float(value))
    for stage in row.get("_nero_joint_hold_stages", ()):
        value = getattr(stage, "path_clearance_margin", None)
        if value is not None and np.isfinite(value):
            margins.append(float(value))
    return dict(validation_status=status, **stages,
                minimum_safety_margin_m=min(margins) if margins else None,
                margin_definition="minimum recorded path_clearance_margin; not absolute obstacle distance",
                failure_reason=None if status == "pass" else reason or None)


class TrainingRun:
    def __init__(self, args, run_dir):
        self.root = Path(run_dir)
        self.workspace = None
        self.scenes = []
        args._genx_training_run = self
        args.genx_training_capture = True
        if getattr(args, "genx_training_log_mode", "full") == "compact":
            self.workspace = tempfile.TemporaryDirectory(prefix="whole-grasp-genx-")
            args.save_dir = self.workspace.name

    def begin(self, args, arm, label):
        scene = Scene(self.root / f"scene_{len(self.scenes) + 1:04d}", args, arm, label)
        self.scenes.append(scene)
        return scene

    def finish(self, outcome):
        try:
            for scene in self.scenes:
                scene.meta["run_outcome"] = outcome
                scene.flush()
                counts = scene.meta["counts"]
                print(f"[genx-training] {scene.path} raw={counts['raw']} "
                      f"planning_pass={counts['refined_planning_pass']} "
                      f"physical_success={counts['physical_success']} "
                      f"physical_unknown={counts['physical_unknown']} "
                      f"bytes={scene.meta['storage_bytes']} complete={scene.meta['training_complete']}")
        finally:
            if self.workspace is not None:
                self.workspace.cleanup()


def read_joint_snapshot(arm, event):
    started = time.monotonic()
    try:
        q = np.asarray(arm.get_joint_angles(), float)
        if q.shape != (7,) or not np.isfinite(q).all():
            raise ValueError("actual joint feedback must be seven finite radians")
        return dict(value_rad=q.tolist(), source="arm.get_joint_angles actual feedback",
                    event=event, read_started_monotonic=started,
                    read_completed_monotonic=time.monotonic(), status="available")
    except Exception as exc:
        return dict(value_rad=None, event=event, status="unavailable", reason=str(exc))


class Scene:
    def __init__(self, directory, args, arm, label):
        self.path, self.args, self.arm = Path(directory), args, arm
        self.path.mkdir(parents=True, exist_ok=False)
        self.id = self.path.parent.name + "/" + self.path.name
        self.raw, self.refined = [], []
        self.by_generator, self.by_variant, self.by_candidate = {}, {}, {}
        self.by_plan = {}
        self.ik_observation_cache = {}
        self.camera = None
        self.asset_tcp = None
        self.selected = None
        self.pending = {}
        self.finished = {}
        self.attempt_observations = None
        self.active_teacher_context = None
        self.meta = dict(schema_version=3, scene_id=self.id, plan_label=label,
            object_id=getattr(args, "_active_target_label", None) or getattr(args, "target_class", None),
            units=dict(length="m", joints="rad", rotation="4x4 rigid matrix"),
            pose_frame="base_link", gripper_reference="GenX canonical asset root",
            object_points=dict(available=False, frame="base_link"),
            environment_points=dict(available=False, frame="base_link"),
            legacy_log_retention=getattr(args, "genx_training_log_mode", "full"),
            collision_definition="model safety check including required clearance; failure need not mean physical contact",
            recording_errors=[], validation_scope="configured workflow, not physical success",
            physical_success_definition="independent observation required; software proxy stored separately",
            q_planning_start=dict(value_rad=None, status="not_reached",
                event="candidate_planning_after_generation"), q_generation_start=None,
            teacher_joint_states={}, teacher_contexts=[],
            contact_metric_definitions=dict(
                units="m", contact_depth="median contact-band inset from finger front along approach; not GenX advance",
                center_offset="signed offset along local TCP width axis; centering_applied distinguishes proposed/applied",
                penetration="max(0, -minimum point-to-open-finger-capsule surface clearance); model geometry, not force",
                missing="null means this measurement was not reached; never zero-filled"),
            pregrasp_pose_definition="base->TCP and base->flange matrices, explicitly named; contact pose remains base->GenX asset",
            collection_started_monotonic=time.monotonic())
        # Losses/constraints can be reconstructed without retaining trajectories.
        self.meta["configuration"] = plain({k: v for k, v in vars(args).items()
            if not k.startswith("_") and isinstance(v, (str, bool, int, float, list, tuple, type(None)))})
        hold = getattr(args, "post_grasp_hold_joints_deg", None)
        self.meta["task_scope"] = dict(
            contact_check_only=bool(getattr(args, "grasp_contact_check_only", False)),
            grasp_validation_mode=bool(getattr(args, "grasp_validation_mode", False)),
            post_grasp_hold_joints_rad=None if hold is None else np.deg2rad(hold).tolist(),
            place_xyz_m=getattr(args, "place_xyz", None),
            configuration_units="native CLI units as named; actual q/poses/clearances use rad/m")
        self.meta["configuration_files"] = {}
        for name in ("config", "calib_json", "ik_urdf"):
            filename = getattr(args, name, None)
            if filename and Path(filename).is_file():
                path = Path(filename).resolve()
                self.meta["configuration_files"][name] = dict(path=str(path),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        np.save(self.path / "object_points.npy", np.empty((0, 3), np.float32), allow_pickle=False)
        np.save(self.path / "environment_points.npy", np.empty((0, 3), np.float32), allow_pickle=False)
        self.flush()

    def read_q(self, event):
        return read_joint_snapshot(self.arm, event)

    def planning_started(self):
        self.meta["q_planning_start"] = self.read_q("candidate_planning_after_generation")

    def joint_state_ref(self, values, source):
        q = np.asarray(values, dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all():
            raise ValueError("teacher joint state must contain seven finite radians")
        for key, state in self.meta["teacher_joint_states"].items():
            if state["value_rad"] == q.tolist():
                return key
        key = f"q{len(self.meta['teacher_joint_states']):04d}"
        self.meta["teacher_joint_states"][key] = dict(value_rad=q.tolist(), source=source)
        return key

    def planner_attempt_started(self, row, *_):
        raw = self.raw_for_row(row)
        self.attempt_generation_scene_id = (raw or {}).get("generation_scene_id", self.id)
        self.attempt_observations = dict(teacher_context_ids=[], pregrasp_ik_calls=[])
        self.active_teacher_context = None

    def teacher_started(self, q_start, pre_tcp, label):
        """Observe the q already read by the planner; never read hardware again."""
        from .transforms import _make_T_from_pose
        state_ref = self.joint_state_ref(q_start, "actual q_start used by plan_up_and_over_grasp_sequence")
        context = dict(context_id=f"teacher{len(self.meta['teacher_contexts']):04d}",
            initial_q_ref=state_ref, label=str(label), observed_monotonic=time.monotonic(),
            generation_scene_id=getattr(self, "attempt_generation_scene_id", self.id),
            pregrasp_pose_base_tcp=transform(_make_T_from_pose(pre_tcp)).tolist())
        self.meta["teacher_contexts"].append(context)
        self.active_teacher_context = context["context_id"]
        if self.attempt_observations is not None:
            self.attempt_observations["teacher_context_ids"].append(context["context_id"])

    def pregrasp_ik_started(self, tcp_pose, flange_pose, q_previous, label):
        if "pregrasp" not in str(label).lower() or self.attempt_observations is None:
            return
        from .transforms import _make_T_from_pose
        self.attempt_observations["pregrasp_ik_calls"].append(dict(
            teacher_context_id=self.active_teacher_context,
            pose_base_tcp=transform(_make_T_from_pose(tcp_pose)).tolist(),
            pose_base_flange=transform(_make_T_from_pose(flange_pose)).tolist(),
            seed_q_ref=self.joint_state_ref(q_previous, "actual pregrasp IK current_joints_override"),
            label=str(label), status="started", failure_reason=None))

    def pregrasp_ik_finished(self, label, solution_count=None, exc=None):
        if self.attempt_observations is None:
            return
        call = next((item for item in reversed(self.attempt_observations["pregrasp_ik_calls"])
                     if item["label"] == str(label) and item["status"] == "started"), None)
        if call is None:
            return
        from .types import PlanNotExecutable
        status = "pass" if solution_count else "fail"
        if exc is not None:
            status = "fail" if isinstance(exc, PlanNotExecutable) else "error"
            if isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)):
                status = "timeout_or_budget"
        call.update(status=status, retained_solution_count=solution_count,
                    failure_reason=None if exc is None else f"{type(exc).__name__}: {exc}")
        key = self.ik_observation_key(call["pose_base_tcp"],
            self.meta["teacher_joint_states"][call["seed_q_ref"]]["value_rad"])
        self.ik_observation_cache[key] = copy.deepcopy(call)

    @staticmethod
    def ik_observation_key(tcp, seed):
        return (tuple(np.round(np.asarray(tcp).ravel(), 9)),
                tuple(np.round(np.asarray(seed).ravel(), 9)))

    def pregrasp_ik_cached(self, tcp_pose, seed, label):
        """Reuse logged evidence alongside the planner's unchanged failure cache."""
        if "pregrasp" not in str(label).lower() or self.attempt_observations is None:
            return
        from .transforms import _make_T_from_pose
        original = self.ik_observation_cache.get(self.ik_observation_key(_make_T_from_pose(tcp_pose), seed))
        if original is not None:
            call = copy.deepcopy(original)
            call.update(label=str(label), teacher_context_id=self.active_teacher_context,
                        reused_from_cache=True, original_ik_label=original["label"])
            self.attempt_observations["pregrasp_ik_calls"].append(call)

    def configure(self, camera, request, asset_tcp):
        self.camera, self.asset_tcp = transform(camera), transform(asset_tcp)
        self.meta.update(T_base_camera=self.camera.tolist(),
                         T_genx_asset_tcp=self.asset_tcp.tolist(),
                         gripper_model=request["gripper_name"], opening_m=request["opening_m"],
                         table_height_m=request["table_z"],
                         required_table_clearance_m=request["table_margin"],
                         pregrasp_offset_m=request["pregrasp_offset"],
                         seed=request["seed"], generation_request_monotonic=time.monotonic())
        from .paths import PROJECT_ROOT
        asset = PROJECT_ROOT / "third_party/GraspGenX/assets/x_grippers" / request["gripper_name"]
        self.meta["gripper_asset_directory"] = str(asset)
        provenance = asset / "nero_asset_provenance.json"
        if provenance.is_file():
            self.meta["gripper_asset_provenance"] = json.loads(provenance.read_text())
        self.flush()

    def set_camera(self, camera):
        from .graspgenx_integration import canonical_to_tcp
        self.camera, self.asset_tcp = transform(camera), transform(canonical_to_tcp(self.args))
        self.meta.update(T_base_camera=self.camera.tolist(), T_genx_asset_tcp=self.asset_tcp.tolist())

    def tag_rows(self, rows):
        for row in rows:
            raw = self.by_generator.get(int(row["generator_index"]))
            if raw is not None:
                row["training_candidate_id"] = raw["candidate_id"]

    def raw_for_row(self, row):
        candidate_id = row.get("training_candidate_id")
        if candidate_id is None:
            return self.by_generator.get(int(row["generator_index"]))
        if candidate_id in self.by_candidate:
            return self.by_candidate[candidate_id]
        # Active perception may re-evaluate old hypotheses alongside new GenX
        # outputs whose local indices start again at zero. Preserve provenance.
        collection = getattr(self.args, "_genx_training_run", None)
        for previous in getattr(collection, "scenes", ()):
            source = previous.by_candidate.get(candidate_id)
            if source is not None:
                raw = copy.deepcopy(source)
                raw.update(variants=[], validation_status="not_validated", full_path="not_checked",
                    ik="not_checked", collision="not_checked", contact_geometry="not_checked",
                    executed=False, physical_grasp_success=None, software_grasp_success=None,
                    generation_scene_id=previous.id, generation_scene_path=str(previous.path),
                    reused_in_this_scene=True)
                raw.update(failure_category="table_collision" if raw.get("table") == "fail" else None,
                           failure_stage="table" if raw.get("table") == "fail" else None)
                self.raw.append(raw); self.by_candidate[candidate_id] = raw
                self.meta["contains_reused_generation_context"] = True
                return raw
        raise ValueError(f"unknown original candidate {candidate_id}; refusing index-only match")

    def generated(self, payload, object_file=None):
        model_meta = payload.get("training_metadata", {})
        self.meta["genx_model"] = model_meta
        from genx_adapter.experiment import LEGACY_MODELS
        self.meta["genx_adapter"] = payload.get("adapter", dict(
            model="E0" if getattr(self.args, "genx_adapter_model", "E0") in LEGACY_MODELS else "B0",
            lambda_position=0., lambda_rotation=0., applied_steps=0))
        if object_file and Path(object_file).is_file():
            centered = points32(np.load(object_file, allow_pickle=False))
            origin = np.asarray(model_meta["model_input_origin_camera_m"], float)
            if origin.shape != (3,) or not np.isfinite(origin).all():
                raise ValueError("model point-cloud origin must be three finite camera coordinates")
            local = np.eye(4); local[:3, 3] = origin
            model_frame = transform(model_meta.get("T_camera_model_frame", np.eye(4)))
            base_centered = transform(self.camera @ model_frame @ local)
            points = points32(centered.astype(np.float64) @ base_centered[:3, :3].T + base_centered[:3, 3])
            np.save(self.path / "object_points.npy", points, allow_pickle=False)
            self.meta["T_base_object_points"] = np.eye(4).tolist()
            self.meta["T_base_genx_centered_camera"] = base_centered.tolist()
            self.meta["object_points"] = dict(available=True, frame="base_link",
                count=len(points), dtype="float32", source="model-consumed points restored to their camera origin, then transformed to base_link",
                note="metres; original scene position preserved; model inference centering unchanged",
                model_centered_points_sha256=hashlib.sha256(centered.tobytes()).hexdigest(),
                sha256=hashlib.sha256(points.tobytes()).hexdigest(),
                identical_across_sampler_passes=model_meta.get("same_input_all_passes"))
        for candidate in payload.get("training_raw_candidates", payload["candidates"]):
            index = int(candidate["index"])
            if index in self.by_generator:
                raise ValueError("duplicate generator_index")
            table_safe = candidate.get("table_safe")
            table_status = "not_checked" if table_safe is None else ("pass" if table_safe else "fail")
            row = dict(candidate_id=f"{self.id}:g{index}", generator_index=index,
                generation_scene_id=self.id,
                pose_base_asset=(self.camera @ transform(candidate["pose_camera"])).tolist(),
                genx_score=float(candidate["score"]),
                table_clearance_m=candidate.get("minimum_table_clearance_m"),
                table=table_status,
                validation_status="not_validated", contact_geometry="not_checked", ik="not_checked",
                collision="fail" if table_status == "fail" else "not_checked", full_path="not_checked", variants=[],
                executed=False, physical_grasp_success=None, software_grasp_success=None)
            row.update(failure_category="table_collision" if table_status == "fail" else None,
                       failure_stage="table" if table_status == "fail" else None)
            row["original_pose_sha256"] = hashlib.sha256(
                np.asarray(row["pose_base_asset"], dtype=np.float64).tobytes()).hexdigest()
            for key in ("sampler_pass", "sample_index", "retained_by_sampler_topk", "pose_genx_centered_code"):
                if key in candidate:
                    row[key] = candidate[key]
            self.raw.append(row); self.by_generator[index] = row
            self.by_candidate[row["candidate_id"]] = row
        self.flush()

    def environment(self, safety_scene):
        points = points32(safety_scene.environment_base)
        digest = hashlib.sha256(points.tobytes()).hexdigest()
        old = self.meta["environment_points"]
        if old.get("available"):
            if old["sha256"] != digest:
                raise ValueError("planner changed environment within scene; dataset invalid, not overwritten")
            return
        np.save(self.path / "environment_points.npy", points, allow_pickle=False)
        self.meta["environment_points"] = dict(available=True, frame="base_link",
            count=len(points), dtype="float32", sha256=digest,
            source="actual MotionSafetyScene.environment_base (after planner filters)",
            map_id=str(safety_scene.map_id), generation=int(safety_scene.generation),
            table_plane_separately_in_scene_meta=True)
        env = getattr(safety_scene, "environment_map", None)
        if env is not None:
            hard = len(env.hard_environment_base)
            self.meta["environment_map"] = dict(map_id=env.map_id, generation=env.generation,
                hard_count=hard, uncertain_count=len(env.uncertain_environment_base),
                note="environment_points stores actual union used by planner; no downsampling for logging")

    def variant(self, index, record, pipeline_row=None):
        raw = self.raw_for_row(pipeline_row) if pipeline_row is not None else self.by_generator.get(int(index))
        if raw is None:
            raise ValueError(f"no raw candidate for generator_index={index}")
        pose = record.get("pose_base_asset")
        if pose is not None:
            transform(pose)
        entry = {"minimum_safety_margin_m": None, "minimum_clearance_m": None, **record}
        entry.setdefault("contact_metrics", contact_metrics(pipeline_row or {}))
        entry.setdefault("pregrasp_pose_base_tcp", None)
        entry.setdefault("pregrasp_pose_base_flange", None)
        entry.setdefault("teacher_context_ids", [])
        entry.setdefault("pregrasp_ik_calls", [])
        entry.update(failure_details(entry, entry["pregrasp_ik_calls"]))
        entry.update(candidate_id=raw["candidate_id"],
                     variant_id=f"{raw['candidate_id']}:v{len(self.refined)}",
                     executed=False, execution_started=False, physical_grasp_success=None,
                     software_grasp_success=None, planning_scene_id=self.id,
                     generation_scene_id=raw.get("generation_scene_id", self.id))
        entry["generation_state_ref"] = dict(scene_id=entry["generation_scene_id"], field="q_generation_start")
        self.refined.append(entry); self.by_variant[entry["variant_id"]] = entry
        raw["variants"].append(entry["variant_id"])
        if pipeline_row is not None:
            pipeline_row["_training_variant_id"] = entry["variant_id"]
        return entry

    def geometry_groups(self, groups, rows):
        for group, row in zip(groups, rows):
            for record in group.get("training_attempts", []):
                self.variant(row["generator_index"], dict(record, attempt_stage="geometry"), row)

    def route(self, row, method="native_pipeline", extra=None):
        index = row.get("generator_index")
        if index is None:
            return
        raw = self.raw_for_row(row)
        if raw is None:
            return
        pose = pose_from_row(row, self.camera, self.args)
        record = dict(method=method, pose_base_asset=pose.tolist(), attempt_stage="route",
                      **validation(row))
        previous = (self.by_plan.get(id(row["_workflow_motion_plan"]))
                    if row.get("_workflow_motion_plan") is not None else
                    self.by_variant.get(row.get("_training_last_path_variant_id")))
        if previous is not None and np.allclose(pose, previous["pose_base_asset"], rtol=0, atol=1e-8):
            for key in ("pregrasp_pose_base_tcp", "pregrasp_pose_base_flange",
                        "teacher_context_ids", "pregrasp_ik_calls", "table"):
                if key in previous:
                    record[key] = copy.deepcopy(previous[key])
        record["minimum_table_clearance_m"] = row.get("workflow_preflight_mesh_table_clearance_m")
        if extra:
            record.update(extra)
        entry = self.variant(index, record, row)
        self.finished.pop(id(row), None)
        # Never assign validation of an advanced/recentered pose to the raw pose.
        if np.allclose(pose, raw["pose_base_asset"], rtol=0, atol=1e-8):
            raw.update(validation(row))
            raw.update(failure_details(raw, entry["pregrasp_ik_calls"]))
            if raw["table"] == "fail":
                raw.update(collision="fail", collision_failure_source="gripper_mesh_table_clearance")
        return entry

    def select(self, row, plan=None):
        if row is None:
            return
        variant_id = row.get("_training_variant_id")
        if variant_id in self.by_variant:
            # Final selection can adjust an equivalent jaw/centering after the
            # first preflight. Save the actual selected pose, never relabel a
            # previous pose as if it had been executed.
            selected_pose = pose_from_row(row, self.camera, self.args)
            if plan is not None and getattr(plan, "before_close", None):
                from .transforms import _make_T_from_pose
                selected_pose = transform(_make_T_from_pose(plan.before_close[-1].tcp_pose)
                                          @ np.linalg.inv(self.asset_tcp))
            entry = self.by_variant[variant_id]
            if not np.allclose(selected_pose, entry["pose_base_asset"], rtol=0, atol=1e-8):
                entry = self.variant(row["generator_index"], dict(validation(row),
                    method="final_selection", pose_base_asset=selected_pose.tolist(), attempt_stage="route"), row)
                variant_id = entry["variant_id"]
            self.selected = variant_id
            self.meta["selected_variant_id"] = variant_id

    def path_started(self, row):
        self.pending[id(row)] = row

    def path_finished(self, row):
        self.pending.pop(id(row), None)
        self.finished[id(row)] = row

    def abort(self, exc):
        for row in list(self.finished.values()):
            self.route(row, "completed_before_interruption")
        for row in list(self.pending.values()):
            status = "timeout_or_budget" if isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)) else "error"
            row = dict(row, _training_path_status=status, workflow_preflight_ok=False)
            self.route(row, "interrupted_preflight", {"failure_reason": f"{type(exc).__name__}: {exc}"})
        self.pending.clear()
        self.finished.clear()

    def planner_attempt(self, row, pose_variant, route_mode, attempt_index, plan=None, exc=None):
        """Every actual pose/path attempt, including roll/jaw/stage fallbacks.

        A pickup route alone does not label the requested final hold as passed.
        Final workflow qualification is recorded separately by route().
        """
        from .transforms import _make_T_from_pose
        snapshot = dict(row, _workflow_grasp_tcp=pose_variant["grasp_tcp"],
                        workflow_preflight_ok=False, _training_path_status="not_validated")
        stages = validation(snapshot)
        if plan is not None:
            snapshot["_workflow_motion_plan"] = plan
            stages = validation(snapshot)
            stages.update(ik="pass", collision="pass")
        status = "pass" if plan is not None else "not_checked"
        # Runtime errors from actual planner guards are distinguishable from
        # program/hardware exceptions by their typed exception classes.
        from .types import PlanNotExecutable, UnsafeMotionTarget
        if exc is not None:
            status = "fail" if isinstance(exc, (PlanNotExecutable, UnsafeMotionTarget)) else "error"
            if isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)) or any(
                    word in str(exc).lower() for word in ("timed out", "timeout", "budget exhausted")):
                status = "timeout_or_budget"
        record = dict(stages, pose_base_asset=pose_from_row(snapshot, self.camera, self.args).tolist(),
            method="planner_pose_fallback", attempt_stage="pickup_path", pickup_path=status,
            route_mode=route_mode, attempt_index=int(attempt_index),
            failure_reason=None if exc is None else f"{type(exc).__name__}: {exc}",
            pregrasp_offset_m=pose_variant.get("pregrasp_offset"),
            lift_relax_deg=pose_variant.get("lift_relax_deg"),
            table_clearance_m=pose_variant.get("mesh_table_check", {}).get("clearance"))
        observations = copy.deepcopy(self.attempt_observations or {})
        record.update(observations)
        pre = pose_variant.get("pre_tcp")
        record["pregrasp_pose_base_tcp"] = None if pre is None else transform(_make_T_from_pose(pre)).tolist()
        pregrasp_calls = observations.get("pregrasp_ik_calls", [])
        if pregrasp_calls:
            record["pregrasp_pose_base_flange"] = pregrasp_calls[-1]["pose_base_flange"]
        if plan is not None and pre is not None:
            for stage in getattr(plan, "before_close", ()):
                if ("pregrasp" in str(getattr(stage, "label", "")).lower()
                        and np.allclose(stage.tcp_pose, pre, atol=1e-8, rtol=0)):
                    record["pregrasp_pose_base_flange"] = transform(_make_T_from_pose(stage.flange_pose)).tolist()
                    break
        table = pose_variant.get("mesh_table_check", {})
        record["table"] = table.get("status", "pass" if "clearance" in table else "not_checked")
        if pose_variant.get("tcp_table_check", {}).get("status") == "fail":
            record.update(table="fail", collision_failure_source="tcp_table_guard")
        if record["table"] == "fail":
            record["collision"] = "fail"
            record.setdefault("collision_failure_source", "gripper_mesh_table_clearance")
        elif record["table"] == "error":
            record.update(collision="error", minimum_clearance_m=None)
        if status in ("error", "timeout_or_budget", "fail"):
            record.update(validation_status=status, full_path=status)
        if row.get("_training_open_route_only"):
            record.update(open_path=record.pop("pickup_path"), full_path="not_checked")
        entry = self.variant(row["generator_index"], record, snapshot)
        row["_training_last_path_variant_id"] = entry["variant_id"]
        if plan is not None:
            # Different successful roll/approach plans may share a contact pose.
            # Bind final qualification to its actual frozen plan, not last pass.
            self.by_plan[id(plan)] = entry
        self.attempt_observations = None
        self.active_teacher_context = None

    def search_finished(self, report):
        self.meta["refinement_search"] = {k: report[k] for k in (
            "native_full_routes", "refined_full_routes", "route_attempts", "geometry_samples", "stopped_by_budget", "seconds") if k in report}
        if report.get("stopped_by_budget"):
            for raw in self.raw:
                if raw["validation_status"] == "not_validated":
                    raw["search_status"] = "timeout_or_budget"
                    raw["search_note"] = "search terminated; this is not an infeasibility label for the raw pose"

    def execution(self, event, value=None, *, variant_id=None):
        variant_id = self.selected if variant_id is None else variant_id
        if variant_id is None:
            return
        entry = self.by_variant[variant_id]
        if event == "start":
            entry["execution_started"] = True
        elif event == "closing":
            entry["close_command_attempted"] = True
        elif event == "closed":
            entry["executed"] = True
            entry["close_observed"] = plain(value)
        elif event == "stability":
            entry["software_grasp_success"] = value.get("stable")
            entry["software_success_source"] = "post-lift gripper feedback proxy, not independent truth"
        elif event == "physical_result":
            payload = value if isinstance(value, dict) else {}
            res = str(payload.get("result", "unknown")).strip().lower()
            entry["physical_grasp_success"] = {"success": True, "failure": False, "unknown": None}.get(res, None)
            entry["physical_observation"] = dict(
                source=str(payload.get("source", "operator_post_grasp")),
                reason=payload.get("reason"),
                recorded_unix_s=time.time(),
            )
        elif event == "runtime_interrupted":
            entry.setdefault("runtime_interruptions", []).append(
                dict(plain(value) if isinstance(value, dict) else {"detail": str(value)},
                     recorded_unix_s=time.time())
            )
        self.flush()

    def flush(self):
        required_model = ("release", "checkpoints", "grasp_repr", "kappa", "effective_schedulers", "inference_steps")
        model = self.meta.get("genx_model", {})
        self.meta["missing_model_fields"] = [key for key in required_model if key not in model]
        self.meta["training_complete"] = bool(self.meta["object_points"].get("available")
            and self.meta["environment_points"].get("available")
            and self.meta["q_planning_start"]["status"] == "available"
            and (self.meta.get("q_generation_start") or {}).get("status") == "available"
            and not self.meta["recording_errors"]
            and not self.meta["missing_model_fields"]
            and self.meta["object_points"].get("identical_across_sampler_passes") is True)
        self.meta["q_generation_read_to_inference_s"] = (
            None if not self.meta.get("q_generation_start") or not self.meta.get("genx_model")
            else self.meta["genx_model"].get("generation_started_monotonic", 0.)
                 - self.meta["q_generation_start"].get("read_completed_monotonic", 0.))
        generation = self.meta.get("q_generation_start") or {}
        planning = self.meta["q_planning_start"]
        both = generation.get("status") == planning.get("status") == "available"
        self.meta["joint_state_consistency"] = dict(
            generation_to_planning_max_abs_delta_rad=(float(np.max(np.abs(
                np.asarray(generation["value_rad"]) - planning["value_rad"]))) if both else None),
            note="q_generation_start, q_planning_start and per-teacher initial_q_ref are separate actual observations; no substitution")
        for context in self.meta["teacher_contexts"]:
            q = self.meta["teacher_joint_states"][context["initial_q_ref"]]["value_rad"]
            local_generation = context["generation_scene_id"] == self.id
            context["generation_comparison"] = "local_generation" if local_generation else "external_source_scene"
            context["generation_max_abs_delta_rad"] = (float(np.max(np.abs(np.asarray(q)
                - generation["value_rad"]))) if local_generation and generation.get("status") == "available" else None)
        self.meta["teacher_context_complete"] = all(r.get("teacher_context_ids")
            for r in self.refined if r.get("pickup_path") == "pass" or r.get("full_path") == "pass")
        persist_scene(self.path, self.meta, self.raw, self.refined)


def run_worker_with_state(command, *, scene, ready, release, timeout, adapter_context=None, process=None, done=None, **kwargs):
    """Read actual q after model loading, immediately before inference starts."""
    started = time.monotonic()
    from contextlib import nullcontext
    with (nullcontext(process) if process is not None else subprocess.Popen(command, **kwargs)) as process:
        try:
            sampled = False
            while process.poll() is None:
                if done is not None and done.exists():
                    if ready is not None and not sampled:
                        raise RuntimeError("GenX completed without fresh generation state")
                    return subprocess.CompletedProcess(command, 0)
                if ready is not None and not sampled and Path(ready).exists():
                    state = {"acknowledged": True}
                    if adapter_context is None:
                        scene.meta["q_generation_start"] = scene.read_q("worker_ready_before_generation")
                    else:
                        snapshot, environment = adapter_context()
                        if scene is not None:
                            scene.meta["q_generation_start"] = snapshot
                        environment_file = Path(release).with_name("adapter_environment_base.npy")
                        np.save(environment_file, points32(environment), allow_pickle=False)
                        state.update(q_generation_start=snapshot, environment_base_path=str(environment_file))
                    write_json(release, state)
                    sampled = True
                if time.monotonic() - started >= timeout:
                    raise subprocess.TimeoutExpired(command, timeout)
                time.sleep(.01)
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, command)
            return subprocess.CompletedProcess(command, process.returncode)
        except BaseException:
            process.kill()
            process.wait()
            raise
