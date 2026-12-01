"""Fixed-pose GenX evaluation without training-data contamination or repairs."""
import json
import sys
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from real_nero_grasp.cli import parse_args
from real_nero_grasp.experiment_log import initialize_experiment_log, finalize_experiment_log
from real_nero_grasp.genx_training_log import capture_enabled, emit
from real_nero_grasp.grasp_candidates import choose_default_grasp_candidate, recommend_grasp_candidate, grasp_candidate_width_shift, grasp_camera_summary, save_grasp_candidates_json, save_selected_grasp_pose
from real_nero_grasp.grasp_geometry import grasp_to_tcp_poses, _axis_vector
from real_nero_grasp.grasp_planner import _plan_grasp_pose_fallbacks, annotate_grasp_candidate_workflow_preflight
from real_nero_grasp.graspgenx_evaluation import annotate_fixed_candidates, assert_original_pose
from real_nero_grasp.graspgenx_integration import canonical_to_tcp, generate_graspgenx_candidates
from real_nero_grasp.transforms import _make_T_from_pose
from real_nero_grasp.types import PlanNotExecutable, UnsafeMotionTarget
from real_nero_grasp.grasp_workflow import GraspWorkflowHooks, plan_and_maybe_execute_grasp


def settings(*extra):
    argv = ["main", "--phase", "grasp", "--calib-json", "/tmp/test.json",
            "--grasp-generator", "graspgenx", "--grasp-table-reference-z", "0",
            "--table-z", "0", "--graspgenx-table-only", *extra]
    with mock.patch.object(sys, "argv", argv):
        return parse_args()


def proposal(args, index, score, x=0):
    asset = np.eye(4)
    asset[:3, 3] = [x, 0, .4]
    tcp = asset @ canonical_to_tcp(args)
    grasp = SimpleNamespace(nero_tcp_pose_camera=tcp, rotation_matrix=tcp[:3, :3],
                            translation=tcp[:3, 3], width=.1, depth=0)
    return dict(idx=index, generator_index=index, generator_score=score, raw_score=score,
                generator="graspgenx", grasp=grasp, genx_pose_camera=asset.tolist(),
                genx_native_table_safe=True, genx_refinement_only=False)


def test_policy_overrides_copied_repair_flags_and_keeps_motion_guards():
    args = settings("--nero-grasp-refine", "--graspgenx-contact-advance", "auto",
                    "--adaptive-lift-heights", "--genx-training-log-mode", "compact")
    assert not args.nero_grasp_refine
    assert args.graspgenx_contact_advance == 0
    assert args.grasp_target_valid_plans == 1
    assert args.grasp_roll_candidates_deg == [0.]
    assert not args.adaptive_lift_heights
    assert args.motion_mode == "ik_joint" and args.grasp_motion_path_guard
    assert not capture_enabled(args)
    assert args.genx_training_log_mode == "full"


@pytest.mark.parametrize("extra", [
    ("--grasp-generator", "graspnet"), ("--no-grasp-motion-path-guard",),
    ("--min-grasp-z", ".1"), ("--active-grasp-feedback",),
    ("--fixed-rpy", "0", "0", "0"),
])
def test_incompatible_or_unguarded_modes_rejected(extra, capsys):
    with pytest.raises(SystemExit):
        settings(*extra)
    assert "error: --graspgenx-table-only" in capsys.readouterr().err


def test_normal_genx_defaults_still_use_automatic_training_and_existing_policy():
    argv = ["main", "--phase", "grasp", "--calib-json", "/tmp/test.json",
            "--grasp-generator", "graspgenx", "--graspgenx-contact-advance", "auto"]
    with mock.patch.object(sys, "argv", argv):
        args = parse_args()
    assert not args.graspgenx_table_only
    assert args.graspgenx_contact_advance == "auto"
    assert args.genx_training_log_mode == "full"


def test_table_only_never_creates_training_scene_but_preserves_test_log(tmp_path):
    args = settings()
    args.save_dir = str(tmp_path)
    with mock.patch("real_nero_grasp.genx_training_log.TrainingRun") as collection:
        initialize_experiment_log(args)
        collection.assert_not_called()
    # Even a stale collector or compact flag must not enable training writes.
    args.genx_training_capture = True
    args.genx_training_log_mode = "compact"
    args._genx_training_scene = mock.Mock()
    assert not capture_enabled(args)
    emit(args, "select", {})
    args._genx_training_scene.select.assert_not_called()
    finalize_experiment_log(args, result=SimpleNamespace(status="planning_failed", detail="offline"))
    data = json.loads((Path(args.save_dir) / "experiment_result.json").read_text())
    assert data["method"]["adapter_training_eligible"] is False
    assert data["method"]["graspgenx_table_only"] is True
    assert not list(tmp_path.rglob("scene_meta.json"))


@pytest.mark.parametrize("table_margin,expected_indices", [
    (.005, [2, 0]), (.003, [2, 1, 0]), (0., [4, 2, 1, 0]),
])
def test_generation_only_filters_table_and_never_runs_auto_contact(tmp_path, table_margin, expected_indices):
    args = settings()
    args.manual_topk = 1
    args.graspgenx_table_margin = table_margin
    # Exercise the direct API as well as the normalized CLI path.
    args.nero_grasp_refine = True
    args.graspgenx_contact_advance = "auto"
    args._genx_training_scene = mock.Mock()
    cloud = SimpleNamespace(points=np.tile([0, 0, .4], (150, 1)))
    pose = np.eye(4)
    pose[2, 3] = .4

    def worker(command, **kwargs):
        request = json.loads((tmp_path / "graspgenx/request.json").read_text())
        assert not any(key.startswith("training_") for key in request)
        assert request["table_margin"] == table_margin
        candidates = [dict(index=i, score=score, table_safe=clearance >= request["table_margin"],
                           minimum_table_clearance_m=clearance,
                           pose_camera=pose.tolist())
                      for i, score, clearance in [(0, .2, .02), (1, .5, .004), (2, .8, .02),
                                                  (3, .9, -.001), (4, .85, 0.)]]
        (tmp_path / "graspgenx/candidates.json").write_text(json.dumps(dict(
            source=f"GraspGenX diffusion, {request['gripper_name']}", candidates=candidates)))

    with mock.patch("real_nero_grasp.grasp_candidates.annotate_grasp_candidate_physical_aperture",
                    side_effect=AssertionError("contact repair must not run")):
        _, rows = generate_graspgenx_candidates(cloud, np.eye(4), args, tmp_path, runner=worker)
    assert [r["generator_index"] for r in rows] == expected_indices
    for row in rows:
        assert row["genx_contact_advance_m"] == 0
        np.testing.assert_array_equal(row["genx_pose_camera"], pose)


def test_contact_command_equals_raw_network_pose_despite_stale_offsets():
    args = settings()
    row = proposal(args, 0, .9)
    row["grasp"].nero_execution_advance_m = .012
    args.graspgenx_contact_advance = "auto"
    transform = np.eye(4)
    transform[:3, 3] = [.1, -.2, .03]
    _, contact, _ = grasp_to_tcp_poses(row["grasp"], transform, args, width_shift=.02, roll_offset_deg=30)
    np.testing.assert_allclose(_make_T_from_pose(contact),
                               transform @ row["genx_pose_camera"] @ canonical_to_tcp(args), atol=1e-7)
    assert_original_pose(row, contact, transform, args)
    changed = contact.copy()
    changed[2] += .003
    with pytest.raises(PlanNotExecutable, match="modified"):
        assert_original_pose(row, changed, transform, args)


def test_annotation_keeps_unknown_contact_and_still_rejects_unsafe_table():
    args = settings()
    row = proposal(args, 0, .9)
    with mock.patch("real_nero_grasp.collision.assert_table_guard_target_tcp",
                    side_effect=UnsafeMotionTarget("below table")):
        failed = annotate_fixed_candidates([row], np.eye(4), np.zeros(6), args)[0]
    assert failed["table_guard_ok"] is False
    assert "below table" in failed["table_guard_reason"]
    assert "physical_aperture_ok" not in failed
    assert "reachability_ok" not in failed
    assert failed["contact_quality_status"] == "not_evaluated_table_only"


def test_recommendation_uses_genx_score_without_manual_quality_weights():
    args = settings()
    rows = [dict(generator_score=.2, raw_score=.2, priority=999, physical_aperture_ok=True),
            dict(generator_score=.8, raw_score=.8, priority=0, physical_aperture_ok=False)]
    assert recommend_grasp_candidate(rows, args) is rows[1]
    assert rows[1]["recommendation_score"] == .8
    assert "recommended_quality_ok" not in rows[1]


@pytest.mark.parametrize("validation", [False, True])
def test_failed_fixed_pose_is_never_repaired(validation):
    args = settings()
    args.adaptive_pregrasp_offsets = True
    args.adaptive_lift_heights = True
    args.lift_orientation_relax = True
    args.motion_neutral_transport_fallback = True
    args.grasp_validation_mode = validation
    args.grasp_validation_first = validation
    attempts = []
    pre, contact, lift = grasp_to_tcp_poses(proposal(args, 0, .9)["grasp"], np.eye(4), args)

    def reject(variant, mode, index):
        attempts.append((variant, mode, index))
        raise UnsafeMotionTarget("candidate_pregrasp collision")

    selected, failures = _plan_grasp_pose_fallbacks(pre, contact, lift, args, reject)
    assert selected is None
    assert len(attempts) == len(failures) == 1
    np.testing.assert_array_equal(attempts[0][0]["grasp_tcp"], contact)


def test_complete_planner_rejects_collision_then_keeps_first_unchanged_pose():
    args = settings()
    args.grasp_progressive_beam = False
    args.grasp_lift_endpoint_precheck = False
    args.grasp_target_valid_plans = 3  # The mode must still stop at one.
    args.motion_neutral_pregrasp_fallback = True
    rows = [proposal(args, 2, .7, .02), proposal(args, 0, .9), proposal(args, 1, .8, .01)]
    rows = annotate_fixed_candidates(rows, np.eye(4), np.zeros(6), args)
    attempts = []
    valid_plan = object()

    def guarded_plan(arm, pre, contact, lift, *positional, **kwargs):
        attempts.append(np.asarray(contact).copy())
        if len(attempts) == 1:
            raise UnsafeMotionTarget("candidate_pregrasp hits neighbor")
        return valid_plan

    annotated = annotate_grasp_candidate_workflow_preflight(
        rows, mock.Mock(), args, object(), object(), np.eye(4), np.zeros(6), "target",
        plan_up_and_over_grasp_sequence_hook=guarded_plan)
    assert [r["idx"] for r in annotated] == [0, 1, 2]
    assert len(attempts) == 2
    assert not annotated[0]["workflow_preflight_ok"]
    assert annotated[1]["workflow_preflight_ok"]
    assert not annotated[2]["workflow_preflight_ok"]
    assert annotated[1]["_workflow_motion_plan"] is valid_plan
    assert annotated[1]["genx_original_pose_preserved"] is True
    assert "physical_aperture_ok" not in annotated[1]
    _, selected = choose_default_grasp_candidate(annotated, None, args)
    assert selected["idx"] == 1


@pytest.mark.parametrize("missing_plan", [False, True])
def test_workflow_skips_contact_repairs_and_requires_a_frozen_safety_plan(tmp_path, missing_plan):
    args = settings()
    args.execute = False
    args.grasp_progressive_beam = False
    args.grasp_lift_endpoint_precheck = False
    args._genx_training_run = mock.Mock()  # Stale collectors cannot capture this test.
    row = proposal(args, 0, .9)
    target = SimpleNamespace(points=np.tile([0, 0, .4], (150, 1)))
    motion_plan = object()
    dependencies = {item.name: mock.Mock(name=item.name) for item in fields(GraspWorkflowHooks)}
    dependencies.update(
        axis_vector=_axis_vector,
        grasp_to_tcp_poses=grasp_to_tcp_poses,
        grasp_candidate_width_shift=grasp_candidate_width_shift,
        choose_default_grasp_candidate=choose_default_grasp_candidate,
        defer_candidate_endpoint_reachability=lambda args: True,
        grasp_camera_summary=grasp_camera_summary,
        execution_gripper_open_width=lambda grasp, args, *, selected_row=None: .1,
        save_grasp_candidates_json=save_grasp_candidates_json,
        save_selected_grasp_pose=save_selected_grasp_pose,
        prepare_table_referenced_scene=lambda *a: (target, target, np.eye(4), None, None, None),
    )
    def full_preflight(*positional, **kwargs):
        rows = annotate_grasp_candidate_workflow_preflight(*positional, **kwargs,
            plan_up_and_over_grasp_sequence_hook=lambda *a, **k: motion_plan)
        if missing_plan:
            rows[0].pop("_workflow_motion_plan")
        return rows
    dependencies["annotate_grasp_candidate_workflow_preflight"] = full_preflight
    dependencies["annotate_grasp_candidate_physical_aperture"].side_effect = AssertionError("contact filter used")
    dependencies["annotate_grasp_candidate_reachability"].side_effect = AssertionError("legacy endpoint filter used")
    arm = mock.Mock()
    arm.get_tcp_pose.return_value = np.zeros(6)
    arm.get_joint_angles.return_value = np.zeros(7)
    with mock.patch("real_nero_grasp.graspgenx_integration.generate_graspgenx_candidates", return_value=([row["grasp"]], [row])), \
         mock.patch("real_nero_grasp.pointcloud_fusion.save_cloud"):
        result = plan_and_maybe_execute_grasp(arm, args, target, target, np.eye(4),
            np.zeros((2, 2, 3)), object(), str(tmp_path), {"label": "banana"},
            hooks=GraspWorkflowHooks(**dependencies))
    assert result.status.value == ("planning_failed" if missing_plan else "planned_only")
    args._genx_training_run.begin.assert_not_called()
    arm.move_j.assert_not_called()
    arm.close_gripper.assert_not_called()
    dependencies["plan_up_and_over_grasp_sequence"].assert_not_called()  # No late fallback planning.
    if not missing_plan:
        saved = json.loads((tmp_path / "selected_grasp_pose.json").read_text())
        assert saved["selected_candidate"]["genx_original_pose_preserved"] is True
