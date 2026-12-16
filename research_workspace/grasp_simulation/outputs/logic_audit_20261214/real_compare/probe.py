"""Offline, isolated workflow probes. Run from whole_grasp_latest with the simulation Python."""
import contextlib
import io
import sys
from dataclasses import fields
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np

sys.path.insert(0, str(Path.cwd()))
from real_nero_grasp import cli, experiment_log as log, workflow as wf
from real_nero_grasp.probabilistic_nbv.candidate_views import load_candidate_pool
from real_nero_grasp.types import ActiveViewResult, ActiveCenterObservation, GraspAttemptResult, GraspAttemptStatus

pool = load_candidate_pool("config/probabilistic_nbv.yaml", for_selection=True)
print("selection pool", len(pool.candidates))
err = io.StringIO()
with patch.object(sys, "argv", ["main.py", "--genx-adapter-model", "E3"]), contextlib.redirect_stderr(err):
    try:
        cli.parse_args()
    except SystemExit as exc:
        print("E3", exc.code, err.getvalue().splitlines()[-1])

def probe(folder, servo=False, pending=False):
    with patch.object(sys, "argv", ["main.py", "--calib-json", "offline.json", "--save-dir", folder, "--active-view",
                                    "--active-view-strategy", "sim_evidence_nbv",
                                    "--enable-clear-obstacle"]):
        args = cli.parse_args()
    args.grasp_stability_interval = 0
    log.initialize_experiment_log(args)
    mask = np.ones((4, 4), dtype=bool)
    inst = {"label": "banana", "mask": mask}
    capture = (None, object(), object(), args.save_dir, inst, None)
    arm = Mock(get_joint_angles=lambda: np.zeros(7),
               print_gripper_status=lambda: SimpleNamespace(value=.025, force=3.0))
    active = ActiveViewResult(capture[1], capture[2], np.eye(4), not pending, 1 if pending else 3,
                              "sim_evidence_clear_pending" if pending else "fused",
                              center_observation=ActiveCenterObservation(inst, mask))
    def simulated_execution(*a, **k):
        retention = log.sample_grasp_stability(arm, args, SimpleNamespace(contact_width=.030, contact_force=3.0))
        assert retention["stable"] is False
        return GraspAttemptResult(GraspAttemptStatus.SUCCESS, True, "executed")
    delivery = Mock()
    hooks = {field.name: Mock() for field in fields(wf.WorkflowHooks)}
    hooks.update(arm_factory=lambda *a, **k: contextlib.nullcontext(arm),
                 capture_target_cloud_with_retries=lambda args: capture,
                 T_base_camera_from_flange=lambda *a: np.eye(4),
                 maybe_clear_obstacles_before_active=lambda arm, args, frame, **k: frame,
                 run_optional_active_view=lambda *a, **k: active,
                 plan_and_maybe_execute_grasp=Mock(side_effect=simulated_execution),
                 record_workflow_motion=wf.record_workflow_motion,
                 with_workflow_motion=wf.with_workflow_motion,
                 recapture_original_target_after_clear=lambda *a: capture,
                 after_grasp_lifted=delivery if servo else None)
    result = wf.run_single_grasp(args, hooks=wf.WorkflowHooks(**hooks))
    record = log.finalize_experiment_log(args, result)
    print(dict(servo_enabled=servo, clear_pending=pending, planned=hooks["plan_and_maybe_execute_grasp"].called,
               servo_called=delivery.called, stable=record["grasp_stability"]["stable"],
               status=record["outcome"]["status"], success=record["outcome"]["success"]))
    assert not delivery.called
    assert record["outcome"]["success"] == (not servo and not pending)

with TemporaryDirectory() as folder:
    probe(folder)
    probe(folder, servo=True)
    probe(folder, pending=True)

