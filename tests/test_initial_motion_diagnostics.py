"""Simulated feedback/clock only: no SDK connection or control threads."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from real_nero_grasp import arm_execution, initial_motion_diagnostics, runtime
from real_nero_grasp.experiment_log import initialize_experiment_log
from real_nero_grasp.session_control import SessionControlHooks, prepare_initial_pose_for_capture
from real_nero_grasp.types import ControlledMotionStopTriggered


def setup_initial(monkeypatch, tmp_path):
    now = [10.0]
    clock = NS(time=lambda: 1000.0 + now[0], monotonic=lambda: now[0],
               sleep=lambda dt: now.__setitem__(0, now[0] + dt))
    monkeypatch.setattr(arm_execution, "time", clock)
    monkeypatch.setattr(initial_motion_diagnostics, "time", clock)
    args = NS(save_dir=str(tmp_path), phase="grasp", execute=True,
              skip_initial_move=False, yes_initial=True, initial_joints_deg=[10.] * 7,
              nero_speed_percent=5, move_wait_timeout=60., move_poll_interval=.1,
              move_joint_tol=np.deg2rad(2.), move_stall_grace=1.,
              move_stall_confirm_samples=5, move_stall_delta_deg=.02,
              move_stall_far_error_deg=5.)
    parser = NS(arm_status=NS(timestamp=1010., msg=NS(ctrl_mode=1, arm_status=0,
                mode_feedback=1, teach_status=0, motion_status=0, err_code=0)))
    for name in ("joint_12", "joint_34", "joint_56", "joint_7"):
        setattr(parser, name, NS(timestamp=1010.))
    arm = NS(get_joint_angles=lambda: np.zeros(7), move_j=Mock(),
             open_gripper=Mock(), arm=NS(_parser=parser,
                 _msg_mode=NS(ctrl_mode=1, move_mode=1, mit_mode=0, move_spd_rate_ctrl=5)))
    stop = Mock(return_value={"confirmed": True, "method": "test_hold"})
    emergency = Mock()
    def wait(*a):
        return arm_execution.wait_until_joints_reached(
            *a, table_guard_enabled_hook=lambda _: True,
            check_table_guard_current_hook=lambda *a, **kw: None,
            check_runtime_collision_current_hook=lambda *a, **kw: None)
    hooks = SessionControlHooks(print_status=Mock(), preflight_initial_table_path=Mock(),
                                wait_until_joints_reached=wait,
                                wrap_angle_error=lambda a, b: a-b,
                                safe_stop=emergency, terminate_motion=stop)
    return args, arm, hooks, stop, emergency, now


def test_real_initial_stall_routes_to_confirmed_stop_and_persists_evidence(monkeypatch, tmp_path, capsys):
    import cameras.preflight
    args, arm, hooks, stop, emergency, now = setup_initial(monkeypatch, tmp_path)
    monkeypatch.setattr(runtime, "parse_args", lambda: args)
    monkeypatch.setattr(cameras.preflight, "grasp_preflight", lambda _: None)
    monkeypatch.setattr(runtime, "run_single_grasp",
                        lambda _: prepare_initial_pose_for_capture(arm, args, hooks=hooks))
    assert runtime.main() == 2
    arm.move_j.assert_called_once()
    arm.open_gripper.assert_not_called()
    stop.assert_called_once()
    emergency.assert_not_called()
    assert now[0] - 10 < 2  # Early stall, rather than the configured 60 s timeout.
    output = capsys.readouterr().out
    assert "early stationary-feedback stall" in output
    assert "before timeout" not in output
    assert "after requesting electronic emergency stop" not in output
    import json
    from pathlib import Path
    result = json.loads((Path(args.save_dir) / "experiment_result.json").read_text())
    assert result["outcome"]["status"] == "controlled_motion_stop"
    assert result["outcome"]["motion_sent"] is True
    assert result["initial_pose_stop"]["confirmed"] is True
    assert result["initial_pose_stop"]["electronic_emergency_stop_requested"] is False
    evidence, = result["initial_motion_attempts"]
    assert evidence["sdk_call_completed"] is True
    assert evidence["wait_failure_reason"] == "stalled"
    first, last = evidence["samples"][0], evidence["samples"][-1]
    assert first["event"] == "before_command" and last["event"] == "wait_finished"
    assert first["joints_rad"] == last["joints_rad"] == [0.] * 7
    assert last["host_mode_request"]["move_spd_rate_ctrl"] == 5
    assert last["device"]["status"]["mode_feedback"] == 1
    assert last["joint_frame_timestamps"]["joint_7"] == 1010.


def test_diagnostic_cache_failure_cannot_bypass_initial_stop(monkeypatch, tmp_path):
    args, arm, hooks, stop, emergency, _ = setup_initial(monkeypatch, tmp_path)
    initialize_experiment_log(args)
    monkeypatch.setattr(initial_motion_diagnostics, "snapshot_driver_cache",
                        Mock(side_effect=ValueError("bad diagnostic cache")))
    with pytest.raises(ControlledMotionStopTriggered):
        prepare_initial_pose_for_capture(arm, args, hooks=hooks)
    stop.assert_called_once()
    emergency.assert_not_called()
    assert "bad diagnostic cache" in args._experiment_log_state[
        "initial_motion_attempts"][0]["samples"][-1]["read_error"]


def test_observation_ring_is_bounded_and_keeps_precommand_and_final_samples(monkeypatch, tmp_path):
    args, arm, _, _, _, now = setup_initial(monkeypatch, tmp_path)
    initialize_experiment_log(args)
    record = initial_motion_diagnostics.begin_initial_motion(arm, args, np.zeros(7))
    for _ in range(300):
        now[0] += .26
        initial_motion_diagnostics.sample_initial_motion(arm, args, joints=np.zeros(7))
    initial_motion_diagnostics.finish_initial_motion(arm, args, reached=False)
    assert len(record["samples"]) == 64
    assert record["samples_dropped"] == 238
    assert record["samples"][0]["event"] == "before_command"
    assert record["samples"][-1]["event"] == "wait_finished"
    arm.move_j.assert_not_called()


def test_unconfirmed_initial_stop_keeps_failure_exit_without_claiming_estop(monkeypatch, tmp_path, capsys):
    import cameras.preflight
    args, arm, hooks, stop, emergency, _ = setup_initial(monkeypatch, tmp_path)
    stop.return_value = {"confirmed": False}
    monkeypatch.setattr(runtime, "parse_args", lambda: args)
    monkeypatch.setattr(cameras.preflight, "grasp_preflight", lambda _: None)
    monkeypatch.setattr(runtime, "run_single_grasp",
                        lambda _: prepare_initial_pose_for_capture(arm, args, hooks=hooks))
    assert runtime.main() == 3
    assert arm._suppress_program_exit_estop
    emergency.assert_not_called()
    arm.open_gripper.assert_not_called()
    assert "after requesting electronic emergency stop" not in capsys.readouterr().out
