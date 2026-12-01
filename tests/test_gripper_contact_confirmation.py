import unittest
from contextlib import nullcontext
from itertools import count
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

import real_nero_single_grasp_runner as runner


@pytest.mark.parametrize("requested,reported,expected_status", [
    (.080, .0801, "success"),
    (.100, .0998, "success"),
    (.100, .0001, "execution_failed"),
])
def test_orbbec_open_gripper_only_checks_measured_opening(
    monkeypatch, tmp_path, capsys, requested, reported, expected_status,
):
    from real_nero_grasp import runtime, session_control

    project = Path(__file__).resolve().parents[1]
    arm = mock.Mock()
    arm.print_gripper_status.return_value = SimpleNamespace(value=reported, mode="width")
    monkeypatch.setattr(runtime, "RealNeroGraspArm", mock.Mock(return_value=nullcontext(arm)))
    capture = mock.Mock(side_effect=AssertionError("gripper-only test must return before capture"))
    monkeypatch.setattr(runtime, "prepare_initial_pose_for_capture", capture)
    ticks = count(step=.01)
    monkeypatch.setattr(session_control, "time", SimpleNamespace(time=lambda: next(ticks), sleep=lambda _: None))
    args = [
        "--config", str(project / "config/pipeline_orbbec.yaml"),
        "--phase", "grasp", "--execute", "--grasp-generator", "graspgenx",
        "--trajectory-executor", "move_j", "--gripper-open-width", str(requested),
        "--yolo-weights", str(tmp_path / "absent.pt"), "--gripper-open-timeout", "0.05",
        "--save-dir", str(tmp_path / "workflow"),
    ]
    if requested == .080:
        with pytest.raises(ValueError, match="Camera self-mask opening mismatch"):
            runtime.main(args)
        runtime.RealNeroGraspArm.assert_not_called()
    assert runtime.main([*args, "--gripper-test", "open"]) == (0 if expected_status == "success" else 2)
    arm.open_gripper.assert_called_once_with(requested, .50, 1.)
    capture.assert_not_called()
    output = capsys.readouterr().out
    assert f"[session] status={expected_status} motion_sent=True" in output
    if expected_status == "execution_failed":
        assert "gripper_open_unconfirmed" in output


def test_status_diagnostics_do_not_mutate_si_width_or_send_commands(capsys):
    msg = SimpleNamespace(value=.0001, force=-.061, mode='width', status_code=64)
    feedback = SimpleNamespace(msg=msg, timestamp=99.8)
    arm = runner.RealNeroGraspArm.__new__(runner.RealNeroGraspArm)
    arm.gripper = SimpleNamespace(get_gripper_status=mock.Mock(return_value=feedback))
    before = vars(msg).copy()
    with mock.patch('real_nero_grasp.arm.time.time', return_value=100.):
        actual = arm.print_gripper_status()
    assert actual is msg and vars(msg) == before
    arm.gripper.get_gripper_status.assert_called_once_with()
    assert 'feedback_age=200.0ms' in capsys.readouterr().out


@pytest.mark.parametrize("version,running,request_m,value,stamp,status_code", [
    ("1.12", True, .1, 99.911, 99.995, 64),
    ("1.11", False, .1, 99.911, 99.995, 64),
    ("1.11", True, .085, 99.911, 99.995, 64),
    ("1.11", True, .1, 99.911, 99.890, 64),
    ("1.11", True, .1, 99.911, 99.930, 64),
    ("1.11", True, .1, 99.911, 99.995, 96),
    ("1.11", True, .1, 105.0, 99.995, 64),
])
def test_mit_open_candidate_rejects_other_modes_or_invalid_feedback(
    version, running, request_m, value, stamp, status_code,
):
    arm = runner.RealNeroGraspArm.__new__(runner.RealNeroGraspArm)
    arm._device_firmware_version = version
    arm._mit_session_owner = SimpleNamespace(owns_control=True, running=running)
    arm._last_gripper_command = {"width": request_m}
    arm._last_gripper_command_at = 99.94
    msg = SimpleNamespace(mode="angle", value=value, force=.016, status_code=status_code)
    arm.gripper = SimpleNamespace(get_gripper_status=lambda: SimpleNamespace(msg=msg, timestamp=stamp))
    with mock.patch("real_nero_grasp.arm.time.time", return_value=100.):
        assert arm.print_gripper_status() is msg


def test_v111_mit_full_open_uses_two_distinct_width_candidates(capsys):
    arm = runner.RealNeroGraspArm.__new__(runner.RealNeroGraspArm)
    arm._device_firmware_version = "1.11"
    arm._mit_session_owner = SimpleNamespace(owns_control=True, running=True)
    arm._last_gripper_command = {"width": .100}
    arm._last_gripper_command_at = 99.94
    msg = SimpleNamespace(mode="angle", value=99.911, force=.016, status_code=64)
    not_open = SimpleNamespace(mode="angle", value=89.911, force=.016, status_code=64)
    feedback = [SimpleNamespace(msg=item, timestamp=stamp) for item, stamp in (
        (msg, 99.970), (msg, 99.970),  # Re-reading a cached packet is one sample.
        (not_open, 99.980), (msg, 99.990), (msg, 99.995),
    )]
    arm.gripper = SimpleNamespace(get_gripper_status=mock.Mock(side_effect=feedback))
    args = SimpleNamespace(gripper_open_width=.100, gripper_open_tol=.004,
                           gripper_open_timeout=.5, gripper_open_confirm_samples=2,
                           move_poll_interval=.01)
    with mock.patch("real_nero_grasp.arm.time.time", return_value=100.), \
         mock.patch("real_nero_grasp.session_control.time.sleep"):
        assert runner.wait_until_gripper_open(arm, args)
    assert arm.gripper.get_gripper_status.call_count == 5
    assert msg.mode == "angle" and msg.value == 99.911
    assert "gripper open confirmed: value=0.0999m" in capsys.readouterr().out


class GripperContactConfirmationTest(unittest.TestCase):
    def test_force_confirmation_keeps_loaded_command_instead_of_unloading(self):
        arm = runner.RealNeroGraspArm.__new__(runner.RealNeroGraspArm)
        arm.gripper_max_width = 0.085
        arm.gripper_max_force = 0.30
        arm.gripper = mock.Mock()
        statuses = [
            SimpleNamespace(value=0.0848, force=0.05, mode="width"),
            SimpleNamespace(value=0.0822, force=0.30, mode="width"),
            SimpleNamespace(value=0.0821, force=0.29, mode="width"),
            SimpleNamespace(value=0.0820, force=0.29, mode="width"),
        ]
        arm.print_gripper_status = mock.Mock(side_effect=statuses)

        with mock.patch.object(runner.time, "sleep"):
            result = arm.close_gripper_slow(
                open_width=0.085,
                close_width=0.0,
                force=0.30,
                step_m=0.002,
                interval_s=0.0,
                settle_s=0.1,
                verbose=True,
                stop_force=0.28,
                contact_confirm_samples=2,
                contact_confirm_interval_s=0.0,
                empty_width_threshold=0.005,
            )

        self.assertTrue(result.contact_detected)
        self.assertEqual(result.stop_reason, "force_contact")
        commands = arm.gripper.move_gripper_m.call_args_list
        self.assertEqual(len(commands), 2)
        self.assertAlmostEqual(commands[0].kwargs["value"], 0.085, places=6)
        self.assertAlmostEqual(commands[1].kwargs["value"], 0.083, places=6)
        # In particular, no third command resets the target to the measured
        # contact width (0.0822 m), which previously unloaded the force.


if __name__ == "__main__":
    unittest.main()
