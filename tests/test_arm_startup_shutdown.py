import unittest
import time
import tempfile
from pathlib import Path
from unittest import mock
from types import SimpleNamespace

import numpy as np

from control_backends.force_ctrl.feedback_health import FeedbackHealthMonitor, FeedbackNotReady
from real_nero_grasp.arm import RealNeroGraspArm
from real_nero_grasp.session_control import SessionControlHooks, move_initial
from real_nero_grasp.types import UnsafeMotionTarget


class ArmStartupShutdownTests(unittest.TestCase):
    def test_frame_trace_starts_before_enable_and_flushes_after_disconnect(self):
        arm = self._bare_arm()
        events = []
        arm.arm.get_joint_angles.return_value = np.zeros(7)
        arm.arm.enable.side_effect = lambda: events.append('enable') or True
        arm.arm.disconnect.side_effect = lambda: events.append('disconnect')
        with tempfile.TemporaryDirectory() as directory:
            arm._diagnostic_dir = directory
            trace = mock.Mock(path=Path(directory)/'sdk_can_trace.jsonl')
            trace.close.side_effect = lambda: events.append('trace_close') or {'closed': True}
            def start_trace(*args):
                events.append('trace_start')
                return trace
            with mock.patch('control_backends.force_ctrl.diagnostic_trace.SDKFrameTrace', side_effect=start_trace), \
                 mock.patch.object(arm, '_send_ordinary_trajectory_terminate'), \
                 mock.patch.object(arm, '_clear_all_ordinary_trajectories'), \
                 mock.patch('real_nero_grasp.arm.time.sleep', return_value=None):
                arm.__enter__()
            arm._controlled_stop_request_confirmed = True
            arm.__exit__(None, None, None)
            self.assertTrue((Path(directory)/'sdk_can_trace_status.json').is_file())
        self.assertLess(events.index('trace_start'), events.index('enable'))
        self.assertLess(events.index('disconnect'), events.index('trace_close'))

    def test_frame_trace_setup_failure_refuses_enable(self):
        arm = self._bare_arm()
        arm._diagnostic_dir = '/unused/offline-test'
        arm._sdk_frame_trace = None
        with mock.patch('control_backends.force_ctrl.diagnostic_trace.SDKFrameTrace', side_effect=OSError('log unavailable')):
            with self.assertRaisesRegex(OSError, 'log unavailable'):
                arm.__enter__()
        arm.arm.enable.assert_not_called()
        arm.arm._send_msg.assert_not_called()
        arm.arm.disconnect.assert_called_once()

    @staticmethod
    def _bare_arm(speed_percent=5):
        arm = object.__new__(RealNeroGraspArm)
        arm.arm = mock.Mock()
        arm.firmware = 'V111'
        arm.arm.get_firmware.return_value = {'software_version': '1.11'}
        arm.enable_timeout_s = 1.0
        arm.speed_percent = speed_percent
        arm._safety_stop_latched = False
        arm._safety_stop_reason = None
        arm._safety_stop_request_confirmed = False
        arm._controlled_stop_request_confirmed = False
        arm.arm.get_joint_angles.return_value = np.zeros(7)
        arm.arm.get_arm_status.side_effect = lambda: SimpleNamespace(timestamp=time.time(), msg=SimpleNamespace(
            ctrl_mode=1, mode_feedback=1, arm_status=0, err_code=0, teach_status=0, motion_status=0,
        ))
        arm.arm.get_driver_states.side_effect = lambda _: ArmStartupShutdownTests._driver_status(
            enabled=bool(arm.arm.enable.call_count),
        )

        def fresh_sample(_monitor):
            stamp = time.time()
            return {"q": arm.get_joint_angles(), "position_timestamps": np.full(7, stamp),
                    "motor_timestamps": np.full(7, stamp)}
        arm._read_stop_feedback = fresh_sample
        return arm

    @staticmethod
    def _driver_status(enabled):
        return SimpleNamespace(timestamp=time.time(), msg=SimpleNamespace(foc_status=SimpleNamespace(
            driver_enable_status=enabled, driver_error_status=False, stall_status=False,
            collision_status=False, voltage_too_low=False, motor_overheating=False,
            driver_overcurrent=False, driver_overheating=False,
        )))

    def test_reconnect_keeps_existing_joint_hold(self):
        arm = self._bare_arm()
        arm.arm.get_driver_states.side_effect = lambda _: self._driver_status(enabled=True)
        with mock.patch("real_nero_grasp.arm.time.sleep", return_value=None):
            self.assertIs(arm.__enter__(), arm)

        arm.arm.enable.assert_not_called()
        arm.arm._send_msg.assert_not_called()
        arm.arm.move_j.assert_not_called()
        arm.arm.set_speed_percent.assert_called_once_with(5)
        np.testing.assert_array_equal(arm._startup_hold_joints, np.zeros(7))

    def test_startup_reads_ready_feedback_without_sleep(self):
        arm = self._bare_arm()
        sample = {"q": np.zeros(7)}
        arm._read_stop_feedback = mock.Mock(return_value=sample)
        with mock.patch("real_nero_grasp.arm.time.sleep") as sleep:
            self.assertIs(arm._read_startup_feedback(FeedbackHealthMonitor()), sample)
        arm._read_stop_feedback.assert_called_once()
        sleep.assert_not_called()

    def test_reconnect_retries_first_missing_frame_and_resumes_immediately(self):
        arm = self._bare_arm()
        arm.arm.get_driver_states.side_effect = lambda _: self._driver_status(enabled=True)
        read = arm._read_stop_feedback

        def late_frame(monitor):
            if arm._read_stop_feedback.call_count == 1:
                arm.arm.set_speed_percent.assert_not_called()
                raise FeedbackNotReady("MIT motor feedback unavailable: joint1")
            return read(monitor)

        arm._read_stop_feedback = mock.Mock(side_effect=late_frame)
        with mock.patch("real_nero_grasp.arm.time.sleep") as sleep:
            self.assertIs(arm.__enter__(), arm)
        self.assertEqual(sleep.call_args_list.count(mock.call(0.01)), 1)
        arm.arm.set_speed_percent.assert_called_once_with(5)
        arm.arm.move_j.assert_not_called()

    def test_reconnect_times_out_when_feedback_stays_missing_and_sends_no_commands(self):
        arm = self._bare_arm()
        arm.arm.get_driver_states.side_effect = lambda _: self._driver_status(enabled=True)
        arm._read_stop_feedback = mock.Mock(
            side_effect=FeedbackNotReady("MIT position feedback unavailable: joint_12"),
        )
        clock = 0.0

        def sleep(seconds):
            nonlocal clock
            clock += seconds

        with mock.patch("real_nero_grasp.arm.time.monotonic", lambda: clock), mock.patch(
            "real_nero_grasp.arm.time.sleep", sleep
        ), self.assertRaisesRegex(RuntimeError, r"not ready within 0\.5s: .*joint_12"):
            arm.__enter__()
        self.assertAlmostEqual(clock, 0.5)
        arm.arm.set_speed_percent.assert_not_called()
        arm.arm.move_j.assert_not_called()
        arm.arm.disconnect.assert_called_once()

    def test_startup_invalid_feedback_is_not_retried(self):
        arm = self._bare_arm()
        arm._read_stop_feedback = mock.Mock(
            side_effect=RuntimeError("Stop feedback is outside physical joint limits")
        )
        with mock.patch("real_nero_grasp.arm.time.sleep") as sleep, self.assertRaisesRegex(
            RuntimeError, "outside physical joint limits"
        ):
            arm._read_startup_feedback(FeedbackHealthMonitor())
        arm._read_stop_feedback.assert_called_once()
        sleep.assert_not_called()

    def test_startup_takes_over_stationary_ethernet_joint_hold_at_zero_speed(self):
        arm = self._bare_arm()
        measured = np.deg2rad([1.0, 10.4, 4.201, 0.0, 6.0, 0.0, 0.003])
        arm.arm.get_joint_angles.return_value = measured.copy()
        ctrl_mode = 3
        original_status = arm.arm.get_arm_status.side_effect
        arm.arm.get_driver_states.side_effect = lambda _: self._driver_status(enabled=True)

        def status():
            wrapped = original_status()
            wrapped.msg.ctrl_mode = ctrl_mode
            return wrapped

        def change_speed(_):
            nonlocal ctrl_mode
            ctrl_mode = 1

        arm.arm.get_arm_status.side_effect = status
        arm.arm.set_speed_percent.side_effect = change_speed
        with mock.patch("real_nero_grasp.arm.time.sleep", return_value=None):
            self.assertIs(arm.__enter__(), arm)

        arm.arm.enable.assert_not_called()
        arm.arm.disable.assert_not_called()
        arm.arm.move_j.assert_called_once_with(measured.tolist())
        control_calls = [
            (call[0], int(call.args[0].track_ctrl) if call[0] == "_send_msg" else call.args[0])
            for call in arm.arm.method_calls
            if call[0] in {"_send_msg", "set_speed_percent", "move_j"}
        ]
        self.assertEqual(control_calls, [
            ("set_speed_percent", 0),
            ("_send_msg", 0x04), ("_send_msg", 0x04), ("_send_msg", 0x04),
            ("move_j", measured.tolist()),
            ("set_speed_percent", 5),
        ])
        np.testing.assert_array_equal(arm._startup_hold_joints, measured)

    def test_startup_rejects_ethernet_motion_or_fault_before_takeover(self):
        for arm_status, motion_status, message in (
            (0, 1, "enabled_other_mode"),
            (3, 0, "unsafe startup controller status"),
        ):
            with self.subTest(arm_status=arm_status, motion_status=motion_status):
                arm = self._bare_arm()
                arm.arm.get_driver_states.side_effect = lambda _: self._driver_status(enabled=True)
                arm.arm.get_arm_status.side_effect = lambda: SimpleNamespace(
                    timestamp=time.time(), msg=SimpleNamespace(
                        ctrl_mode=3, mode_feedback=1, arm_status=arm_status,
                        err_code=0, teach_status=0, motion_status=motion_status,
                    )
                )
                with self.assertRaisesRegex(RuntimeError, message):
                    arm.__enter__()
                arm.arm.set_speed_percent.assert_not_called()
                arm.arm.move_j.assert_not_called()
                arm.arm._send_msg.assert_not_called()
                arm.arm.enable.assert_not_called()
                arm.arm.disconnect.assert_called_once()

    def test_startup_does_not_restore_speed_without_can_hold_acknowledgement(self):
        for can_ack in (False, True):
            with self.subTest(can_ack=can_ack):
                arm = self._bare_arm()
                arm.stop_for_program_exit = mock.Mock()
                arm.arm.get_driver_states.side_effect = lambda _: self._driver_status(enabled=True)
                original_status = arm.arm.get_arm_status.side_effect

                def status():
                    wrapped = original_status()
                    wrapped.msg.ctrl_mode = 1 if can_ack and arm.arm.set_speed_percent.called else 3
                    # If CAN handoff succeeds, never acknowledge arrival at
                    # the newly commanded hold.
                    wrapped.msg.motion_status = int(arm.arm.move_j.called)
                    return wrapped

                arm.arm.get_arm_status.side_effect = status
                ticks = iter(np.arange(0.0, 10.0, 0.05))
                with mock.patch("real_nero_grasp.arm.time.sleep", return_value=None), mock.patch(
                    "real_nero_grasp.arm.time.monotonic", side_effect=lambda: next(ticks)
                ), self.assertRaisesRegex(RuntimeError, "was not acknowledged|hold was not confirmed"):
                    arm.__enter__()

                arm.arm.set_speed_percent.assert_called_once_with(0)
                self.assertEqual(arm.arm.move_j.call_count, int(can_ack))
                arm.arm.enable.assert_not_called()
                arm.stop_for_program_exit.assert_called_once()
                arm.arm.disconnect.assert_called_once()

    def test_reconnect_drift_after_speed_restore_stops_startup(self):
        arm = self._bare_arm()
        arm.arm.get_driver_states.side_effect = lambda _: self._driver_status(enabled=True)
        arm.stop_for_program_exit = mock.Mock()
        slipped = np.deg2rad([0., 9.503, 0., 0., 0., 0., 18.774])
        arm.arm.set_speed_percent.side_effect = lambda _: setattr(
            arm.arm.get_joint_angles, "return_value", slipped,
        )

        with mock.patch("real_nero_grasp.arm.time.sleep", return_value=None), self.assertRaisesRegex(
            RuntimeError, r"after restoring run speed: startup hold drift J7=\+18.77deg",
        ):
            arm.__enter__()

        arm.arm.enable.assert_not_called()
        arm.arm.move_j.assert_not_called()
        arm.stop_for_program_exit.assert_called_once()
        arm.arm.disconnect.assert_called_once()

    def test_reconnect_in_a_live_trajectory_refuses_to_touch_controller(self):
        arm = self._bare_arm()
        arm.arm.get_driver_states.side_effect = lambda _: self._driver_status(enabled=True)
        original_status = arm.arm.get_arm_status.side_effect

        def moving():
            state = original_status()
            state.msg.motion_status = 1
            return state

        arm.arm.get_arm_status.side_effect = moving
        with self.assertRaisesRegex(RuntimeError, "Nero startup could not verify.*moving"):
            arm.__enter__()

        arm.arm.enable.assert_not_called()
        arm.arm._send_msg.assert_not_called()
        arm.arm.move_j.assert_not_called()
        arm.arm.set_speed_percent.assert_not_called()
        arm.arm.disconnect.assert_called_once()

    def test_move_initial_checks_for_drift_during_the_confirmation_prompt(self):
        arm = self._bare_arm()
        arm.arm.get_driver_states.side_effect = lambda _: self._driver_status(enabled=True)
        arm._startup_hold_joints = np.zeros(7)

        def confirm(_):
            arm.arm.get_joint_angles.return_value = np.deg2rad([0., 9.503, 0., 0., 0., 0., 18.774])
            return True

        hooks = SessionControlHooks(
            print_status=mock.Mock(),
            preflight_initial_table_path=mock.Mock(),
            wait_until_joints_reached=mock.Mock(),
            wrap_angle_error=mock.Mock(),
            safe_stop=mock.Mock(),
            confirm_motion=confirm,
        )
        args = SimpleNamespace(initial_joints_deg=np.zeros(7), yes_initial=False)
        with mock.patch("real_nero_grasp.arm.time.sleep", return_value=None), self.assertRaisesRegex(
            UnsafeMotionTarget, "before initial action: startup hold drift J7",
        ):
            move_initial(arm, args, hooks=hooks)
        hooks.preflight_initial_table_path.assert_called_once()
        arm.arm.move_j.assert_not_called()

    def test_startup_clears_stale_target_before_enable_and_holds_feedback(self):
        arm = self._bare_arm(speed_percent=5)
        measured = np.deg2rad(np.asarray([11, -7, 3, 80, 9, -12, 61], dtype=float))
        events = []

        arm.arm.connect.side_effect = lambda: events.append("connect")
        arm.arm.get_firmware.side_effect = (
            lambda **kwargs: events.append("firmware") or {'software_version': '1.11'}
        )
        arm.arm.enable.side_effect = lambda: events.append("enable") or True
        arm.arm.set_speed_percent.side_effect = (
            lambda value: events.append(f"speed:{value}")
        )
        arm.arm.get_joint_angles.side_effect = (
            lambda: events.append("feedback") or measured.copy()
        )
        arm.arm.move_j.side_effect = lambda joints: events.append(
            ("hold", np.asarray(joints, dtype=float))
        )

        def terminate(frames=3):
            events.append(f"terminate:{frames}")
            return frames

        def clear_all(frames=3):
            events.append(f"clear_all:{frames}")
            return frames

        with mock.patch.object(
            arm, "_send_ordinary_trajectory_terminate", side_effect=terminate
        ), mock.patch.object(
            arm, "_clear_all_ordinary_trajectories", side_effect=clear_all
        ), mock.patch("real_nero_grasp.arm.time.sleep", return_value=None):
            entered = arm.__enter__()

        self.assertIs(entered, arm)
        self.assertLess(events.index("firmware"), events.index("speed:0"))
        self.assertLess(events.index("speed:0"), events.index("terminate:3"))
        self.assertLess(events.index("terminate:3"), events.index("clear_all:3"))
        arm.arm.get_firmware.assert_called_once_with(timeout=1.0, min_interval=0.0)
        self.assertLess(events.index("clear_all:3"), events.index("enable"))
        self.assertEqual(events.count("terminate:3"), 2)
        self.assertEqual(events.count("clear_all:3"), 2)
        self.assertEqual(events.count("speed:0"), 2)
        self.assertLess(events.index("speed:0"), events.index("speed:5"))
        hold_events = [event for event in events if isinstance(event, tuple)]
        self.assertEqual(len(hold_events), 1)
        enable_index = events.index("enable")
        post_enable_terminate = events.index("terminate:3", enable_index)
        post_enable_clear = events.index("clear_all:3", post_enable_terminate)
        post_enable_speed_zero = events.index("speed:0", post_enable_clear)
        first_feedback = events.index("feedback", post_enable_speed_zero)
        hold_index = next(
            index for index, event in enumerate(events) if isinstance(event, tuple)
        )
        second_feedback = events.index("feedback", first_feedback + 1)
        self.assertLess(enable_index, post_enable_terminate)
        self.assertLess(post_enable_terminate, post_enable_clear)
        self.assertLess(post_enable_clear, post_enable_speed_zero)
        self.assertLess(post_enable_speed_zero, first_feedback)
        self.assertLess(first_feedback, hold_index)
        self.assertLess(hold_index, second_feedback)
        np.testing.assert_allclose(hold_events[0][1], measured)
        np.testing.assert_allclose(arm._startup_hold_joints, measured)

    def test_startup_refuses_enable_if_pre_enable_stop_fails(self):
        arm = self._bare_arm()
        with mock.patch.object(
            arm,
            "_send_ordinary_trajectory_terminate",
            side_effect=RuntimeError("CAN terminate unavailable"),
        ):
            with self.assertRaisesRegex(RuntimeError, "CAN terminate unavailable"):
                arm.__enter__()

        arm.arm.enable.assert_not_called()
        arm.arm.set_speed_percent.assert_called_once_with(0)
        arm.arm.disconnect.assert_called_once()

    def test_firmware_mismatch_refuses_all_control_before_enable(self):
        arm = self._bare_arm()
        arm.firmware = 'V112'
        with self.assertRaisesRegex(RuntimeError, 'device=1.11 requires V111, configured=V112'):
            arm.__enter__()
        arm.arm._send_msg.assert_not_called()
        arm.arm.enable.assert_not_called()
        arm.arm.set_speed_percent.assert_not_called()
        arm.arm.move_j.assert_not_called()
        arm.arm.electronic_emergency_stop.assert_not_called()
        arm.arm.disconnect.assert_called_once()

    def test_interrupt_during_firmware_query_only_disconnects(self):
        arm = self._bare_arm()
        arm.arm.get_firmware.side_effect = KeyboardInterrupt()
        arm.stop_for_program_exit = mock.Mock()
        with self.assertRaises(KeyboardInterrupt):
            arm.__enter__()
        arm.stop_for_program_exit.assert_not_called()
        arm.arm._send_msg.assert_not_called()
        arm.arm.enable.assert_not_called()
        arm.arm.disconnect.assert_called_once()

    def test_startup_interrupt_checks_hold_before_disconnect(self):
        arm = self._bare_arm()
        events = []
        arm.arm.enable.side_effect = KeyboardInterrupt()
        arm.stop_for_program_exit = mock.Mock(side_effect=lambda reason: events.append('stop') or True)
        arm.arm.disconnect.side_effect = lambda: events.append('disconnect')
        with mock.patch.object(arm, '_send_ordinary_trajectory_terminate'), \
             mock.patch.object(arm, '_clear_all_ordinary_trajectories'):
            with self.assertRaises(KeyboardInterrupt):
                arm.__enter__()
        self.assertEqual(events, ['stop', 'disconnect'])
        arm.arm.disable.assert_not_called()

    def test_normal_context_exit_terminates_before_disconnect(self):
        arm = self._bare_arm()
        events = []
        arm.stop_for_program_exit = mock.Mock(
            side_effect=lambda reason: events.append(("stop", reason)) or True
        )
        arm.arm.disconnect.side_effect = lambda: events.append(("disconnect", None))

        arm.__exit__(None, None, None)

        self.assertEqual(events[0][0], "stop")
        self.assertEqual(events[1][0], "disconnect")
        arm.stop_for_program_exit.assert_called_once_with("program workflow finished")

    def test_exit_does_not_overwrite_confirmed_emergency_stop(self):
        arm = self._bare_arm()
        arm._safety_stop_request_confirmed = True
        arm.stop_for_program_exit = mock.Mock()

        arm.__exit__(None, None, None)

        arm.stop_for_program_exit.assert_not_called()
        arm.arm.disconnect.assert_called_once()

    def test_ctrl_c_during_idle_planning_sends_no_controller_command(self):
        arm = self._bare_arm()
        arm.arm.get_joint_angles.return_value = np.zeros(7)
        arm.arm.get_arm_status.side_effect = None
        arm.arm.get_arm_status.return_value = SimpleNamespace(
            msg=SimpleNamespace(motion_status=0), timestamp=time.time(),
        )
        arm.terminate_motion = mock.Mock()

        with mock.patch("real_nero_grasp.arm.time.sleep", return_value=None):
            stopped = arm.stop_for_keyboard_interrupt()

        self.assertTrue(stopped)
        self.assertTrue(arm._controlled_stop_request_confirmed)
        arm.terminate_motion.assert_not_called()
        arm.arm._send_msg.assert_not_called()
        arm.arm.set_speed_percent.assert_not_called()
        arm.arm.move_j.assert_not_called()

    def test_ctrl_c_while_controller_is_moving_uses_trajectory_stop(self):
        arm = self._bare_arm()
        arm.arm.get_joint_angles.return_value = np.zeros(7)
        arm.arm.get_arm_status.side_effect = None
        arm.arm.get_arm_status.return_value = SimpleNamespace(
            msg=SimpleNamespace(motion_status=1), timestamp=time.time(),
        )
        arm.terminate_motion = mock.Mock(return_value={"confirmed": True})

        stopped = arm.stop_for_keyboard_interrupt()

        self.assertTrue(stopped)
        arm.terminate_motion.assert_called_once()

    def test_initial_timeout_exit_suppresses_estop_escalation(self):
        arm = self._bare_arm()
        arm._suppress_program_exit_estop = True
        arm.arm.get_joint_angles.return_value = np.zeros(7)
        arm._confirm_idle_for_program_exit = mock.Mock(return_value=None)
        arm.terminate_motion = mock.Mock(
            side_effect=RuntimeError("settling not confirmed")
        )
        arm.stop = mock.Mock()

        stopped = arm.stop_for_program_exit("initial timeout")

        self.assertFalse(stopped)
        arm.stop.assert_not_called()


if __name__ == "__main__":
    unittest.main()
