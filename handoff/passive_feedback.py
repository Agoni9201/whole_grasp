"""Receive Nero feedback without connecting an SDK control driver or sending CAN.

The SDK is used only as a decoder, including its configured current-to-torque
scales. The existing controller remains responsible for holding the object.
"""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

from control_backends.force_ctrl.feedback_health import FeedbackHealthMonitor


class PassiveFeedback:
    def __init__(self, channel='can0', firmware='V111', *, bus_factory=None):
        from pyAgxArm import AgxArmFactory, ArmModel, NeroFW, create_agx_arm_config
        config = create_agx_arm_config(robot=ArmModel.NERO,
            firmeware_version=getattr(NeroFW, firmware), interface='socketcan',
            channel=channel, bitrate=1000000)
        # Construction creates a parser, but connect/enable/getters are never used.
        self._decoder_owner = AgxArmFactory.create_arm(config)
        self._parser = self._decoder_owner._parser
        self.torque_scales = {k: self._decoder_owner._config.get(k) for k in
                              ('joint_torque_k', 'joint_torque_b', 'joint_torque_c')}
        self.channel, self.bus_factory = channel, bus_factory
        self._bus = self._thread = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.health = FeedbackHealthMonitor(max_age_s=.05)
        self.error = None
        self.received = self.invalid_frames = 0
        self.gripper_feedback_raw = None

    def start(self):
        import can
        factory = self.bus_factory or can.Bus
        # A separate receive socket sees the same broadcast frames, not a share
        # of the controller's receive queue. No SDK CAN/monitor threads start.
        self._bus = factory(interface='socketcan', channel=self.channel,
                            receive_own_messages=False)
        self._thread = threading.Thread(target=self._receive, name='handover-rx', daemon=True)
        self._thread.start()
        return self

    def _receive(self):
        try:
            while not self._stop.is_set():
                msg = self._bus.recv(timeout=.05)
                if msg is None:
                    continue
                if msg.is_error_frame or msg.is_remote_frame or msg.is_extended_id or len(msg.data) != 8:
                    self.invalid_frames += 1
                    continue
                # Feedback only. In particular, do not decode outbound MIT
                # commands as evidence that a device actually applied them.
                if not (0x2A1 <= msg.arbitration_id <= 0x2A9
                        or 0x251 <= msg.arbitration_id <= 0x257
                        or 0x261 <= msg.arbitration_id <= 0x267):
                    continue
                with self._lock:
                    if msg.arbitration_id == 0x2A8:
                        self.gripper_feedback_raw = dict(can_id='0x2A8',
                            data_hex=bytes(msg.data).hex(), wall_timestamp=float(msg.timestamp))
                    self._parser.parse_packet(msg)
                    self.received += 1
        except Exception as exc:
            self.error = f'{type(exc).__name__}: {exc}'

    def read(self):
        """Return raw attempted feedback even when it fails freshness checks."""
        with self._lock:
            wall, mono = time.time(), time.monotonic()
            error = self.error
            sample = None
            if error is None:
                try:
                    sample = self.health.read(SimpleNamespace(_parser=self._parser), wall, mono)
                except (ValueError, RuntimeError) as exc:
                    error = str(exc)
                    sample = self.health.last_read_sample
            if sample is not None:
                currents, stamps = [], []
                for i in range(1, 8):
                    motor = getattr(self._parser, f'motor_state_{i}', None)
                    value = getattr(getattr(motor, 'msg', None), 'current', None)
                    currents.append(None if value is None else float(value))
                    stamps.append(None if value is None else float(motor.timestamp))
                sample.update(motor_current=currents, current_timestamps=stamps)
            state = getattr(self._parser, 'arm_status', None)
            status = None if state is None else {k: int(getattr(state.msg, k)) for k in
                ('ctrl_mode', 'mode_feedback', 'arm_status', 'err_code')}
            status_stamp = None if state is None else float(state.timestamp)
            return dict(sample=sample, feedback_error=error, status=status,
                        status_wall_timestamp=status_stamp,
                        gripper_feedback_raw=self.gripper_feedback_raw,
                        read_wall_time=wall, read_monotonic=mono)

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.)
        if self._bus is not None:
            self._bus.shutdown()
        self._bus = None


def observed_mode(status):
    if not status:
        return 'unknown'
    if status['mode_feedback'] in (4, 6):
        return 'mit_external_owner'
    if status['mode_feedback'] == 1:
        return 'device_joint_position'
    return 'other'


def status_error(snapshot):
    s, stamp = snapshot['status'], snapshot['status_wall_timestamp']
    if not s or stamp is None or not 0 <= snapshot['read_wall_time']-stamp <= .5:
        return 'missing/stale device status'
    if s['arm_status'] != 0 or s['err_code'] != 0 or s['ctrl_mode'] != 1:
        return f'not healthy CAN control: {s}'
    if observed_mode(s) == 'other':
        return f'not joint-position or MIT hold: {s}'
    return None
