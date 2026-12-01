"""Hardware-free checks at the real send boundary: bytes/errors are preserved."""

import errno
import json
from types import SimpleNamespace

import pytest

from control_backends.force_ctrl.diagnostic_trace import (
    SDKFrameTrace, snapshot_driver_cache, snapshot_motor_cache,
)


class Bus:
    def __init__(self):
        self.calls = []
        self.failure = None
        self.result = object()

    def send(self, frame, *args, **kwargs):
        self.calls.append((frame, args, kwargs))
        if self.failure is not None:
            raise self.failure
        return self.result


class Context:
    def __init__(self, bus):
        self.comm = SimpleNamespace(send_bus=bus)
        self._parser_packet_fun_list = []

    def get_comm(self):
        return self.comm

    def register_parser_packet_fun(self, callback):
        self._parser_packet_fun_list.append(callback)


def robot():
    bus = Bus()
    return SimpleNamespace(_ctx=Context(bus), _config={}, _parser=SimpleNamespace()), bus


def frame():
    return SimpleNamespace(arbitration_id=0x15A, data=bytearray.fromhex("123456789abcdef0"),
                           dlc=8, timestamp=123.5, is_extended_id=False,
                           is_error_frame=False, is_remote_frame=False)


def test_exact_frame_arguments_return_errors_and_dispatch_are_unchanged(tmp_path):
    driver, bus = robot()
    seen = []
    driver._ctx.register_parser_packet_fun(lambda msg: seen.append(msg))
    original_send = bus.send
    trace = SDKFrameTrace(driver, tmp_path / "trace.jsonl")
    packet = frame()
    try:
        assert bus.send(packet, 0.123, marker="unchanged") is bus.result
        assert bus.calls == [(packet, (0.123,), {"marker": "unchanged"})]
        for callback in driver._ctx._parser_packet_fun_list:
            callback(packet)
        assert seen == [packet]
        bus.failure = OSError(errno.ENOBUFS, "no buffer space available")
        with pytest.raises(OSError) as exc:
            bus.send(packet)
        assert exc.value is bus.failure
    finally:
        status = trace.close()
    assert bus.send == original_send
    assert "send" not in vars(bus)
    assert len(driver._ctx._parser_packet_fun_list) == 1
    assert status["capture_errors"] == 0
    rows = [json.loads(row) for row in trace.path.read_text().splitlines()]
    sends = [row for row in rows if row["type"] == "sdk_tx"]
    assert len(sends) == 2
    assert sends[0]["data_hex"] == "123456789abcdef0"
    assert sends[0]["error"] is None
    assert "no buffer space available" in sends[1]["error"]
    assert sends[1]["ended_monotonic_time"] >= sends[1]["started_monotonic_time"]
    assert len([row for row in rows if row["type"] == "sdk_rx_dispatch"]) == 1


def test_trace_catches_send_errors_even_when_sdk_style_comm_swallows_them(tmp_path):
    driver, bus = robot()
    trace = SDKFrameTrace(driver, tmp_path / "trace.jsonl")
    bus.failure = OSError(errno.ENOBUFS, "tx full")
    try:
        try:
            bus.send(frame())
        except OSError as exc:
            assert exc.errno == errno.ENOBUFS  # SDK comm returns normally here
    finally:
        trace.close()
    sends = [json.loads(row) for row in trace.path.read_text().splitlines()
             if json.loads(row)["type"] == "sdk_tx"]
    assert "tx full" in sends[0]["error"]


def test_diagnostic_capture_failure_cannot_mask_original_send_result_or_error(tmp_path):
    driver, bus = robot()
    trace = SDKFrameTrace(driver, tmp_path / "trace.jsonl")
    try:
        assert bus.send(object()) is bus.result  # malformed diagnostic frame only
        bus.failure = ValueError("original send failure")
        with pytest.raises(ValueError, match="original send failure"):
            bus.send(object())
        assert trace.capture_errors == 2
    finally:
        trace.close()


def test_exclusive_log_creation_failure_does_not_install_hooks(tmp_path):
    driver, bus = robot()
    path = tmp_path / "existing.jsonl"
    path.write_text("preserve")
    original_send = bus.send
    with pytest.raises(RuntimeError, match="Cannot start MIT diagnostics"):
        SDKFrameTrace(driver, path)
    assert bus.send == original_send
    assert driver._ctx._parser_packet_fun_list == []
    assert path.read_text() == "preserve"


def test_cache_read_is_read_only_and_missing_current_is_not_zero():
    driver, _ = robot()
    first = SimpleNamespace(timestamp=120.0,
                            msg=SimpleNamespace(velocity=-0.2, current=1.5, torque=7.1, position=0.3))
    driver._parser.motor_state_1 = first
    sample = snapshot_motor_cache(driver)
    assert sample["joints"][0]["current"] == 1.5
    assert sample["joints"][0]["velocity"] == -0.2
    assert sample["joints"][0]["timestamp_unchanged_during_read"] is True
    assert sample["joints"][1]["current"] is None
    assert sample["joints"][1]["timestamp_unchanged_during_read"] is False
    assert first.msg.velocity == -0.2
    assert snapshot_driver_cache(driver)["drivers"][0]["vol"] is None


def test_partial_hook_install_failure_restores_bus_and_callbacks(tmp_path):
    driver, bus = robot()
    original_send = bus.send

    def fail_registration(callback):
        driver._ctx._parser_packet_fun_list.append(callback)
        raise RuntimeError("registration failed")

    driver._ctx.register_parser_packet_fun = fail_registration
    with pytest.raises(RuntimeError, match="registration failed"):
        SDKFrameTrace(driver, tmp_path / "trace.jsonl")
    assert bus.send == original_send
    assert driver._ctx._parser_packet_fun_list == []
