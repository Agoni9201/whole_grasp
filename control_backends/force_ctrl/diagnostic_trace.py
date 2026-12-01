"""Optional SDK observations. Never send, poll hardware, or alter frame contents.

The send hook observes the existing python-can bus, below SDK error handling.
RX callbacks run in the existing SDK parser dispatcher. An independent passive
receiver is still required to distinguish SDK scheduling from bus arrival.
"""

import importlib.metadata
import math
import os
import platform
import time
from pathlib import Path


def _number(obj, field):
    try:
        value = float(getattr(obj, field))
        return value if math.isfinite(value) else None
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None


def snapshot_motor_cache(robot):
    """Separate, asynchronous cache observations; no mutating SDK getters."""
    parser = getattr(robot, "_parser", None)
    joints = []
    for index in range(1, 8):
        wrapped = getattr(parser, f"motor_state_{index}", None)
        before = _number(wrapped, "timestamp")
        msg = getattr(wrapped, "msg", None)
        item = {name: _number(msg, name) for name in
                ("current", "velocity", "position", "torque")}
        after = _number(wrapped, "timestamp")
        joints.append({"joint": index, "timestamp_before": before,
                       "timestamp_after": after,
                       "timestamp_unchanged_during_read": before is not None and before == after,
                       **item})
    return {"sampled_wall_time": time.time(),
            "sampled_monotonic_time": time.monotonic(), "joints": joints}


def snapshot_driver_cache(robot):
    from .device_feedback import describe_device_feedback

    parser = getattr(robot, "_parser", None)
    drivers = [getattr(parser, f"driver_state_{i}", None) for i in range(1, 8)]
    result = describe_device_feedback(getattr(parser, "arm_status", None), drivers, time.time())
    for item, wrapped in zip(result["drivers"], drivers):
        msg = getattr(wrapped, "msg", None)
        for field in ("vol", "foc_temp", "motor_temp", "bus_current", "foc_status_code"):
            item[field] = _number(msg, field)
    return result


class SDKFrameTrace:
    """Observe exact encoded sends and SDK-dispatched RX using a bounded queue.

    Install after connect, before motor enable; close only after sender shutdown
    and driver disconnect. Original calls, return values and exceptions pass
    through unchanged. No JSON or file writes run in send/parser callbacks.
    """

    def __init__(self, robot, path, capacity=8192):
        from .mit_loop import _MITDiagnosticWriter

        ctx = getattr(robot, "_ctx", None)
        comm = ctx.get_comm() if ctx is not None else None
        bus = getattr(comm, "send_bus", None)
        if bus is None or not callable(getattr(bus, "send", None)):
            raise RuntimeError("SDK frame tracing requires the connected python-can send_bus")
        if not callable(getattr(ctx, "register_parser_packet_fun", None)):
            raise RuntimeError("SDK frame tracing requires the parser dispatcher callback")
        self.robot, self.ctx, self.bus = robot, ctx, bus
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.capture_errors = 0
        self.closed = False
        self.original_send = bus.send
        self._had_send_attribute = "send" in vars(bus)
        self._old_send_attribute = vars(bus).get("send")
        config = getattr(robot, "_config", {})
        try:
            sdk_version = importlib.metadata.version("pyAgxArm")
        except importlib.metadata.PackageNotFoundError:
            sdk_version = None
        self.writer = _MITDiagnosticWriter(path, capacity, metadata={
            "type": "metadata", "schema_version": 1, "stream": "sdk_can_trace",
            "wall_time": time.time(), "monotonic_time": time.monotonic(),
            "driver": f"{type(robot).__module__}.{type(robot).__name__}",
            "pid": os.getpid(),
            "sdk_version": sdk_version, "python": platform.python_version(),
            "kernel": platform.release(),
            "torque_coefficients": {key: config.get(key) for key in
                                    ("joint_torque_k", "joint_torque_b", "joint_torque_c")},
            "comm_config": config.get("comm"),
            "semantics": [
                "sdk_tx observes exact bytes passed to the original bus.send, including errors swallowed by SDK comm.send.",
                "Successful bus.send is host enqueue success, not device receipt, execution or acknowledgement.",
                "sdk_rx_dispatch runs after previously registered SDK parser callbacks, not at kernel arrival.",
                "Frame timestamps and cache values are asynchronous; independent CAN capture is required.",
                "No new bus, mode changes, enable calls or device queries are made by this trace.",
            ],
        })

        def traced_send(frame, *args, **kwargs):
            started = time.monotonic()
            error = None
            try:
                return self.original_send(frame, *args, **kwargs)
            except BaseException as exc:
                error = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                ended = time.monotonic()
                self._record_frame("sdk_tx", frame, started_monotonic_time=started,
                                   ended_monotonic_time=ended, error=error)

        self.send_hook = traced_send
        self.receive_hook = self._receive_frame
        try:
            bus.send = self.send_hook
            ctx.register_parser_packet_fun(self.receive_hook)
        except BaseException:
            self._detach()
            self.writer.close(5.0)
            raise

    def _record_frame(self, kind, frame, **extra):
        # Even malformed diagnostic data must not change control flow or mask a
        # send exception. submit() is bounded and never waits for disk writes.
        try:
            if not self.writer.accepting:
                return
            self.writer.submit({
                "type": kind, "wall_time": time.time(), "monotonic_time": time.monotonic(),
                "id": int(frame.arbitration_id), "data_hex": bytes(frame.data).hex(),
                "dlc": int(frame.dlc), "can_timestamp_s": float(frame.timestamp),
                "is_extended_id": bool(frame.is_extended_id),
                "is_error_frame": bool(frame.is_error_frame),
                "is_remote_frame": bool(frame.is_remote_frame),
                **extra,
            })
        except Exception:
            self.capture_errors += 1

    def _receive_frame(self, frame):
        # Store every SDK-delivered frame, including all seven axes and status.
        self._record_frame("sdk_rx_dispatch", frame)

    def _detach(self):
        if getattr(self.bus, "send", None) is self.send_hook:
            if self._had_send_attribute:
                self.bus.send = self._old_send_attribute
            else:
                del self.bus.send
        callbacks = getattr(self.ctx, "_parser_packet_fun_list", ())
        if self.receive_hook in callbacks:
            callbacks.remove(self.receive_hook)

    def close(self):
        if not self.closed:
            self._detach()
            self.closed = True
        status = self.writer.close(5.0)
        return {**status, "capture_errors": self.capture_errors}
