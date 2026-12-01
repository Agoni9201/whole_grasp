"""Bounded observations of initial move_j; no CAN queries or file I/O.

The normal experiment finalizer persists this after arm shutdown. SDK caches
are asynchronous observations, never proof of command receipt or execution.
"""

import time

import numpy as np

from control_backends.force_ctrl.diagnostic_trace import (
    snapshot_driver_cache,
    snapshot_motor_cache,
)


def _number(obj, name):
    try:
        value = float(getattr(obj, name))
        return value if np.isfinite(value) else None
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None


def begin_initial_motion(arm, args, target):
    state = getattr(args, "_experiment_log_state", None)
    if not isinstance(state, dict):
        return None
    record = {
        "target_joints_rad": np.asarray(target, dtype=float).tolist(),
        "configured_speed_percent": getattr(args, "nero_speed_percent", None),
        "wait_policy": {
            name: getattr(args, name, None)
            for name in ("move_wait_timeout", "move_poll_interval", "move_joint_tol",
                         "move_stall_grace", "move_stall_confirm_samples",
                         "move_stall_delta_deg", "move_stall_far_error_deg")
        },
        "started_monotonic": time.monotonic(),
        "sdk_call_completed": False,
        "semantics": "SDK return is not a device acknowledgement; caches are asynchronous",
        "sample_interval_s": 0.25,
        "sample_limit": 64,
        "samples_dropped": 0,
        "samples": [],
    }
    attempts = state.setdefault("initial_motion_attempts", [])
    attempts.append(record)
    if len(attempts) > 8:
        del attempts[1]  # Preserve the first attempt and the latest seven.
    args._initial_motion_diagnostic = record
    sample_initial_motion(arm, args, event="before_command")
    return record


def sample_initial_motion(arm, args, *, joints=None, event="poll"):
    record = getattr(args, "_initial_motion_diagnostic", None)
    if not isinstance(record, dict):
        return
    now = time.monotonic()
    samples = record["samples"]
    if event == "poll" and samples and now - samples[-1]["monotonic_time"] < 0.25:
        return
    sample = {"event": event, "wall_time": time.time(), "monotonic_time": now}
    try:
        q = np.asarray(arm.get_joint_angles() if joints is None else joints,
                       dtype=float).reshape(7)
        sample["joints_rad"] = q.tolist()
        driver = getattr(arm, "arm", None)
        parser = getattr(driver, "_parser", None)
        sample["joint_frame_timestamps"] = {
            name: _number(getattr(parser, name, None), "timestamp")
            for name in ("joint_12", "joint_34", "joint_56", "joint_7")
        }
        mode = getattr(driver, "_msg_mode", None)
        sample["host_mode_request"] = {
            name: _number(mode, name)
            for name in ("ctrl_mode", "move_mode", "mit_mode", "move_spd_rate_ctrl")
        }
        sample["device"] = snapshot_driver_cache(driver)
        sample["motors_sdk_cache"] = snapshot_motor_cache(driver)
    except Exception as exc:
        # Observations may fail, but must never suppress a motion guard/stop.
        sample["read_error"] = f"{type(exc).__name__}: {exc}"
    samples.append(sample)
    if len(samples) > record["sample_limit"]:
        del samples[1]  # Retain the pre-command sample and the latest window.
        record["samples_dropped"] += 1


def finish_initial_motion(arm, args, *, reached=None, joints=None, error=None):
    record = getattr(args, "_initial_motion_diagnostic", None)
    if not isinstance(record, dict):
        return
    sample_initial_motion(arm, args, joints=joints, event="wait_finished")
    record["elapsed_s"] = time.monotonic() - record["started_monotonic"]
    record["reached"] = reached
    record["wait_failure_reason"] = getattr(arm, "_last_wait_failure_reason", None)
    if error is not None:
        record["exception"] = f"{type(error).__name__}: {error}"
    args._initial_motion_diagnostic = None
