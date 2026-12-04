"""抓取 → 伺服 控制权交接层。

move_j 抓取后接管时只保留原来的机械臂驱动：终止位置轨迹、在该驱动上
启动 MIT 位置保持、用新鲜七轴反馈确认静止，再进入视觉伺服。
"""
from __future__ import annotations

import copy
import logging
import time

import numpy as np

from models.nero_model import NeroPinocchioModel
from control_backends.sdk_force_ctrl_backend import SdkForceCtrlBackend
from control_backends.force_ctrl.impedance_profile import (
    VALIDATED_GRAVITY_FACTORS,
    VALIDATED_TOTAL_TORQUE_LIMIT,
)
from control_backends.force_ctrl.feedback_health import FeedbackHealthMonitor
from control_backends.force_ctrl.normal_shutdown import MITSettlingCheck

logger = logging.getLogger(__name__)

GRIPPER_MAX_WIDTH = 0.085   # 与抓取阶段一致的硬件钳位
GRIPPER_MAX_FORCE = 0.50


# def _ramp_gravity_factors(backend, target_factors, duration_s=1.0, steps=20):
#     """Avoid the first MIT frame applying 1.25x gravity and jerking the TCP up."""
#     start = np.ones(7, dtype=float)
#     target = np.asarray(target_factors, dtype=float).ravel()
#     steps = max(int(steps), 1)
#     dt = max(float(duration_s), 0.0) / steps
#     logger.info("[handoff] ramping gravity factors from 1.0 to validated profile")
#     for i in range(1, steps + 1):
#         alpha = i / steps
#         backend.set_gravity_factors(start + alpha * (target - start))
#         if dt > 0.0:
#             time.sleep(dt)
def _wait_position_hold(backend, q_hold, confirm_samples=3, settle_delta_deg=0.5, timeout_s=1.5):
    """MIT 关节保持稳定后再把控制权交给笛卡尔阻抗。"""
    q_hold = np.asarray(q_hold, dtype=float).reshape(7)
    confirmed = 0
    deadline = time.time() + timeout_s
    last_delta = float("nan")
    while time.time() < deadline:
        q = backend.get_joint_angles()
        if q is None or len(q) != 7 or not np.all(np.isfinite(q)):
            time.sleep(0.02)
            continue
        last_delta = float(np.max(np.abs(np.rad2deg(np.asarray(q, dtype=float).reshape(7) - q_hold))))
        if last_delta <= settle_delta_deg:
            confirmed += 1
            if confirmed >= confirm_samples:
                logger.info(
                    "[handoff] MIT position hold settled delta=%.3fdeg", last_delta
                )
                return True
        else:
            confirmed = 0
        time.sleep(0.05)
    logger.warning(
        "[handoff] MIT position hold did not settle in %.1fs last_delta=%.3fdeg",
        timeout_s, last_delta,
    )
    return False


def stop_grasp_control(arm, confirm_samples=2, settle_delta_deg=0.5, timeout_s=3.0):
    """停止 move_j 轨迹（普通终止）并轮询确认关节不再运动。"""
    fallback = np.asarray(arm.get_joint_angles(), dtype=float).reshape(7)
    arm.terminate_motion(fallback_joints=fallback)
    # 阻止稍后的 __exit__ 再次触发程序退出急停（工程内 session_control 同款用法）

    confirmed, last, last_stamp = 0, None, None
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        feedback = arm.arm.get_joint_angles()
        stamp = float(getattr(feedback, 'timestamp', 0.0))
        if not np.isfinite(stamp) or not 0 <= time.time() - stamp <= .5:
            return False
        if stamp == last_stamp:
            time.sleep(.02)
            continue
        last_stamp = stamp
        q = np.asarray(feedback.msg, dtype=float).reshape(7)
        if not np.isfinite(q).all():
            return False
        if last is not None:
            delta = float(np.max(np.abs(np.rad2deg(q - last))))
            if delta <= settle_delta_deg:
                confirmed += 1
                if confirmed >= confirm_samples:
                    arm._suppress_program_exit_estop = True
                    arm._controlled_stop_request_confirmed = True
                    logger.info("[handoff] move_j trajectory confirmed stopped")
                    return True
            else:
                confirmed = 0
        last = q
        time.sleep(0.15)
    logger.warning("[handoff] trajectory stop NOT confirmed in %.1fs", timeout_s)
    return False


class BackendGripper:
    """MIT 后端上的 AGX 夹爪。抓取阶段已经 init 过，不能对第二套 robot 再 init。"""

    def __init__(self, robot, gripper=None, *, v111_mit_width_feedback=False):
        self._robot = robot
        self._v111_mit_width_feedback = bool(v111_mit_width_feedback)
        self.last_command = {}
        self.last_command_at = None
        if gripper is not None:
            self._gripper = gripper
            return
        try:
            self._gripper = robot.init_effector(robot.OPTIONS.EFFECTOR.AGX_GRIPPER)
        except Exception as exc:
            if "already initialized" not in str(exc).lower():
                raise
            for name in ("gripper", "end_effector", "effector"):
                got = getattr(robot, name, None)
                if got is not None:
                    self._gripper = got
                    logger.info("[handoff] reuse already-initialized AGX gripper")
                    return
            raise RuntimeError(
                "AGX gripper already initialized and could not be reused"
            ) from exc

    def open(self, width=GRIPPER_MAX_WIDTH, force=GRIPPER_MAX_FORCE):
        if not np.isfinite(width) or width < 0. or not np.isfinite(force) or force <= 0.:
            raise ValueError('invalid gripper width/force command')
        width = min(float(width), GRIPPER_MAX_WIDTH)
        force = min(float(force), GRIPPER_MAX_FORCE)
        result = self._gripper.move_gripper_m(value=width, force=force)
        self.last_command = dict(width=width, force=force)
        self.last_command_at = time.time()
        return result

    def status(self):
        return self._normalize_status(self._gripper.get_gripper_status())

    def _normalize_status(self, status):
        msg = None if status is None else getattr(status, "msg", None)
        if (self._v111_mit_width_feedback and msg is not None
                and getattr(msg, "mode", None) == "angle"
                and int(getattr(msg, "status_code", 0)) & 0x7F == 0x40
                and self.last_command):
            # V111 reports the 0x2A8 width word as millimetres while labeling
            # the mode byte "angle" after MIT takes over. Width commands remain
            # the only commands this workflow sends to the gripper.
            value_mm = float(msg.value)
            if np.isfinite(value_mm) and 0.0 <= value_mm <= 100.0:
                status = copy.deepcopy(status)
                status.msg.value = value_mm * 1e-3
                status.msg.mode = "width"
        return status

    def diagnostic_feedback(self):
        """Read the SDK cache once and keep both raw and interpreted feedback."""
        raw = copy.deepcopy(self._gripper.get_gripper_status())
        now = time.time()
        result = dict(sampled_wall_time=now,
                      last_command=self.last_command.copy() if self.last_command_at is not None else None,
                      last_command_at=self.last_command_at, fresh=False)
        if raw is None:
            return result
        status = self._normalize_status(raw)
        stamp = float(raw.timestamp)
        age = now - stamp
        foc = raw.msg.foc_status
        result.update(timestamp=stamp, age_ms=age * 1000, fresh=0 <= age <= .5,
                      raw_mode=raw.msg.mode, raw_value=float(raw.msg.value),
                      status_code=int(raw.msg.status_code),
                      width_m=float(status.msg.value) if status.msg.mode == "width" else None,
                      force_n=float(raw.msg.force),
                      driver_enabled=bool(foc.driver_enable_status),
                      driver_error=bool(foc.driver_error_status))
        return result


def build_servo_backend(channel="can0", firmware="v111", dry_run=False, *, pin_model=None):
    """创建并连接 MIT 后端。zero_gravity=False：接管瞬间是位置保持，物体不掉。"""
    model = NeroPinocchioModel() if pin_model is None else pin_model
    backend = SdkForceCtrlBackend(
        dry_run=dry_run,
        channel=channel,
        control_hz=200.0,
        firmware=firmware,
        interface="socketcan",
        torque_limit=VALIDATED_TOTAL_TORQUE_LIMIT,  # 14 N·m
        impedance_torque_limit=4.0,
        # gravity_factors=np.ones(7, dtype=float),
        gravity_factors=VALIDATED_GRAVITY_FACTORS.copy(),
        zero_gravity=False,
        gravity_compensation=True,
        pin_model=model.clone(),  # 200 Hz 内环线程用独立 clone（Pinocchio Data 非线程安全）
        startup_joint_margin=0.08,
        skip_reset=True,
        keep_enabled_on_disconnect=True,
    )
    try:
        backend.connect()
        q = backend.get_joint_angles()
        feedback = backend.get_robot().get_joint_angles()
        stamp = float(getattr(feedback, 'timestamp', 0.0))
        if q is None or len(q) != 7 or not np.all(np.isfinite(q)) or not 0 <= time.time() - stamp <= .5:
            raise RuntimeError("[handoff] MIT joint feedback unavailable or stale")
        return backend
    except BaseException:
        backend.disconnect()
        raise


def handoff(arm, args=None):
    """在抓取 arm 对象仍连接时完成控制权交接，返回可用的伺服后端。"""
    logger.info("[handoff] 1/3 stopping move_j control ...")
    if not stop_grasp_control(arm):
        raise RuntimeError("[handoff] aborted: move_j trajectory did not stop")
    logger.info("[handoff] 2/3 taking over with MIT backend (position hold) ...")
    backend = build_servo_backend(channel=getattr(args, "nero_channel", "can0"),
                                  firmware=getattr(args, "nero_firmware", "V111").lower())
    # _ramp_gravity_factors(backend, VALIDATED_GRAVITY_FACTORS, duration_s=1.0)
    q_hold = backend.get_joint_angles()
    if q_hold is None or len(q_hold) != 7 or not np.all(np.isfinite(q_hold)):
        raise RuntimeError("[handoff] MIT hold pose unavailable after connect")
    _wait_position_hold(backend, q_hold)
    logger.info("[handoff] 3/3 releasing grasp-arm SDK driver ...")
    try:
        arm.arm.disconnect()  # 抓取驱动下线；MIT 已接管
    except Exception as exc:  # 非致命：驱动已无轨迹
        # backend.emergency_stop()
        # backend.disconnect()
        raise RuntimeError("Grasp driver disconnect failed during handoff") from exc
    return backend

def handoff_after_lift(arm, args, close_status=None, *, start=True):
    """Prepare the post-lift servo backend; optionally start its MIT sender.

    Reuse the grasp driver's persistent session. The delivery path prepares its
    camera, detector, and servo node first, then starts MIT on the same driver.
    """
    if close_status is None:
        close_status = getattr(args, "_closed_gripper_status", None)
    width = float(getattr(close_status, "contact_width", None) or 0.0)
    if not np.isfinite(width) or width <= 0.0:
        width = 0.069
    max_width = max(GRIPPER_MAX_WIDTH, float(getattr(args, "gripper_hardware_max_width", GRIPPER_MAX_WIDTH)))
    max_force = max(GRIPPER_MAX_FORCE, float(getattr(args, "gripper_hardware_max_force", GRIPPER_MAX_FORCE)))
    force = min(float(getattr(args, "gripper_force", max_force)), max_force)
    strict_loaded = bool(getattr(args, 'gesture_handover', False) or getattr(args, 'fusion_handover', None))
    existing_gripper = getattr(arm, "gripper", None)
    if strict_loaded:
        command = getattr(arm, "_last_gripper_command", None)
        if not isinstance(command, dict):
            raise RuntimeError("loaded gripper command unavailable; refusing gesture handoff")
        width, force = float(command["width"]), float(command["force"])
        if (not np.isfinite([width, force]).all()
                or not 0.0 <= width <= max_width
                or not 0.0 < force <= max_force):
            raise RuntimeError(
                f"invalid loaded gripper command width={width:.4f} force={force:.3f} "
                f"(limits width<={max_width:.3f}, force<={max_force:.2f}); refusing gesture handoff"
            )

    from real_nero_grasp.mit_trajectory_executor import get_mit_session

    session = get_mit_session(arm, args)
    # Register ownership before starting the sender so all startup failures
    # take the same controlled cleanup path as servo failures.
    args._servo_backend = session

    firmware = str(getattr(args, "nero_firmware", "V111")).upper()
    held = BackendGripper(
        session.get_robot(), gripper=existing_gripper,
        v111_mit_width_feedback=firmware in ("V111", "1.11"),
    )
    held.last_command = dict(width=width, force=force)
    if strict_loaded:
        held.last_command_at = getattr(arm, "_last_gripper_command_at", None)
    args._servo_gripper = held
    if start:
        session.ensure_started()
        _confirm_mit_position_hold(session, arm.get_joint_angles())
        logger.info(
            "[handoff] lift complete; same-driver MIT position hold confirmed; "
            "gripper command retained at %.4fm",
            width,
        )
    return session


def _confirm_mit_position_hold(session, target_q, timeout_s=2.0):
    target_q = np.asarray(target_q, dtype=float).reshape(7)
    if not np.isfinite(target_q).all():
        raise RuntimeError("MIT takeover target is not a finite seven-joint pose")
    robot = session.get_robot()
    loop = session.loop
    health = getattr(loop, "_feedback_health", None)
    monitor = FeedbackHealthMonitor(
        max_age_s=float(getattr(health, "max_age_s", 0.1)),
        max_skew_s=float(getattr(health, "max_skew_s", 0.05)),
        max_control_gap_s=float(getattr(health, "max_control_gap_s", 0.1)),
    )
    settling = MITSettlingCheck(target_q, required_samples=3)
    deadline = time.monotonic() + timeout_s
    last_status = "no arm-status sample"
    waiting_for_mit_mode = False
    while time.monotonic() < deadline:
        sample = monitor.read(robot, time.time(), time.monotonic())
        status = robot.get_arm_status()
        msg = getattr(status, "msg", None)
        if msg is None:
            last_status = "missing"
            waiting_for_mit_mode = True
            time.sleep(0.02)
            continue

        stamp = float(getattr(status, "timestamp", 0.0))
        age_s = time.time() - stamp
        ctrl_mode = int(msg.ctrl_mode)
        arm_status = int(msg.arm_status)
        mode_feedback = int(msg.mode_feedback)
        err_code = int(msg.err_code)
        last_status = (
            f"age={age_s * 1000.0:.1f}ms ctrl_mode={ctrl_mode} "
            f"arm_status={arm_status} mode_feedback={mode_feedback} "
            f"err_code={err_code}"
        )
        if ctrl_mode != 1 or arm_status != 0 or err_code != 0:
            raise RuntimeError(f"MIT takeover reported unhealthy arm status: {last_status}")
        if not 0.0 <= age_s <= 0.5 or mode_feedback not in (4, 6):
            if not waiting_for_mit_mode:
                logger.info(
                    "[handoff] waiting for fresh MIT mode feedback after controller takeover: %s",
                    last_status,
                )
                waiting_for_mit_mode = True
            time.sleep(0.02)
            continue
        if settling.update(sample):
            logger.info(
                "[handoff] same-driver MIT hold confirmed from fresh per-joint "
                "position and motor feedback"
            )
            return
        time.sleep(0.02)
    raise RuntimeError(
        "MIT takeover did not confirm three fresh stationary feedback samples "
        f"within {timeout_s:.1f}s; last_arm_status=({last_status}); "
        f"last_delta={settling.last_delta_deg:.3f}deg "
        f"speed={settling.last_speed_deg_s:.3f}deg/s"
    )


handoff_after_close = handoff_after_lift


def delivery_after_grasp(arm, args):
    """runtime hook 入口：抬升 SUCCESS 后交接 → 伺服递送。"""
    if not getattr(args, 'execute', False):
        raise RuntimeError('Hardware handoff requires --execute')
    from servo_delivery import validate_servo_args
    validate_servo_args(args)
    backend = getattr(args, "_servo_backend", None)
    try:
        from servo_delivery import run_servo_delivery
        args._servo_args_validated = True
        try:
            try:
                if backend is None:
                    # Prepare perception, camera, preview, and the servo node
                    # before starting MIT; only then transfer control.
                    def start_handoff(session):
                        session.ensure_started()
                        _confirm_mit_position_hold(session, arm.get_joint_angles())
                        logger.info(
                            "[handoff] lift complete; same-driver MIT position hold confirmed"
                        )

                    code = run_servo_delivery(
                        args,
                        backend_factory=lambda: handoff_after_lift(
                            arm, args, getattr(args, "_closed_gripper_status", None),
                            start=False,
                        ),
                        backend_start=start_handoff,
                    )
                else:
                    code = run_servo_delivery(args, backend=backend)
            except SystemExit as exc:
                if exc.code in (None, 0):
                    return 0
                raise RuntimeError(f"visual servo exited with status {exc.code}") from exc
        finally:
            del args._servo_args_validated
        if code == 130:
            raise KeyboardInterrupt()  # Propagate interruption to the whole workflow.
        return code
    except Exception as exc:
        logger.warning("[handoff] servo after lift failed; checking controlled cleanup: %s", exc)
        backend = getattr(args, "_servo_backend", None)
        if backend is not None:
            from control_backends.force_ctrl.normal_shutdown import close_backend_normally
            close_backend_normally(backend)
            args._servo_backend = None
        raise
