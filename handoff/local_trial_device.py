"""Existing-position hold plus a single gripper-only command owner for trials."""
import copy
import time

from control_backends.force_ctrl.device_feedback import verify_nero_firmware
from control_backends.force_ctrl.feedback_health import FeedbackHealthMonitor
from .pinch_gripper import GripperOnlyLink


class TrialDevice:
    def __init__(self, link, firmware_info, *, execute=False):
        self.link,self.execute=link,execute
        self.firmware_info=firmware_info
        self.health=FeedbackHealthMonitor(max_age_s=.05)
        self.commands=0

    @classmethod
    def connect(cls,channel='can0',firmware='V111',*,execute=False):
        link=GripperOnlyLink.connect(channel=channel,firmware=firmware.lower(),timeout=.2,
                                     force=.5,max_lead=.005)
        try:
            info=verify_nero_firmware(link.robot,firmware)
            return cls(link,info,execute=execute)
        except BaseException:
            link.close();raise

    def read(self):
        measured=self.link.read()  # Already-enabled, healthy gripper/arm; no enable or mode command.
        robot=self.link.robot
        wall,mono=time.time(),time.monotonic()
        sample=self.health.read(robot,wall,mono)
        currents=[];current_stamps=[]
        for i in range(1,8):
            item=copy.deepcopy(getattr(robot._parser,f'motor_state_{i}'))
            value=getattr(item.msg,'current',None)
            currents.append(None if value is None else float(value))
            current_stamps.append(None if value is None else float(item.timestamp))
        sample.update(motor_current=currents,current_timestamps=current_stamps)
        # Keep values and timestamps from the SAME validated packets. Reading
        # the live cache again could mix a new packet with an older validation.
        read_wall,read_mono=time.time(),time.monotonic()
        self.health.validate_age(sample,read_wall,read_mono)
        snapshot=dict(sample=sample,feedback_error=None,
            status={k:self.link.device_status[k] for k in ('ctrl_mode','mode_feedback','arm_status','err_code')},
            status_wall_timestamp=self.link.last_status_timestamp,read_wall_time=read_wall,read_monotonic=mono)
        # Use the exact original gripper packet stamp, not a computed age proxy.
        feedback=dict(width=measured.width,force=measured.force,
                      wall_timestamp=self.link.last_gripper_timestamp)
        return snapshot,feedback

    def send_opening(self,width,policy,visual):
        if not self.execute:raise ValueError('read-only trial cannot send gripper commands')
        if policy.phase!='LOCAL_OPENING':raise ValueError('no active opening decision')
        snapshot,grip=self.read()
        now=time.monotonic()
        policy.guard(snapshot,grip,visual,now,opening=True)
        if not policy.held_width<=width<=.085 or width<grip['width']-1e-6:
            raise ValueError('trial commands may only open within the held-to-maximum range')
        self.link.require_can_control()
        if abs(width-grip['width'])>self.link.max_lead+1e-9:
            raise ValueError('target leads measured gripper opening too far')
        # read() above reused every GripperOnlyLink feedback/driver/enable
        # check. Repeat the policy at the actual write boundary; no slow
        # inference or additional device reads may sit between this and send.
        policy.guard(snapshot,grip,visual,time.monotonic(),opening=True)
        self.link.gripper.move_gripper_m(value=float(width),force=self.link.force)
        self.commands+=1
        return snapshot,grip

    def close(self):
        self.link.close()  # Disconnect only; no opening, disable or e-stop on exit.
