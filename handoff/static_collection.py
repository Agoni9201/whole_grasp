"""No-actuation adapter for the existing baseline/feature policy.

Uses actual observed control mode; never claims passive data was collected by
the Cartesian MIT controller. All raw samples remain available after a fault.
"""
from dataclasses import asdict

from .fusion_handover import FusionConfig, FusionHandover
from .passive_feedback import status_error


class StaticCollection:
    def __init__(self, config=None):
        self.config = config or FusionConfig(baseline_seconds=5.)
        self.policy = None
        self.mode_lock = None
        self.reference_id = 0
        self.reset_requested = False

    def update(self, feedback, visual, events, now):
        issue = feedback['feedback_error'] or status_error(feedback)
        sample = feedback['sample'] if issue is None else None
        # C explicitly establishes a NEW data reference, without moving the arm
        # or restoring any release permission. It requires a fresh healthy read.
        reset = any(e['action'] == 'cancel' for e in events)
        if reset:
            self.reset_requested = True
        if self.policy is None or self.reset_requested:
            if sample is None:
                return self.snapshot(issue or 'waiting for new reference feedback')
            self.policy = FusionHandover(self.config, mode='shadow', model=None)
            self.policy.begin_hold(sample['q'], source='manual_shadow')
            self.policy.parking_source = 'observed_existing_hold_no_command'
            self.mode_lock = None
            self.reference_id += 1
            self.reset_requested = False
        status = feedback['status']
        if self.mode_lock is not None and status is not None:
            if (status['ctrl_mode'], status['mode_feedback']) != self.mode_lock:
                self.policy.fault('observed control mode changed; C starts a new data reference')
        if issue is not None and self.policy.baseline is not None:
            self.policy.fault('feedback/status invalidated reference: '+issue)
        confirm = any(e['action'] == 'baseline' and 0 <= now-e['at'] <= self.config.visual_max_age
                      and e.get('roi_revision') == (visual or {}).get('roi_revision') for e in events)
        self.policy.tick(sample, visual, now, confirm_untouched=confirm)
        if self.policy.phase == 'FUSION_BASELINE' and self.mode_lock is None:
            self.mode_lock = (status['ctrl_mode'], status['mode_feedback'])
        return self.snapshot(issue)

    def snapshot(self, issue=None):
        state = (dict(phase='STATIC_WAIT_FEEDBACK', reason=issue or 'waiting for feedback',
                      baseline_nm=None, hold_q_rad=None, features=None)
                 if self.policy is None else self.policy.snapshot())
        return dict(state, collection_only=True, reference_id=self.reference_id,
                    feedback_issue=issue, opening_enabled=False, model_configured=False,
                    control_mode_lock=self.mode_lock)


def metadata(config, settings, group, split, firmware):
    return dict(version=2, mode='shadow', dry_run=False,
        control_mode='observed_static_hold', collection_only=True,
        config=asdict(config), firmware_profile=firmware, firmware_queried=False,
        global_serial=settings['serial'], global_backend=settings['backend'],
        global_color_profile=[settings[k] for k in ('width', 'height', 'fps')],
        global_depth_enabled=False, wrist_serial=None,
        receiver_side=settings['receiver_side'], support_verified=None, pull_model=None,
        arm_or_gripper_commands=False, can_transmit=False,
        feedback_kind='current_derived_joint_torque_not_external_force',
        clock='host monotonic seconds shared by parent and observer; raw CAN wall stamps retained',
        collection=dict(group=group, split=split, labels_verified=False,
                        label_semantics='keyboard hints; verify action intervals offline'),
        instructions=('Existing controller holds. Auto object ROI; check region; hands OFF then B baseline; R manual override; N/H/P/T/U labels; C reacquire/reference; Q quit'
            if settings.get('roi_mode')=='auto' else
            'Existing controller holds. R ROI; hands OFF then B baseline; N/H/P/T/U labels; C new reference; Q quit'))
