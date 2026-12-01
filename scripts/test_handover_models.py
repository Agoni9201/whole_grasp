#!/usr/bin/env python3
"""Supervised, stationary experimental trials of the two saved local candidates.

Default records scores only. --execute permits the selected model's bounded
gripper opening after ROI/operator arming and current visual/new-pull checks.
Never enables or moves the arm, never changes its ordinary position mode.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from handoff.fusion_observer import FusionObserver
from handoff.auto_handover_roi import add_roi_arguments, roi_settings
from handoff.fusion_recording import json_value
from handoff.local_model_trial import LocalModelPair,LocalTrialPolicy
from handoff.local_trial_device import TrialDevice
from handoff.pinch_gripper import WidthRamp,GripperResponseWatch
from targets.mediapipe_hand_landmarker import DEFAULT_MODEL_PATH


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=('lr','rf'),required=True)
    p.add_argument('--grasp-group',required=True,help='One actual grasp, including restarts')
    p.add_argument('--condition',choices=('pull','no_contact','hold_no_pull','bump_push','withdraw'),required=True,
                   help='Planned action, not an automatically verified outcome')
    p.add_argument('--execute',action='store_true',help='Selected candidate may actually open gripper in this experimental trial')
    p.add_argument('--receiver-side',choices=('Any','Left','Right'),default='Any',
                   help='Legacy option accepted; trials select a hand by receiving ROI and ignore left/right')
    p.add_argument('--duration',type=float,default=120.)
    p.add_argument('--channel',default='can0')
    p.add_argument('--firmware',choices=('V111','V112'),default='V111')
    p.add_argument('--model-dir',type=Path,default=ROOT/'artifacts/handover_local_models_20261112')
    p.add_argument('--save-dir',type=Path,default=ROOT/'logs/handover_model_trials_20261112')
    add_roi_arguments(p)
    args=p.parse_args(argv)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}',args.grasp_group):p.error('invalid physical grasp group')
    if not 5<args.duration<=600:p.error('duration must be finite and in (5,600]')
    if not DEFAULT_MODEL_PATH.is_file():p.error('local hand detector model is missing')
    try:roi_settings(args)
    except ValueError as exc:p.error(str(exc))
    return args


def run(args,*,pair_factory=LocalModelPair,device_factory=TrialDevice.connect,observer_factory=FusionObserver):
    pair=pair_factory(args.model_dir)  # Validate model files before connecting any device.
    selected={'lr':'logistic_regression','rf':'random_forest'}[args.model]
    policy=LocalTrialPolicy(selected,execute=args.execute)
    name=datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f')+f'_{args.model}_p{os.getpid()}'
    directory=args.save_dir/args.grasp_group/name
    directory.mkdir(parents=True,exist_ok=False)
    settings=dict(backend='orbbec',serial='CL87B530020',width=1280,height=720,fps=30,
        receiver_side='Any',receiver_selection='roi',hand_model=str(DEFAULT_MODEL_PATH),roi=None,
        allow_manual_stop=False,local_model_trial=True,save_dir=str(directory/'global'))
    settings.update(roi_settings(args))
    meta=dict(version=1,mode='experimental_local_model_trial',execute=args.execute,
        trial_protocol_version='stationary_local_candidate_v3_auto_object_roi',
        receiver_selection='roi_ignore_handedness',legacy_receiver_side_argument=args.receiver_side,
        selected_model=selected,model_dir=str(args.model_dir.resolve()),model_sha256=pair.hashes,
        physical_grasp_group=args.grasp_group,planned_condition=args.condition,
        condition_verified=False,physical_handover_success=None,weak_label_model=True,
        thresholds=dict(on=.8,off=.3,new_high_seconds=.3,quiet_seconds=.2),
        feature_window_seconds=2.,required_mode='device_joint_position',
        arm_motion_commands=False,firmware_profile=args.firmware,
        firmware_query=True,global_settings=settings,
        comparison_scope='Both score the same stream before opening; only selected model actuates. Inactive counterfactual outcome unverified.')
    if settings['roi_mode']=='auto':
        meta['roi_weights_sha256']=hashlib.sha256(Path(settings['roi_yolo_weights']).read_bytes()).hexdigest()
    (directory/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
    snapshot_dir=directory/'source_snapshot';snapshot_dir.mkdir()
    manifest=[]
    for relative in ('scripts/test_handover_models.py','handoff/local_model_trial.py',
        'handoff/local_trial_device.py','handoff/local_pull_features.py','handoff/fusion_observer.py',
        'handoff/auto_handover_roi.py',
        'targets/hand_selection.py','handoff/pinch_gripper.py','control_backends/force_ctrl/feedback_health.py'):
        content=(ROOT/relative).read_bytes();target=snapshot_dir/relative
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(content)
        manifest.append(dict(source=relative,sha256=hashlib.sha256(content).hexdigest()))
    (snapshot_dir/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    device=observer=None;process=None;error=None;ramp=None
    watch=GripperResponseWatch();last_command=None;last_send=None;last_grip_stamp=None
    full_open_count=0;sample_count=0;last_ui=last_print=0.;last_phase=None
    interrupted=[False]
    previous_signal=signal.signal(signal.SIGINT,lambda *_:interrupted.__setitem__(0,True))
    start=time.monotonic();last_healthy=None;sent_before_exit=0;stop_reason='duration_limit'
    print(f'[trial] selected={selected} execute={args.execute}; existing ordinary hold stays in control',flush=True)
    print('[trial] receiver=ROI: Left/Right labels and their classification scores do not gate this trial',flush=True)
    print(f"相机窗口：等LOCAL_WAIT_ARM，{'自动定位 '+settings['roi_target_class'] if settings['roi_mode']=='auto' else 'R框选'}；核对绿框确实覆盖所持物体，手完全离开后B；再握住轻拉。R手动备用，C取消/重新定位，Q退出。",flush=True)
    print('保存：',directory,flush=True)
    try:
        device=device_factory(args.channel,args.firmware,execute=args.execute)
        meta['firmware_info']=device.firmware_info
        (directory/'metadata.json').write_text(json.dumps(json_value(meta),ensure_ascii=False,indent=2)+'\n')
        observer=observer_factory(settings);observer.start();process=getattr(observer,'_process',None)
        observer.control('hold')
        with (directory/'samples.jsonl').open('x',buffering=1) as stream:
            while time.monotonic()-start<args.duration and not interrupted[0]:
                tick=time.monotonic();visual,events=observer.poll()
                try:
                    snapshot,grip=device.read()
                    last_healthy=time.monotonic()
                except (ValueError,RuntimeError,TypeError,AttributeError) as exc:
                    if last_healthy is None and time.monotonic()-start<5.:
                        time.sleep(.02);continue
                    raise RuntimeError(f'fresh device/gripper feedback failed: {exc}') from exc
                if policy.phase!='LOCAL_OPENING':
                    scores=pair.observe(snapshot['sample'],snapshot['read_monotonic'])
                else:scores=None
                now=time.monotonic()
                if visual is None and now-start>30.:raise TimeoutError('no global RGB observer frame')
                if visual and now-visual['received_monotonic']>3.:raise TimeoutError('global RGB stopped updating')
                if any(e['action']=='quit' for e in events):
                    stop_reason='operator_quit'
                    if policy.phase=='LOCAL_OPENING':policy.fault('operator quit during opening')
                    break
                policy.tick(snapshot,grip,visual,scores,pair.scored_at,events,now)
                # A one-shot opening changes load; subsequent scores cannot be
                # used as a fair counterfactual for the other model.
                decision_scores_valid=policy.phase not in ('LOCAL_OPENING','LOCAL_DONE')
                if policy.phase=='LOCAL_OPENING':
                    if ramp is None:
                        # Width feedback can jitter slightly below its value
                        # at B. Start the ramp from the current measurement;
                        # the device still refuses any closing command.
                        ramp=WidthRamp(min(policy.held_width,grip['width']),.085,open_seconds=5.)
                        ramp.reset(grip['width'],now)
                    if now-policy.opening_at>10.:raise TimeoutError('gripper opening did not finish within 10 seconds')
                    if last_command is not None:watch.observe(last_command,grip['width'],now)
                    if last_grip_stamp is None or grip['wall_timestamp']>last_grip_stamp:
                        full_open_count=full_open_count+1 if grip['width']>=.084 else 0
                        last_grip_stamp=grip['wall_timestamp']
                        if full_open_count>=3:
                            policy.phase,policy.reason='LOCAL_DONE','opening feedback complete; physical receiving outcome requires review'
                        elif last_send is None or now-last_send>=.05:
                            command=ramp.advance(1.,now,measured_width=grip['width'])
                            if command>policy.held_width+1e-8 and (last_command is None or command>last_command+1e-8):
                                device.send_opening(command,policy,visual)
                                last_command,last_send=command,time.monotonic()
                state=policy.snapshot()
                stream.write(json.dumps(json_value(dict(monotonic=now,wall_time=time.time(),
                    feedback=snapshot['sample'],device_status=snapshot['status'],gripper_feedback=grip,
                    visual=visual,events=events,scores=scores,scored_at=pair.scored_at,
                    features=pair.features,decision_scores_valid=decision_scores_valid,
                    policy=state,gripper_command=last_command,gripper_command_monotonic=last_send)),allow_nan=False)+'\n')
                sample_count+=1
                if now-last_ui>=.2 or policy.phase!=last_phase:
                    score_text=' / '.join(f'{k[:2]}={v:.2f}' for k,v in (scores or {}).items())
                    observer.control('status',phase=policy.phase,reason=policy.reason+' '+score_text,
                                     ready_to_pull=state['ready_to_pull'])
                    last_ui=now
                if now-last_print>=1. or policy.phase!=last_phase:
                    print(f"[trial] {now-start:.1f}s {policy.phase} {policy.reason} scores={scores}",flush=True)
                    last_print=now
                last_phase=policy.phase
                if policy.terminal:
                    stop_reason='terminal_policy';break
                time.sleep(max(0.,.02-(time.monotonic()-tick)))
        if interrupted[0]:
            stop_reason='operator_interrupt'
            if policy.phase=='LOCAL_OPENING':policy.fault('Ctrl+C during opening')
    except Exception as exc:
        error=f'{type(exc).__name__}: {exc}';policy.fault(error);stop_reason='exception'
        print('[trial][stop]',error,file=sys.stderr,flush=True)
    finally:
        signal.signal(signal.SIGINT,previous_signal)
        if device is not None:sent_before_exit=device.commands
        for resource in (observer,device):
            if resource is not None:
                try:resource.close()
                except Exception as exc:error=(error+'; ' if error else '')+f'close {exc}'
        summary=dict(samples=sample_count,selected_model=selected,execute=args.execute,
            policy=policy.snapshot(),error=error,gripper_commands=sent_before_exit,
            stop_reason=stop_reason,duration_seconds=time.monotonic()-start,
            last_attempted_feedback=getattr(getattr(device,'health',None),'last_read_sample',None),
            arm_motion_commands=False,physical_handover_success=None,condition_verified=False,
            camera_worker_returncode=None if process is None else process.returncode,
            outcome='opening_feedback_complete' if policy.phase=='LOCAL_DONE' else
                'shadow_candidate' if policy.phase=='LOCAL_WOULD_RELEASE' else
                'fault_or_partial_opening' if policy.phase=='LOCAL_FAULT' else 'no_completed_opening')
        (directory/'summary.json').write_text(json.dumps(json_value(summary),ensure_ascii=False,indent=2)+'\n')
    print('本轮结束，现有位置保持未改变。日志：',directory,flush=True)
    return (1 if error or policy.phase=='LOCAL_FAULT' else 0),directory


def main(argv=None):return run(parse_args(argv))[0]


if __name__=='__main__':raise SystemExit(main())
