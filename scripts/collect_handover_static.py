#!/usr/bin/env python3
"""Record an already-held object: global RGB and passive seven-axis CAN feedback.

Does not enable, move, stop, change modes or command a gripper. An existing
controller must keep holding; MIT remains with its existing sender if active.
--feedback-only skips cameras, ROI, action keys and baseline state completely.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from handoff.fusion_handover import FusionConfig
from handoff.auto_handover_roi import add_roi_arguments, roi_settings
from handoff.fusion_observer import FusionObserver, validate_camera_settings, validate_roi
from handoff.fusion_recording import json_value
from handoff.passive_feedback import PassiveFeedback, observed_mode, status_error
from handoff.static_collection import StaticCollection, metadata
from targets.mediapipe_hand_landmarker import DEFAULT_MODEL_PATH


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--receiver-side', choices=('Any', 'Left', 'Right'), default='Any',
                   help='Legacy argument recorded only; receiving region accepts either hand')
    p.add_argument('--group', required=True, help='One physical grasp, including restarts')
    p.add_argument('--split', required=True, choices=('train', 'validation', 'test'))
    p.add_argument('--root', type=Path, default=ROOT/'logs/handover_dataset_20261112')
    p.add_argument('--channel', default='can0')
    p.add_argument('--firmware', choices=('V111', 'V112'), default='V111',
                   help='Decoder profile; passive collection does not query firmware')
    p.add_argument('--backend', choices=('orbbec', 'realsense'), default='orbbec')
    p.add_argument('--serial', default='CL87B530020')
    p.add_argument('--width', type=int, default=1280)
    p.add_argument('--height', type=int, default=720)
    p.add_argument('--fps', type=int, default=30)
    p.add_argument('--hand-model', default=str(DEFAULT_MODEL_PATH))
    p.add_argument('--roi', type=float, nargs=4, metavar=('X0', 'Y0', 'X1', 'Y1'))
    p.add_argument('--duration', type=float, default=300.)
    p.add_argument('--hz', type=float, default=50.)
    p.add_argument('--baseline-seconds', type=float, default=5.)
    p.add_argument('--feedback-only', action='store_true',
                   help='Seven-axis raw recording only: no camera, hand detector, ROI, keys or baseline')
    add_roi_arguments(p)
    args = p.parse_args(argv)
    try:
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}', args.group):
            raise ValueError('group uses letters, digits, _, . or -; max 64 characters')
        if not (0 < args.duration < 86400 and 0 < args.hz <= 100
                and 0 < args.baseline_seconds < float('inf')
                and (args.feedback_only or args.baseline_seconds < args.duration)):
            raise ValueError('require 0 < baseline-seconds < duration < 86400; 0 < hz <= 100')
        validate_camera_settings(vars(args))
        if args.roi is not None:
            args.roi = validate_roi(args.roi)
        if not args.feedback_only and not Path(args.hand_model).is_file():
            raise ValueError('hand model is missing')
        if not args.feedback_only:
            roi_settings(args)
        for other in ('train', 'validation', 'test'):
            if other != args.split and (args.root/other/args.group).exists():
                raise ValueError(f'physical grasp {args.group} already exists in {other}')
    except ValueError as exc:
        p.error(str(exc))
    return args


def save_sources(directory):
    paths = ('scripts/collect_handover_static.py', 'scripts/collect_handover_shadow.sh',
        'handoff/static_collection.py', 'handoff/passive_feedback.py',
        'handoff/fusion_handover.py', 'handoff/fusion_observer.py', 'handoff/auto_handover_roi.py',
        'handoff/fusion_recording.py', 'control_backends/force_ctrl/feedback_health.py',
        'targets/hand_selection.py', 'targets/mediapipe_hand_landmarker.py',
        'cameras/realsense.py', 'cameras/orbbec.py')
    manifest = []
    for name in paths:
        content = (ROOT/name).read_bytes()
        target = directory/'capture_snapshot'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        manifest.append(dict(source=str(ROOT/name), saved_as=name,
                             sha256=hashlib.sha256(content).hexdigest()))
    (directory/'capture_snapshot/manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')


def collect(args, *, observer_factory=FusionObserver, feedback_factory=PassiveFeedback):
    config = FusionConfig(baseline_seconds=args.baseline_seconds)
    session = datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f')+f'_p{os.getpid()}'
    directory = args.root/args.split/args.group/'handover_fusion'/session
    directory.mkdir(parents=True, exist_ok=False)
    settings = dict(backend=args.backend, serial=args.serial, width=args.width,
        height=args.height, fps=args.fps, receiver_side='Any',
        hand_model=args.hand_model, roi=args.roi, allow_manual_stop=False,
        collection_only=True, save_dir=str(directory/'global'))
    if not args.feedback_only:
        settings.update(roi_settings(args))
    meta = metadata(config, settings, args.group, args.split, args.firmware)
    meta.update(legacy_receiver_side_argument=args.receiver_side,
                receiver_selection='roi_ignore_handedness', global_settings=settings)
    if settings.get('roi_mode')=='auto':
        meta['roi_weights_sha256']=hashlib.sha256(Path(settings['roi_yolo_weights']).read_bytes()).hexdigest()
    meta['camera_started'] = not args.feedback_only
    if args.feedback_only:
        meta.update(control_mode='observed_raw_feedback', capture_kind='seven_axis_feedback_only',
            global_serial=None, global_backend=None, global_color_profile=None,
            receiver_side=None, camera_started=False,
            baseline_required=False,
            instructions='No keys required. Existing controller holds; leave object/arm untouched until automatic exit.',
            label_intent='No-contact diagnostic protocol; actual behavior must be confirmed by operator after recording')
    (directory/'metadata.json').write_text(json.dumps(meta, indent=2)+'\n')
    save_sources(directory)
    observer = None if args.feedback_only else observer_factory(settings)
    reader = None
    collector = None if args.feedback_only else StaticCollection(config)
    start = time.monotonic()
    deadline = start+args.duration
    stop = [False]
    previous_signal = signal.signal(signal.SIGINT, lambda *_: stop.__setitem__(0, True))
    rows, modes, phases = 0, Counter(), Counter()
    error = None
    process = None
    last_report = None
    last_ui = last_print = 0.
    last_sequence = None
    unique_frames = 0
    baseline_seen = False
    healthy_reads = 0
    last_healthy = None
    feedback_issues = Counter()
    last_feedback_issue = None
    reported_feedback_issue = None
    print('只读同步采集：保留已有控制器，不切换MIT/位置模式，不发送机械臂或夹爪指令。', flush=True)
    if args.feedback_only:
        print(f'纯反馈记录：不启动相机，无需R/B或动作按键。保持未接触，约{args.duration:g}秒自动结束，Ctrl+C可提前保存退出。', flush=True)
    else:
        print(f"窗口操作：停稳后{'自动定位物体（R可手动备用）' if settings['roi_mode']=='auto' else 'R确认/框选接取区'}；核对绿框、手完全离开后B；N/H/P/T/U标动作；C重建参照/重新定位；Q退出。", flush=True)
    print('保存目录：', directory, flush=True)
    try:
        if observer is not None:
            observer.start()
            process = getattr(observer, '_process', None)
        reader = feedback_factory(args.channel, args.firmware)
        reader.start()
        meta['torque_scales'] = reader.torque_scales
        (directory/'metadata.json').write_text(json.dumps(json_value(meta), indent=2)+'\n')
        with (directory/'samples.jsonl').open('x', buffering=1) as stream:
            while not stop[0] and time.monotonic() < deadline:
                tick = time.monotonic()
                visual, events = (None, []) if observer is None else observer.poll()
                for event in events:
                    action = event.get('action', '')
                    if action in ('roi_selection_started', 'roi_selection_empty', 'roi_drag_started', 'roi_drag_finished', 'roi'):
                        messages = dict(roi_selection_started='已进入框选：在原相机画面按住鼠标左键拖动，松开确认。',
                            roi_selection_empty='框的面积为零，请按住鼠标左键拖出矩形。',
                            roi_drag_started='已收到鼠标按下。', roi_drag_finished='已收到鼠标松开。',
                            roi='ROI已确认；手完全离开后按B。')
                        print('[global][roi]', messages[action], flush=True)
                snapshot = reader.read()
                now = snapshot['read_monotonic']
                feedback_issue = snapshot['feedback_error'] or status_error(snapshot)
                if feedback_issue:
                    feedback_issues[feedback_issue] += 1
                    last_feedback_issue = feedback_issue
                if feedback_issue != reported_feedback_issue:
                    if feedback_issue:
                        print('[collect][feedback]', feedback_issue, flush=True)
                    elif reported_feedback_issue:
                        print('[collect][feedback] fresh feedback checks recovered', flush=True)
                    reported_feedback_issue = feedback_issue
                if snapshot['sample'] is not None and not feedback_issue:
                    healthy_reads += 1
                    last_healthy = now
                if visual is not None and visual['sequence'] != last_sequence:
                    unique_frames += 1
                    last_sequence = visual['sequence']
                if observer is not None and visual is None and now-start > 30.:
                    raise TimeoutError('global camera startup timeout')
                if visual is not None and now-visual['received_monotonic'] > 3.:
                    raise TimeoutError('global camera has no new frames for 3 seconds')
                if last_healthy is None and now-start > 5.:
                    raise TimeoutError('no healthy seven-axis feedback; existing control was not changed; '
                                       f'last check failure: {last_feedback_issue or "no complete sample"}')
                if reader.error:
                    raise RuntimeError(reader.error)
                if args.feedback_only:
                    state = dict(phase='FEEDBACK_ONLY', reason=feedback_issue or 'recording raw seven-axis feedback; no baseline required',
                        collection_only=True, feedback_issue=feedback_issue, reference_id=None,
                        baseline_nm=None, hold_q_rad=None, features=None,
                        opening_enabled=False, model_configured=False)
                else:
                    old_reference = collector.reference_id
                    state = collector.update(snapshot, visual, events, now)
                    if collector.reference_id != old_reference:
                        observer.control('hold')  # UI reference only; camera process has no CAN.
                    if now-last_ui >= .2 or (state['phase'], state.get('reason')) != last_report:
                        observer.control('status', phase=state['phase'], reason=state.get('reason', ''))
                        last_ui = now
                mode = observed_mode(snapshot['status'])
                row = dict(monotonic=now, wall_time=snapshot['read_wall_time'],
                    feedback=snapshot['sample'], device_status=snapshot['status'],
                    device_status_wall_timestamp=snapshot['status_wall_timestamp'],
                    gripper_feedback_raw=snapshot.get('gripper_feedback_raw'),
                    observed_control_mode=mode, feedback_error=state.get('feedback_issue'),
                    policy=state, visual=visual, events=events)
                stream.write(json.dumps(json_value(row), allow_nan=False)+'\n')
                rows += 1
                modes[mode] += 1
                phases[state['phase']] += 1
                baseline_seen |= state.get('baseline_nm') is not None
                report = (state['phase'], state.get('reason'))
                if now-last_print >= 1. or report != last_report:
                    if args.feedback_only:
                        f = snapshot['sample'] or {}
                        values = f.get('tau')
                        torque = '--' if values is None else ', '.join(f'{v:.3f}' for v in values)
                        print(f'[read] {now-start:.1f}/{args.duration:g}s {mode} J1..J7 Nm=[{torque}]', flush=True)
                    else:
                        readiness = 'BASELINE READY' if state.get('baseline_nm') is not None else 'NO BASELINE'
                        print(f'[collect] {now-start:.1f}s {mode} {readiness} '
                              f"{state['phase']}: {state.get('reason')} | label={(visual or {}).get('label', 'UNKNOWN')}", flush=True)
                    last_print = now
                last_report = report
                if last_healthy is not None and now-last_healthy > 3.:
                    raise TimeoutError('no healthy fresh feedback for 3 seconds; raw diagnostics retained; '
                                       f'last check failure: {last_feedback_issue or "no complete sample"}')
                if any(e['action'] == 'quit' for e in events):
                    break
                time.sleep(max(0., 1./args.hz-(time.monotonic()-tick)))
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
        print('[collect] stopped:', error, file=sys.stderr, flush=True)
    finally:
        signal.signal(signal.SIGINT, previous_signal)
        for resource in (observer, reader):
            if resource is not None:
                try:
                    resource.close()
                except Exception as exc:
                    error = (error+'; ' if error else '')+f'close {type(exc).__name__}: {exc}'
        worker_code = None if process is None else process.returncode
        if worker_code not in (None,0):
            error = (error+'; ' if error else '')+f'camera worker exit {worker_code}'
        summary = dict(samples=rows, visual_frames_polled=unique_frames,
            capture_kind='seven_axis_feedback_only' if args.feedback_only else 'global_rgb_and_seven_axis',
            camera_started=observer is not None,
            healthy_feedback_reads=healthy_reads,
            feedback_issue_counts=dict(feedback_issues), last_feedback_issue=last_feedback_issue,
            baseline_completed=baseline_seen, observed_control_modes=dict(modes),
            phases=dict(phases), error=error, arm_or_gripper_commands=False,
            can_transmit=False, worker_returncode=worker_code,
            ready_for_training=False, labels_verified=False,
            instructions=('Raw-only diagnostic; confirm actual no-contact scope after recording; no video or accepted baseline'
                if args.feedback_only else 'Review actual action intervals; restarts remain in the same physical grasp group'))
        (directory/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print('采集结束；已有控制方式未改变。数据：', directory, flush=True)
    return (1 if error else 0), directory


def main(argv=None):
    return collect(parse_args(argv))[0]


if __name__ == '__main__':
    raise SystemExit(main())
