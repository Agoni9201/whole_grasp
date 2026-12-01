#!/usr/bin/env python3
"""Preview/record the external handover RGB worker without robot or CAN access."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from handoff.fusion_observer import FusionObserver,validate_camera_settings
from handoff.auto_handover_roi import add_roi_arguments, roi_settings
from targets.mediapipe_hand_landmarker import DEFAULT_MODEL_PATH


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend',choices=('orbbec','realsense'),default='orbbec')
    parser.add_argument('--serial',required=True)
    parser.add_argument('--width',type=int,default=1280)
    parser.add_argument('--height',type=int,default=720)
    parser.add_argument('--fps',type=int,default=30)
    parser.add_argument('--receiver-side',choices=('Any','Left','Right'),default='Any',
                        help='Legacy argument; preview now accepts either hand inside the receiving region')
    parser.add_argument('--hand-model',default=str(DEFAULT_MODEL_PATH))
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--max-frames',type=int,default=0,help='0: preview until Q; headless requires a finite limit')
    parser.add_argument('--save-dir',type=Path,default=ROOT/'logs/handover_camera_preview')
    add_roi_arguments(parser)
    args=parser.parse_args(argv)
    if args.max_frames<0 or (args.headless and args.max_frames==0):
        parser.error('headless preview needs --max-frames > 0')
    settings=dict(backend=args.backend,serial=args.serial,width=args.width,height=args.height,fps=args.fps,
        receiver_side='Any',hand_model=args.hand_model,headless=args.headless,
        max_frames=args.max_frames,allow_manual_stop=False,roi=None,roi_preview=True)
    try:settings.update(roi_settings(args))
    except ValueError as exc:parser.error(str(exc))
    validate_camera_settings(settings)
    if not Path(args.hand_model).is_file():parser.error('hand model file is missing')
    directory=args.save_dir/datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f')
    settings['save_dir']=str(directory)
    print('Camera-only external RGB + MediaPipe + original-size recording. No CAN, arm, gripper or baseline.',flush=True)
    print('Preview only: automatic object ROI; either hand. R=manual ROI, C=reacquire. B/S cannot authorize robot actions.',flush=True)
    observer=FusionObserver(settings);last=None;first_at=None;frames_seen=0;process=None
    try:
        observer.start();process=observer._process;startup_deadline=time.monotonic()+30.
        while True:
            frame,events=observer.poll()
            if frame and frame['sequence']!=last:
                last=frame['sequence'];frames_seen+=1
                if first_at is None:first_at=time.monotonic()
                if frames_seen==1 or frames_seen%30==0:
                    print(f"[global] {frame['backend']} {frame['serial']} color={frame['color_profile']} "
                        f"depth={frame['depth_enabled']} frame_age_ms={(time.monotonic()-frame['received_monotonic'])*1000:.1f}",flush=True)
            if any(event['action']=='quit' for event in events):break
            if first_at is None and time.monotonic()>startup_deadline:
                raise TimeoutError('external RGB observer startup timeout')
            if first_at is not None and frame and time.monotonic()-frame['received_monotonic']>3.:
                raise TimeoutError('external RGB observer stopped producing frames')
            time.sleep(.01)
    except KeyboardInterrupt:
        pass
    finally:
        observer.close()
    observations=[json.loads(line) for line in (directory/'observations.jsonl').read_text().splitlines()]
    summary=dict(camera_only=True,settings=settings,frames_recorded=len(observations),depth_enabled=False,
        worker_returncode=None if process is None else process.returncode,
        can_opened=False,arm_or_gripper_commands=False,observations=str(directory/'observations.jsonl'),
        recording=str(directory/'global_rgb.avi'))
    (directory/'preview_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(f'Closed camera-only observer. {len(observations)} frames saved to {directory}',flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
