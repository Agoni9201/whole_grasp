"""Fixed RGB hand observer in a fresh camera-only interpreter (no CAN).

R confirms/selects the exposed-object ROI AFTER arm hold. B independently
declares no contact and requests baseline capture. Neither key opens a gripper.
"""
from __future__ import annotations

import json
import multiprocessing
import os
from pathlib import Path
import select
import subprocess
import sys
import time

import numpy as np


def global_camera_settings(args):
    settings=dict(backend=getattr(args,'fusion_global_backend','realsense'),
        serial=args.fusion_global_serial,
        width=getattr(args,'fusion_global_width',640),
        height=getattr(args,'fusion_global_height',480),
        fps=getattr(args,'fusion_global_fps',30))
    validate_camera_settings(settings)
    return settings


def validate_camera_settings(settings):
    if settings.get('backend','realsense') not in ('realsense','orbbec'):
        raise ValueError('unsupported fusion global backend')
    if not settings.get('serial'):
        raise ValueError('fusion global observer requires an explicit serial')
    if any(type(settings.get(key,default)) is not int or settings.get(key,default)<=0
           for key,default in (('width',640),('height',480),('fps',30))):
        raise ValueError('fusion global width/height/fps must be positive integers')


def create_global_camera(settings):
    """Camera-only factory; never share the wrist SDK session or enable depth."""
    from cameras.realsense import create_camera
    validate_camera_settings(settings)
    return create_camera(backend=settings.get('backend','realsense'),serial=settings['serial'],
        width=settings.get('width',640),height=settings.get('height',480),fps=settings.get('fps',30),
        enable_depth=False,depth_preset='unchanged',depth_filters='off',warmup=10,timeout=2.)


def roi_pixels(roi,image_shape):
    height,width=image_shape[:2]
    return np.rint(np.asarray(validate_roi(roi))*[width-1,height-1,width-1,height-1]).astype(int)


def selection_roi(rect,image_shape):
    x,y,w,h=rect
    if w<=0 or h<=0:return None
    height,width=image_shape[:2]
    return validate_roi([x/width,y/height,(x+w)/width,(y+h)/height])


def validate_global_frame(frame,settings):
    expected=(settings.get('height',480),settings.get('width',640),3)
    if (frame.bgr.shape!=expected or frame.bgr.dtype!=np.uint8
            or frame.serial!=settings['serial'] or frame.backend!=settings.get('backend','realsense')):
        raise ValueError('global frame identity/native shape does not match selected RGB profile')
    if frame.depth_m is not None:
        raise ValueError('global observer must remain RGB-only')


def validate_roi(roi):
    a = np.asarray(roi, float)
    if (a.shape != (4,) or not np.isfinite(a).all()
            or not 0 <= a[0] < a[2] <= 1 or not 0 <= a[1] < a[3] <= 1):
        raise ValueError('fusion ROI must be normalized XMIN YMIN XMAX YMAX in [0,1]')
    return a.tolist()


def record_hand_observations(observations):
    """Retain every detected hand, including rejected hands, for offline replay."""
    from .fusion_recording import json_value
    return [json_value(dict(index=i, handedness=o.handedness,
        handedness_score=float(o.handedness_score),
        landmarks_normalized=np.asarray(o.landmarks_normalized),
        landmarks_pixel=np.asarray(o.landmarks_pixel))) for i, o in enumerate(observations)]


def region_visual_evidence(observations,image_shape,roi):
    """Select one geometrically valid receiving hand by ROI, irrespective of side.

    Handedness scores describe left/right classification, not landmark quality.
    Outside hands do not compete with a sole hand in the receiving region.
    """
    from targets.hand_selection import filter_hand_observations
    accepted,rejected=filter_hand_observations(observations,image_shape,
        fingertips=True,require_handedness=False)
    result=dict(visible=False,in_roi=False,clear=False,receiver_side='Any',
        receiver_selection='roi',rejected=rejected,landmarks=None,
        region_candidate_count=0,region_ambiguous=False)
    if roi is None:return result
    box=np.asarray(validate_roi(roi))
    def hits(points):
        xy=np.asarray(points,float)[:,:2]
        return ((xy[:,0]>=box[0]) & (xy[:,0]<=box[2])
                & (xy[:,1]>=box[1]) & (xy[:,1]<=box[3]))
    candidates=[];occupied=False
    for observation in accepted:
        hit=hits(observation.landmarks_normalized)
        occupied=occupied or bool(np.any(hit))
        if np.count_nonzero(hit[1:])>=2 and np.any(hit[[4,8,12,16,20]]):
            candidates.append(observation)
    # Bad geometry inside/overlapping the ROI cannot prove an empty region or
    # uniquely identify its hand. A bad hand clearly outside does not compete.
    blocked=False
    for rejection in rejected:
        points=np.asarray(observations[rejection['index']].landmarks_normalized,float)
        if points.ndim!=2 or points.shape[1]<2 or not np.isfinite(points[:,:2]).all() or not len(points):
            blocked=True;continue
        xy=points[:,:2]
        overlaps = bool(np.max(xy[:,0])>=box[0] and np.min(xy[:,0])<=box[2]
            and np.max(xy[:,1])>=box[1] and np.min(xy[:,1])<=box[3])
        blocked = bool(blocked or overlaps)
    # A second visible hand touching the region is ambiguous even if only one
    # has enough fingertips inside to be a complete candidate.
    touching=sum(bool(np.any(hits(o.landmarks_normalized))) for o in accepted)
    ambiguous=bool(blocked or touching>1)
    result.update(clear=bool(not occupied and not blocked),region_candidate_count=len(candidates),
                  region_ambiguous=ambiguous)
    if len(candidates)==1 and not ambiguous:
        result.update(visible=True,in_roi=True,landmarks=np.asarray(candidates[0].landmarks_pixel).tolist())
    return result


def visual_evidence(observations, image_shape, roi, receiver_side='Any'):
    """Image proximity only, deliberately not a grip/contact classifier."""
    if receiver_side=='Any':return region_visual_evidence(observations,image_shape,roi)
    from targets.hand_selection import filter_hand_observations
    accepted, rejected = filter_hand_observations(observations, image_shape, fingertips=True)
    selected = [o for o in accepted if o.handedness == receiver_side]
    # A rejected unknown-side detection could be the receiver: do not override it.
    ambiguous = len(selected) != 1 or any(r['side'] == receiver_side
        or r['reason'] == 'hand side uncertain' for r in rejected)
    result = dict(visible=not ambiguous, in_roi=False, clear=False,
                  receiver_side=receiver_side, rejected=rejected, landmarks=None)
    if roi is None:
        return result
    box = np.asarray(validate_roi(roi))
    def hits(o):
        xy = np.asarray(o.landmarks_normalized)[:, :2]
        return (xy[:, 0] >= box[0]) & (xy[:, 0] <= box[2]) & (xy[:, 1] >= box[1]) & (xy[:, 1] <= box[3])
    result['clear'] = not rejected and not any(np.any(hits(o)) for o in accepted)
    if not ambiguous:
        # Two finger landmarks in the ROI, including a fingertip. This is still
        # only a candidate; a palm passing through the image cannot suffice.
        o = selected[0]
        hit = hits(o)
        result['in_roi'] = bool(np.count_nonzero(hit[1:]) >= 2 and np.any(hit[[4, 8, 12, 16, 20]]))
        result['landmarks'] = np.asarray(o.landmarks_pixel).tolist()
    return result


class FusionObserver:
    def __init__(self, settings):
        self.settings = settings
        self.latest = None
        self._process = self._connection = None

    def start(self):
        parent, child = multiprocessing.Pipe()
        self._connection = parent
        env = os.environ.copy()
        for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
            env[key] = '1'
        root = str(Path(__file__).resolve().parents[1])
        env['PYTHONPATH'] = os.pathsep.join(filter(None, (root, env.get('PYTHONPATH'))))
        try:
            self._process = subprocess.Popen(
                [sys.executable, '-m', 'handoff.fusion_observer', '--worker-fd', str(child.fileno()),
                 '--settings', json.dumps(self.settings)], pass_fds=(child.fileno(),),
                close_fds=True, start_new_session=True, stdin=subprocess.DEVNULL, env=env)
        except BaseException:
            parent.close()
            self._connection = None
            raise
        finally:
            child.close()
        return self

    def control(self, kind, **fields):
        # Never queue unbounded UI updates while selectROI is waiting for a user.
        if self._connection is not None and select.select([], [self._connection], [], 0)[1]:
            self._connection.send(dict(kind=kind, **fields))

    def poll(self):
        events = []
        try:
            for _ in range(64):
                if not self._connection.poll():
                    break
                packet = self._connection.recv()
                if packet.get('kind') == 'error':
                    raise RuntimeError(packet['error'])
                if packet.get('kind') == 'frame':
                    self.latest = packet
                    events.extend(packet.get('events', []))
        except (EOFError, OSError) as exc:
            if any(e['action'] == 'quit' for e in events):
                return self.latest, events
            raise RuntimeError('global hand observer disconnected') from exc
        if self._process is not None and self._process.poll() is not None and not events:
            raise RuntimeError('global hand observer exited')
        return self.latest, events

    def close(self):
        try:
            if self._process is not None:
                try:
                    self.control('close')
                except (OSError, EOFError):
                    pass
                try:
                    # Femto SDK teardown outlasts the old two-second grace.
                    # Recordings have already been flushed in the worker.
                    self._process.wait(timeout=5.)
                except subprocess.TimeoutExpired:
                    self._process.terminate()
                    try:
                        self._process.wait(timeout=2.)
                    except subprocess.TimeoutExpired:
                        self._process.kill()
                        self._process.wait(timeout=2.)
        finally:
            if self._connection is not None:
                self._connection.close()
            self._connection = self._process = None


def worker(connection, settings):
    import socket
    original_socket = socket.socket
    class CameraSocket(original_socket):
        def __init__(self, family=socket.AF_INET, *args, **kwargs):
            if family == getattr(socket, 'AF_CAN', None):
                raise RuntimeError('CAN is forbidden in the fusion visual observer')
            super().__init__(family, *args, **kwargs)
    socket.socket = CameraSocket
    import cv2
    from targets.mediapipe_hand_landmarker import MediaPipeHandLandmarker
    camera = detector = video = log = None
    headless=bool(settings.get('headless',False))
    max_frames=int(settings.get('max_frames',0))
    collection_only = bool(settings.get('collection_only', False))
    local_trial = bool(settings.get('local_model_trial', False))
    roi_preview = bool(settings.get('roi_preview', False))
    receiver_side='Any' if local_trial or roi_preview else settings.get('receiver_side','Any')
    inplace_roi = collection_only or local_trial or roi_preview
    auto_region = object_detector = None
    auto_error = None
    roi_mode = settings.get('roi_mode', 'manual')
    if roi_mode == 'auto':
        from .auto_handover_roi import AutoObjectRegion, ObjectRegionDetector
        auto_region = AutoObjectRegion()
    elif roi_mode == 'aruco':
        from .auto_handover_roi import ArucoRegionDetector, AutoArucoRegion
        auto_region = AutoArucoRegion(expand_scale=settings.get('aruco_expand', 3.0))
    title = ('Handover camera only | auto ROI, R=manual C=reacquire Q=exit' if roi_preview else
             'Local handover trial' if local_trial else 'Handover collection'
             if collection_only else 'Global handover | S=shadow park R=ROI B=baseline P=pull T=touch U=withdraw H=hold N=no-contact C=cancel Q=quit')
    try:
        directory = Path(settings['save_dir'])
        directory.mkdir(parents=True, exist_ok=True)
        log = (directory/'observations.jsonl').open('x', buffering=1)
        if auto_region is not None:
            try:
                if roi_mode == 'aruco':
                    object_detector = ArucoRegionDetector(
                        aruco_dict=settings.get('aruco_dict', 'DICT_4X4_50'),
                        marker_ids=settings.get('aruco_ids'))
                else:
                    object_detector = ObjectRegionDetector(settings['roi_yolo_weights'], settings['roi_target_class'])
            except Exception as exc:
                auto_error = f'{type(exc).__name__}: {exc}'
                auto_region.reason = 'AUTO ROI unavailable: R for manual ROI (see logged error)'
        camera = create_global_camera(settings)
        detector = MediaPipeHandLandmarker(model_path=settings['hand_model'], num_hands=2,
            min_detection_confidence=.35, min_presence_confidence=.35, min_tracking_confidence=.35)
        camera.start()
        if not headless:
            flags = cv2.WINDOW_NORMAL
            if inplace_roi:
                flags |= getattr(cv2, 'WINDOW_GUI_NORMAL', 0)
            cv2.namedWindow(title, flags)
        selection = dict(active=False, anchor=None, cursor=None, ready=None)
        mouse_events = []
        if inplace_roi and not headless:
            def on_mouse(event, x, y, flags, _):
                if not selection['active']:
                    return
                x = max(0, min(int(x), settings.get('width', 640)-1))
                y = max(0, min(int(y), settings.get('height', 480)-1))
                if event == cv2.EVENT_LBUTTONDOWN:
                    selection['anchor'] = (x, y)
                    mouse_events.append(dict(action='roi_drag_started', pixel=[x,y], at=time.monotonic()))
                selection['cursor'] = (x, y)
                if event == cv2.EVENT_LBUTTONUP and selection['anchor'] is not None:
                    ax, ay = selection['anchor']
                    selection['ready'] = (min(ax,x), min(ay,y), abs(x-ax), abs(y-ay))
                    selection['active'] = False
                    mouse_events.append(dict(action='roi_drag_finished', rect=list(selection['ready']), at=time.monotonic()))
            cv2.setMouseCallback(title, on_mouse)
        roi, confirmed, revision = settings.get('roi'), False, 0
        roi_source = 'configured' if roi is not None else None
        manual_override, last_object_at, last_object_sequence = False, None, None
        object_detections = []
        local_ready, last_status_at = False, None
        held, phase, reason, label = ((True, 'ROI_PREVIEW', 'Camera only: check automatic region', 'UNKNOWN')
            if roi_preview else (False, 'FOLLOW_RECEIVER', 'waiting for arm to hold', 'UNKNOWN'))
        key_notice, key_notice_until = '', 0.
        running, video_index = True, 0
        while running:
            while connection.poll():
                command = connection.recv()
                if command['kind'] == 'close':
                    running = False
                    break
                if command['kind'] == 'hold':
                    held = True
                    confirmed = False
                    revision += 1
                    if auto_region is not None:
                        auto_region.reset()
                        if auto_error:auto_region.reason = 'AUTO ROI unavailable: R for manual ROI (see logged error)'
                        roi, roi_source, manual_override, last_object_at, last_object_sequence = None, None, False, None, None
                if command['kind'] == 'status':
                    phase, reason = command['phase'], command['reason']
                    held = phase != 'FOLLOW_RECEIVER'
                    local_ready = bool(command.get('ready_to_pull',False))
                    last_status_at = time.monotonic()
            if not running:
                break
            frame = camera.read()
            validate_global_frame(frame,settings)
            observations = detector.detect(frame.bgr)  # Deliberately works without XYZ/depth.
            frame_events = []
            aruco_live = (roi_mode == 'aruco' and auto_region is not None and object_detector is not None
                          and not auto_error and not manual_override and not selection['active']
                          and phase in ('ROI_PREVIEW', 'FOLLOW_RECEIVER', 'FUSION_SETTLING')
                          and frame.sequence != last_object_sequence
                          and 0 <= time.monotonic()-frame.received_monotonic <= .25)
            auto_allowed = phase in ('LOCAL_WAIT_ARM', 'FUSION_WAIT_BASELINE', 'ROI_PREVIEW')
            if aruco_live:
                last_object_at = frame.received_monotonic
                last_object_sequence = frame.sequence
                try:
                    from .auto_handover_roi import aruco_expanded_region
                    object_detections = object_detector.detect(frame.bgr)
                    if object_detections:
                        best = max(object_detections, key=lambda d: float(d.get('side_px', 0.)))
                        roi = aruco_expanded_region(
                            best, expand_scale=auto_region.expand_scale,
                            min_w=auto_region.min_w, min_h=auto_region.min_h)
                        if phase == 'ROI_PREVIEW':
                            confirmed, roi_source = True, 'auto_aruco'
                            auto_region.reason = f'ARUCO ROI live (id={best.get("marker_id")}): follows gripper; holds if occluded'
                        else:
                            roi_source = 'auto_aruco_live'
                            auto_region.reason = f'ARUCO ROI live (id={best.get("marker_id")}): tracking gripper until arm settles'
                    else:
                        auto_region.reason = ('ARUCO ROI: marker occluded, holding last box'
                                              if roi is not None else 'ARUCO ROI: marker not visible')
                except Exception as exc:
                    auto_error = f'{type(exc).__name__}: {exc}'
                    auto_region.reason = 'AUTO ROI unavailable: R for manual ROI (see logged error)'
            elif (auto_region is not None and object_detector is not None and not auto_error
                    and auto_allowed and held and not confirmed and not manual_override
                    and frame.sequence != last_object_sequence
                    and not selection['active'] and 0 <= time.monotonic()-frame.received_monotonic <= .25
                    and (last_object_at is None or frame.received_monotonic-last_object_at >= auto_region.interval)):
                last_object_at = frame.received_monotonic
                last_object_sequence = frame.sequence
                try:
                    object_detections = object_detector.detect(frame.bgr)
                    chosen = auto_region.observe(object_detections, frame.received_monotonic)
                    if chosen is not None:
                        roi_source = 'auto_aruco' if roi_mode == 'aruco' else 'auto_object'
                        roi, confirmed, revision = chosen, True, revision+1
                        frame_events.append(dict(action='roi', source=roi_source,
                            anchor=auto_region.anchor, at=time.monotonic()))
                except Exception as exc:
                    auto_error = f'{type(exc).__name__}: {exc}'
                    auto_region.reason = 'AUTO ROI unavailable: R for manual ROI (see logged error)'
            evidence = visual_evidence(observations, frame.bgr.shape, roi, receiver_side)
            canvas = frame.bgr.copy()
            if roi:
                x0, y0, x1, y1 = roi_pixels(roi,frame.bgr.shape)
                cv2.rectangle(canvas, (x0, y0), (x1, y1), (0, 255, 0) if confirmed else (0, 200, 255), 2)
            if roi_mode == 'aruco':
                for det in object_detections:
                    pts = det.get('corners_pixel')
                    if pts:
                        poly = np.rint(np.asarray(pts, dtype=float)).astype(np.int32).reshape((-1, 1, 2))
                        cv2.polylines(canvas, [poly], True, (255, 255, 0), 2)
            for o in observations:
                for x, y in o.landmarks_pixel:
                    cv2.circle(canvas, (int(x), int(y)), 2, (255, 100, 0), -1)
                px, py = o.palm_pixel
                cv2.putText(canvas, f'{o.handedness} {o.handedness_score:.2f}',
                    (max(0, int(px)-25), max(14, int(py)-12)),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 0), 1)
            if selection['active'] and selection['anchor'] and selection['cursor']:
                cv2.rectangle(canvas, selection['anchor'], selection['cursor'], (0,200,255), 2)
            if inplace_roi and selection['active']:
                # R arms an in-place selection, not a second selectROI window.
                # Keep this visible until mouse release, regardless of notices.
                h, w = canvas.shape[:2]
                cv2.rectangle(canvas, (2,2), (w-3,h-3), (0,200,255), 3)
                cv2.rectangle(canvas, (5,133), (min(w-5,850),178), (0,0,0), -1)
                cv2.putText(canvas, 'ROI SELECT: hold LEFT mouse, drag, then release',
                    (12,162), cv2.FONT_HERSHEY_SIMPLEX, .65, (0,200,255), 2)
                if selection['cursor']:
                    px, py = selection['cursor']
                    cv2.line(canvas, (px-9,py), (px+9,py), (0,200,255), 1)
                    cv2.line(canvas, (px,py-9), (px,py+9), (0,200,255), 1)
            for i, text in enumerate((phase, reason[:95],
                'AUTO ROI preview only; R=manual override; C=reacquire; Q=exit' if roi_preview else
                'Check green box; hands OFF, B=start; R=manual ROI; C=reset; Q=exit' if local_trial else
                'Read-only. Check receiving box; hands OFF, B; R=manual; C=new reference' if collection_only else
                'S=park; R=ROI; hands OFF object, then B' if settings.get('allow_manual_stop')
                    else 'R=ROI; hands OFF object, then B',
                f"receiver={'ROI (either hand)' if receiver_side=='Any' else receiver_side} candidate={evidence['in_roi']} label={label}")):
                cv2.putText(canvas, text, (8, 24+24*i), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1)
            if auto_region is not None and not manual_override:
                cv2.putText(canvas, auto_region.reason, (8, 149), cv2.FONT_HERSHEY_SIMPLEX,
                            .5, (0, 255, 0) if confirmed else (0, 200, 255), 1)
            if time.monotonic() < key_notice_until:
                cv2.putText(canvas, key_notice, (8, 125), cv2.FONT_HERSHEY_SIMPLEX,
                            .45, (0, 80, 255), 1)
            if local_trial:
                # Large, current-state guidance, separate from the small debug
                # line. A queued READY must not survive a lost hand/old image.
                fresh_status = last_status_at is not None and 0<=time.monotonic()-last_status_at<=.25
                fresh_frame = 0<=time.monotonic()-frame.received_monotonic<=.25
                pull_ready = (phase=='LOCAL_ARMED' and local_ready and fresh_status and fresh_frame
                              and confirmed and evidence['visible'] and evidence['in_roi'])
                banner, color = 'WAIT: check receiving hand and decision status', (0,200,255)
                if phase=='LOCAL_FAULT':banner, color = 'STOPPED: Q to exit; check terminal reason', (0,0,255)
                elif phase=='LOCAL_OPENING':banner = 'OPENING: keep holding the object'
                elif phase=='LOCAL_CONFIRM':banner = 'PULL CANDIDATE: confirming'
                elif phase in ('LOCAL_DONE','LOCAL_WOULD_RELEASE'):banner = phase
                elif selection['active']:banner = 'DRAW ROI: object receiving part + nearby fingertips'
                elif not confirmed:banner = ('WAIT: automatic object ROI; R for manual override'
                    if auto_region is not None and not manual_override else 'WAIT: R to confirm receiving region')
                elif phase=='LOCAL_WAIT_ARM':banner = 'CHECK green box at held object; HANDS OFF, then B'
                elif phase=='LOCAL_ARMED' and not fresh_frame:banner = 'WAIT: global image stale'
                elif phase=='LOCAL_ARMED' and not evidence['visible']:banner = 'WAIT: receiving hand not reliably detected'
                elif phase=='LOCAL_ARMED' and not evidence['in_roi']:banner = 'WAIT: fingertips OUTSIDE green box - redraw R if needed'
                elif pull_ready:banner, color = 'READY: gently pull', (0,255,0)
                elif phase=='LOCAL_ARMED':banner = 'WAIT: hold still briefly; waiting for current quiet score'
                h,w=canvas.shape[:2]
                cv2.rectangle(canvas,(5,h-64),(w-5,h-5),(0,0,0),-1)
                cv2.putText(canvas,banner,(15,h-26),cv2.FONT_HERSHEY_SIMPLEX,.85,color,2)
            if not headless:cv2.imshow(title, canvas)
            key = -1 if headless else cv2.waitKey(1) & 0xff
            if ord('A') <= key <= ord('Z'):
                key += ord('a')-ord('A')
            events = frame_events + mouse_events[:]
            mouse_events.clear()
            now = time.monotonic()
            local_roi_allowed = phase in ('LOCAL_WAIT_ARM','LOCAL_ARMED','LOCAL_CONFIRM')
            r_blocked = (not roi_preview and (not held or (not local_roi_allowed if local_trial else phase in
                    ('FOLLOW_RECEIVER', 'FUSION_SETTLING', 'FUSION_OPENING', 'HANDOVER_DONE', 'FUSION_FAULT'))))
            if key == ord('r') and r_blocked:
                if phase == 'FUSION_FAULT':
                    key_notice = 'R blocked: fault latched. Q exits; ROI cannot reset fault.'
                elif phase in ('FUSION_OPENING', 'HANDOVER_DONE'):
                    key_notice = 'R blocked: opening/finished phase; ROI cannot be changed.'
                elif local_trial:
                    key_notice = 'R not ready: wait for LOCAL_WAIT_ARM. Fault/opening cannot be reset by ROI.'
                else:
                    key_notice = 'R not ready: park and wait for FUSION_WAIT_BASELINE.'
                key_notice_until = now+5.
                events.append(dict(action='roi_rejected', phase=phase, reason=key_notice, at=now))
            window_closed = False
            if not headless:
                try:
                    window_closed = cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1
                except cv2.error:
                    window_closed = True
            if key in (27, ord('q')) or window_closed:
                events.append(dict(action='quit', at=now))
                running = False
            elif key == ord('s') and settings.get('allow_manual_stop') and phase == 'FOLLOW_RECEIVER':
                events.append(dict(action='stop', at=now))
            elif key == ord('r') and held and (not local_trial or local_roi_allowed):
                if phase in ('FUSION_OPENING', 'HANDOVER_DONE', 'FUSION_FAULT'):
                    if not collection_only:
                        events.append(dict(action='cancel', at=now))
                elif phase not in ('FOLLOW_RECEIVER', 'FUSION_SETTLING'):
                    manual_override = True
                    chosen = roi if roi is not None and not confirmed else None
                    if chosen is None:
                        if inplace_roi:
                            # Keep recording/IPC flowing while the user draws.
                            # Blocking selectROI otherwise creates long video
                            # gaps and trips the passive collector's freshness check.
                            if not selection['active']:
                                selection.update(active=True, anchor=None, cursor=None, ready=None)
                                confirmed, revision = False, revision+1
                                events.append(dict(action='roi_selection_started', at=now))
                            key_notice = 'Drag over the exposed object; release mouse to confirm ROI.'
                            key_notice_until = now+10.
                        else:
                            x, y, w, h = cv2.selectROI(title, frame.bgr, showCrosshair=True)
                            if w > 0 and h > 0:
                                chosen = selection_roi((x,y,w,h),frame.bgr.shape)
                    if chosen is not None:
                        roi = chosen
                        confirmed, revision, roi_source = True, revision+1, 'manual'
                        events.append(dict(action='roi', at=time.monotonic()))
            elif key == ord('b') and not roi_preview and held and confirmed and phase == ('LOCAL_WAIT_ARM' if local_trial else 'FUSION_WAIT_BASELINE'):
                events.append(dict(action='arm_trial' if local_trial else 'baseline', at=now))
                label = 'NO_CONTACT'
            elif key == ord('c'):
                events.append(dict(action='cancel', at=now))
                label = 'UNKNOWN'
                if inplace_roi or auto_region is not None:
                    confirmed = False
                    revision += 1
                    selection.update(active=False, anchor=None, cursor=None, ready=None)
                    if auto_region is not None:
                        auto_region.reset()
                        if auto_error:auto_region.reason = 'AUTO ROI unavailable: R for manual ROI (see logged error)'
                        roi, roi_source, manual_override, last_object_at, last_object_sequence = None, None, False, None, None
            labels = {ord('n'): 'NO_CONTACT', ord('t'): 'BUMP_PUSH', ord('p'): 'TAKE_PULL',
                      ord('u'): 'POST_RELEASE', ord('h'): 'HOLD_NO_PULL'}
            if key in labels:
                label = labels[key]
                events.append(dict(action='label', label=label, at=now))
            if inplace_roi and selection['ready'] is not None:
                chosen = selection_roi(selection['ready'], frame.bgr.shape)
                selection['ready'] = None
                if chosen is not None:
                    roi, confirmed, revision, roi_source = chosen, True, revision+1, 'manual'
                    events.append(dict(action='roi', at=time.monotonic()))
                    key_notice = 'ROI confirmed (green). Hands OFF object, then press B.'
                    key_notice_until = time.monotonic()+10.
                else:
                    selection.update(active=True, anchor=None, cursor=None)
                    key_notice = 'Empty ROI: hold LEFT mouse and drag a rectangle.'
                    key_notice_until = time.monotonic()+10.
                    events.append(dict(action='roi_selection_empty', at=time.monotonic()))
            evidence = visual_evidence(observations, frame.bgr.shape, roi, receiver_side)
            for event in events:
                event['roi_revision'] = revision
            if max_frames>0 and video_index+1>=max_frames:
                events.append(dict(action='quit',source='camera_preview_limit',at=time.monotonic()))
                running=False
            packet = dict(kind='frame', sequence=frame.sequence,
                serial=frame.serial, hardware_ms=frame.hardware_ms,
                backend=frame.backend,color_profile=[frame.bgr.shape[1],frame.bgr.shape[0],camera.fps],
                depth_enabled=False,
                received_monotonic=frame.received_monotonic, detected_monotonic=time.monotonic(),
                raw_hand_observations=record_hand_observations(observations),
                roi_selecting=selection['active'],
                roi_source=roi_source,
                auto_roi=None if auto_region is None else dict(reason=auto_region.reason,
                    anchor=auto_region.anchor, detections=object_detections,
                    detection_frame_monotonic=last_object_at, error=auto_error,
                    manual_override=manual_override),
                roi=roi, roi_confirmed=confirmed, roi_revision=revision, label=label,
                events=events, **evidence)
            if video is None:
                video = cv2.VideoWriter(str(directory/'global_rgb.avi'),
                    cv2.VideoWriter_fourcc(*'MJPG'), camera.fps, (frame.bgr.shape[1],frame.bgr.shape[0]))
                if not video.isOpened():
                    raise RuntimeError('cannot open global RGB recording')
            video.write(frame.bgr)
            packet['video_index'] = video_index
            video_index += 1
            # The source sequence and log order map frames to the recorded video;
            # AVI FPS is nominal, timestamps in JSONL remain authoritative.
            from .fusion_recording import json_value
            log.write(json.dumps(json_value(packet), allow_nan=False)+'\n')
            connection.send(packet)
    except (EOFError, BrokenPipeError):
        pass
    except BaseException as exc:
        try:
            connection.send(dict(kind='error', error=f'{type(exc).__name__}: {exc}'))
        except (OSError, EOFError):
            pass
    finally:
        # Flush AVI index and buffered image data BEFORE SDK stop/hand-detector
        # teardown. Camera shutdown can exceed the parent's process timeout.
        if video is not None:
            video.release()
        if log is not None:
            log.close()
        try:
            if detector is not None:detector.close()
        finally:
            try:
                if camera is not None:camera.close()
            finally:
                if not headless:cv2.destroyAllWindows()
                connection.close()


if __name__ == '__main__':
    import argparse
    from multiprocessing.connection import Connection
    p = argparse.ArgumentParser()
    p.add_argument('--worker-fd', type=int, required=True)
    p.add_argument('--settings', required=True)
    args = p.parse_args()
    worker(Connection(args.worker_fd), json.loads(args.settings))
