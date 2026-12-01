"""Independent RGB backends, native-size ROI/recording and startup metadata."""
from types import SimpleNamespace as NS
from unittest.mock import Mock
import json
import time

import numpy as np
import pytest

from handoff.fusion_observer import (global_camera_settings,create_global_camera,
    roi_pixels,selection_roi,validate_global_frame,worker)


def settings(**kw):
    return dict(backend='orbbec',serial='global',width=1280,height=720,fps=30,**kw)


def test_camera_factory_uses_explicit_independent_serial_and_never_enables_depth(monkeypatch):
    from cameras import realsense
    factory=Mock();monkeypatch.setattr(realsense,'create_camera',factory)
    create_global_camera(settings())
    kwargs=factory.call_args.kwargs
    assert (kwargs['backend'],kwargs['serial'],kwargs['width'],kwargs['height'],kwargs['fps'])==('orbbec','global',1280,720,30)
    assert kwargs['enable_depth'] is False and kwargs['depth_preset']=='unchanged'
    assert kwargs['depth_filters']=='off' and 'emitter_enabled' not in kwargs


def test_legacy_global_defaults_remain_realsense_640_by_480():
    assert global_camera_settings(NS(fusion_global_serial='old'))==dict(
        backend='realsense',serial='old',width=640,height=480,fps=30)


@pytest.mark.parametrize('backend',['realsense','orbbec'])
def test_same_backend_wrist_and_global_require_distinct_explicit_serials(backend):
    from real_nero_grasp.servo_cli import servo_parser
    from handoff.fusion_cli import validate_fusion_args
    args=servo_parser().parse_args(['--fusion-handover','shadow','--target-source','mediapipe',
        '--hand-camera-center','--fusion-global-backend',backend,'--fusion-global-serial','global',
        '--fusion-receiver-side','Right','--fusion-preview-grip-width-mm','40'])
    args.camera_backend,args.camera_serial=backend,'global'
    with pytest.raises(ValueError,match='distinct explicit serials'):validate_fusion_args(args)
    args.camera_serial=None
    with pytest.raises(ValueError,match='distinct explicit serials'):validate_fusion_args(args)
    args.camera_serial='wrist'
    validate_fusion_args(args)


@pytest.mark.parametrize('field,value',[('fusion_global_width',0),('fusion_global_height',-1),('fusion_global_fps',0)])
def test_invalid_native_profile_is_rejected_before_hardware(field,value):
    with pytest.raises(ValueError,match='positive integers'):
        global_camera_settings(NS(fusion_global_serial='global',**{field:value}))


@pytest.mark.parametrize('shape',[(480,640,3),(720,1280,3)])
def test_roi_display_and_mouse_selection_use_actual_image_shape(shape):
    height,width=shape[:2]
    assert roi_pixels([0.,0.,1.,1.],shape).tolist()==[0,0,width-1,height-1]
    assert selection_roi((width//4,height//4,width//2,height//2),shape)==[.25,.25,.75,.75]
    assert selection_roi((0,0,0,0),shape) is None


def test_wrong_camera_or_shape_is_not_silently_resized_into_requested_profile():
    frame=NS(bgr=np.zeros((720,1280,3),np.uint8),backend='orbbec',serial='global',depth_m=None)
    validate_global_frame(frame,settings())
    frame.serial='wrist'
    with pytest.raises(ValueError,match='identity/native shape'):
        validate_global_frame(frame,settings())
    frame.serial='global';frame.depth_m=np.zeros((720,1280))
    with pytest.raises(ValueError,match='RGB-only'):
        validate_global_frame(frame,settings())


@pytest.mark.parametrize('local_trial',[False,True])
def test_worker_writes_native_720p_video_profile_and_logs_without_depth(tmp_path,monkeypatch,local_trial):
    import cv2
    import socket
    from handoff import fusion_observer
    from targets import mediapipe_hand_landmarker
    frame=NS(bgr=np.zeros((720,1280,3),np.uint8),backend='orbbec',serial='global',
        depth_m=None,hardware_ms=100.,received_monotonic=time.monotonic(),sequence=5)
    camera=NS(start=Mock(),read=Mock(return_value=frame),close=Mock(),fps=30)
    points=np.zeros((21,3));points[:,:2]=.5
    points[5,0]=.44;points[17,0]=.56
    detected_hand=NS(landmarks_normalized=points,landmarks_pixel=np.rint(points[:,:2]*[1279,719]).astype(int),
        palm_pixel=(640,360),handedness='Left',handedness_score=.6)
    detector=NS(detect=Mock(return_value=[detected_hand] if local_trial else []),close=Mock())
    connection=NS(poll=lambda:False,send=Mock(),close=Mock())
    writer=NS(isOpened=lambda:True,write=Mock(),release=Mock())
    cleanup=[]
    writer.release.side_effect=lambda:cleanup.append('video')
    detector.close.side_effect=lambda:cleanup.append('detector')
    camera.close.side_effect=lambda:cleanup.append('camera')
    video_factory=Mock(return_value=writer)
    monkeypatch.setattr(socket,'socket',socket.socket) # Restore worker's CAN restriction at fixture teardown.
    monkeypatch.setattr(fusion_observer,'create_global_camera',lambda _:camera)
    monkeypatch.setattr(mediapipe_hand_landmarker,'MediaPipeHandLandmarker',lambda **_:detector)
    monkeypatch.setattr(cv2,'VideoWriter',video_factory)
    monkeypatch.setattr(cv2,'namedWindow',Mock(side_effect=AssertionError('headless must not open a GUI')))
    worker(connection,dict(settings(),headless=True,max_frames=1,save_dir=str(tmp_path),hand_model='test',
        receiver_side='Right',local_model_trial=local_trial,roi=[.4,.35,.6,.65]))
    assert video_factory.call_args.args[2:]==(30,(1280,720))
    assert writer.write.call_args.args[0].shape==(720,1280,3)
    rows=[json.loads(line) for line in (tmp_path/'observations.jsonl').read_text().splitlines()]
    assert rows[0]['backend']=='orbbec' and rows[0]['color_profile']==[1280,720,30]
    assert rows[0]['depth_enabled'] is False and rows[0]['video_index']==0
    assert rows[0]['events'][0]['action']=='quit'
    if local_trial:
        assert rows[0]['receiver_side']=='Any' and rows[0]['in_roi']
        assert rows[0]['raw_hand_observations'][0]['handedness']=='Left'
    camera.close.assert_called_once();writer.release.assert_called_once()
    assert cleanup==['video','detector','camera']


@pytest.mark.parametrize('scenario',['drag','repeat_r','empty_roi','fault'])
@pytest.mark.parametrize('local_trial',[False,True])
def test_static_roi_drag_keeps_frames_recording_without_blocking_selectroi(tmp_path,monkeypatch,scenario,local_trial):
    import cv2
    import socket
    from collections import deque
    from handoff import fusion_observer
    from targets import mediapipe_hand_landmarker
    frame=NS(bgr=np.zeros((720,1280,3),np.uint8),backend='orbbec',serial='global',
        depth_m=None,hardware_ms=100.,received_monotonic=time.monotonic(),sequence=5)
    camera=NS(start=Mock(),read=lambda:frame,close=Mock(),fps=30)
    fault_phase = scenario == 'fault'
    commands=deque([dict(kind='hold'),dict(kind='status',
        phase=('LOCAL_FAULT' if fault_phase else 'LOCAL_WAIT_ARM') if local_trial else
            ('FUSION_FAULT' if fault_phase else 'FUSION_WAIT_BASELINE'),reason='select ROI')])
    connection=NS(poll=lambda:bool(commands),recv=commands.popleft,send=Mock(),close=Mock())
    callback=[]
    key_codes=([ord('r'),ord('c'),0] if fault_phase else
        [ord('r'),ord('r'),-1,ord('b')] if scenario=='repeat_r' else
        [ord('r'),-2,-1,ord('b')] if scenario=='empty_roi' else [ord('r'),-1,ord('b')])
    keys=iter(key_codes);key_count=[0]
    def key(_):
        k=next(keys)
        key_count[0]+=1
        if scenario=='repeat_r' and key_count[0]==2:
            callback[0](cv2.EVENT_LBUTTONDOWN,320,180,0,None)
        if k==-2:
            callback[0](cv2.EVENT_LBUTTONDOWN,320,180,0,None)
            callback[0](cv2.EVENT_LBUTTONUP,320,180,0,None)
            return -1
        if k==-1:
            if scenario!='repeat_r':
                callback[0](cv2.EVENT_LBUTTONDOWN,320,180,0,None)
            callback[0](cv2.EVENT_LBUTTONUP,960,540,0,None)
        return k
    monkeypatch.setattr(socket,'socket',socket.socket)
    monkeypatch.setattr(fusion_observer,'create_global_camera',lambda _:camera)
    monkeypatch.setattr(mediapipe_hand_landmarker,'MediaPipeHandLandmarker',lambda **_:NS(detect=lambda _:[],close=Mock()))
    writer=NS(isOpened=lambda:True,write=Mock(),release=Mock())
    monkeypatch.setattr(cv2,'VideoWriter',lambda *a:writer)
    for name in ('namedWindow','imshow','destroyAllWindows'):monkeypatch.setattr(cv2,name,Mock())
    monkeypatch.setattr(cv2,'setMouseCallback',lambda _,fn:callback.append(fn))
    monkeypatch.setattr(cv2,'getWindowProperty',lambda *_:1)
    monkeypatch.setattr(cv2,'waitKey',key)
    monkeypatch.setattr(cv2,'selectROI',Mock(side_effect=AssertionError('static selection must not block recording')))
    worker(connection,dict(settings(),max_frames=len(key_codes),save_dir=str(tmp_path),hand_model='test',
        receiver_side='Right',collection_only=not local_trial,local_model_trial=local_trial))
    rows=[json.loads(line) for line in (tmp_path/'observations.jsonl').read_text().splitlines()]
    assert len(rows)==writer.write.call_count==len(key_codes)
    if fault_phase:
        assert any(e['action']=='roi_rejected' for e in rows[0]['events'])
        assert not any(e['action']=='cancel' for e in rows[0]['events'])
        assert any(e['action']=='cancel' for e in rows[1]['events'])
        return
    assert rows[0]['roi_confirmed'] is False
    assert rows[0]['roi_selecting'] is True
    assert any(e['action']=='roi_selection_started' for e in rows[0]['events'])
    assert rows[-2]['roi']==[.25,.25,.75,.75] and rows[-2]['roi_confirmed']
    assert any(e['action']=='roi' for e in rows[-2]['events'])
    assert any(e['action']==('arm_trial' if local_trial else 'baseline') for e in rows[-1]['events'])
    actions=[e['action'] for row in rows for e in row['events']]
    assert 'roi_drag_started' in actions and 'roi_drag_finished' in actions
    if scenario=='repeat_r':
        assert rows[1]['roi_revision']==rows[0]['roi_revision']
        assert actions.count('roi_selection_started')==1
    if scenario=='empty_roi':
        assert any(e['action']=='roi_selection_empty' for e in rows[1]['events'])
        assert rows[1]['roi_selecting'] is True


def test_session_metadata_and_observer_settings_share_the_native_profile(tmp_path,monkeypatch):
    from handoff import fusion_observer,fusion_servo
    from handoff.fusion_recording import FusionRecorder
    from handoff.fusion_handover import FusionConfig
    recorder_factory=Mock(side_effect=FusionRecorder)
    from handoff import fusion_recording
    monkeypatch.setattr(fusion_recording,'FusionRecorder',recorder_factory)
    observer=NS(start=Mock(),poll=lambda:(dict(received_monotonic=time.monotonic()),[]),close=Mock())
    factory=Mock(return_value=observer);monkeypatch.setattr(fusion_observer,'FusionObserver',factory)
    monkeypatch.setattr(fusion_servo,'fusion_config',lambda _:FusionConfig())
    args=NS(save_dir=str(tmp_path),fusion_handover='shadow',execute=False,fusion_pull_model=None,
        camera_serial='wrist',camera_backend='orbbec',fusion_global_serial='global',
        fusion_global_backend='orbbec',fusion_global_width=1280,fusion_global_height=720,
        fusion_global_fps=30,hand_model='test',fusion_receiver_side='Right',fusion_roi=None)
    _,recorder=fusion_servo.start_fusion_session(args)
    recorder.close()
    metadata=json.loads(next(tmp_path.rglob('metadata.json')).read_text())
    assert metadata['global_backend']=='orbbec' and metadata['global_color_profile']==[1280,720,30]
    assert metadata['global_depth_enabled'] is False
    assert factory.call_args.args[0]['serial']=='global'
    assert factory.call_args.args[0]['width']==1280 and factory.call_args.args[0]['height']==720


def test_worker_mouse_roi_and_overlay_remain_on_native_720p_coordinates(tmp_path,monkeypatch):
    import cv2
    import socket
    from handoff import fusion_observer
    from targets import mediapipe_hand_landmarker
    frame=NS(bgr=np.zeros((720,1280,3),np.uint8),backend='orbbec',serial='global',
        depth_m=None,hardware_ms=100.,received_monotonic=time.monotonic(),sequence=5)
    camera=NS(start=Mock(),read=lambda:frame,close=Mock(),fps=30)
    commands=[dict(kind='hold'),dict(kind='status',phase='FUSION_WAIT_BASELINE',reason='test')]
    connection=NS(poll=lambda:bool(commands),recv=lambda:commands.pop(0),send=Mock(),close=Mock())
    keys=iter([ord('r'),ord('q')]);rectangle=Mock()
    monkeypatch.setattr(socket,'socket',socket.socket)
    monkeypatch.setattr(fusion_observer,'create_global_camera',lambda _:camera)
    monkeypatch.setattr(mediapipe_hand_landmarker,'MediaPipeHandLandmarker',lambda **_:NS(detect=lambda _:[],close=Mock()))
    for key in ('namedWindow','imshow','destroyAllWindows'):monkeypatch.setattr(cv2,key,Mock())
    monkeypatch.setattr(cv2,'waitKey',lambda _:next(keys))
    monkeypatch.setattr(cv2,'getWindowProperty',lambda *_:1.)
    monkeypatch.setattr(cv2,'selectROI',lambda *_args,**_kwargs:(640,360,320,180))
    monkeypatch.setattr(cv2,'rectangle',rectangle)
    monkeypatch.setattr(cv2,'VideoWriter',lambda *_:NS(isOpened=lambda:True,write=lambda _:None,release=lambda:None))
    worker(connection,dict(settings(),save_dir=str(tmp_path),hand_model='test',receiver_side='Right'))
    rows=[json.loads(line) for line in (tmp_path/'observations.jsonl').read_text().splitlines()]
    assert rows[0]['roi']==[.5,.5,.75,.75] and rows[0]['roi_confirmed']
    assert rows[0]['events'][0]['action']=='roi'
    assert rectangle.call_args.args[1:3]==((640,360),(959,539))
