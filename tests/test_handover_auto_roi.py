"""Object-anchored ROI cannot authorize a release or follow an occluding hand."""
from collections import deque
import json
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from handoff.auto_handover_roi import (AutoObjectRegion, ObjectRegionDetector,
    expanded_region, valid_box)


def target(box=(.24,.2,.29,.42), confidence=.8):
    return dict(box=list(box), confidence=confidence, class_name='banana')


def test_three_stable_observations_lock_an_expanded_object_region_then_ignore_changes():
    region = AutoObjectRegion()
    assert region.observe([target()], 10.) is None
    assert region.observe([target()], 10.25) is None
    result = region.observe([target()], 10.5)
    assert result == pytest.approx([.2,.123,.33,.497])
    assert region.anchor['stable_detections'] == 3
    assert region.observe([target((.7,.7,.8,.8))], 20.) == result
    region.reset()
    assert region.roi is None and region.anchor is None


@pytest.mark.parametrize('bad', [[], [target(),target()], [target(confidence=.2)],
    [target((-.1,.2,.3,.4))], [target((0,0,1,1))], [target((.2,.2,.201,.3))],
    [target((.2,float('nan'),.3,.4))]])
def test_missing_multiple_unreliable_or_invalid_targets_never_lock(bad):
    region = AutoObjectRegion()
    for at in (0.,.25,.5,.75):
        assert region.observe(bad, at) is None


def test_duplicate_timestamps_movement_long_gaps_and_absences_reset_stability():
    region=AutoObjectRegion()
    assert region.observe([target()], 1.) is None
    assert region.observe([target()], 1.) is None
    assert region.count == 1
    assert region.observe([target((.6,.6,.7,.8))], 1.25) is None
    assert region.count == 1
    assert region.observe([target((.6,.6,.7,.8))], 1.5) is None
    assert region.observe([],1.75) is None
    assert region.observe([target()], 2.) is None
    assert region.count == 1
    assert region.observe([target()], 4.) is None
    assert region.count == 1
    assert region.observe([target()],4.25) is None
    assert region.observe([target()],4.5) is not None


def test_region_is_clipped_at_image_boundary_and_has_no_center_fallback():
    assert expanded_region([0.,0.,.02,.04]) == pytest.approx([0.,0.,.06,.09])
    assert valid_box(expanded_region([.98,.96,1.,1.]))
    with pytest.raises(ValueError): expanded_region([.5,.5,.5,.6])


def test_missing_weights_are_rejected_before_importing_any_detector(tmp_path):
    with pytest.raises(FileNotFoundError):ObjectRegionDetector(tmp_path/'absent.pt','banana')


@pytest.mark.parametrize('target_class',['banana','unsupported'])
def test_detector_filters_target_class_uses_cpu_and_normalizes_native_pixels(tmp_path,monkeypatch,target_class):
    import sys
    def tensor(values):
        result=NS(numpy=lambda:np.asarray(values));result.detach=result.cpu=lambda:result
        return result
    model=NS(names={0:'apple',3:'banana'},predict=Mock(return_value=[NS(boxes=NS(
        xyxy=tensor([[320,180,640,540]]),conf=tensor([.8])))]))
    factory=Mock(return_value=model);threads=Mock()
    monkeypatch.setitem(sys.modules,'torch',NS(set_num_threads=threads))
    monkeypatch.setitem(sys.modules,'ultralytics',NS(YOLO=factory))
    monkeypatch.setenv('YOLO_CONFIG_DIR',str(tmp_path/'config'))
    weights=tmp_path/'local.pt';weights.write_bytes(b'test')
    if target_class=='unsupported':
        with pytest.raises(ValueError,match='not uniquely present'):ObjectRegionDetector(weights,target_class)
        assert not model.predict.called
    else:
        detector=ObjectRegionDetector(weights,'banana')
        values=detector.detect(np.zeros((720,1280,3),np.uint8))
        assert values==[target((.25,.25,.5,.75))]
        assert model.predict.call_args.kwargs['classes']==[3]
        assert model.predict.call_args.kwargs['device']=='cpu'
        threads.assert_called_once_with(1)
        assert factory.call_args.args==(str(weights),)


def test_entry_defaults_are_auto_and_any_hand_and_missing_auto_weights_fail_early(tmp_path):
    from scripts.test_handover_models import parse_args
    from handoff.auto_handover_roi import roi_settings
    argv=['--model','lr','--grasp-group','roi_test','--condition','pull']
    args=parse_args(argv)
    assert roi_settings(args)['roi_mode']=='auto' and args.receiver_side=='Any'
    with pytest.raises(SystemExit):parse_args(argv+['--roi-yolo-weights',str(tmp_path/'absent.pt')])
    assert parse_args(argv+['--roi-mode','manual','--roi-yolo-weights',str(tmp_path/'absent.pt')]).roi_mode=='manual'


def test_static_capture_default_auto_and_explicit_roi_preserves_manual_confirmation():
    from scripts.collect_handover_static import parse_args
    from handoff.auto_handover_roi import roi_settings
    args=parse_args(['--group','roi_unit','--split','train'])
    assert args.receiver_side=='Any' and roi_settings(args)['roi_mode']=='auto'
    args=parse_args(['--group','roi_unit','--split','train','--roi','.1','.2','.3','.4'])
    assert roi_settings(args)['roi_mode']=='manual'


@pytest.mark.parametrize('scenario', ['no_b','armed_freeze','manual','cancel','ambiguous',
                                     'detector_error','fault','duplicate_frames','preview'])
def test_worker_auto_region_without_drag_and_manual_override_do_not_bypass_gates(tmp_path,monkeypatch,scenario):
    import cv2
    import socket
    from handoff import auto_handover_roi, fusion_observer
    from targets import mediapipe_hand_landmarker
    clock=[20.];index=[0];callback=[];rows=[]
    phase='LOCAL_FAULT' if scenario=='fault' else 'LOCAL_WAIT_ARM'
    commands=deque([] if scenario=='preview' else [dict(kind='hold'),dict(kind='status',phase=phase,reason='test')])
    keys=([ord('b')]*5 if scenario=='preview' else
          [-1,ord('r'),-2,ord('b'),-1] if scenario=='manual' else
          [-1,-1,-1,ord('c'),-1,-1,-1,ord('b')] if scenario=='cancel' else
          [-1,-1,ord('b'),-1,-1] if scenario=='armed_freeze' else [-1]*5)
    def read():
        clock[0]+=.26;index[0]+=1
        return NS(bgr=np.zeros((720,1280,3),np.uint8),backend='orbbec',serial='global',
            depth_m=None,hardware_ms=clock[0]*1000,received_monotonic=clock[0],
            sequence=1 if scenario=='duplicate_frames' else index[0])
    def send(packet):
        rows.append(packet)
        if any(e['action']=='arm_trial' for e in packet.get('events',[])):
            commands.append(dict(kind='status',phase='LOCAL_OPENING',reason='freeze test'))
    def key(_):
        k=keys[index[0]-1]
        if k==-2:
            callback[0](cv2.EVENT_LBUTTONDOWN,320,180,0,None)
            callback[0](cv2.EVENT_LBUTTONUP,960,540,0,None)
            return -1
        return k
    detect=Mock(side_effect=RuntimeError('test model error')) if scenario=='detector_error' else Mock(
        return_value=[target(),target()] if scenario=='ambiguous' else [target()])
    monkeypatch.setattr(auto_handover_roi,'ObjectRegionDetector',lambda *args:NS(detect=detect))
    monkeypatch.setattr(socket,'socket',socket.socket)
    monkeypatch.setattr(fusion_observer.time,'monotonic',lambda:clock[0])
    monkeypatch.setattr(fusion_observer,'create_global_camera',lambda _:NS(start=Mock(),read=read,close=Mock(),fps=30))
    monkeypatch.setattr(mediapipe_hand_landmarker,'MediaPipeHandLandmarker',lambda **_:NS(detect=lambda _:[],close=Mock()))
    for name in ('namedWindow','imshow','destroyAllWindows'):monkeypatch.setattr(cv2,name,Mock())
    monkeypatch.setattr(cv2,'setMouseCallback',lambda _,fn:callback.append(fn))
    monkeypatch.setattr(cv2,'getWindowProperty',lambda *_:1)
    monkeypatch.setattr(cv2,'waitKey',key)
    monkeypatch.setattr(cv2,'VideoWriter',lambda *args:NS(isOpened=lambda:True,write=Mock(),release=Mock()))
    connection=NS(poll=lambda:bool(commands),recv=commands.popleft,send=send,close=Mock())
    fusion_observer.worker(connection,dict(backend='orbbec',serial='global',width=1280,height=720,fps=30,
        max_frames=len(keys),save_dir=str(tmp_path),hand_model='test',local_model_trial=scenario!='preview',
        roi_preview=scenario=='preview',receiver_side='Right',roi_mode='auto',
        roi_yolo_weights='test.pt',roi_target_class='banana'))
    assert len(rows)==len(keys) and all(r['receiver_side']=='Any' for r in rows)
    events=[e for r in rows for e in r['events']]
    if scenario=='manual':
        assert detect.call_count==2
        assert rows[2]['roi']==[.25,.25,.75,.75] and rows[2]['roi_source']=='manual'
        assert rows[2]['auto_roi']['manual_override']
    elif scenario in ('ambiguous','detector_error','fault','duplicate_frames'):
        assert not any(r['roi_confirmed'] for r in rows)
        assert not any(e['action']=='arm_trial' for e in events)
        if scenario=='fault':assert not detect.called
        if scenario=='duplicate_frames':assert detect.call_count==1
        if scenario=='detector_error':assert 'test model error' in rows[-1]['auto_roi']['error']
        return
    else:
        assert rows[2]['roi_confirmed'] and rows[2]['roi_source']=='auto_object'
        assert rows[2]['auto_roi']['anchor']['stable_detections']==3
        if scenario=='cancel':
            assert not rows[3]['roi_confirmed'] and rows[3]['roi'] is None
            assert rows[6]['roi_confirmed'] and rows[6]['roi_revision']>rows[2]['roi_revision']
            assert detect.call_count==6
        else:
            assert detect.call_count==3
            assert all(r['roi']==rows[2]['roi'] for r in rows[2:])
    if scenario in ('armed_freeze','manual','cancel'):
        assert sum(e['action']=='arm_trial' for e in events)==1
    else:
        assert not any(e['action'] in ('arm_trial','baseline','stop') for e in events)
    stored=[json.loads(line) for line in (tmp_path/'observations.jsonl').read_text().splitlines()]
    assert stored[-1]['roi']==rows[-1]['roi']
