"""Passive capture: decoder fidelity, no control writes, reference and mode provenance."""
import json
import queue
import struct
import time
from types import SimpleNamespace as NS
from unittest.mock import Mock

import can
import numpy as np
import pytest

from handoff.fusion_handover import FusionConfig
from handoff.passive_feedback import PassiveFeedback, observed_mode, status_error
from handoff.static_collection import StaticCollection, metadata


def snapshot(now, *, mode=6, q=0., velocity=0., torque=0., error=None):
    return dict(sample=dict(q=np.full(7,q), dq_raw=np.full(7,velocity), tau=np.full(7,torque),
        motor_timestamps=np.full(7,100.+now), position_timestamps=np.full(7,100.+now),
        sampled_wall_time=100.+now+.001, sampled_monotonic_time=now),
        feedback_error=error, status=dict(ctrl_mode=1, mode_feedback=mode, arm_status=0, err_code=0),
        status_wall_timestamp=100.+now, read_wall_time=100.+now+.001, read_monotonic=now)


def visual(now, **fields):
    return dict(received_monotonic=now, sequence=round(now*100), roi_confirmed=True,
                roi_revision=1, clear=True, visible=False, in_roi=False, **fields)


def ready_collector(mode=6):
    config=FusionConfig(settle_seconds=.1, baseline_seconds=.2, window_seconds=.5)
    collector=StaticCollection(config)
    now=10.
    for _ in range(30):
        now+=.05
        events=([dict(action='baseline',at=now,roi_revision=1)]
                if collector.policy and collector.policy.phase=='FUSION_WAIT_BASELINE' else [])
        state=collector.update(snapshot(now,mode=mode),visual(now),events,now)
        if state['baseline_nm'] is not None:
            return collector,now
    raise AssertionError('did not complete reference')


@pytest.mark.parametrize('mode',[1,4,6])
def test_existing_hold_mode_is_observed_without_fake_mit_or_release(mode):
    collector,now=ready_collector(mode)
    assert collector.mode_lock==(1,mode)
    for _ in range(20):
        now+=.05
        v=visual(now);v.update(visible=True,in_roi=True)
        state=collector.update(snapshot(now,mode=mode,torque=10.),v,[],now)
    assert state['phase']=='FUSION_WAIT_TAKE'
    assert state['features'] is not None
    assert state['opening_enabled'] is False and not state['model_configured']
    assert state['pull_score'] is None


def test_settling_uses_real_velocity_and_untouched_confirmation_is_required():
    c=StaticCollection(FusionConfig(settle_seconds=.1,baseline_seconds=.2))
    for i in range(15):
        now=10.+i*.05
        state=c.update(snapshot(now,velocity=.2),visual(now),[],now)
    assert state['phase']=='FUSION_SETTLING'
    for i in range(15,30):
        now=10.+i*.05
        state=c.update(snapshot(now),visual(now),[],now)
    assert state['phase']=='FUSION_WAIT_BASELINE' and state['baseline_nm'] is None
    assert state['baseline_readiness']['ready'] is True


@pytest.mark.parametrize('bad_visual',[dict(clear=False),dict(roi_confirmed=False),dict(received_monotonic=0.)])
def test_near_hand_unknown_roi_or_old_image_cannot_start_baseline(bad_visual):
    c,_=ready_collector()
    c.policy.reset_baseline()
    now=12.
    v=visual(now);v.update(bad_visual)
    c.update(snapshot(now),v,[],now)
    now+=.05;v=visual(now);v.update(bad_visual)
    state=c.update(snapshot(now),v,[dict(action='baseline',at=now,roi_revision=1)],now)
    assert state['baseline_nm'] is None and state['phase']!='FUSION_BASELINE'


def test_mode_change_invalidates_reference_and_c_explicitly_starts_new_data_reference():
    c,now=ready_collector(6)
    now+=.05
    fault=c.update(snapshot(now,mode=1),visual(now),[],now)
    assert fault['phase']=='FUSION_FAULT'
    now+=.05
    state=c.update(snapshot(now,mode=1),visual(now),[dict(action='cancel',at=now)],now)
    assert state['reference_id']==2 and state['baseline_nm'] is None
    assert state['phase']=='FUSION_SETTLING' and state['control_mode_lock'] is None
    assert state['opening_enabled'] is False


def test_bad_feedback_preserves_raw_diagnostics_but_invalidates_baseline():
    c,now=ready_collector();now+=.05
    raw=snapshot(now,error='stale seven-axis feedback')
    state=c.update(raw,visual(now),[],now)
    assert state['phase']=='FUSION_FAULT' and 'stale' in state['feedback_issue']
    assert raw['sample']['tau'].shape==(7,)


class ReceiveBus:
    def __init__(self):
        self.messages=queue.Queue()
        self.shutdown=Mock()
        self.send=Mock(side_effect=AssertionError('passive recorder must never send CAN'))
    def recv(self,timeout):
        try:return self.messages.get(timeout=timeout)
        except queue.Empty:return None


def frames(wall,mode=6):
    result=[can.Message(arbitration_id=0x2A1,is_extended_id=False,
                        timestamp=wall,data=bytes([1,0,mode,0,0,0,0,0]))]
    for ident in (0x2A5,0x2A6,0x2A7,0x2A9):
        result.append(can.Message(arbitration_id=ident,is_extended_id=False,
                                  timestamp=wall,data=struct.pack('>ii',1000,-2000)))
    for i in range(1,8):
        result.append(can.Message(arbitration_id=0x250+i,is_extended_id=False,
                                  timestamp=wall,data=struct.pack('>hhi',10,200,0)))
    return result


def test_sdk_parser_only_with_receive_bus_preserves_current_scaling_velocity_and_kernel_time():
    bus=ReceiveBus()
    r=PassiveFeedback(bus_factory=lambda **_:bus)
    r._decoder_owner.connect=Mock(side_effect=AssertionError('no SDK controller connection'))
    r._decoder_owner.get_motor_states=Mock(side_effect=AssertionError('mutating getter forbidden'))
    wall=time.time()
    for msg in frames(wall):bus.messages.put(msg)
    try:
        r.start()
        deadline=time.monotonic()+1.
        while r.received<12 and time.monotonic()<deadline:time.sleep(.001)
        result=r.read()
        assert result['feedback_error'] is None
        f=result['sample']
        np.testing.assert_allclose(f['motor_current'],.2)
        scales=np.prod([r.torque_scales[k] for k in ('joint_torque_k','joint_torque_b','joint_torque_c')],axis=0)
        np.testing.assert_allclose(f['tau'],.2*scales)
        np.testing.assert_allclose(f['dq_raw'],.01)
        assert f['motor_timestamps'].tolist()==[wall]*7
        assert observed_mode(result['status'])=='mit_external_owner'
        assert status_error(result) is None
        r._decoder_owner.connect.assert_not_called()
        r._decoder_owner.get_motor_states.assert_not_called()
    finally:r.close()
    bus.send.assert_not_called();bus.shutdown.assert_called_once()
    assert r._decoder_owner._ctx.get_comm() is None


def test_stale_decode_returns_attempted_raw_sample_without_claiming_health():
    r=PassiveFeedback()
    for msg in frames(time.time()-1.):r._parser.parse_packet(msg)
    result=r.read()
    assert 'stale' in result['feedback_error']
    assert result['sample'] is not None
    assert status_error(result)=='missing/stale device status'


def test_metadata_distinguishes_passive_data_from_live_mit_controller():
    data=metadata(FusionConfig(),dict(serial='global',backend='orbbec',width=1280,
        height=720,fps=30,receiver_side='Right'),'scene02_grasp01','train','V111')
    assert data['control_mode']=='observed_static_hold'
    assert data['collection_only'] and data['can_transmit'] is False
    assert data['arm_or_gripper_commands'] is False and data['firmware_queried'] is False
    assert data['collection']['labels_verified'] is False and data['support_verified'] is None


@pytest.mark.parametrize('extra',[
    ['--group','../wrong'],['--duration','nan'],['--hz','inf'],['--width','0'],
    ['--duration','2','--baseline-seconds','5']])
def test_bad_arguments_are_rejected_without_hardware(extra,tmp_path):
    from scripts.collect_handover_static import parse_args
    with pytest.raises(SystemExit):parse_args(['--group','good','--split','train',*extra])


def test_physical_grasp_cannot_move_between_splits(tmp_path):
    from scripts.collect_handover_static import parse_args
    (tmp_path/'test/same').mkdir(parents=True)
    with pytest.raises(SystemExit):
        parse_args(['--root',str(tmp_path),'--group','same','--split','train'])


def test_receive_only_session_roundtrip_through_video_inventory_review_and_window_export(tmp_path,monkeypatch):
    import cv2
    from dataclasses import replace
    from scripts import collect_handover_static as entry
    from tools.check_handover_dataset import inventory
    from tools.review_handover_labels import locate_sources, ReviewProject, REVIEW_PLAYER_VERSION
    from tools.prepare_handover_reviewed_windows import prepare
    monkeypatch.setattr(entry,'FusionConfig',lambda **kw:replace(FusionConfig(**kw),
        settle_seconds=.1,window_seconds=.4))

    class Observer:
        def __init__(self,settings):
            self.settings=settings;self._process=NS(returncode=0)
            self.phase='FOLLOW_RECEIVER';self.confirmed=False;self.baseline_sent=False;self.index=0
        def start(self):
            d=tmp_path/self.settings['save_dir'];d.mkdir(parents=True)
            self.log=(d/'observations.jsonl').open('w')
            self.video=cv2.VideoWriter(str(d/'global_rgb.avi'),cv2.VideoWriter_fourcc(*'MJPG'),30.,(64,48))
        def control(self,kind,**kw):
            if kind=='status':self.phase=kw['phase']
            if kind=='hold':self.confirmed=False
        def poll(self):
            now=time.monotonic();events=[]
            if self.phase=='FUSION_WAIT_BASELINE':
                self.confirmed=True
                if not self.baseline_sent:
                    events=[dict(action='baseline',at=now,roi_revision=1),
                            dict(action='label',label='NO_CONTACT',at=now,roi_revision=1)]
                    self.baseline_sent=True
            v=visual(now);v.update(roi_confirmed=self.confirmed,label='NO_CONTACT',events=events,
                video_index=self.index,sequence=self.index,raw_hand_observations=[])
            self.log.write(json.dumps(v)+'\n');self.log.flush()
            self.video.write(np.full((48,64,3),self.index%255,np.uint8));self.index+=1
            return v,events
        def close(self):self.video.release();self.log.close()

    class Feedback:
        torque_scales={};error=None
        def __init__(self,*_):pass
        def start(self):pass
        def read(self):
            now=time.monotonic();wall=time.time();s=snapshot(now,mode=1)
            s.update(read_wall_time=wall,status_wall_timestamp=wall)
            s['sample'].update(sampled_wall_time=wall,
                motor_timestamps=np.full(7,wall),position_timestamps=np.full(7,wall))
            return s
        def close(self):pass

    args=entry.parse_args(['--root',str(tmp_path/'data'),'--group','static_unit','--split','train',
        '--duration','1.4','--baseline-seconds','.15','--width','64','--height','48'])
    code,d=entry.collect(args,observer_factory=Observer,feedback_factory=Feedback)
    assert code==0
    summary=json.loads((d/'summary.json').read_text())
    assert summary['baseline_completed'] and summary['healthy_feedback_reads']>20
    assert summary['observed_control_modes']=={'device_joint_position':summary['samples']}
    rows=[json.loads(line) for line in (d/'samples.jsonl').read_text().splitlines()]
    assert all(0 <= row['monotonic']-row['visual']['received_monotonic'] < .1 for row in rows)
    assert all(row['policy']['opening_enabled'] is False for row in rows)
    report=inventory(args.root)
    assert len(report['sessions'])==1 and not report['sessions'][0]['capture_issues']
    sources=locate_sources(args.root,None)
    review=ReviewProject(sources,tmp_path/'review')
    try:
        session=review.index()['sessions'][0]
        assert session['frames']==summary['samples']
        saved=review.save(session['id'],[dict(start_frame=0,end_frame=session['frames']-1,
            label='NO_CONTACT',player_version=REVIEW_PLAYER_VERSION)])
        report,windows=prepare(saved['saved_to'],margin=.05)
        assert report['control_mode']=='observed_static_hold' and windows
        assert all(w['observed_mode_feedback']==1 for w in windows)
    finally:review.close()


def test_startup_error_still_closes_observer_and_saves_no_actuation_summary(tmp_path):
    from scripts import collect_handover_static as entry
    observer=NS(_process=None,start=Mock(side_effect=RuntimeError('camera failed')),close=Mock())
    args=entry.parse_args(['--root',str(tmp_path),'--group','failed','--split','train'])
    feedback_factory=Mock(side_effect=AssertionError('must not open CAN after camera start failure'))
    code,d=entry.collect(args,observer_factory=lambda _:observer,feedback_factory=feedback_factory)
    assert code==1 and 'camera failed' in json.loads((d/'summary.json').read_text())['error']
    observer.close.assert_called_once();feedback_factory.assert_not_called()


def test_wall_clock_jump_remains_rejected_and_stop_reports_the_actual_check_failure(tmp_path,monkeypatch):
    from scripts import collect_handover_static as entry
    clock=[100.]
    reason='MIT wall clock changed by +453.7ms; CAN feedback age is untrusted.'
    monkeypatch.setattr(entry.time,'monotonic',lambda:clock[0])
    monkeypatch.setattr(entry.time,'sleep',lambda _:None)
    observer=NS(_process=NS(returncode=0),start=Mock(),close=Mock(),control=Mock(),
        poll=lambda:(visual(clock[0]),[]))
    class Feedback:
        torque_scales={};error=None
        def start(self):pass
        def close(self):pass
        def read(self):
            clock[0]+=.1
            return snapshot(clock[0],mode=1,error=None if clock[0]<100.5 else reason)
    args=entry.parse_args(['--root',str(tmp_path),'--group','clock_jump','--split','train',
                           '--duration','10'])
    code,d=entry.collect(args,observer_factory=lambda _:observer,feedback_factory=lambda *_:Feedback())
    summary=json.loads((d/'summary.json').read_text())
    assert code==1 and reason in summary['error']
    assert summary['last_feedback_issue']==reason
    assert summary['feedback_issue_counts'][reason]>=25
    rows=[json.loads(line) for line in (d/'samples.jsonl').read_text().splitlines()]
    assert all(r['feedback_error']==reason for r in rows if r['monotonic']>=100.5)
    assert all(r['policy']['baseline_nm'] is None for r in rows)
    assert summary['arm_or_gripper_commands'] is False
    observer.close.assert_called_once()


def test_feedback_only_needs_no_camera_hand_model_roi_or_baseline_and_saves_raw_feedback(tmp_path,monkeypatch):
    from scripts import collect_handover_static as entry
    clock=[100.]
    monkeypatch.setattr(entry.time,'monotonic',lambda:clock[0])
    monkeypatch.setattr(entry.time,'sleep',lambda _:None)
    monkeypatch.setattr(entry,'StaticCollection',Mock(side_effect=AssertionError('no baseline policy in raw mode')))
    observer_factory=Mock(side_effect=AssertionError('no camera observer in raw mode'))
    class Feedback:
        torque_scales={};error=None
        close=Mock()
        def start(self):pass
        def read(self):
            clock[0]+=.05
            value=snapshot(clock[0],mode=1,torque=clock[0]-100.)
            value['sample']['motor_current']=np.full(7,.2)
            return value
    reader=Feedback()
    args=entry.parse_args(['--root',str(tmp_path),'--group','raw_unit','--split','train',
        '--duration','1','--feedback-only','--hand-model',str(tmp_path/'missing_model.task')])
    code,d=entry.collect(args,observer_factory=observer_factory,feedback_factory=lambda *_:reader)
    summary=json.loads((d/'summary.json').read_text())
    meta=json.loads((d/'metadata.json').read_text())
    assert code==0 and summary['samples']>=19
    assert summary['capture_kind']=='seven_axis_feedback_only' and not summary['camera_started']
    assert summary['worker_returncode'] is None and summary['visual_frames_polled']==0
    assert meta['global_serial'] is None and meta['control_mode']=='observed_raw_feedback'
    assert meta['baseline_required'] is False and meta['can_transmit'] is False
    rows=[json.loads(line) for line in (d/'samples.jsonl').read_text().splitlines()]
    assert all(r['visual'] is None and not r['events'] for r in rows)
    assert all(r['policy']['phase']=='FEEDBACK_ONLY' and r['policy']['baseline_nm'] is None for r in rows)
    assert rows[-1]['feedback']['tau'][0]>rows[0]['feedback']['tau'][0]
    assert all(len(r['feedback']['motor_current'])==7 for r in rows)
    assert not (d/'global').exists()
    observer_factory.assert_not_called();reader.close.assert_called_once()
