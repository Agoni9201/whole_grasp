"""Stationary experimental releases: actual saved inference and mocked actuators."""
import copy
import importlib.util
import json
import time
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from handoff.local_model_trial import LocalModelPair, LocalTrialPolicy, NAMES
from handoff.local_trial_device import TrialDevice
from handoff.local_pull_features import local_features
from handoff.pinch_gripper import GripperOnlyLink

ROOT=Path(__file__).resolve().parents[1]
MODELS=ROOT/'artifacts/handover_local_models_20261112'


def frame(now):
    snapshot=dict(feedback_error=None,read_monotonic=now,read_wall_time=100.+now,
        status_wall_timestamp=100.+now,status=dict(ctrl_mode=1,mode_feedback=1,arm_status=0,err_code=0),
        sample=dict(q=np.zeros(7),dq_raw=np.zeros(7),tau=np.zeros(7),
                    motor_timestamps=np.full(7,100.+now),position_timestamps=np.full(7,100.+now)))
    grip=dict(width=.04,force=.1,wall_timestamp=100.+now)
    visual=dict(received_monotonic=now,roi_confirmed=True,roi_revision=1,
                visible=False,in_roi=False,clear=True)
    return snapshot,grip,visual


class Session:
    def __init__(self,selected=NAMES[0],execute=False):
        self.policy=LocalTrialPolicy(selected,execute=execute);self.now=10.

    def step(self,score=.1,hand=False,events=(),edit=None,scored_at=None):
        self.now+=.1
        snapshot,grip,visual=frame(self.now)
        visual.update(visible=hand,in_roi=hand,clear=not hand)
        if edit:edit(snapshot,grip,visual)
        self.policy.tick(snapshot,grip,visual,{name:score if name==self.policy.selected else .99 for name in NAMES},
            self.now if scored_at is None else scored_at,list(events),self.now)
        return self.policy.phase

    def arm(self):
        for _ in range(10):self.step()
        assert self.policy.phase=='LOCAL_WAIT_ARM'
        self.step(events=[dict(action='arm_trial',at=self.now+.1,roi_revision=1)])
        assert self.policy.phase=='LOCAL_ARMED'

    def quiet(self):
        for _ in range(5):self.step(hand=True)
        assert self.policy.edge_armed


@pytest.mark.parametrize('selected',NAMES)
@pytest.mark.parametrize('execute',[False,True])
def test_only_selected_model_new_pull_can_trigger_with_present_receiver(selected,execute):
    s=Session(selected,execute);s.arm();s.quiet()
    assert s.policy.phase=='LOCAL_ARMED'  # Inactive model was high throughout.
    for _ in range(4):s.step(.95,True)
    assert s.policy.phase==('LOCAL_OPENING' if execute else 'LOCAL_WOULD_RELEASE')
    assert s.policy.opening_score[selected]==.95
    assert s.policy.snapshot()['support_verified'] is None


def test_old_high_short_bump_and_invisible_receiver_do_not_release():
    s=Session();s.arm()
    for _ in range(12):s.step(.95,True)
    assert s.policy.phase=='LOCAL_ARMED' and not s.policy.edge_armed
    s.quiet()
    for _ in range(3):s.step(.95,True)
    s.step(.1,True)
    assert not s.policy.terminal
    for _ in range(10):s.step(.95,False)
    assert s.policy.phase=='LOCAL_ARMED' and not s.policy.edge_armed
    for _ in range(10):s.step(.95,True)
    assert not s.policy.terminal


@pytest.mark.parametrize('edit',[
    lambda s,g,v:v.update(clear=False),
    lambda s,g,v:v.update(roi_confirmed=False),
    lambda s,g,v:v.update(received_monotonic=0.),
])
def test_b_cannot_arm_without_fresh_confirmed_clear_roi(edit):
    s=Session()
    for _ in range(10):s.step()
    s.step(events=[dict(action='arm_trial',at=s.now+.1,roi_revision=1)],edit=edit)
    assert s.policy.phase=='LOCAL_WAIT_ARM'


@pytest.mark.parametrize('edit',[
    lambda s,g,v:s['status'].update(mode_feedback=6),
    lambda s,g,v:s['status'].update(ctrl_mode=3),
    lambda s,g,v:s['status'].update(err_code=1),
    lambda s,g,v:s.update(read_monotonic=s['read_monotonic']-.06),
    lambda s,g,v:s['sample']['q'].__setitem__(0,.01),
    lambda s,g,v:s['sample']['dq_raw'].__setitem__(0,.1),
    lambda s,g,v:g.update(wall_timestamp=0.),
    lambda s,g,v:g.update(width=.05),
])
def test_arm_mode_motion_expiry_or_changed_opening_latches_fault(edit):
    s=Session(execute=True);s.arm();s.quiet()
    s.step(.95,True,edit=edit)
    assert s.policy.phase=='LOCAL_FAULT'
    s.step(.95,True,events=[dict(action='cancel')])
    assert s.policy.phase=='LOCAL_FAULT'


def test_score_repetition_camera_loss_and_roi_replacement_cancel_confirmation():
    s=Session();s.arm();s.quiet();stamp=s.now+.1
    for _ in range(5):s.step(.95,True,scored_at=stamp)
    assert not s.policy.terminal and not s.policy.edge_armed
    s.quiet();s.step(.95,True)
    s.step(.95,True,edit=lambda a,b,v:v.update(received_monotonic=0.))
    assert not s.policy.edge_armed
    s.step(.95,True,edit=lambda a,b,v:v.update(roi_revision=2))
    assert s.policy.phase=='LOCAL_WAIT_ARM'


@pytest.mark.parametrize('change',['vision','cancel','stall'])
def test_opening_stops_on_vision_loss_operator_cancel_or_stalled_loop(change):
    s=Session(execute=True);s.arm();s.quiet()
    for _ in range(4):s.step(.95,True)
    assert s.policy.phase=='LOCAL_OPENING'
    if change=='stall':s.now+=.3
    s.step(.95,change!='vision',events=[dict(action='cancel')] if change=='cancel' else [])
    assert s.policy.phase=='LOCAL_FAULT'


def test_saved_pair_features_and_predictions_match_direct_offline_computation():
    pair=LocalModelPair(MODELS)
    for now in 10.+np.arange(101)*.02:
        pair.observe(dict(motor_timestamps=np.full(7,now),q=np.zeros(7),
                          tau=np.sin(now*np.arange(1,8))),float(now))
    t=[row[0] for row in pair.history];tau=[row[1] for row in pair.history]
    expected=local_features(t,tau)
    np.testing.assert_allclose(pair.features,expected,atol=1e-10)
    for name,data in pair.models.items():
        x=expected[None,:]
        if data['scaler'] is not None:x=data['scaler'].transform(x)
        assert pair.scores[name]==pytest.approx(data['estimator'].predict_proba(x)[0,1],abs=1e-12)
    stamps=pair.last_stamps.copy();before=copy.deepcopy(pair.scores)
    pair.observe(dict(motor_timestamps=stamps,q=np.zeros(7),tau=np.ones(7)*999),12.01)
    assert pair.scores==before
    pair.observe(dict(motor_timestamps=stamps+1,q=np.zeros(7),tau=np.zeros(7)),13.)
    assert pair.scores is None and len(pair.history)==1


def test_two_second_motion_history_invalidates_inference():
    pair=LocalModelPair(MODELS)
    for now in 10.+np.arange(101)*.02:
        pair.observe(dict(motor_timestamps=np.full(7,now),q=np.full(7,.01 if now>11. else 0.),
                          tau=np.zeros(7)),float(now))
    assert pair.scores is None


def test_corrupt_model_is_refused_before_pickle_load(tmp_path,monkeypatch):
    import joblib
    (tmp_path/'models').mkdir()
    for name in ('frozen_models.json','protocol.json'):
        (tmp_path/name).write_bytes((MODELS/name).read_bytes())
    (tmp_path/'models/logistic_regression.joblib').write_bytes(b'corrupt')
    load=Mock();monkeypatch.setattr(joblib,'load',load)
    with pytest.raises(ValueError,match='hash mismatch'):LocalModelPair(tmp_path)
    load.assert_not_called()


@pytest.mark.parametrize('fault',['shadow','mode','lead','vision','expiry','range','closing','phase'])
def test_device_refuses_unsafe_writes_at_last_boundary(monkeypatch,fault):
    from handoff import local_trial_device
    s=Session(execute=True);s.arm();s.quiet()
    for _ in range(4):s.step(.95,True)
    snapshot,grip,visual=frame(s.now);visual.update(visible=True,in_roi=True)
    link=NS(force=.5,max_lead=.005,require_can_control=Mock(),gripper=NS(move_gripper_m=Mock()))
    device=TrialDevice(link,{},execute=fault!='shadow')
    device.read=lambda:(snapshot,grip)
    clock=[s.now];monkeypatch.setattr(local_trial_device.time,'monotonic',lambda:clock[0])
    target=.041
    if fault=='mode':snapshot['status']['mode_feedback']=6
    if fault=='lead':target=.046
    if fault=='vision':visual['in_roi']=False
    if fault=='expiry':link.require_can_control.side_effect=lambda:clock.__setitem__(0,s.now+.3)
    if fault=='range':target=.086
    if fault=='closing':target=.039
    if fault=='phase':s.policy.phase='LOCAL_ARMED'
    with pytest.raises(ValueError):device.send_opening(target,s.policy,visual)
    link.gripper.move_gripper_m.assert_not_called()


def test_device_valid_write_is_exactly_one_bounded_gripper_command(monkeypatch):
    from handoff import local_trial_device
    s=Session(execute=True);s.arm();s.quiet()
    for _ in range(4):s.step(.95,True)
    snapshot,grip,visual=frame(s.now);visual.update(visible=True,in_roi=True)
    link=NS(force=.5,max_lead=.005,require_can_control=Mock(),gripper=NS(move_gripper_m=Mock()))
    device=TrialDevice(link,{},execute=True);device.read=lambda:(snapshot,grip)
    monkeypatch.setattr(local_trial_device.time,'monotonic',lambda:s.now)
    device.send_opening(.041,s.policy,visual)
    link.gripper.move_gripper_m.assert_called_once_with(value=.041,force=.5)
    assert device.commands==1


def test_device_read_retains_exact_packet_and_raw_velocity_without_arm_writes():
    wall=time.time()
    wrap=lambda msg:NS(msg=msg,timestamp=wall)
    parser=NS()
    for name,indices in [('joint_12',[1,2]),('joint_34',[3,4]),('joint_56',[5,6]),('joint_7',[7])]:
        setattr(parser,name,wrap(NS(**{f'joint_{i}':.1 for i in indices})))
    for i in range(1,8):setattr(parser,f'motor_state_{i}',wrap(NS(velocity=.012,torque=.5,current=.2)))
    state=wrap(NS(ctrl_mode=1,mode_feedback=1,arm_status=0,err_code=0,motion_status=1))
    foc=NS(driver_enable_status=True,**{k:False for k in ('voltage_too_low','motor_overheating',
        'driver_overcurrent','driver_overheating','sensor_status','driver_error_status')})
    packet=wrap(NS(mode='width',value=.04,force=.1,foc_status=foc))
    gripper=NS(get_gripper_status=Mock(return_value=packet),move_gripper_m=Mock())
    robot=NS(_parser=parser,get_arm_status=lambda:state,get_joints_enable_status_list=lambda:[True]*7,
             get_motor_states=Mock(side_effect=AssertionError('shared SDK mutation forbidden')))
    device=TrialDevice(GripperOnlyLink(robot,gripper,timeout=.2),{})
    snapshot,grip=device.read()
    assert snapshot['status']==dict(ctrl_mode=1,mode_feedback=1,arm_status=0,err_code=0)
    assert snapshot['status_wall_timestamp']==grip['wall_timestamp']==wall
    assert gripper.get_gripper_status.call_count==1
    np.testing.assert_allclose(snapshot['sample']['dq_raw'],.012)
    np.testing.assert_allclose(snapshot['sample']['motor_current'],.2)
    assert all(getattr(parser,f'motor_state_{i}').msg.velocity==.012 for i in range(1,8))
    robot.get_motor_states.assert_not_called();gripper.move_gripper_m.assert_not_called()


@pytest.mark.parametrize('query_failure',[False,True])
def test_trial_connect_only_opens_one_link_and_queries_firmware(monkeypatch,query_failure):
    from handoff import local_trial_device
    link=NS(robot=object(),close=Mock())
    connect=Mock(return_value=link);verify=Mock(side_effect=ValueError('wrong firmware') if query_failure else None,
                                             return_value={'profile':'v111'})
    monkeypatch.setattr(GripperOnlyLink,'connect',connect)
    monkeypatch.setattr(local_trial_device,'verify_nero_firmware',verify)
    if query_failure:
        with pytest.raises(ValueError,match='wrong firmware'):TrialDevice.connect(execute=True)
    else:
        device=TrialDevice.connect(execute=True);assert device.link is link
        device.close()
    connect.assert_called_once_with(channel='can0',firmware='v111',timeout=.2,force=.5,max_lead=.005)
    verify.assert_called_once_with(link.robot,'V111');link.close.assert_called_once()


@pytest.fixture
def entry():
    spec=importlib.util.spec_from_file_location('local_trial_entry',ROOT/'scripts/test_handover_models.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('model',['lr','rf'])
@pytest.mark.parametrize('scenario',['execute','shadow','vision_loss','unresponsive'])
def test_entry_records_both_models_and_only_selected_model_opens(tmp_path,monkeypatch,entry,model,scenario):
    clock=[10.];width=[.04];sent=[];closed=[]
    monkeypatch.setattr(entry.time,'monotonic',lambda:clock[0])
    monkeypatch.setattr(entry.time,'time',lambda:100.+clock[0])
    monkeypatch.setattr(entry.time,'sleep',lambda dt:clock.__setitem__(0,clock[0]+max(dt,.001)))
    class Pair:
        hashes={name:'test' for name in NAMES}
        features=[0.]*28;scored_at=None
        def __init__(self,*_):pass
        def observe(self,sample,now):
            if self.scored_at is None or now-self.scored_at>=.099:self.scored_at=now
            return {name:(.95 if now>=12. else .1) if name=={'lr':NAMES[0],'rf':NAMES[1]}[model] else .99 for name in NAMES}
    class Observer:
        _process=None
        def __init__(self,settings):
            assert settings['local_model_trial'] and settings['receiver_side']=='Any'
            assert settings['receiver_selection']=='roi'
            assert settings['roi_mode']=='auto' and settings['roi_target_class']=='banana'
        def start(self):pass
        def control(self,*a,**kw):pass
        def close(self):closed.append('camera')
        def poll(self):
            _,_,v=frame(clock[0]);v.update(visible=clock[0]>=11.3,in_roi=clock[0]>=11.3,clear=clock[0]<11.3)
            if scenario=='vision_loss' and sent:v.update(visible=False,in_roi=False)
            events=[dict(action='arm_trial',at=clock[0],roi_revision=1)] if 11.<=clock[0]<11.3 else []
            return v,events
    class Device:
        firmware_info={};commands=0
        def __init__(self,*a,**kw):assert kw['execute']==(scenario!='shadow')
        def read(self):
            if scenario=='execute' and not sent and clock[0]>12.15:width[0]=.0399
            s,g,_=frame(clock[0]);g['width']=width[0];return s,g
        def send_opening(self,target,policy,visual):
            assert policy.phase=='LOCAL_OPENING' and policy.selected=={'lr':NAMES[0],'rf':NAMES[1]}[model]
            assert 0<target-width[0]<=.005+1e-9
            sent.append((clock[0],target))
            if scenario!='unresponsive':width[0]=target
            self.commands+=1
        def close(self):closed.append('device')
    args=entry.parse_args(['--model',model,'--grasp-group','held01','--condition','pull',
        '--duration','20','--save-dir',str(tmp_path),'--receiver-side','Right']+([] if scenario=='shadow' else ['--execute']))
    code,directory=entry.run(args,pair_factory=Pair,device_factory=Device,observer_factory=Observer)
    summary=json.loads((directory/'summary.json').read_text())
    metadata=json.loads((directory/'metadata.json').read_text())
    assert metadata['receiver_selection']=='roi_ignore_handedness'
    assert metadata['trial_protocol_version']=='stationary_local_candidate_v3_auto_object_roi'
    assert metadata['roi_weights_sha256']
    assert metadata['legacy_receiver_side_argument']=='Right'
    assert (directory/'source_snapshot/targets/hand_selection.py').read_bytes()==(ROOT/'targets/hand_selection.py').read_bytes()
    assert (directory/'source_snapshot/handoff/auto_handover_roi.py').read_bytes()==(ROOT/'handoff/auto_handover_roi.py').read_bytes()
    rows=[json.loads(line) for line in (directory/'samples.jsonl').read_text().splitlines()]
    assert set(rows[0]['scores'])==set(NAMES)
    assert summary['physical_handover_success'] is None
    assert summary['condition_verified'] is False and summary['arm_motion_commands'] is False
    assert closed==['camera','device']
    if scenario=='shadow':
        assert not sent and code==0 and summary['outcome']=='shadow_candidate'
    elif scenario=='execute':
        assert code==0 and summary['outcome']=='opening_feedback_complete'
        assert .084<=width[0]<=.085 and len(sent)>20
        assert np.all(np.diff([target for _,target in sent])>0)
        assert all((b[1]-a[1])/(b[0]-a[0])<=(.085-.0399)/5+1e-7 for a,b in zip(sent,sent[1:]))
    else:
        assert code==1 and summary['policy']['phase']=='LOCAL_FAULT'
        if scenario=='vision_loss':assert len(sent)==1
        else:assert 'NO RESPONSE' in summary['error']
