"""Experimental stationary handover policy for the two local action candidates.

No arm commands. Opening is possible only in an explicitly executed trial;
candidate scores are not evidence of verified human support.
"""
from collections import deque
import hashlib
import json
from pathlib import Path

import numpy as np

from .local_pull_features import FEATURE_VERSION, local_features
from .passive_feedback import status_error

NAMES = ('logistic_regression', 'random_forest')


class LocalModelPair:
    def __init__(self, directory):
        import joblib
        self.directory = Path(directory).resolve()
        self.models = {}
        frozen = json.loads((self.directory/'frozen_models.json').read_text())
        protocol_bytes=(self.directory/'protocol.json').read_bytes()
        if hashlib.sha256(protocol_bytes).hexdigest()!=frozen['protocol_sha256']:
            raise ValueError('frozen protocol hash mismatch')
        protocol = json.loads(protocol_bytes)
        if protocol['feature_version'] != FEATURE_VERSION:
            raise ValueError('local model feature version mismatch')
        self.hashes = {}
        for name in NAMES:
            path = self.directory/'models'/f'{name}.joblib'
            checksum = hashlib.sha256(path.read_bytes()).hexdigest()
            if checksum != frozen['models'][name]['sha256']:
                raise ValueError('model hash mismatch; do not load an unverified pickle')
            data = joblib.load(path)
            if (data.get('version') != 2 or data.get('feature_version') != FEATURE_VERSION
                    or data.get('model_type') != name
                    or data.get('control_mode') != 'device_joint_position'):
                raise ValueError('local trial requires a matching ordinary-position model')
            if data.get('protocol_sha256') != frozen['protocol_sha256']:
                raise ValueError('model/protocol identity mismatch')
            # Inference scheduling only; the fitted trees and scores are unchanged.
            if name == 'random_forest':data['estimator'].n_jobs = 1
            self.models[name] = data
            self.hashes[name] = checksum
        self.history = deque()
        self.last_stamps = None
        self.features = self.scores = self.scored_at = None

    def reset(self):
        self.history.clear()
        self.last_stamps = None
        self.features = self.scores = self.scored_at = None

    def observe(self, sample, now):
        stamps = np.asarray(sample['motor_timestamps'],float)
        if self.last_stamps is not None:
            if np.any(stamps < self.last_stamps):raise ValueError('motor clock reversed')
            if not np.all(stamps > self.last_stamps):return self.scores
        if self.history and now-self.history[-1][0] > .1:
            self.reset()
        self.last_stamps = stamps.copy()
        self.history.append((now,np.asarray(sample['tau'],float).copy(),np.asarray(sample['q'],float).copy()))
        while self.history and now-self.history[0][0] > 2.+1e-9:
            self.history.popleft()
        if len(self.history)<20 or now-self.history[0][0]<1.8:
            return None
        if np.max(np.ptp([x[2] for x in self.history],axis=0))>.003:
            self.features=self.scores=self.scored_at=None
            return None
        if self.scored_at is not None and now-self.scored_at < .1-1e-9:
            return self.scores
        values = local_features([x[0] for x in self.history],[x[1] for x in self.history])
        self.features = values.tolist()
        self.scores = {}
        for name,data in self.models.items():
            x=values[None,:]
            if data['scaler'] is not None:x=data['scaler'].transform(x)
            self.scores[name] = float(data['estimator'].predict_proba(x)[0,1])
        self.scored_at = now
        return self.scores


class LocalTrialPolicy:
    def __init__(self, selected, *, execute=False):
        if selected not in NAMES:raise ValueError('select one local model')
        self.selected, self.execute = selected, execute
        self.phase, self.reason = 'LOCAL_SETTLING','waiting for measured stationary hold'
        self.motion=deque();self.hold_q=None;self.held_width=None
        self.roi_revision=None;self.last_now=None;self.last_motion_stamp=None
        self.visual_since=self.low_since=self.high_since=None
        self.edge_armed=False;self.last_score_at=None;self.high_count=0
        self.opening_score=None;self.opening_at=None

    def clear_candidate(self):
        self.visual_since=self.low_since=self.high_since=None
        self.edge_armed=False;self.high_count=0;self.last_score_at=None

    def fault(self,reason):
        self.phase,self.reason='LOCAL_FAULT',str(reason)
        self.clear_candidate()

    @property
    def terminal(self):
        return self.phase in ('LOCAL_DONE','LOCAL_FAULT','LOCAL_WOULD_RELEASE')

    def guard(self,snapshot,grip,visual,now,*,opening=False):
        issue=snapshot.get('feedback_error') or status_error(snapshot)
        if issue:raise ValueError(issue)
        if not 0<=now-snapshot['read_monotonic']<=.05:
            raise ValueError('joint snapshot expired before decision/write')
        status=snapshot['status']
        if status['mode_feedback']!=1:raise ValueError('trial requires unchanged ordinary joint-position hold; no MIT takeover')
        f=snapshot['sample']
        q=np.asarray(f['q'],float);dq=np.asarray(f['dq_raw'],float)
        if (q.shape!=(7,) or dq.shape!=(7,) or not np.isfinite(np.r_[q,dq]).all()
                or np.max(np.abs(dq))>.02):
            raise ValueError('arm moving or invalid measured position')
        if self.hold_q is not None and np.max(np.abs(q-self.hold_q))>.009:
            raise ValueError('arm moved outside frozen trial pose')
        if not 0<=snapshot['read_wall_time']-grip['wall_timestamp']<=.2:
            raise ValueError('gripper feedback stale')
        if not np.isfinite(grip['width']) or not 0<=grip['width']<=.085:
            raise ValueError('gripper width out of bounds')
        if not opening and self.held_width is not None and abs(grip['width']-self.held_width)>.003:
            raise ValueError('held gripper width changed before opening')
        if opening:
            if not self.visual_ok(visual,now):raise ValueError('receiver lost or ROI changed during opening')

    def visual_ok(self,v,now):
        return bool(v and 0<=now-v.get('received_monotonic',-1e20)<=.25
            and v.get('roi_confirmed') and v.get('roi_revision')==self.roi_revision
            and v.get('visible') and v.get('in_roi') and not v.get('error'))

    def tick(self,snapshot,grip,visual,scores,scored_at,events,now):
        if self.terminal:return
        if self.last_now is not None and not 0<now-self.last_now<=.25:
            self.fault('trial loop stalled or clock reversed');return
        self.last_now=now
        try:self.guard(snapshot,grip,visual,now,opening=self.phase=='LOCAL_OPENING')
        except (ValueError,TypeError,KeyError) as exc:
            self.fault(exc);return
        if any(e['action'] in ('cancel','quit') for e in events):
            if self.phase=='LOCAL_OPENING':self.fault('operator stopped during opening')
            else:
                self.phase,self.reason='LOCAL_WAIT_ARM','cancelled; check receiving region and confirm hands away again'
                self.held_width=None;self.roi_revision=None;self.clear_candidate()
            return
        q=np.asarray(snapshot['sample']['q'],float)
        stamp=tuple(snapshot['sample']['position_timestamps'])
        if stamp!=self.last_motion_stamp:
            self.motion.append((now,q.copy()));self.last_motion_stamp=stamp
        while len(self.motion)>1 and now-self.motion[1][0]>=.5:self.motion.popleft()
        still=(len(self.motion)>=3 and now-self.motion[0][0]>=.5
            and np.max(np.ptp([q for _,q in self.motion],axis=0))<=.003)
        if self.phase=='LOCAL_SETTLING':
            if still:
                self.hold_q=q.copy()
                self.phase,self.reason='LOCAL_WAIT_ARM','check receiving region; hands away, then B to start this experimental trial'
            return
        if self.phase=='LOCAL_OPENING':return
        if self.phase=='LOCAL_WAIT_ARM':
            fresh_visual=bool(visual and 0<=now-visual.get('received_monotonic',-1e20)<=.25)
            ready=(still and fresh_visual and visual.get('roi_confirmed') and visual.get('clear')
                and scores is not None and scored_at is not None and 0<=now-scored_at<=.25)
            self.reason=('ready: hands OFF, press B' if ready else
                'need settled hold, confirmed ROI, fresh clear image and two-second score history')
            if any(e['action']=='arm_trial' and 0<=now-e['at']<=.25
                   and e.get('roi_revision')==(visual or {}).get('roi_revision') for e in events) and ready:
                if not .001<grip['width']<.084:
                    self.fault('requires an already-held object with measured opening below 84mm');return
                self.held_width=grip['width'];self.roi_revision=visual['roi_revision']
                self.phase,self.reason='LOCAL_ARMED','show receiver; waiting for quiet score followed by a NEW pull'
                self.clear_candidate()
            return
        if visual and visual.get('roi_revision')!=self.roi_revision:
            self.phase,self.reason='LOCAL_WAIT_ARM','ROI changed; confirm hands away with B again'
            self.held_width=None;self.clear_candidate();return
        valid_score=(scores is not None and scored_at is not None and 0<=now-scored_at<=.25
            and np.isfinite(scores.get(self.selected,float('nan'))))
        if not self.visual_ok(visual,now) or not valid_score:
            self.clear_candidate();self.phase='LOCAL_ARMED'
            if not visual or not 0<=now-visual.get('received_monotonic',-1e20)<=.25:
                self.reason='WAIT: global image stale or missing'
            elif not visual.get('roi_confirmed'):
                self.reason='WAIT: ROI not confirmed; R to select receiving region'
            elif not visual.get('visible'):
                self.reason='WAIT: receiving hand missing or ambiguous'
            elif not visual.get('in_roi'):
                self.reason='WAIT: receiving fingertips outside green ROI; move fingers into ROI or redraw R'
            elif visual.get('error'):
                self.reason='WAIT: global observer error'
            else:
                self.reason='WAIT: action score stale or two-second motion history not ready'
            return
        if self.visual_since is None:self.visual_since=now
        score=scores[self.selected]
        if not self.edge_armed:
            if score<=.3:
                if self.low_since is None:self.low_since=now
                if now-self.low_since>=.2 and now-self.visual_since>=.2:self.edge_armed=True
            else:self.low_since=None
            self.reason='receiver visible; wait for quiet score <=0.3 before NEW pull';return
        if score<.8:
            self.high_since=None;self.high_count=0;self.phase='LOCAL_ARMED'
            self.reason='waiting for new pull score >=0.8';return
        if self.last_score_at!=scored_at:
            if self.high_since is None:self.high_since=scored_at
            self.high_count+=1;self.last_score_at=scored_at
        self.phase,self.reason='LOCAL_CONFIRM','receiver + NEW high score; confirming 0.3 seconds'
        if scored_at-self.high_since>=.3-1e-9 and self.high_count>=4:
            self.opening_score=dict(scores);self.opening_at=now
            self.phase='LOCAL_OPENING' if self.execute else 'LOCAL_WOULD_RELEASE'
            self.reason='experimental bounded opening' if self.execute else 'shadow candidate; no gripper command'

    def snapshot(self):
        return dict(phase=self.phase,reason=self.reason,selected_model=self.selected,
            execute=self.execute,hold_q_rad=None if self.hold_q is None else self.hold_q.tolist(),
            held_width=self.held_width,roi_revision=self.roi_revision,
            edge_armed=self.edge_armed,ready_to_pull=self.phase=='LOCAL_ARMED' and self.edge_armed,
            opening_score=self.opening_score,opening_at=self.opening_at,
            support_verified=None,experimental_weak_label_model=True)
