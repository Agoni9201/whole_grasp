#!/usr/bin/env python3
"""Pure offline replay of saved feedback; never connects camera, CAN or gripper."""
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from handoff.local_model_trial import LocalModelPair,LocalTrialPolicy,NAMES
from handoff.fusion_recording import json_value


def main():
    directory=ROOT/'artifacts/handover_model_trial_20261112'
    directory.mkdir(parents=True,exist_ok=True)
    model_dir=ROOT/'artifacts/handover_local_models_20261112'
    pair=LocalModelPair(model_dir)
    protocol=json.loads((model_dir/'protocol.json').read_text())
    source=next(Path(s['source']) for s in protocol['manifest']['entries'] if s['role']=='negative_challenge')/'samples.jsonl'
    expected=next(s['source_sha256']['samples.jsonl'] for s in protocol['manifest']['entries'] if s['role']=='negative_challenge')
    assert hashlib.sha256(source.read_bytes()).hexdigest()==expected
    policies={name:LocalTrialPolicy(name,execute=False) for name in NAMES}
    durations=[];armed=False;terminal={};rows=updates=0;last_score=None;start=None
    for line in source.open():
        row=json.loads(line)
        if row.get('feedback_error') or not row.get('feedback'):continue
        now=row['monotonic']
        if start is None:start=now
        begin=perf_counter();scores=pair.observe(row['feedback'],now)
        durations.append((perf_counter()-begin)*1000)
        updates+=int(pair.scored_at!=last_score);last_score=pair.scored_at
        snapshot=dict(sample=row['feedback'],feedback_error=None,status=row['device_status'],
            status_wall_timestamp=row['device_status_wall_timestamp'],read_wall_time=row['wall_time'],read_monotonic=now)
        # No video exists in this source. These are synthetic test fixtures,
        # NOT reconstructed visual evidence or an observed real handover.
        grip=dict(width=.04,force=.1,wall_timestamp=row['wall_time'])
        visual=dict(received_monotonic=now,roi_confirmed=True,roi_revision=1,
                    clear=not armed,visible=armed,in_roi=armed)
        arm=not armed and scores is not None and all(p.phase=='LOCAL_WAIT_ARM' for p in policies.values())
        events=[dict(action='arm_trial',at=now,roi_revision=1)] if arm else []
        for name,policy in policies.items():
            policy.tick(snapshot,grip,visual,scores,pair.scored_at,events,now)
            if policy.terminal and name not in terminal:
                terminal[name]=dict(elapsed_seconds=now-start,**policy.snapshot())
        if arm:armed=True
        rows+=1
    result=dict(mode='offline_only_no_devices',rows=rows,scoring_updates=updates,
        source=str(source),source_sha256=expected,model_sha256=pair.hashes,
        actual_visual_and_gripper_available=False,synthetic_visual_and_width=True,
        interpretation='Observed confirmed-no-contact torques with an invented continuously eligible receiver. Policy replay only; no measured fused/physical release accuracy.',
        outcomes={name:terminal.get(name,p.snapshot()) for name,p in policies.items()},
        combined_feature_and_inference_ms=dict(max=max(durations),p99=float(np.percentile(durations,99))),
        source_snapshot_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in (
            'scripts/test_handover_models.py','handoff/local_model_trial.py','handoff/local_trial_device.py',
            'handoff/pinch_gripper.py','handoff/fusion_observer.py','tools/verify_handover_model_trial.py')})
    (directory/'offline_replay.json').write_text(json.dumps(json_value(result),ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('rows','scoring_updates','outcomes','combined_feature_and_inference_ms')},ensure_ascii=False))


if __name__=='__main__':main()
