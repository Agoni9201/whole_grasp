#!/usr/bin/env python3
"""Compare saved and ROI-only visual eligibility without devices or model fitting."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from handoff.fusion_observer import visual_evidence

SOURCES=[
    'scene02_grasp01/2026-11-12_20-42-53_392710_rf_p177695',
    'scene02_live_grasp03/2026-11-12_20-44-26_464707_lr_p178234',
    'scene02_grasp01/2026-11-12_20-49-21_649056_rf_p193073',
    'scene02_live_grasp03/2026-11-12_20-50-15_432971_lr_p193474']


def main():
    destination=ROOT/'artifacts/handover_roi_any_hand_20261112'
    destination.mkdir(parents=True,exist_ok=True)
    runs=[]
    for relative in SOURCES:
        source=ROOT/'logs/handover_model_trials_20261112'/relative
        path=source/'global/observations.jsonl'
        observations=[json.loads(line) for line in path.open()]
        first=json.loads(next((source/'samples.jsonl').open()))['monotonic']
        totals=dict(frames=0,confirmed_frames=0,old_eligible=0,new_eligible=0,
            gained_frames=0,lost_frames=0,new_ambiguous=0)
        examples=[]
        for row in observations:
            hands=[NS(**raw) for raw in row['raw_hand_observations']]
            v=visual_evidence(hands,(row['color_profile'][1],row['color_profile'][0]),row['roi'],'Any')
            totals['frames']+=1
            if not row['roi_confirmed']:continue
            totals['confirmed_frames']+=1
            old=bool(row['visible'] and row['in_roi']);new=bool(v['visible'] and v['in_roi'])
            totals['old_eligible']+=int(old);totals['new_eligible']+=int(new)
            totals['gained_frames']+=int(new and not old);totals['lost_frames']+=int(old and not new)
            totals['new_ambiguous']+=int(v['region_ambiguous'])
            elapsed=row['received_monotonic']-first
            if '20-50-15' in relative and any(abs(elapsed-target)<.025 for target in (31.,51.4,51.85)):
                examples.append(dict(elapsed=elapsed,old_eligible=old,new_eligible=new,
                    candidate_count=v['region_candidate_count'],ambiguous=v['region_ambiguous'],
                    raw_sides=[dict(side=h.handedness,score=h.handedness_score) for h in hands]))
        runs.append(dict(source=str(source),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         totals=totals,examples=examples))
    result=dict(mode='offline_visual_qualification_only',runs=runs,
        no_hardware_or_actuation=True,no_model_or_score_threshold_change=True,
        interpretation='Reuses archived predictions; measures visual qualification only. Gained eligibility is not verified grip/support/release accuracy. No data after an old run stopped is invented.')
    (destination/'visual_replay.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps([dict(run=Path(r['source']).name,**r['totals']) for r in runs]))


if __name__=='__main__':main()
