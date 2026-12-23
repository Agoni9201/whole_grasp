from pathlib import Path
import json
import os
from scripts.train_revo_adapter import read_pair
from tools.verify_genx_training_data import verify_scene

D=Path(__file__).parent
B=D.parent/"revo_review_20261221"
rows=[]
groups={}
for base in (B,D):
    for scene in sorted((base/"compact").glob("sim-*")):
        demo=base/"demos"/(scene.name+".json")
        verify_scene(scene)
        m,positive,*_=read_pair(scene,demo)
        seed=m["scene_seed"]
        assert seed in (0,1,5,6)
        split="train" if seed in (0,5) else "val"
        assert m["parent_scene_id"] not in groups
        groups[m["parent_scene_id"]]=split
        assert positive["hold_report"]["samples"]==501
        rows.append(dict(scene=os.path.relpath(scene,D),demo=os.path.relpath(demo,D),split=split))
        print(split,m["parent_scene_id"],positive["success"])
assert len(rows)==22 and sum(x=='train' for x in groups.values())==11
(D/"split.json").write_text(json.dumps(rows,indent=2))
