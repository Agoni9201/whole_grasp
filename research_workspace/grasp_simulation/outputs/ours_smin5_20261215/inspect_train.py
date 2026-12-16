"""Read the Stage 1 checkpoint and its exact training split only."""
from pathlib import Path
import json
import sys
import numpy as np

root = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(root),str(root/'grasp_simulation')]
from genx_adapter.model import load_adapter
from genx_adapter.dataset_1201 import load_scene
from sim_pipeline.common import ASSET_TCP

_,meta=load_adapter(root/'genx_adapter/outputs/stage1_1207_reg/best.pt')
print('epoch',meta['epoch'])
print({k:meta['training'][k] for k in ('corr_weight','corr_min_sigma','batch_size','b_batch_size','position_weight','rotation_weight')})
train=set(meta['splits']['train'])
dz, physical, dist, rot = [], [], [], []
seen = set()
for path in sorted((root/'data/train1207').rglob('scene_meta.json')):
    info=json.loads(path.read_text())
    if info['scene_id'] not in train:
        continue
    scene=load_scene(path,root/'whole-grasp')
    assert scene.scene_id not in seen
    seen.add(scene.scene_id)
    labels={r['variant_id']:r for r in json.loads((path.parent/'refined_grasps.json').read_text())}
    physical.extend(labels[t.variant_id]['physical_grasp_success'] is True for t in scene.a_targets)
    tcp=np.asarray(info['T_base_genx_centered_camera']).reshape(4,4)
    for pair in scene.b_pairs:
        delta=tcp @ (pair.pose_good_centered.numpy()-pair.pose_raw_centered.numpy()) @ ASSET_TCP
        dz.append(delta[2,3]*1000)
        dist.append(pair.trans_mm)
        rot.append(pair.rot_deg)
assert seen == train
print('train scenes',len(train),'A targets',len(physical),'physical true',sum(physical),'B pairs',len(dist))
print('asset delta median mm and deg', np.median(dist),np.median(rot))
print('B target minus raw TCP height mm p25/50/75',np.percentile(dz,[25,50,75]),'below -1 mm',sum(v<-1 for v in dz),'above +1 mm',sum(v>1 for v in dz))
