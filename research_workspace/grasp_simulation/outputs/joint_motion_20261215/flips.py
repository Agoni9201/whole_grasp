"""Link flip180 sessions to the same candidate's Stage 1 supervision, without changing data."""
from pathlib import Path
import json,re
import numpy as np
from scipy.spatial.transform import Rotation
here=Path(__file__).resolve().parent
project=here.parents[2]
ids=json.loads((project/'genx_adapter/outputs/stage1_1207_reg/split_manifest.json').read_text())['splits']
found=[]
for folder,split in [('train1207','train'),('test1207','test')]:
    for p in sorted((project/'data'/folder).rglob('scene_meta.json')):
        m=json.loads(p.read_text())
        if m['scene_id'] not in ids[split]:
            continue
        s=(p.parents[3]/'terminal.log').read_text(errors='replace')
        if 're-entering flipped pose' not in s:
            continue
        (idx,j7),=re.findall(r'pose-review\] candidate=(\d+).*?dJ7_from_obs=([+-]?[.\d]+)deg',s)
        rows=[r for r in json.loads((p.parent/'refined_grasps.json').read_text()) if r['candidate_id']==m['scene_id']+':g'+idx]
        passing=[r for r in rows if r['validation_status']=='pass' or r['physical_grasp_success'] is True]
        native,=[r for r in passing if r['method']=='native_pipeline']
        taught,=[r for r in passing if r['method']=='manual_taught_full_route']
        rot=np.asarray(native['pose_base_asset'])[:3,:3].T @ np.asarray(taught['pose_base_asset'])[:3,:3]
        entry=dict(split=split,capture=p.parents[3].name,index=idx,initial_plan_j7_deg=float(j7),
                   rotation_change_deg=round(float(np.rad2deg(Rotation.from_matrix(rot).magnitude())),2),
                   native_id=native['variant_id'],taught_id=taught['variant_id'],
                   successful=taught['physical_grasp_success'])
        if split=='train':
            entry.update(native_weight=(1.5 if native['physical_grasp_success'] else 1)/len(passing),
                         taught_weight=(1.5 if taught['physical_grasp_success'] else 1)/len(passing))
        visual=[r for r in rows if r.get('measured_joints_rad') is not None]
        if len(visual)==1:
            entry['visual_j7_from_generation_deg']=round(float(np.rad2deg(visual[0]['measured_joints_rad'][6]-m['q_generation_start']['value_rad'][6])),2)
        found.append(entry)
print(json.dumps(found,indent=2))
