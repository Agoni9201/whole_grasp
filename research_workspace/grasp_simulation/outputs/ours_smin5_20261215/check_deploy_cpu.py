"""Offline deployment inference hook test using one recorded input, no robot runtime."""
from pathlib import Path
from types import SimpleNamespace
import sys,json
import numpy as np
import torch

here = Path(__file__).resolve().parent
project = here.parents[2]
deploy = project/'whole_grasp_latest'
sys.path.insert(0,str(deploy))
from tools.genx_adapter_inference import DenoisingAdapter
from genx_adapter.frozen_genx import FrozenGenX, WEIGHTS
from genx_adapter.scripts.audit_compact import read_pose,centered_points
from real_nero_grasp.paths import DEFAULT_IK_URDF

scene, = (project/'data/test1207/banana_20261202_214154/workflow').glob('*/scene_0001')
meta = json.loads((scene/'scene_meta.json').read_text())
root = project/'whole-grasp/third_party/GraspGenX'
genx = FrozenGenX(root,[meta],torch.device('cpu'))
release = root/'ext/graspgenx_checkpoints/release'
cfg = SimpleNamespace(eval=SimpleNamespace(**{folder+'_checkpoint':str(release/folder/file)
                                             for folder,file,_ in WEIGHTS.values()}))
camera = read_pose(meta['T_base_camera'])
centered = read_pose(meta['T_base_genx_centered_camera'])
origin = (np.linalg.inv(camera) @ centered)[:3,3]
points = centered_points(np.load(scene/'object_points.npy'),centered)
options = dict(ik_urdf=DEFAULT_IK_URDF,ik_base_link='base_link',ik_tip_link='link7',
               T_genx_asset_tcp=meta['T_genx_asset_tcp'])
request = dict(input_npy=str(scene/'object_points.npy'),gripper_name=meta['gripper_model'],
               T_base_camera=meta['T_base_camera'], opening_m=meta['opening_m'],table_z=meta['table_height_m'],
               table_margin=meta['required_table_clearance_m'], pregrasp_offset=meta['pregrasp_offset_m'])
genx.generator.num_grasps_per_object = 8
for model, strength in [('B1',0.),('Ours',.5),('B2',.5),('Ours',0.)]:
    request['adapter']=dict(options,model=model,lambda_position=strength,lambda_rotation=strength)
    worker = DenoisingAdapter(genx.generator,cfg,request,root,deploy/'genx_adapter')
    worker.set_scene(dict(q_generation_start=meta['q_generation_start'],
                          environment_base_path=scene/'environment_points.npy'))
    torch.manual_seed(42)
    results=[]
    with worker.installed(),torch.inference_mode():
        for _ in range(2):
            worker.begin_pass(origin,points)
            output, _, _ = genx.model.infer(dict(points=torch.from_numpy(points)[None],
                                                 sweep_volume_open_and_mid=genx.volume))
            results.append(output['grasps_pred'].clone())
    report=worker.metadata()
    if model=='B1':
        baseline = results
    if model=='Ours' and not strength:
        for a,b in zip(baseline,results):
            torch.testing.assert_close(a,b)
    assert report['applied_steps']==40
    assert report['guided_steps']==(0 if model=='B2' else 24)
    assert report['residual_steps']==(0 if not strength else 40 if model=='B2' else 30)
    print(model,strength,{k:report[k] for k in ['applied_steps','guided_steps','residual_steps']},
          report['passes'][0]['residual_timesteps'],flush=True)
