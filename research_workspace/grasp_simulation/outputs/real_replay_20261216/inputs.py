"""Read only the two collections. No planning, SDK or model execution."""
from pathlib import Path
import json, sys, hashlib
import numpy as np

here = Path(__file__).resolve().parent
project = here.parents[2]
sys.path[:0] = [str(project), str(project/'grasp_simulation')]
from genx_adapter.data import scene_inputs
from genx_adapter.scripts.audit_compact import read_pose, load_chain
from sim_pipeline.common import ASSET_TCP, DEFAULT_IK_URDF
legacy = project/'data/genx_adapter_table_only'
compact = project/'data/sim_evidence_nbv_real_20261209'
ck = project/'genx_adapter/outputs/stage1_1207_reg/best.pt'
urdf = Path(DEFAULT_IK_URDF)
chain = load_chain(urdf,'base_link','link7')
limits = np.asarray([j[3:] for j in chain])
def read(p):
    return json.loads(p.read_text())
def digest(value):
    return hashlib.sha256(value).hexdigest()
def check_cloud(x):
    assert x.ndim == 2 and x.shape[1] == 3 and len(x) > 0 and np.isfinite(x).all()
    return x
def load(p):
    m=read(p)
    if p.name=='scene_meta.json':
        assert m['training_complete'] and m['gripper_model']=='nero_2f_100'
        assert digest(urdf.read_bytes()) == m['configuration_files']['ik_urdf']['sha256']
        _,clouds,_,_=scene_inputs({k:(p.parent/k).read_bytes() for k in
            ('scene_meta.json','object_points.npy','environment_points.npy')},project/'whole-grasp')
        obj,env=clouds['object_points'],clouds['environment_points']
        camera=read_pose(m['T_base_camera'])
        worker=camera@read_pose(m['genx_model']['T_camera_model_frame'])
        plane=np.array(m['configuration']['table_plane'])
        np.testing.assert_allclose(np.linalg.inv(worker)[2],plane,atol=1e-9,rtol=0)
        origin=np.asarray(m['genx_model']['model_input_origin_camera_m'])
        shift=np.eye(4)
        shift[:3,3]=origin
        centered=read_pose(m['T_base_genx_centered_camera'])
        np.testing.assert_allclose(centered,worker@shift,atol=1e-9,rtol=0)
        np.testing.assert_allclose(ASSET_TCP,read_pose(m['T_genx_asset_tcp']),atol=1e-8,rtol=0)
        np.testing.assert_allclose(m['configuration']['tcp_offset'],[.165,0,-.025,0,0,0])
        state=m['q_generation_start']
        margin=m['required_table_clearance_m']
    else:
        assert m['gripper_name']=='nero_2f_100' and 'T_table_camera' not in m
        camera=read_pose(m['T_base_camera'])
        proposal=check_cloud(np.load(p.parent/'proposal_camera.npy',allow_pickle=False))
        obj=(proposal@camera[:3,:3].T+camera[:3,3]).astype(np.float32)
        env=np.load(p.parent/'adapter_environment_base.npy',allow_pickle=False)
        state=read(p.parent/'generation_state.json')['q_generation_start']
        origin=proposal.mean(axis=0)
        centered=camera.copy()
        centered[:3,3]+=camera[:3,:3]@origin
        plane=np.array([0,0,1,-m['table_z']])
        margin=m['table_margin']
    q=np.asarray(state['value_rad'])
    assert state['status']=='available' and q.shape==(7,) and np.all((q>=limits[:,0]) & (q<=limits[:,1]))
    return check_cloud(obj),check_cloud(env),q,plane,camera,centered,origin,margin
