import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation
from sim_backend import (NeroRevo2SimEnv,SimNeroRevo2Arm,SimWristCamera,
                         NeroRevo2IK,SimSceneManager)
from sim_backend.env import ASSETS, CAMERA, HOME_Q, transform
from sim_backend.scenes import FAMILIES
from sim_pipeline.physical_check import run_trial,plan
from sim_pipeline.genx_bridge import map_pose

REF = json.loads(Path(__file__).with_name('reference.json').read_text())
PACK = ASSETS/'x_grippers/revo2_right'

def test_arm_and_mimic():
    e = NeroRevo2SimEnv()
    m = e.model
    assert (m.nq,m.nv,m.nu,m.neq)==(18,18,13,5)
    for key,value in dict(base=e.T_world_base,plane=e.table_plane_base,
                          table=m.geom('tabletop').size,camera=m.cam_intrinsic[m.camera(CAMERA).id],
                          link=e.T_base_link7(),optical=e.T_base_camera_optical()).items():
        np.testing.assert_allclose(value,REF['arm'][key],atol=1e-12)
    arm = SimNeroRevo2Arm(e)
    q = [.84,.51,.41,.32,.23,.14]
    feedback = arm.set_hand_joints(q)
    np.testing.assert_allclose(feedback.q6,q,atol=.001)
    assert not feedback.holding and e.data.ncon==0
    robot = ET.parse(ASSETS.parent/'third_party/revo2_description/urdf/revo2_right_hand.urdf')
    for j in robot.findall('.//joint[mimic]'):
        mimic = j.find('mimic')
        expected = float(mimic.get('multiplier'))*e.data.joint(mimic.get('joint')).qpos[0]
        assert e.data.joint(j.get('name')).qpos[0]==pytest.approx(expected,abs=.0001)
    with pytest.raises(ValueError):
        arm.set_hand_joints([2]*6)
    arm.open_hand()
    assert np.isfinite(e.data.qvel).all() and np.max(abs(e.data.qvel))<.02

@pytest.mark.parametrize('frame',['link7','tcp','genx'])
def test_ik(frame):
    e = NeroRevo2SimEnv()
    arm = SimNeroRevo2Arm(e)
    arm.set_tcp_offset([.14,.05,-.01,.1,.2,.3])
    T = dict(link7=np.eye(4),tcp=e.T_link7_tcp,genx=e.T_link7_genx)[frame]
    goal = e.T_base_link7(HOME_Q+.05)@T
    q = NeroRevo2IK(e).solve(goal,frame=frame,first_feasible=True)
    np.testing.assert_allclose(e.T_base_link7(q)@T,goal,atol=.0005)

@pytest.mark.parametrize('seed',[0,37])
@pytest.mark.parametrize('family',FAMILIES)
def test_scene_reference(family,seed):
    e = SimSceneManager().build(family,seed)
    expected = REF[f'{family}/{seed}']
    assert set(e.object_names)==set(expected)
    for name,spec in expected.items():
        m = e.model
        np.testing.assert_allclose(e.data.joint(name+'_free').qpos,spec['pose'],atol=1e-12)
        assert m.body(name).mass.item()==spec['mass']
        ids = np.flatnonzero(m.geom_bodyid==m.body(name).id)
        assert len(ids)==len(spec['geoms'])
        for gid,ref in zip(ids,spec['geoms']):
            np.testing.assert_allclose(m.geom_size[gid],ref['size'])
            np.testing.assert_allclose(m.geom_friction[gid],ref['friction'])
            assert m.geom_condim[gid]==ref['condim']
    assert e.get_body_surface_points_base('target',128).shape==(128,3)

def test_camera_noise_and_deprojection():
    e = SimSceneManager().build()
    e.advance(.4)
    with SimWristCamera(e) as cam:
        f = cam.read()
        assert f.rgb.shape==(720,1280,3) and f.depth_m.shape==(720,1280)
        mask = f.seg_body_ids==e.model.body('target').id
        p = cam.deproject_points_base(f.depth_m,mask)
        assert len(p)>1000
        assert np.linalg.norm(p.mean(0)-e.body_position_base('target'))<.03
    with SimWristCamera(e,mode='noisy_orbbec') as cam:
        noisy = cam.read()
        assert np.array_equal(f.seg_body_ids,noisy.seg_body_ids)
        assert np.std((f.depth_m-noisy.depth_m)[mask])>0
    assert not e.check_hand_contact('target')
    assert not e.check_lift_hold_success('target',e.body_position_base('target')[2])
    bad = np.eye(4)
    bad[:3,:3] = np.diag([1,-1,-1])
    bad[:3,3] = [-.4,.06,.02]
    assert plan(e,[bad]) is None

def test_assets_and_frames():
    cfg = json.loads((PACK/'config.json').read_text())
    assert cfg['type']=='revolute_3f' and cfg['symmetric'] is False
    robot = ET.parse(PACK/'gripper.urdf')
    assert set(cfg['links'])=={l.get('name') for l in robot.findall('link')}
    assert all((PACK/m.get('filename')).is_file() for m in robot.iter('mesh'))
    for name in ['vis','coll']:
        mesh = trimesh.load(PACK/f'{name}_mesh.obj',force='mesh')
        assert len(mesh.faces)>1000
        if name=='vis':
            np.testing.assert_allclose(mesh.bounds,cfg['bbox'],atol=1e-7)
    e = NeroRevo2SimEnv()
    link = e.T_base_link7()
    genx = link@e.T_link7_genx
    a,b = map_pose(e,genx)
    np.testing.assert_allclose(a,link,atol=1e-12)
    np.testing.assert_allclose(b,e.T_base_tcp(),atol=1e-12)
    for key in ('open','close'):
        angles = cfg[key].copy()
        assert list(angles)==[e.model.actuator(i).name for i in e.hand_controls]
        frames = {'world':genx}
        joints = robot.findall('joint')
        for j in [joints[-1],*joints[:-1]]:
            origin = j.find('origin')
            xyz,rpy = [np.fromstring(origin.get(k),sep=' ') for k in ('xyz','rpy')]
            T = frames[j.find('parent').get('link')]@transform(xyz,Rotation.from_euler('xyz',rpy).as_matrix())
            if j.get('type')!='fixed':
                mimic = j.find('mimic')
                name = j.get('name')
                if mimic is not None:
                    angles[name] = float(mimic.get('multiplier'))*angles[mimic.get('joint')]
                axis = np.fromstring(j.find('axis').get('xyz'),sep=' ')
                T[:3,:3] = T[:3,:3]@Rotation.from_rotvec(angles[name]*axis).as_matrix()
                e.data.joint(name).qpos[0] = angles[name]
            frames[j.find('child').get('link')] = T
        mj.mj_forward(e.model,e.data)
        for n,T in frames.items():
            if n=='world':
                continue
            pose = e.data.site(n[:-5]) if n.endswith('_tip_link') else e.data.body(n)
            np.testing.assert_allclose(e.T_base_world@transform(pose.xpos,pose.xmat),T,atol=1e-9)

@pytest.mark.parametrize('family,preset',[(f,'power') for f in FAMILIES]+[('single_clear','pinch')])
def test_p0_physical_lift_and_release(family,preset):
    e = SimSceneManager().build(family,0)
    assert e.model.joint('target_free').type.item()==mj.mjtJoint.mjJNT_FREE
    assert all(t==mj.mjtEq.mjEQ_JOINT for t in e.model.eq_type)
    result = run_trial(e,preset=preset)
    print(family,preset,result.get('lift_m'),result.get('hold_report'))
    assert result['contact'] and result['forces_N']['thumb']>.01
    assert result['hold'] and result['hold_report']['samples']==501
    assert result['lift_m']==pytest.approx(.08,abs=.003)
    assert result['released'] and result['success']
    assert abs(result['release_z_m']-result['initial_z_m'])<.002
    assert not e.contact_partners(e.model.body('target').id)&e.finger_ids
