"""Build both representations from the same right-hand URDF transforms."""
from pathlib import Path
import json
import shutil
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT/'third_party/revo2_description'
OUT = ROOT/'assets'
REF = ROOT.parent/'grasp_simulation/manipulator_grasp/assets'
PACK = OUT/'x_grippers/revo2_right'
URDF = ET.parse(SRC/'urdf/revo2_right_hand.urdf').getroot()
BASE = 'right_hand_base_link'
ACTIVE = [j.get('name') for j in URDF.findall('joint') if j.find('limit') is not None and j.find('mimic') is None]
LIMITS = [URDF.find(f"joint[@name='{name}']/limit") for name in ACTIVE]
CLOSE = [float(lim.get('upper')) for lim in LIMITS]
OPEN = [CLOSE[0], 0.10, 0.10, 0.10, 0.10, 0.10]
# GenX canonical origin in right_hand_base_link and coaxial flush mounting on nero_gripper_flange.
# MOUNT aligns hand +Z (fingers) -> link7 +X (coaxial with link7 flange),
# hand +X (palm/thumb) -> link7 +Y (away from Orbbec camera at -Y, matching real Nero + Revo 2),
# hand +Y -> link7 +Z.
CENTER = np.array([.058, .004, 0.])
TCP_Z_GENX = 0.090
MOUNT = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
POS = np.array([.038, 0., -.0235])
sub = ET.SubElement

def fmt(x):
    return ' '.join(map(str,x))

def vec(x):
    return np.fromstring(x, sep=' ')

def pose(e):
    o = e.find('origin')
    T = np.eye(4)
    T[:3,3] = vec(o.get('xyz'))
    T[:3,:3] = Rotation.from_euler('xyz', vec(o.get('rpy'))).as_matrix()
    return T

def attrs(T):
    return dict(pos=fmt(T[:3,3]),quat=fmt(Rotation.from_matrix(T[:3,:3]).as_quat()[[3,0,1,2]]))

def save(root,path):
    ET.indent(root)
    ET.ElementTree(root).write(path,encoding='utf-8',xml_declaration=True)

def geometry(q,kind):
    frames = {BASE:trimesh.transformations.translation_matrix(-CENTER)}
    for j in URDF.findall('joint'):
        T = frames[j.find('parent').get('link')] @ pose(j)
        if j.get('type')!='fixed':
            m = j.find('mimic')
            a = q[j.get('name')] if m is None else q[m.get('joint')]*float(m.get('multiplier'))+float(m.get('offset'))
            T = T @ trimesh.transformations.rotation_matrix(a,vec(j.find('axis').get('xyz')))
        frames[j.find('child').get('link')] = T
    parts = []
    for l in URDF.findall('link'):
        for v in l.findall(kind):
            mesh = trimesh.load(PACK/v.find('geometry/mesh').get('filename'))
            parts.append(mesh.apply_transform(frames[l.get('name')] @ pose(v)))
    return trimesh.util.concatenate(parts), frames

def envelope(frames):
    # Inner grasp region spanned by distal contact pads and fingertips.
    p = np.array([T[:3,3] for n,T in frames.items() if n.endswith(('_tip_link','_touch_link'))])
    return np.ptp(p,axis=0).tolist(), ((p.max(0)+p.min(0))/2).tolist()

def build():
    shutil.copytree(SRC/'meshes/revo2_right_hand',PACK/'meshes',dirs_exist_ok=True)
    for m in URDF.iter('mesh'):
        m.set('filename','meshes/'+Path(m.get('filename')).name)
    op,cl = [dict(zip(ACTIVE,q)) for q in (OPEN,CLOSE)]
    vis,frames = geometry(op,'visual')
    coll,_ = geometry(op,'collision')
    shut,_ = geometry(cl,'visual')
    _,mid = geometry(dict(zip(ACTIVE,np.mean([OPEN,CLOSE],axis=0))),'collision')
    vis.export(PACK/'vis_mesh.obj')
    coll.export(PACK/'coll_mesh.obj')
    points = {k:trimesh.sample.sample_surface(mesh,10500,seed=0)[0].tolist() for k,mesh in [('open',vis),('close',shut)]}
    (PACK/'points.json').write_text(json.dumps(points))
    # Open blue box: H_x in [0.024, 0.092] (between 4 open fingers at 0.030 and open thumb at 0.095).
    # Half-open yellow box: H_x in [0.028, 0.064], z_H in [0.065, 0.099] (strictly inside closing grip pocket).
    e, o = [0.068, 0.065, 0.050], [0.000, 0.0, 0.092]
    e2, o2 = [0.036, 0.050, 0.034], [-0.012, 0.0, 0.082]
    depth = max(T[2,3] for n,T in frames.items() if n.endswith('_tip_link'))
    cfg = dict(open=op,close=cl,fingertip=[0.,0.,depth],sweep_volume=dict(extents=e,offset=o,extents2=e2,offset2=o2),
               links=['world']+[l.get('name') for l in URDF.findall('link')],standoff=[0.,.005],
               bbox=vis.bounds.tolist(),symmetric=False,type='revolute_3f')
    (PACK/'config.json').write_text(json.dumps(cfg,indent=2))
    robot = ET.parse(REF/'agilex_nero/mjcf/nero7.xml').getroot()
    # Keep nero_gripper_flange (real circular flange bolted to link7) and remove only the 2-finger gripper base/jaws.
    for p in list(robot.iter()):
        for c in list(p):
            name = c.get('name', '')
            if (name in ('tcp', 'nero_gripper_base', 'nero_gripper_link1', 'nero_gripper_link2', 'nero_gripper')
                    or 'gripper_base' in str(c.attrib) or 'gripper_link' in str(c.attrib)
                    or 'gripper_joint' in str(c.attrib)):
                p.remove(c)
    flange = robot.find(".//body[@name='nero_link7']")
    mount = np.eye(4)
    mount[:3,:3],mount[:3,3] = MOUNT,POS
    genx_pose = mount @ trimesh.transformations.translation_matrix(CENTER)
    # ASSET_TCP = [[0, 0, -1, 0], [0, 1, 0, 0], [1, 0, 0, TCP_Z_GENX], [0, 0, 0, 1]]
    asset_tcp = np.array([[0., 0., -1., 0.], [0., 1., 0., 0.], [1., 0., 0., TCP_Z_GENX], [0., 0., 0., 1.]])
    tcp_pose = genx_pose @ asset_tcp
    sub(flange,'site',name='genx',size='.002',rgba='0 0 0 0',**attrs(genx_pose))
    sub(flange,'site',name='revo2_tcp',size='.002',rgba='0 0 0 0',**attrs(tcp_pose))
    sub(flange,'site',name='tcp',size='.002',rgba='0 0 0 0',**attrs(tcp_pose))
    bodies = {BASE:sub(flange,'body',name=BASE,gravcomp='1',**attrs(mount))}
    for j in URDF.findall('joint'):
        parent = bodies[j.find('parent').get('link')]
        child = j.find('child').get('link')
        if child.endswith('_tip_link'):
            sub(parent,'site',name=child[:-5],size='.002',rgba='0 0 0 0',**attrs(pose(j)))
            continue
        b = bodies[child] = sub(parent,'body',name=child,gravcomp='1',**attrs(pose(j)))
        if j.get('type')=='fixed':
            continue
        lim,m,name = j.find('limit'),j.find('mimic'),j.get('name')
        bounds = lim.get('lower')+' '+lim.get('upper')
        sub(b,'joint',name=name,axis=j.find('axis').get('xyz'),range=bounds,damping='.012',armature='.00015')
        if m is not None:
            sub(robot.find('equality'),'joint',joint1=name,joint2=m.get('joint'),polycoef=f"0 {m.get('multiplier')} 0 0 0",solref='.004 1',solimp='.99 .999 .001')
        else:
            force = max(float(lim.get('effort')), 4.0)
            sub(robot.find('actuator'),'position',joint=name,name=name,kp='8',kv='.20',ctrlrange=bounds,forcerange=f'-{force} {force}')
    meshes = set()
    for l in URDF.findall('link'):
        if l.get('name') not in bodies:
            continue
        b = bodies[l.get('name')]
        i = l.find('inertial')
        inertia = i.find('inertia')
        sub(b,'inertial',mass=i.find('mass').get('value'),pos=i.find('origin').get('xyz'),
            fullinertia=fmt(inertia.get('i'+k) for k in ('xx','yy','zz','xy','xz','yz')))
        for kind in ('visual','collision'):
            for v in l.findall(kind):
                path = v.find('geometry/mesh').get('filename')
                key = Path(path).stem
                if key not in meshes:
                    sub(robot.find('asset'),'mesh',name=key,file='../../x_grippers/revo2_right/'+path)
                    meshes.add(key)
                if kind=='visual':
                    color = '.12 .17 .21 1' if 'touch' in key or 'base_visual' in key else '.86 .90 .95 1'
                    options = dict(contype='0',conaffinity='0',group='2',rgba=color)
                else:
                    # No end-effector friction boost: fingers use the scene object protocol (1.0 / 0.005 / 0.001).
                    options = dict(contype='2',conaffinity='1',group='3',rgba='0 0 0 0',condim='6',friction='1.0 .005 .001',solref='.006 1')
                sub(b,'geom',type='mesh',mesh=key,**attrs(pose(v)),**options)
    save(robot,OUT/'agilex_nero/mjcf/nero7.xml')
    scene = ET.parse(REF/'scenes/scene_nero_base.xml').getroot()
    scene.remove(scene.find('contact'))
    save(scene,OUT/'scenes/scene_nero_revo2_base.xml')
    sub(URDF,'link',name='world')
    j = sub(URDF,'joint',name='world_to_revo2',type='fixed')
    sub(j,'parent',link='world')
    sub(j,'child',link=BASE)
    sub(j,'origin',xyz=fmt(-CENTER),rpy='0 0 0')
    save(URDF,PACK/'gripper.urdf')

if __name__=='__main__':
    build()
