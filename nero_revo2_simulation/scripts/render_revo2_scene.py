"""Render live MuJoCo views, including the measured CPU grasp."""
from pathlib import Path
import sys
import cv2
import numpy as np
import mujoco as mj
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from sim_backend.scenes import SimSceneManager,FAMILIES
from sim_pipeline.physical_check import run_trial

def view(env,look=None,distance=1.,az=120,el=-22):
    cam = 'orbbec_wrist_cam'
    if look is not None:
        cam = mj.MjvCamera()
        mj.mjv_defaultCamera(cam)
        cam.lookat[:] = look
        cam.distance,cam.azimuth,cam.elevation = distance,az,el
    with mj.Renderer(env.model,540,960) as renderer:
        renderer.update_scene(env.data,camera=cam)
        return renderer.render().copy()

def panel(image,title):
    out = np.full((598,960,3),[23,33,47],np.uint8)
    out[:540] = image
    cv2.rectangle(out,(22,558),(28,582),(77,210,193),-1)
    cv2.putText(out,title,(46,579),cv2.FONT_HERSHEY_SIMPLEX,.8,(233,242,253),2,cv2.LINE_AA)
    return out

def main():
    env = SimSceneManager().build()
    env.advance(.4)
    tiles = [panel(view(env,[1.12,.6,1.04],1.15,108,-18),'01   Nero 7-DOF   /   Revo 2 right'),
             panel(view(env),'02   Orbbec   /   wrist RGB')]
    def capture(e):
        look = e.data.body('target').xpos+[0,0,.048]
        tiles.append(panel(view(e,look,.30,65,-12),'03   Power grasp   /   80 mm lift, 1 s hold'))
    if not run_trial(env,on_hold=capture)['success']:
        raise RuntimeError('Physical grasp failed')
    for i,fam in enumerate(FAMILIES[1:],4):
        env = SimSceneManager().build(fam)
        env.advance(.4)
        look = env.data.body('target').xpos+[0,0,.071]
        tiles.append(panel(view(env,look,.41,145,-33),f'{i:02d}   {fam}'))
    gap = np.full((598,12,3),12,np.uint8)
    rows = [np.hstack([tiles[i],gap,tiles[i+1],gap,tiles[i+2]]) for i in (0,3)]
    image = np.vstack([rows[0],np.full((12,rows[0].shape[1],3),12,np.uint8),rows[1]])
    out = ROOT/'outputs/revo2_overview.png' if len(sys.argv)==1 else Path(sys.argv[1])
    if not out.resolve().is_relative_to(ROOT):
        raise ValueError('Output must be inside the simulation project')
    out.parent.mkdir(exist_ok=True)
    if not cv2.imwrite(str(out),image[:,:,::-1]):
        raise OSError(out)
    print(out)

if __name__=='__main__':
    main()
