"""Isolate the real selector's nested inference function without starting the robot or inference worker."""
import sys, runpy
from pathlib import Path
from types import SimpleNamespace, FunctionType, CodeType
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
root=Path(__file__).resolve().parents[3]/"whole_grasp_latest"
sys.path.insert(0,str(root))
from real_nero_grasp import cli
from real_nero_grasp.probabilistic_nbv import selector, evaluate_task_gain, GenXPotentialAdapter
scene=runpy.run_path(str(root/"tests/test_probabilistic_nbv_task_gain.py"))['_symmetric_scene']
v,target,cams,intr=scene()
fn=selector.run_probabilistic_nbv_active_view
code=next(c for c in fn.__code__.co_consts if isinstance(c,CodeType) and c.co_name=="infer")
def cell(x):
    return (lambda: x).__closure__[0]
def no_launch(*a):
    raise AssertionError("No subprocess expected")
def audit(event,args):
    if event=="subprocess.Popen":
        no_launch()
sys.addaudithook(audit)
with TemporaryDirectory() as folder:
    for mode in ["B1","B2","B3_global","B3_local","Ours"]:
        with patch.object(sys,"argv",["main.py","--calib-json","offline.json","--phase","grasp","--grasp-generator","graspgenx",
            "--graspgenx-python",sys.executable,"--active-view","--active-view-strategy","probabilistic_nbv","--genx-adapter-model",mode]):
            args=cli.parse_args()
        _,cfg,_=selector._options(args)
        result=SimpleNamespace(T_base_camera=np.eye(4),target_cloud=SimpleNamespace(points=np.random.default_rng(1).normal(size=(256,3))*.01))
        values=dict(result=result,grasp_pose=np.eye(4),args=args,run_dir=Path(folder),hooks=SimpleNamespace(transform_cloud=lambda cloud,T:cloud))
        infer=FunctionType(code,fn.__globals__,closure=tuple(cell(values[k]) for k in code.co_freevars))
        potential=GenXPotentialAdapter(infer,args=args)
        rep=evaluate_task_gain(cams,v,target,intr,genx_adapter=potential,observation_T_base_cam=np.eye(4),
            scene_key=mode,grasp_enabled=cfg.grasp_enabled,grasp_lambda=cfg.grasp_lambda,resolution_wh=(64,36))
        print(mode,rep.grasp_status,rep.grasp_reason,'calls',potential.call_count,'gains',[(s.geometry_gain,s.grasp_gain) for s in rep.ranked_scores])
        assert "Adapter requires a measured scene and joint feedback" in rep.grasp_reason
        assert all(s.grasp_gain==0 for s in rep.ranked_scores)

