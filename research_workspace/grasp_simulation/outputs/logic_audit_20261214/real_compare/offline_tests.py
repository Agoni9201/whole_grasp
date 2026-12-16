"""Run with the simulation interpreter from whole_grasp_latest, with local LFS pointer checkout."""
import sys, types, pytest, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
def blocked(*a,**k):raise AssertionError('hardware/network disabled')
sdk=types.ModuleType("pyAgxArm")
sdk.create_agx_arm_config=sdk.AgxArmFactory=blocked
sys.modules["pyAgxArm"]=sdk
urllib.request.urlopen=blocked
euler=types.ModuleType("transforms3d.euler")
euler.euler2mat=blocked
sys.modules[euler.__name__]=euler
xml = types.ModuleType("graspnetAPI.utils.xmlhandler")
xml.xmlReader=blocked
sys.modules[xml.__name__]=xml
from tempfile import TemporaryDirectory
from real_nero_grasp import graspgenx_integration as genx
import hashlib
tmp = TemporaryDirectory()
root = Path(tmp.name)
(root/'models').symlink_to(Path.cwd()/'models')
(root/'tools').symlink_to(Path.cwd()/'tools')
(root/'graspnet-baseline').symlink_to(Path.cwd()/'graspnet-baseline')
assets = Path('third_party/GraspGenX/assets/x_grippers/nero_2f_100')
(root/assets).mkdir(parents=True)
for name in ['gripper.urdf','coll_mesh.obj','vis_mesh.obj']:
    src=Path.cwd()/assets/name
    if name.endswith('.obj'):
        lfs=src.read_text().splitlines()[1].split(':')[1]
        src=Path.cwd().parent/'whole-grasp'/assets/name
        assert hashlib.sha256(src.read_bytes()).hexdigest()==lfs
        print('matched LFS',name,lfs)
    (root/assets/name).symlink_to(src)
genx.PROJECT_ROOT=root
orig=genx.graspgenx_worker_launch
def launch(args,*a):
    import copy
    args=copy.copy(args)
    args.graspgenx_python=sys.executable
    return orig(args,*a)
genx.graspgenx_worker_launch=launch
# Workers are mocked by the tests. Fail on direct launches of the inference script.
def forbid_worker(event, args):
    if event == 'subprocess.Popen' and "run_graspgenx_worker.py" in str(args[1]):
        raise AssertionError("no real worker in offline review")
sys.addaudithook(forbid_worker)
raise SystemExit(pytest.main(['-p','no:cacheprovider','-q','--tb=short']+['tests/test_'+f+'.py' for f in 'clear_fail_closed_flow clear_largest_visible_fallback post_clear_appearance genx_adapter_deployment occlusion_guided_grasp graspgenx_mainflow grasp_close_pose_gate'.split()]+['tests/test_probabilistic_nbv_selector.py::test_sim_workflow_restarts_observation_from_fresh_capture_after_clear']))
