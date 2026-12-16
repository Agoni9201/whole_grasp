"""Trace only the simulated control and CPU geometry. Replace CUDA sampling by geometry proposals."""
import sys, json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sim_backend import SimSceneManager
from sim_framework.active_bridge import ActivePerceptionBridge
from sim_framework.contracts import FrameworkConfig, ObservationArchive
from sim_framework.generators import GraspGenXAdapterGenerator, HeuristicAntipodalGenerator
from sim_pipeline.common import ADAPTER
from genx_adapter.energy_guidance import build_four_state_sdf, build_obstacle_sdf, OnlineGraspEnergy
from scripts.run_three_layer_benchmark import parse_args
args = parse_args()
print("default",args.nbv_mode,args.grasp_model,args.strength,args.guidance_scale)
calls = []
def standin(cmd, **kw):
    folder = Path(cmd[-1])
    req = json.loads((folder / "request.json").read_text())
    with np.load(folder/"points.npz") as saved:
        d = dict(saved)
    calls.append((d,req))
    print("adapter sampler request",len(calls),req['guidance_scale'],len(d['obj']),len(d['env']), sorted(d),flush=True)
    candidates = HeuristicAntipodalGenerator().generate(d['obj'],d['env'],req["table_plane_base"],req["T_base_camera"],req['q_generation_start'])
    assert len(candidates)>=req['count']
    c = candidates[:req['count']]
    req["standin_poses"]=np.array([x.pose_base_asset for x in c])
    np.savez(folder/"result.npz",poses=req["standin_poses"],scores=[x.score for x in c])
    for name in ["model.json","report.json"]:
        (folder/name).write_text("{}")
    return SimpleNamespace(returncode=0)
backend=GraspGenXAdapterGenerator(checkpoint=ADAPTER/"outputs/stage1_1207_reg/best.pt",
                 guidance_scale=3., strength=.5,count=16,topk=16,worker_runner=standin)
env=SimSceneManager().build("S2_Moderate_Blind",scene_seed=0,table="tilted")
try:
    env.advance(1.2)
    b=ActivePerceptionBridge(env,ObservationArchive.for_scene(env),config=FrameworkConfig(nbv_mode="adaptive",generator="adapter",max_side_views_target=1))
    orig=b._select_view
    def compare(obs,rd,mode):
        for testmode in ['adaptive','geometry_nbv']:
            _,ranked=b._view_ranking(obs,rd,testmode)
            _,_,sel=b._select_view_funnel(ranked,b.arm.get_joint_angles(),testmode)
            print(testmode,'top score',[(x['tilt_deg'],x['azimuth_deg'],round(x['total_gain'],2)) for x in ranked[:3]],'selected', {k:sel[k] for k in ['tilt_deg','azimuth_deg','geometry_gain','grasp_gain','grasp_share','nbv_grasp_status']})
        return orig(obs,rd,mode)
    b._select_view=compare
    fb,c=b.acquire_and_select(env.model.body("target").id,generator=backend)
    print('views added',fb.used_side_views,'regenerated',b.last_trace["views"][0]['regenerated'],'calls',len(calls))
finally:
    env.close()

# Compare gradients wrt the base-frame translation of a fixed pool of 16 poses.
poses = calls[0][1]["standin_poses"]
gradients=[]
for d,r in calls:
    plane=np.asarray(r["table_plane_base"])
    cameras=r.get("evidence_view_cameras",[])
    if cameras:
        views=[(d[f'view_{i}_env'],d[f'view_{i}_obj'],np.array(cam)) for i,cam in enumerate(cameras)]
        field=build_four_state_sdf(views=views,table_plane=plane)
    else:
        field=build_obstacle_sdf(d["env"], d["obj"],np.asarray(r["T_base_camera"]),plane,"cpu")
    world=np.asarray(r["T_base_genx_centered_camera"])
    energy=OnlineGraspEnergy.from_scene(Path(r['genx_root'])/'assets/x_grippers/nero_2f_100/coll_mesh.obj',
              d["obj"],world,plane,np.array(r["asset_tcp"]),r["pregrasp_offset_m"],r["required_table_clearance_m"],"cpu",obstacle_field=field)
    delta=torch.zeros((len(poses),3),requires_grad=True)
    base=torch.tensor(poses,dtype=torch.float32)
    base[:,:3,3]=base[:,:3,3]+delta
    local=torch.as_tensor(np.linalg.inv(world),dtype=torch.float32)@base
    terms=energy(local,field.penetration,return_terms=True)
    grad=[torch.autograd.grad(t.sum(),delta,retain_graph=True)[0].detach().numpy() for t in terms]
    gradients.append([*grad,sum(grad)])
    print('term means',[float(t.detach().mean()) for t in terms])
for name,first,second in zip(["table","obstacle","support","total"],*gradients):
    diff=np.linalg.norm(second-first,axis=1)
    print(name,'gradients changed (>1e-6)',int((diff>1e-6).sum()),'/',len(diff),'max_delta_norm',float(diff.max()))

