"""Audit stored paired guided candidates. Replay their single-view scores on today's simulation."""
from pathlib import Path
from types import SimpleNamespace
import sys,json,hashlib
import numpy as np
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
from sim_framework.active_bridge import ActivePerceptionBridge
from sim_framework.layout_loader import load_layout
from sim_framework.generators import _candidate
from sim_framework._grasp_probe import GraspProbe
from sim_pipeline.common import ASSET_TCP,ADAPTER
j=json.loads((root/"outputs/diag_multiview_nbv_evidence_ablation.json").read_text())
assert j["status"]=="complete"
assert hashlib.sha256((ADAPTER/"outputs/stage1_1207_reg/best.pt").read_bytes()).hexdigest()==j["settings"]["checkpoint_sha256"]["teacher_v2"]
grad_change=0
diff=[]
for run in j["runs"]:
    a,b=[run["methods"]["teacher_v2_"+s] for s in ('single','multi')]
    x,y=a['sampler_report'],b['sampler_report']
    assert all(x[k]==y[k] for k in ['seed','strength','guidance_scale','checkpoint_sha256','initial_noise_sha256','model_centered_points_sha256','T_base_camera','q_generation_start'])
    assert x['guidance_scale']>0 and len(x['guidance_gradient_norms'])==len(y['guidance_gradient_norms'])==12
    grad_change+=int(not np.allclose(x['guidance_gradient_norms'],y['guidance_gradient_norms']))
    for p,q in zip(a['candidates'],b['candidates'],strict=True):
        assert p['generator_index']==q['generator_index']
        diff.append(np.linalg.norm(np.subtract(p['pose_base_asset'],q['pose_base_asset'])[:3,3])*1000)
print('pairs with different recorded guidance update norm sequences',grad_change,'/',len(j['runs']))
print('same-index positions changed >1mm',sum(v>1 for v in diff),'/',len(diff),'median mm',np.median(diff))
for key in ['teacher_v2_single','teacher_v2_multi']:
    r=j["summaries"]["Overall"]["methods"][key]
    print(key,r['grasps'],r['effective_grasps'],r['effective_and_ik_reachable'],r['mujoco_collisions'],r['evidence_field_stats']['unknown_fraction'])
def score(b,obs,rows,mode):
    _,ranking=b._view_ranking(obs,SimpleNamespace(rows=rows),mode)
    first=ranking[0]
    _,_,selected=b._select_view_funnel(ranking,b.arm.get_joint_angles(),mode)
    return ((first["tilt_deg"],first["azimuth_deg"]),(selected.get("tilt_deg"),selected.get("azimuth_deg")),selected.get("grasp_share"))
for layout,ref in j["acquisitions"].items():
    path=root/ref["layout_file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest()==ref['layout_sha256']
    env=load_layout(path,scene_seed=0)
    try:
        env.advance(1.2)
        b=ActivePerceptionBridge(env)
        b._capture('initial')
        b._capture_view_anchor()
        obs=b.archive.build_instance_observation_from_archive(env.model.body('target').id)
        print(layout,"target counts (current/archive)",len(obs.target_points_base),ref['initial_target_points'],flush=True)
        assert np.allclose(b.archive.frames[0].T_base_camera,ref['views'][0]['T_base_camera'],atol=1e-6)
        # Today's depth/voxel pipeline can change the point counts. Use one identical current observation across all comparisons.
        print('raw pixels (current/archive)',int(obs.views[0].target_mask.sum()),ref['views'][0]['raw_target_points'])
        probe=GraspProbe(obs,env.table_plane_base,b.config)
        print('geometry (best, selected, share)',score(b,obs,[],'geometry_nbv'))
        for run in j['runs']:
            if run['layout']!=layout:continue
            top=sorted(run['methods']['teacher_v2_single']['candidates'],key=lambda r:-r['genx_score'])[:16]
            rows=[]
            for r in top:
                p=np.array(r['pose_base_asset'])
                c=_candidate('E2',r['generator_index'],p@ASSET_TCP,r['genx_score'],1,{},p)
                rows.append(probe.evaluate(c))
            print('guided replay',run['seed'],score(b,obs,rows,'adaptive'),flush=True)
    finally:
        env.close()

