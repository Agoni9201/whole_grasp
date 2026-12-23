"""Offline integrity and paired physical outcome summary, no GPU runs."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import csv
import json
import torch
from scripts.train_revo_adapter import load_adapter, read_pair

D=Path(__file__).parent
B=D.parent/"revo_review_20261221"
def read(p):
    return json.loads(p.read_text())
def digest(p):
    return sha256(p.read_bytes()).hexdigest()

pilot,meta=load_adapter(B/"pilot/best.pt")
parity,_=load_adapter(D/"parity/best.pt")
assert all(torch.equal(pilot.state_dict()[k],v) for k,v in parity.state_dict().items())
net,info=load_adapter(D/"expanded/best.pt",expected_genx=meta["genx"])
assert info["hand_preset"]=="power" and info["target"]=="wrist_se3"
assert net.config.pose_dim==6 and net.config.scene_dim==596 and info["guided_weight"]==.2
assert info["split_sha256"]==digest(D/"split.json")
assert min(read(D/"expanded/curve.json"),key=lambda x:x['val']) == dict(epoch=info['epoch'],val=info['val'])
folds={}
parents=set()
for row in read(D/"split.json"):
    m,positive,*_=read_pair(D/row['scene'],D/row['demo'])
    assert m["parent_scene_id"] not in parents and positive["hold_report"]["samples"]==501
    parents.add(m["parent_scene_id"])
    folds[m["scene_id"]]=row["split"]
assert Counter(folds.values())==dict(train=11,val=11)
assert {s:f for s,f,domain in info['sources'] if domain=="mujoco_sim"}==folds
assert set(read(D/"expanded/contact.json")['training_scenes'])=={s for s in folds if folds[s]=='train'}
assert all(folds[s]=='train' for s in read(B/"pilot/contact.json")['training_scenes'])
print("11/11 train/val scenes. Pilot tensors identical. Expanded epoch",info['epoch'])
rows=[]
def check(kind,a,b):
    left,right=read(a),read(b)
    for k in ("parent_scene_id","q_generation_start","q_planning_start","table_plane_base","T_base_camera","hand","strategy","camera_mode","hold_pose","obstacle_layout"):
        assert left[k]==right[k],(a,b,k)
    for k in ("initial_noise_sha256","model_centered_points_sha256","guidance_step","guidance_parameters","identity","strength","residual_s_min","seed","count","passes","topk"):
        assert left['model'][k]==right['model'][k],(a,b,k)
    assert left['parent_scene_id'] not in parents
    for name,r,p in [('pilot',left,a),(kind,right,b)]:
        m=r['model']
        expected='power_center' if name=='power' else 'jaws'
        assert m["guidance_energy"]["support_mode"]==expected
        assert m["identity"]["gripper"]==m["adapter_trained_gripper"]=="revo2_right"
        assert r["hand"]["preset"]=="power" and m["revo_contact_profile_sha256"]==digest(B/"pilot/contact.json")
        assert m["checkpoint_sha256"]==digest(D/"expanded/best.pt" if name=="expanded" else B/"pilot/best.pt")
        if name=="power":
            assert m["revo_support"]["profile_sha256"]==m["revo_contact_profile_sha256"]
        v=(r["refined_grasps"] or [{}])[0]
        status="held" if r["trial_success"] else v.get("failure_category","no_plan")
        if r["trial_success"]:
            assert v["hold_trace"]["samples"]==501 and v["physical_grasp_success"] and r["executed"]
        forces=v.get('close_feedback',{}).get('target_forces_N',{})
        rows.append(dict(comparison=kind,scene=r['parent_scene_id'],method=name,status=status,
                         held=int(r["trial_success"]),thumb_N=forces.get('thumb'),
                         axial_mm=round(v["estimated_load_center_tcp_m"][0]*1000,2) if v else None,source=str(p)))
for obj in ('box','apple','bottle','tomato'):
    for k in ('power','expanded'):
        check(k,B/'fresh'/f'{obj}_revo.json',D/f'single_clear_{obj}_3_{k}.json')
check('power',B/'side.json',D/'side_power.json')
for f in ('clutter_multi_apple_7','clutter_multi_box_7','single_side_occluded_bottle_7'):
    check('power',D/(f+'_pilot.json'),D/(f+'_power.json'))
for obj in ('cup','potato'):
    for seed in (5,6):
        base=f'single_side_occluded_{obj}_{seed}_'
        check('expanded',D/(base+'pilot.json'),D/(base+'expanded.json'))
with (D/'results.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
for k in ('power','expanded'):
    for method in ('pilot',k):
        print(k,method,Counter(r["status"] for r in rows if r["comparison"]==k and r["method"]==method))
for k in ('three_layer','three_ranked'):
    e=read(D/(k+'.json'))['episodes'][0]
    x=e['decision_log'][0]['execution']
    assert e['vlm_api_calls']==0
    print(k,e['status'],x['candidate_id'],x['failure_reason'])
