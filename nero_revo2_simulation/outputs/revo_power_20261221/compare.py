"""Paired Revo 2 development runs. Run from the simulation root with PYTHONPATH=."""
from pathlib import Path
import json
import sys
from hashlib import sha256
from sim_pipeline.closed_loop import run_trial
from sim_pipeline.common import dump

D = Path(__file__).parent
B = D.parent/'revo_review_20261221'
PROF = B/'pilot/contact.json'
PILOT = B/'pilot/best.pt'
def digest(p):
    return sha256(p.read_bytes()).hexdigest()

def trial(fam, obj, scene, seed, name, ckpt, power, old=None, strategy="evidence_nbv"):
    path=old or D/f'{fam}_{obj}_{scene}_{name}.json'
    if not path.exists():
        assert old is None
        result=run_trial(fam,scene,target_object=obj,seed=seed, strategy=strategy,
            generator="E2" if ckpt else "E0", checkpoint=ckpt, guidance_scale=3., strength=.5,
            count=32,passes=2,topk=16,revo_contact_profile=PROF,revo_power_support=PROF if power else None)
        dump(path,result)
    r=json.loads(path.read_text())
    m=r["model"]
    assert r["parent_scene_id"]==f"mujoco:{fam}:{obj}:tilted:{scene}" and r["strategy"]==strategy
    assert r["hand"]["preset"]=="power" and m["identity"]["gripper"]=="revo2_right"
    assert m["revo_contact_profile_sha256"]==digest(PROF)
    assert m["checkpoint_sha256"]==(digest(ckpt) if ckpt else None)
    assert m["guidance_energy"]["support_mode"]==("power_center" if power else "jaws")
    assert m["seed"]==seed and (m["count"],m["passes"],m["topk"])==(32,2,16)
    if power:
        assert m["revo_support"]["profile_sha256"]==digest(PROF)
    if r["trial_success"]:
        assert r["refined_grasps"][0]["hold_trace"]["samples"]==501
    print("RESULT",fam,obj,scene,name,r["executed"],r["trial_success"],
        r["refined_grasps"][0]["failure_category"] if r["refined_grasps"] else "no_plan",flush=True)
    return (m["model_centered_points_sha256"],m["initial_noise_sha256"],r["q_generation_start"],
            r["table_plane_base"],m["guidance_parameters"],m["guidance_step"],r["hand"]["close_command_q"])

def support():
    for obj in ["box","apple","bottle","tomato"]:
        a=trial("single_clear",obj,3,102,"pilot",PILOT,False,B/"fresh"/f"{obj}_revo.json")
        b=trial("single_clear",obj,3,102,"power",PILOT,True)
        assert a==b
    assert trial("single_side_occluded","box",4,103,"pilot",PILOT,False,B/"side.json")==trial(
        "single_side_occluded","box",4,103,"power",PILOT,True,D/"side_power.json")
    for fam,obj in [("clutter_multi","apple"),("single_side_occluded","bottle"),("clutter_multi","box")]:
        assert trial(fam,obj,7,107,"pilot",PILOT,False)==trial(fam,obj,7,107,"power",PILOT,True)

if __name__=="__main__":
    support()
