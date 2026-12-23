"""Collect separate simulated demonstrations on an exactly replayed observation."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim_backend import SimSceneManager
from sim_pipeline.common import dump
from sim_pipeline.fusion_nbv import fuse
from sim_pipeline.physical_check import check_points


def replay(folder):
    meta = json.loads((folder/"scene_meta.json").read_text())
    if meta["gripper_model"] != "revo2_right" or meta["data_domain"] != "mujoco_sim":
        raise ValueError("Only Revo 2 simulations can be replayed")
    family, obj, table, seed = meta["parent_scene_id"].split(":")[1:]
    env = SimSceneManager().build(family, int(seed), table=table, q_init=meta["q_init"], target_object=obj)
    try:
        env.advance(1.)
        f = fuse(env, meta["view_strategy"], camera_mode=meta.get("camera_mode","clean"),
                 noise_seed=meta["seed"], gate_mode=meta.get("gate_mode","proximity"))
        for key, pts in (("object_points",f.target_points_base), ("environment_points",f.environment_points_base)):
            if hashlib.sha256(np.asarray(pts,np.float32).tobytes()).hexdigest()!=meta[key]["sha256"]:
                raise ValueError("Unmatched replay cloud " + key)
        np.testing.assert_allclose(env.data.qpos[env.q_indices],meta["q_generation_start"]["value_rad"],rtol=0,atol=1e-8)
        np.testing.assert_allclose(env.T_link7_genx,meta["hand"]["T_link7_genx"],rtol=0,atol=1e-9)
        result=check_points(env, f.target_points_base, preset=meta["hand"]["preset"])
        return dict(result, scene_id=meta["scene_id"], parent_scene_id=meta["parent_scene_id"],
                    source="replayed_heuristic_lift_hold_release", object_sha256=meta["object_points"]["sha256"])
    finally:
        env.close()


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    for folder in sorted(args.root.glob("sim-*")):
        dest=args.output/(folder.name+".json")
        if dest.exists():
            continue
        result=replay(folder)
        dump(dest,result)
        print(folder.name,result["parent_scene_id"],result["success"],result.get("lift_m"),flush=True)
