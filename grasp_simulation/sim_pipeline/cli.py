"""Shared trial settings for experiment and capture entry points."""
import argparse
from pathlib import Path
import numpy as np
from sim_backend.env import HOME_Q
from sim_backend.scenes import FAMILIES, TARGET_OBJECTS
from .config_loader import DEFAULT_CONFIG_PATH, load_grasp_config
from .fusion_nbv import STRATEGIES


def joint_config(value):
    if value=="home":
        return HOME_Q.copy()
    if value=="alternate":
        q=HOME_Q.copy()
        q[0]-=.18
        return q
    try:
        q=np.array([float(i) for i in value.split(",")])
    except ValueError as e:
        raise argparse.ArgumentTypeError("Expected home, alternate, or seven comma-separated radians") from e
    if q.shape!=(7,):
        raise argparse.ArgumentTypeError("Expected seven joint angles")
    return q


def arguments(batch=False):
    pre=argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config",type=Path,default=DEFAULT_CONFIG_PATH)
    pre_args,_=pre.parse_known_args()
    cfg=load_grasp_config(pre_args.config)

    p=argparse.ArgumentParser()
    p.add_argument("--config",type=Path,default=pre_args.config,help="YAML config file (default config/grasp_config.yaml)")
    p.add_argument("--families" if batch else "--family",choices=FAMILIES,nargs="+" if batch else None,
                   default=["single_clear"] if batch else "single_clear")
    p.add_argument("--target-objects" if batch else "--target-object",choices=TARGET_OBJECTS,nargs="+" if batch else None,
                   default=["box"] if batch else "box")
    p.add_argument("--seeds" if batch else "--scene-seed",type=int,nargs="+" if batch else None,default=[0] if batch else 0)
    p.add_argument("--q-inits" if batch else "--q-init",type=joint_config,nargs="+" if batch else None,
                   default=[HOME_Q] if batch else HOME_Q)
    resolved=cfg["resolved_model"]
    p.add_argument("--strategy",choices=STRATEGIES,default="evidence_nbv")
    p.add_argument("--generator",choices=("E0","E2","E3","geometric_topdown"),default=resolved["closed_loop_generator"])
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--guidance-scale",type=float,default=resolved["guidance_scale"])
    p.add_argument("--strength",type=float,default=resolved["residual_strength"])
    p.add_argument("--count",type=int,default=cfg["count"])
    p.add_argument("--passes",type=int,default=cfg["passes"])
    p.add_argument("--topk",type=int,default=cfg["topk"])
    p.add_argument("--seed",type=int,default=cfg["seed"],help="paired diffusion and sensor noise seed")
    p.add_argument("--table",choices=("tilted","horizontal"),default="tilted")
    p.add_argument("--camera-mode",choices=("clean","noisy_orbbec"),default="clean")
    p.add_argument("--table-margin",type=float,default=cfg["table_margin_m"],help="minimum CAD-to-table clearance in meters (default -0.015 = -15mm)")
    p.add_argument("--filter-mode",choices=("table_only","full"),default=cfg["filter_mode"],
                   help="table_only: direct GenX + table filter + IK (matches real robot); full: also gate on obstacle/path collision")
    p.add_argument("--repair-budget",type=int,default=cfg["repair_budget"],help="post-hoc local repair attempts (0 = disabled, matches real robot)")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--obstacle-layout",type=Path, help="JSON with measured obstacle dimensions and offsets")
    p.add_argument("--hold-pose",choices=("hardware","lift_only"),default=cfg["hold_pose"])
    p.add_argument("--gate-mode",choices=("proximity","feedback"),default="proximity",help="hardware proximity gate or mandatory first feedback view")
    if not batch:
        p.add_argument("--preview",action="store_true",help="save stage previews and show interactive windows with --viewer")
        p.add_argument("--viz-dir",type=Path,help="write stage PNGs and geometry under DIR/scene_id")
        p.add_argument("--paired",action="store_true",help="3 view strategies x E0/E2 x guidance off/on")
        p.add_argument("--viewer",action="store_true",help="open interactive MuJoCo 3D visualization window")
        p.add_argument("--keep-open",action="store_true",help="keep MuJoCo viewer open after grasp finishes")
    return p.parse_args()
