"""Train an offline Revo 2 pose Adapter on trusted demonstrations and guided states."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent)]
from sim_pipeline.gpu_worker import load_revo_genx
from sim_pipeline.genx_bridge import topdown_tcp,model_root
from sim_pipeline.revo_contact import contact_features
from genx_adapter.data import FEATURES
from genx_adapter.model import AdapterConfig, ConditionalResMLP, load_adapter
from genx_adapter.obs_features import compute_z_obs, OBS_FEATURES_SPEC
from genx_adapter.scripts.audit_compact import centered_points
from genx_adapter.train_stage1 import correction_target, minimum_correction_step

SCHEMA = dict(FEATURES, version="stage1-1201", scene_dim=596,
              scene_fields=FEATURES["scene_fields"] + [["z_obs",45]], z_obs=OBS_FEATURES_SPEC)


def read_pair(folder, demonstration):
    m = json.loads((folder/"scene_meta.json").read_text())
    demo = json.loads(demonstration.read_text())
    if (m["gripper_model"] != "revo2_right" or m["hand"]["model"] != "revo2_right"
            or demo["scene_id"] != m["scene_id"] or demo["parent_scene_id"] != m["parent_scene_id"]
            or m["pose_frame"] != "base_link" or m["units"]["length"] != "m"
            or m["units"]["joints"] != "rad" or m["hand"]["preset"] != demo["preset"]
            or demo["object_sha256"] != m["object_points"]["sha256"]):
        raise ValueError("Hand, frames or demonstration mismatch")
    if demo["preset"] != "power":
        raise ValueError("Only fixed power demonstrations are supported")
    if m["data_domain"] == "mujoco_sim":
        if demo.get("source") != "replayed_heuristic_lift_hold_release":
            raise ValueError("Expected independent simulated demonstration")
        if not all(demo.get(k) is True for k in ("success", "hold", "contact", "released")):
            return None
    elif m["data_domain"] == "real":
        if demo.get("source") != "operator_verified_revo2" or demo.get("success") is not True:
            raise ValueError("Real positive labels require operator confirmation")
    else:
        raise ValueError("Unknown domain")
    from sim_backend.env import as_transform
    as_transform(demo["measured_T_base_genx"])
    for field, n in ((m["q_generation_start"]["value_rad"],7), (demo["close_q6"],6),
                     (demo["hold_q6"],6), (demo["preclose_q7"],7)):
        if np.shape(field) != (n,) or not np.isfinite(field).all():
            raise ValueError("Malformed joint feedback")
    model = m["genx_model"]
    if (model["generator"] != "E0" or model["identity"]["gripper"] != "revo2_right"
            or model.get("checkpoint") is not None or model.get("strength", 0) != 0
            or not 0 < model["guidance_scale"] < float("inf")):
        raise ValueError("Expected frozen J15 rollout without an Adapter")
    arrays = []
    for key in ("object_points","environment_points"):
        cloud = np.load(folder/(key+".npy"),allow_pickle=False)
        if sha256(cloud.tobytes()).hexdigest() != m[key]["sha256"]:
            raise ValueError("Cloud hash mismatch")
        arrays.append(cloud)
    desc = m["denoising_trace"]
    path = folder/desc["path"]
    if sha256(path.read_bytes()).hexdigest() != desc["sha256"]:
        raise ValueError("Trace hash mismatch")
    with np.load(path,allow_pickle=False) as src:
        trace = {k:src[k] for k in src.files}
    expected = (model["passes"],20,model["count"],6)
    if (any(trace[k].shape!=expected for k in ("x_t","eps_base","eps_applied"))
            or trace["observation"].shape != (*expected[:3],512)
            or not all(np.isfinite(v).all() for k,v in trace.items() if k!="scene_id")):
        raise ValueError("Invalid states or sampler indexing")
    if (str(trace["scene_id"]) != m["scene_id"] or trace["geometry"].shape != (39,)
            or not np.array_equal(trace["steps"],np.tile(np.arange(19,-1,-1),(model["passes"],1)))):
        raise ValueError("Trace layout mismatch")
    params = model["guidance_parameters"]
    active = (trace["steps"] >= params["s_min"]) & (trace["steps"] <= params["s_max"])
    if (not active.any() or not np.array_equal(trace["eps_base"][~active], trace["eps_applied"][~active])
            or np.array_equal(trace["eps_base"][active], trace["eps_applied"][active])):
        raise ValueError("No verified J15 correction or unexpected off-schedule updates")
    return m, demo, trace, *arrays


def cache(g, net, pair):
    m,d,t,obj,env = pair
    T = np.asarray(m["T_base_genx_centered_camera"])
    n = np.asarray(m["table_plane_base"])
    z = compute_z_obs(obj,env,T[:3,3],n[:3],-n[3])
    pose = np.linalg.inv(T) @ d["measured_T_base_genx"]
    points = centered_points(obj,T)
    if sha256(points.tobytes()).hexdigest()!=m["genx_model"]["model_centered_points_sha256"]:
        raise ValueError("Not the original model input")
    scene = SimpleNamespace(scene_id=m["scene_id"],points=torch.from_numpy(points)[None],
                            poses=torch.tensor(pose[None],dtype=torch.float32),
                            geometry=torch.tensor(np.r_[t["geometry"],z],dtype=torch.float32))
    (clean,obs,cond),_ = g.prepare_scene(scene,net,m["seed"],m["genx_model"]["count"])
    # Match each saved rollout to its original object embedding, including later sampler passes.
    steps = t["steps"][:,:,None].repeat(t["x_t"].shape[2],axis=2)
    # x_t precedes this step's guidance. Only use states downstream of an actual update.
    changed = np.any(t["eps_base"] != t["eps_applied"], axis=-1)
    influenced = np.zeros_like(changed)
    influenced[:, 1:] = np.logical_or.accumulate(changed[:, :-1], axis=1)
    mask = (steps >= minimum_correction_step(g,.15)) & influenced
    if not mask.any():
        raise ValueError("No guided states")
    x, base, visual, ts = [torch.as_tensor(arr[mask],device=g.device) for arr in
                            (t["x_t"],t["eps_base"],t["observation"],steps)]
    with torch.no_grad():
        target = correction_target(x,clean.expand_as(x),base,g.pos.alphas_cumprod.to(g.device)[ts],
                                   g.rot.alphas_cumprod.to(g.device)[ts],5.)
    cond_roll = torch.cat([visual,cond[:,512:].expand(len(x),-1)],1)
    return clean,obs,cond,(x,base,ts,cond_roll,target)


def pack(rows):
    """Cache once per fold. Keep scene sampling uniform across different rollout budgets."""
    clean, obs, cond = [torch.cat(block) for block in zip(*(row[:3] for row in rows))]
    rollout = tuple(torch.cat(col) for col in zip(*(row[3] for row in rows)))
    sizes = [len(row[3][0]) for row in rows]
    common_size = sizes[0] if len(set(sizes)) == 1 else None
    lengths = torch.tensor(sizes, device=clean.device)
    return clean, obs, cond, rollout, lengths, lengths.cumsum(0) - lengths, common_size


def batches(g, data, batch_size, rng):
    def pick(n):
        return torch.randint(n,(batch_size,),generator=rng,device=g.device)
    clean, obs, cond, rollout, lengths, starts, common_size = data
    ids = pick(len(clean))
    target = clean[ids]
    clean_batch = g.training_batch(target, obs[ids], cond[ids], pick(20),
                                   torch.randn(target.shape,device=g.device,generator=rng))
    if common_size is not None:
        # Preserve the pilot RNG sequence for uniform capture budgets.
        choices = starts[ids] + pick(common_size)
    else:
        frac = torch.rand(batch_size,device=g.device,generator=rng)
        choices = starts[ids] + (frac * lengths[ids]).long()
    return clean_batch, tuple(col[choices] for col in rollout)


def objective(net,batch):
    def mse(data):
        return (net(*data[:4])-data[4]).square().mean()
    return mse(batch[0])+.2*mse(batch[1])


def contact_profile(pairs):
    # Convert angular deviations of the table normal to length using a 50 mm lever arm.
    scale = .05
    feats = []
    for m,d,_,obj,_ in pairs:
        plane = np.asarray(m["table_plane_base"])
        center = topdown_tcp(obj,plane,0.)[:3,3]
        feats.append(contact_features(d["measured_T_base_genx"],center,plane,scale))
    return dict(hand="revo2_right",preset="power",normal_scale_m=scale,
                mean=np.mean(feats,axis=0).tolist(),training_scenes=[p[0]["scene_id"] for p in pairs])


def train(args):
    torch.manual_seed(args.seed)
    manifest=json.loads(args.split.read_text())
    pairs = {"train":[], "val":[]}
    seen = {}
    used = []
    for row in manifest:
        fold=row["split"]
        pair=read_pair(args.split.parent/row["scene"], args.split.parent/row["demo"])
        if pair is None:
            continue
        m=pair[0]
        for key in (m["parent_scene_id"],m["object_points"]["sha256"]):
            if seen.setdefault(key,fold)!=fold:
                raise ValueError("Source leaked across folds")
        pairs[fold].append(pair)
        used.append([m["scene_id"],fold,m["data_domain"]])
    if not all(pairs.values()):
        raise ValueError("Need successful examples in both folds")
    m=pairs["train"][0][0]
    local = dict(m["genx_model"],genx_root=str(model_root()),adapter_root=str(ROOT.parent/"genx_adapter"))
    g,_,hand,_,_=load_revo_genx(local)
    net=ConditionalResMLP(AdapterConfig(scene_dim=596)).to(g.device)
    data={}
    for fold, samples in pairs.items():
        for m,*_ in samples:
            if m["genx_model"]["identity"] != hand:
                raise ValueError("Hand or frozen model mismatch")
        data[fold] = pack([cache(g,net,pair) for pair in samples])
        print(fold, "positive scenes", len(samples), "guided states", len(data[fold][3][0]), flush=True)
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/"contact.json").write_text(json.dumps(contact_profile(pairs["train"]),indent=2))
    optimizer=torch.optim.AdamW(net.parameters(),lr=args.lr)
    rng=torch.Generator(device=g.device).manual_seed(args.seed)
    val=batches(g,data["val"],512,rng)
    best=float("inf")
    history=[]
    for epoch in range(args.epochs+1):
        if epoch:
            net.train()
            for _ in range(8):
                loss=objective(net,batches(g,data["train"],64,rng))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
        net.eval()
        with torch.no_grad():
            score=objective(net,val).item()
        history.append(dict(epoch=epoch,val=score))
        if score<best:
            best=score
            net.save(args.out/"best.pt",dict(genx=hand,features=SCHEMA,epoch=epoch,val=best,
                     split_sha256=sha256(args.split.read_bytes()).hexdigest(),sources=used,
                     method="stage1_clean_and_guided_correction",seed=args.seed,lr=args.lr,
                     hand_preset="power", target="wrist_se3", guided_weight=.2))
        print(epoch,score,flush=True)
    (args.out/"curve.json").write_text(json.dumps(history,indent=2,allow_nan=False))
    _,info=load_adapter(args.out/"best.pt",expected_genx=hand)
    print("selected",info["epoch"],best)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--lr",type=float,default=2e-4)
    p.add_argument("--seed",type=int,default=101)
    train(p.parse_args())
