"""Paired Stage 2 distillation from the locked online Teacher v2."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .dataset_1201 import load_1201_splits
from .energy_guidance import (GuidanceStep, ONLINE_GUIDANCE, OnlineGraspEnergy, clean_estimate,
                              guidance_descent, scene_folders)
from .frozen_genx import FrozenGenX, file_sha256
from .local_geometry import LocalGeometry, capture_geometry
from .model import ANCHOR_FEATURE_DIM, ANCHOR_PART_SIZES, load_adapter
from .train import optimizer_for
from .train_stage1 import cache_split, joint_loss, minimum_correction_step, noise_batch

TEACHER = ONLINE_GUIDANCE
TEACHER_STEP = GuidanceStep(TEACHER.eta_pos, TEACHER.eta_rot, TEACHER.clip_pos,
                            TEACHER.clip_rot, TEACHER.pivot_mode)


@dataclass
class GuideScene:
    clean: torch.Tensor
    failed: torch.Tensor
    observation: torch.Tensor
    condition: torch.Tensor
    energy: OnlineGraspEnergy
    geometry: LocalGeometry


class GuideBatch(NamedTuple):
    inputs: tuple[torch.Tensor, ...]
    eps_teacher: torch.Tensor
    features: torch.Tensor | None
    colliding: torch.Tensor


@torch.no_grad()
def first_inputs(genx, scene):
    from graspgenx.models.model_utils import convert_to_ptv3_pc_format

    g = genx.generator
    points = convert_to_ptv3_pc_format(scene.points.to(genx.device) * g.kappa, grid_size=g.grid_size)
    obj = g.object_encoder(points)
    obs = torch.cat((obj, g.gripper_encoder(genx.volume)), dim=-1)
    cond = torch.cat((obj, scene.geometry.to(genx.device)[None]), dim=-1)
    return genx.matrix_to_rt(scene.poses.to(genx.device), g.grasp_repr, g.kappa), obs, cond


@torch.no_grad()
def cache_guidance(genx, scenes, examples, folders, cfg, rng):
    guides = []
    start = 0
    for scene in scenes:
        folder = folders[scene.scene_id]
        meta = scene.meta
        env, obj, plane = capture_geometry(meta, folder)
        world = np.asarray(meta["T_base_genx_centered_camera"])
        mesh = Path(cfg.whole_grasp) / "third_party/GraspGenX/assets/x_grippers" / meta["gripper_model"] / "coll_mesh.obj"
        geometry = LocalGeometry.from_scene(env, obj, meta["T_base_camera"], world, plane,
                                            meta["T_genx_asset_tcp"], meta["pregrasp_offset_m"], genx.device)
        energy = OnlineGraspEnergy.from_scene(mesh, obj, world, plane, meta["T_genx_asset_tcp"],
                                             meta["pregrasp_offset_m"], meta["required_table_clearance_m"],
                                             genx.device, settings=TEACHER, obstacle_field=geometry.field)
        rows = json.loads((folder / "raw_grasps.json").read_text())
        failed = [row["pose_base_asset"] for row in rows if row["table"] == "fail"
                  or row["validation_status"] == "fail" or row["physical_grasp_success"] is False]
        stop = start + len(scene.a_targets)
        clean = examples.source[start:stop]
        raw = clean[:0]
        if failed:
            bases = np.asarray(failed)[rng.permutation(len(failed))[:16]]
            centered = np.linalg.inv(world) @ bases
            raw = genx.matrix_to_rt(torch.as_tensor(centered, device=genx.device, dtype=clean.dtype),
                                    genx.generator.grasp_repr, genx.generator.kappa)
        guides.append(GuideScene(clean, raw, examples.observation[start:start + 1],
                                 examples.condition[start:start + 1], energy, geometry))
        start = stop
    return guides


def mixed_poses(scene, size, rng):
    n_failed = size // 2 if len(scene.failed) else 0

    def draw(poses, n):
        return poses[torch.randint(len(poses), (n,), generator=rng, device=poses.device)]

    clean = draw(scene.clean, size - n_failed)
    return torch.cat((clean, draw(scene.failed, n_failed))) if n_failed else clean


@torch.no_grad()
def guide_batch(genx, stage1_frozen, scene, poses, rng, *, strength, local, local_geo_query_s1=False):
    n = len(poses)
    t = torch.randint(TEACHER.s_min, TEACHER.s_max + 1, (n,), generator=rng, device=poses.device)
    eps = torch.randn(poses.shape, generator=rng, device=poses.device)
    x, base, t, cond, _ = genx.training_batch(poses, scene.observation.expand(n, -1),
                                              scene.condition.expand(n, -1), t, eps)
    eps_s1 = base + strength * stage1_frozen(x, base, t, cond)
    x0_s1, alpha = clean_estimate(genx, x, eps_s1, t)
    colliding = None

    def obstacle(sweep, margin):
        nonlocal colliding
        field = scene.geometry.field
        with torch.no_grad():
            colliding = field.penetration(sweep.detach(), 0.) > 0
        return field.penetration(sweep, margin)

    def energy(pose, _):
        return scene.energy(pose, obstacle)

    improved, _, _ = guidance_descent(x0_s1, energy, genx, TEACHER_STEP, scene.energy.tcp_local)
    eps_teacher = (x - alpha.sqrt() * improved) / (1 - alpha).sqrt()
    eps_query = eps_s1 if local_geo_query_s1 else base
    features = scene.geometry.query_step(genx, x, eps_query, t, normalized=True) if local else None
    return GuideBatch((x, base, t, cond), eps_teacher, features, colliding)


def guide_errors(adapter, batch, cfg, *, report_local_state=False):
    features = batch.features if adapter.config.local_geo_dim else None
    prediction = adapter(*batch.inputs, features, report_local_state=report_local_state)
    residual, ratio = prediction if report_local_state else (prediction, None)
    eps = batch.inputs[1] + cfg.residual_strength * residual
    target = batch.eps_teacher
    errors = (cfg.position_weight * F.mse_loss(eps[:, :3], target[:, :3], reduction="none").mean(-1)
              + cfg.rotation_weight * F.mse_loss(eps[:, 3:], target[:, 3:], reduction="none").mean(-1))
    return (errors, ratio) if report_local_state else errors


def anchor_losses(adapter, batches, cfg):
    """Express Stage 1's unscaled residual targets in deployed epsilon units."""
    return tuple(loss * cfg.residual_strength ** 2 for loss in joint_loss(adapter, batches, cfg))


def stage2_optimizer(adapter, upstream, cfg):
    if not adapter.config.local_geo_dim:
        return optimizer_for(adapter, upstream, cfg)
    local = [*adapter.local_geo_encoder.parameters(), *adapter.local_geo_proj.parameters()]
    ids = {id(param) for param in local}
    global_params = [param for param in adapter.parameters() if id(param) not in ids]
    return optimizer_for(adapter, upstream, cfg, param_groups=[
        {"params": global_params}, {"params": local, "lr": cfg.local_lr},
    ])


def anchor_geometries(scenes, guides):
    return tuple([guide.geometry for scene, guide in zip(scenes, guides, strict=True)
                  for _ in getattr(scene, lineage)] for lineage in ("a_targets", "b_pairs"))


@torch.no_grad()
def local_anchor_batch(genx, stage1_frozen, batch, indices, geometries, *, strength, local_geo_query_s1):
    inputs, weights = batch
    x, base, t, cond = inputs[:4]
    eps_query = base + strength * stage1_frozen(x, base, t, cond) if local_geo_query_s1 else base
    groups = defaultdict(list)
    scene_geometries = {}
    for row, index in enumerate(indices.tolist()):
        geometry = geometries[index]
        scene_geometries[id(geometry)] = geometry
        groups[id(geometry)].append(row)
    features = x.new_empty((len(x), sum(ANCHOR_PART_SIZES), ANCHOR_FEATURE_DIM))
    for key, rows in groups.items():
        features[rows] = scene_geometries[key].query_step(genx, x[rows], eps_query[rows], t[rows], normalized=True)
    return inputs, weights, features


def merge_guide_batches(batches, size=256):
    inputs = [torch.cat(values).split(size) for values in zip(*(batch.inputs for batch in batches), strict=True)]
    targets = torch.cat([batch.eps_teacher for batch in batches]).split(size)
    collisions = torch.cat([batch.colliding for batch in batches]).split(size)
    features = (torch.cat([batch.features for batch in batches]).split(size)
                if batches[0].features is not None else [None] * len(targets))
    return [GuideBatch(*batch) for batch in zip(zip(*inputs, strict=True), targets, features, collisions, strict=True)]


@torch.no_grad()
def validate(adapter, anchor_bank, guide_bank, cfg):
    clean, corr, anchor_loss = anchor_losses(adapter, anchor_bank, cfg)
    errors, ratios = zip(*(guide_errors(adapter, batch, cfg, report_local_state=True) for batch in guide_bank))
    errors = torch.cat(errors)
    colliding = errors[torch.cat([batch.colliding for batch in guide_bank])]
    guide = errors.mean().item()
    return {"val_clean_loss": clean.item(), "val_corr_loss": corr.item(), "val_anchor_loss": anchor_loss.item(),
            "val_guide_loss": guide, "val_total_loss": anchor_loss.item() + cfg.guide_weight * guide,
            "val_guide_loss_colliding": colliding.mean().item() if len(colliding) else None,
            "val_guide_colliding_count": len(colliding), "val_guide_count": len(errors),
            "local_state_ratio": torch.cat(ratios).mean().item() if adapter.config.local_geo_dim else 0.}


def plot_losses(history, path):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 6), layout="constrained")
    for ax, name in zip(fig.subplots(1, 3).flat, ("anchor", "guide", "total")):
        for split in ("train", "val"):
            ax.plot([r["epoch"] for r in history], [r[f"{split}_{name}_loss"] for r in history], label=split)
        ax.set(xlabel="Epoch", ylabel=f"{name.capitalize()} loss")
        ax.legend()
    fig.savefig(path, dpi=150)


def run(cfg, output, device, *, b1_output=None):
    outputs = [output] if b1_output is None else [output, b1_output]
    if len(set(path.resolve() for path in outputs)) != len(outputs):
        raise ValueError("The two models need distinct output directories")
    for path in outputs:
        if any((path / name).exists() for name in ("best.pt", "last.pt", "metrics.jsonl", "summary.json")):
            raise FileExistsError(f"Training artifacts already exist in {path}")
    torch.manual_seed(cfg.seed)
    train, val, _, features, audit = load_1201_splits(cfg.train_root, None, cfg.whole_grasp)
    splits = {k: [s.scene_id for s in scenes] for k, scenes in (("train", train), ("val", val))}
    genx = FrozenGenX(Path(cfg.whole_grasp) / "third_party/GraspGenX", [s.meta for s in train + val], device)
    adapter, stage1 = load_adapter(cfg.init_weights, expected_genx=genx.identity)
    if adapter.config.scene_dim != 596 or features != stage1["features"]:
        raise ValueError("Stage 1 adapter and 1201 conditioning features differ")
    if any(ids != stage1["splits"][name] for name, ids in splits.items()):
        raise ValueError("Stage 1 and Stage 2 scene splits differ")
    models = [adapter.to(device)]
    stage1_frozen = deepcopy(adapter).eval().requires_grad_(False)
    local = b1_output is not None
    if local:
        models.append(adapter.with_local_geometry(local_geo_query_s1=cfg.local_geo_query_s1,
                                                  local_geo_pool=cfg.local_geo_pool))
    query_opts = {"strength": cfg.residual_strength, "local_geo_query_s1": models[-1].config.local_geo_query_s1}
    before = genx.frozen_state()

    print(f"Caching frozen GenX observations and evidence for {len(train)} train and {len(val)} val scenes "
          f"({len(audit['skipped_empty_train_scenes'])} without passing targets skipped)", flush=True)
    first = first_inputs(genx, train[0])
    train_examples = cache_split(genx, train, first, train[0].scene_id)
    val_examples = cache_split(genx, val, first, train[0].scene_id)
    folders = scene_folders(cfg.train_root)
    raw_rng = np.random.default_rng(cfg.seed)
    train_guides = cache_guidance(genx, train, train_examples[0], folders, cfg, raw_rng)
    val_guides = cache_guidance(genx, val, val_examples[0], folders, cfg, raw_rng)
    train_geos = anchor_geometries(train, train_guides)
    val_geos = anchor_geometries(val, val_guides)
    corr_opts = {"correction_min": minimum_correction_step(genx, cfg.corr_min_sigma), "c_max": cfg.corr_clip_norm}
    val_rng = torch.Generator(device=device).manual_seed(cfg.seed + 1)
    anchor_bank = []
    for group, opts, geometries in zip(val_examples, ({}, corr_opts), val_geos, strict=True):
        indices = torch.arange(len(group.weight), device=device).repeat_interleave(cfg.val_repeats)
        batch = noise_batch(genx, group, indices, val_rng, **opts)
        anchor_bank.append(local_anchor_batch(genx, stage1_frozen, batch, indices, geometries, **query_opts)
                           if local else batch)
    guide_opts = {**query_opts, "local": local}
    guide_bank = merge_guide_batches([
        guide_batch(genx, stage1_frozen, scene, chunk, val_rng, **guide_opts)
        for scene in val_guides for chunk in torch.cat((scene.clean, scene.failed))
        .repeat_interleave(cfg.val_repeats, dim=0).split(cfg.guide_batch_size)
    ])

    rng = torch.Generator(device=device).manual_seed(cfg.seed)
    scene_rng = np.random.default_rng(cfg.seed)
    optimizers = [stage2_optimizer(model, genx.model, cfg) for model in models]
    schedulers = [torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.max_epochs, eta_min=cfg.min_lr)
                  for opt in optimizers]
    metadata = {"genx": genx.identity, "features": features, "training": vars(cfg), "splits": splits,
                "teacher": {"version": "online-v2", **asdict(TEACHER)},
                "stage1_sha256": file_sha256(Path(cfg.init_weights))}
    banks = [[batch[:2] for batch in anchor_bank]]
    if local:
        banks.append(anchor_bank)
    initial = [validate(model, bank, guide_bank, cfg) for model, bank in zip(models, banks, strict=True)]
    print(f"Initial validation {initial}", flush=True)
    histories = [[] for _ in models]
    best_rows = [{"val_ema_loss": float("inf")} for _ in models]
    with ExitStack() as stack:
        for path in outputs:
            path.mkdir(parents=True, exist_ok=True)
        files = [stack.enter_context((path / "metrics.jsonl").open("x")) for path in outputs]
        for epoch in range(1, cfg.max_epochs + 1):
            for model in models:
                model.train()
            sums = torch.zeros((len(models), 3), device=device)
            weights = torch.zeros(3, device=device)
            train_a, train_b = train_examples
            order = torch.randperm(len(train_a.weight), generator=rng, device=device)
            for a_idx in order.split(cfg.batch_size):
                b_idx = torch.randint(len(train_b.weight), (cfg.b_batch_size,), generator=rng, device=device)
                a = noise_batch(genx, train_a, a_idx, rng)
                b = noise_batch(genx, train_b, b_idx, rng, **corr_opts)
                batches = [(a, b)]
                if local:
                    batches.append((local_anchor_batch(genx, stage1_frozen, a, a_idx, train_geos[0], **query_opts),
                                    local_anchor_batch(genx, stage1_frozen, b, b_idx, train_geos[1], **query_opts)))
                scene = train_guides[scene_rng.integers(len(train_guides))]
                poses = mixed_poses(scene, cfg.guide_batch_size, rng)
                guided = guide_batch(genx, stage1_frozen, scene, poses, rng, **guide_opts)
                w = torch.stack((a[1].sum(), b[1].sum(), weights.new_tensor(len(poses))))
                weights += w
                for i, (model, optimizer, anchor) in enumerate(zip(models, optimizers, batches, strict=True)):
                    clean, corr, anchor_loss = anchor_losses(model, anchor, cfg)
                    guide = guide_errors(model, guided, cfg).mean()
                    optimizer.zero_grad(set_to_none=True)
                    (anchor_loss + cfg.guide_weight * guide).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True)
                    optimizer.step()
                    sums[i] += torch.stack((clean, corr, guide)).detach() * w

            stats = (sums / weights).tolist()
            for i, model in enumerate(models):
                model.eval()
                clean, corr, guide = stats[i]
                anchor = clean + cfg.corr_weight * corr
                row = {"epoch": epoch, "lr": optimizers[i].param_groups[0]["lr"], "train_clean_loss": clean,
                       "train_corr_loss": corr, "train_anchor_loss": anchor, "train_guide_loss": guide,
                       "train_total_loss": anchor + cfg.guide_weight * guide,
                       **validate(model, banks[i], guide_bank, cfg)}
                if model.config.local_geo_dim:
                    row["local_lr"] = optimizers[i].param_groups[1]["lr"]
                total = row["val_total_loss"]
                ema = 0.2 * total + 0.8 * histories[i][-1]["val_ema_loss"] if histories[i] else total
                row["val_ema_loss"] = ema
                files[i].write(json.dumps(row, allow_nan=False) + "\n")
                files[i].flush()
                histories[i].append(row)
                ckpt = {**metadata, "epoch": epoch, "val_total_loss": total, "val_ema_loss": ema}
                if ema < best_rows[i]["val_ema_loss"]:
                    best_rows[i] = row
                    model.save(outputs[i] / "best.pt", ckpt)
                model.save(outputs[i] / "last.pt", ckpt)
                schedulers[i].step()
                print(f"{outputs[i].name} epoch={epoch} val={total:.5f} ema={ema:.5f} "
                      f"best={best_rows[i]['val_ema_loss']:.5f}@{best_rows[i]['epoch']}", flush=True)

    after = genx.frozen_state()
    for i, path in enumerate(outputs):
        summary = {"epochs": cfg.max_epochs, "best_epoch": best_rows[i]["epoch"],
                   "selection_metric": "val_ema_loss", "best_epoch_raw_val_loss": best_rows[i]["val_total_loss"],
                   "best_val_ema_loss": best_rows[i]["val_ema_loss"], "best_metrics": best_rows[i],
                   "initial_validation": initial[i], "last_metrics": histories[i][-1],
                   "parameters": sum(p.numel() for p in models[i].parameters()), "teacher": metadata["teacher"],
                   "train_scenes": len(train), "val_scenes": len(val),
                   "train_root_scenes_skipped": len(audit["skipped_empty_train_scenes"]),
                   "train_raw_failed_cached": sum(len(s.failed) for s in train_guides),
                   "frozen_before": before, "frozen_after": after, "frozen_unchanged": before == after}
        (path / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        plot_losses(histories[i], path / "loss_curves.png")
    if before != after:
        raise RuntimeError("Frozen GenX fingerprint changed during Stage 2")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--b1-output", type=Path, help="Train B1 on the same batches and write a second run")
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    cfg = SimpleNamespace(**{"local_geo_query_s1": False, "local_geo_pool": "part_pool",
                             **yaml.safe_load(args.config.read_text())})
    cfg.residual_strength = getattr(cfg, "residual_strength", .5)
    cfg.local_lr = getattr(cfg, "local_lr", .00075)
    if cfg.residual_strength != .5:
        parser.error("residual_strength must match the inference strength of 0.5")
    if args.max_epochs is not None:
        cfg.max_epochs = args.max_epochs
    if cfg.max_epochs < 1:
        parser.error("max_epochs must be positive")
    locked = dict(w_obs=TEACHER.w_obs, eta_pos=TEACHER.eta_pos, eta_rot=TEACHER.eta_rot,
                  rho_pos=TEACHER.clip_pos, rho_rot=TEACHER.clip_rot, clip_pos=TEACHER.clip_pos,
                  clip_rot=TEACHER.clip_rot, guide_s_min=TEACHER.s_min, guide_s_max=TEACHER.s_max,
                  pivot_mode=TEACHER.pivot_mode, obstacle_mode=TEACHER.obstacle_mode)
    for key, value in locked.items():
        if getattr(cfg, key, value) != value:
            parser.error(f"{key}={getattr(cfg, key)} conflicts with locked Teacher v2 ({value}). "
                         "Use the matching historical trainer for older Teacher settings.")
    for key in ("whole_grasp", "train_root", "test_root", "init_weights"):
        setattr(cfg, key, str(Path(getattr(cfg, key)).resolve()))
    run(cfg, args.output, torch.device("cuda:0" if args.device == "cuda" else args.device),
        b1_output=args.b1_output)


if __name__ == "__main__":
    main()
