"""Train one residual adapter on passing poses and raw-to-passing corrections."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import torch
import yaml

from .dataset_1201 import load_1201_splits, training_views
from .frozen_genx import FrozenGenX
from .model import AdapterConfig, ConditionalResMLP
from .tensor_utils import clip_norm
from .train import optimizer_for, sample_metrics


class Examples(NamedTuple):
    source: torch.Tensor
    good: torch.Tensor
    observation: torch.Tensor
    condition: torch.Tensor
    weight: torch.Tensor


@torch.no_grad()
def cache_split(genx, scenes, first_inputs, first_scene_id):
    from graspgenx.models.model_utils import convert_to_ptv3_pc_format

    clean_first, obs_first, condition_first = first_inputs
    g = genx.generator

    def encode(matrices):
        return genx.matrix_to_rt(matrices.to(genx.device), g.grasp_repr, g.kappa)

    def examples(source, good, obs, condition, rows):
        weights = torch.tensor([r.weight for r in rows], device=genx.device)
        return Examples(source, good, obs.expand(len(rows), -1), condition.expand(len(rows), -1), weights)

    a, b = [], []
    for scene in scenes:
        if scene.scene_id == first_scene_id:
            clean, obs, condition = clean_first, obs_first, condition_first
        else:
            points = convert_to_ptv3_pc_format(scene.points.to(genx.device) * g.kappa, grid_size=g.grid_size)
            obj = g.object_encoder(points)
            # The native gripper embedding is shared by all Nero 100 mm captures.
            obs = torch.cat((obj, obs_first[:, 512:]), dim=-1)
            condition = torch.cat((obs[:, :512], scene.geometry.to(genx.device)[None]), dim=-1)
            clean = encode(scene.poses)
        a.append(examples(clean, clean, obs, condition, scene.a_targets))
        if scene.b_pairs:
            raw = encode(torch.stack([r.pose_raw_centered for r in scene.b_pairs]))
            good = encode(torch.stack([r.pose_good_centered for r in scene.b_pairs]))
            b.append(examples(raw, good, obs, condition, scene.b_pairs))
    return tuple(Examples(*(torch.cat(field) for field in zip(*rows))) for rows in (a, b))


def correction_target(noisy, good, eps_base, alpha_pos, alpha_rot, c_max):
    """Use each scheduler's alpha_bar, then clip position and rotation residuals separately."""
    residuals = []
    for x, star, base, alpha in zip(
        noisy.split(3, -1), good.split(3, -1), eps_base.split(3, -1), (alpha_pos, alpha_rot)
    ):
        alpha = alpha.reshape(-1, 1)
        eps_target = (x - alpha.sqrt() * star) / (1 - alpha).sqrt()
        residuals.append(clip_norm(eps_target - base, c_max))
    return torch.cat(residuals, dim=-1)


def minimum_correction_step(genx, min_sigma):
    eligible = ((1 - genx.pos.alphas_cumprod).sqrt() >= min_sigma) & (
        (1 - genx.rot.alphas_cumprod).sqrt() >= min_sigma)
    return int(torch.where(eligible)[0][0])


@torch.no_grad()
def noise_batch(genx, examples, indices, rng, *, correction_min=None, c_max=5.):
    source = examples.source[indices]
    t = torch.randint(0 if correction_min is None else correction_min, genx.pos.config.num_train_timesteps,
                      (len(indices),), device=source.device, generator=rng)
    eps = torch.randn(source.shape, device=source.device, generator=rng)
    batch = genx.training_batch(source, examples.observation[indices], examples.condition[indices], t, eps)
    if correction_min is not None:
        target = correction_target(batch[0], examples.good[indices], batch[1],
                                   genx.pos.alphas_cumprod[t], genx.rot.alphas_cumprod[t], c_max)
        batch = (*batch[:4], target)
    return batch, examples.weight[indices]


def weighted_loss(adapter, weighted_batch, cfg):
    batch, weights, *local_features = weighted_batch
    losses = sample_metrics(adapter, batch, cfg, *local_features)["loss"]
    return (weights * losses).sum() / weights.sum().clamp_min(torch.finfo(weights.dtype).tiny)


def joint_loss(adapter, batches, cfg):
    clean, corr = (weighted_loss(adapter, batch, cfg) for batch in batches)
    return clean, corr, clean + cfg.corr_weight * corr


def update(adapter, optimizer, batches, cfg):
    clean, corr, total = joint_loss(adapter, batches, cfg)
    optimizer.zero_grad(set_to_none=True)
    total.backward()
    torch.nn.utils.clip_grad_norm_(adapter.parameters(), cfg.grad_clip, error_if_nonfinite=True)
    optimizer.step()
    return clean.detach(), corr.detach()


def overfit(adapter, genx, batches, cfg):
    probe = deepcopy(adapter).train()
    optimizer = optimizer_for(probe, genx.model, cfg)
    with torch.no_grad():
        start = float(joint_loss(probe, batches, cfg)[2])
    for _ in range(cfg.overfit_steps):
        update(probe, optimizer, batches, cfg)
    with torch.no_grad():
        end = float(joint_loss(probe, batches, cfg)[2])
    if not end < start:
        raise RuntimeError(f"fixed-batch overfit loss did not decrease: {start} -> {end}")
    return {"steps": cfg.overfit_steps, "initial_loss": start, "final_loss": end}


def plot_losses(history, path):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 3.5), layout="constrained")
    epochs = [row["epoch"] for row in history]
    for ax, name in zip(fig.subplots(1, 3), ("clean", "corr", "total")):
        for split in ("train", "val"):
            ax.plot(epochs, [row[f"{split}_{name}_loss"] for row in history], label=split)
        ax.set(xlabel="Epoch", ylabel=f"{name.capitalize()} loss")
        ax.legend()
    fig.savefig(path, dpi=150)


def run(cfg, output, device, skip_overfit):
    for name in ("best.pt", "last.pt", "metrics.jsonl", "summary.json", "split_manifest.json"):
        if (output / name).exists():
            raise FileExistsError(f"Training artifact already exists: {output / name}. Choose a new --output.")
    torch.manual_seed(cfg.seed)
    output.mkdir(parents=True, exist_ok=True)
    train, val, test, features, audit = load_1201_splits(
        cfg.train_root, cfg.test_root, cfg.whole_grasp,
        use_recorded_table_plane=getattr(cfg, "use_recorded_table_plane", False))
    splits = {name: [s.scene_id for s in scenes] for name, scenes in
              (("train", train), ("val", val), ("test", test))}
    if getattr(cfg, "mask_failed_training", False):
        train = training_views(train, cfg)
        active = {"scenes": sum(any(t.weight > 0 for t in s.a_targets) for s in train),
                  "a_targets": sum(t.weight > 0 for s in train for t in s.a_targets),
                  "b_pairs": sum(t.weight > 0 for s in train for t in s.b_pairs),
                  "masked_variants": [t.variant_id for s in train for t in s.a_targets if t.weight == 0]}
        if not active["a_targets"] or not active["b_pairs"]:
            raise ValueError("Training requires active targets and correction pairs")
        audit["active_train"] = active
    drop = getattr(cfg, "train_object_drop", 0.)
    alternate = training_views(train, cfg, object_drop=drop) if drop else None
    if alternate:
        audit["augmentation"] = {"object_drop": drop, "seed": cfg.seed, "epochs": "even",
                                 "points_before": sum(s.points.shape[1] for s in train),
                                 "points_after": sum(s.points.shape[1] for s in alternate)}
    with (output / "split_manifest.json").open("x") as manifest:
        json.dump({"splits": splits, "audit": audit}, manifest, indent=2)
    genx = FrozenGenX(Path(cfg.whole_grasp) / "third_party/GraspGenX", [s.meta for s in train + val], device)
    before = genx.frozen_state()
    adapter = ConditionalResMLP(AdapterConfig(
        scene_dim=596,
        dropout=getattr(cfg, "dropout", 0.0),
        obj_dropout=getattr(cfg, "obj_dropout", 0.0),
    )).to(device)
    first, parity = genx.prepare_scene(train[0], adapter, cfg.seed)
    train_a, train_b = cache_split(genx, train, first, train[0].scene_id)
    val_a, val_b = cache_split(genx, val, first, train[0].scene_id)
    if alternate:
        # Isolate any random draws made by the frozen point encoder.
        with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
            aug_a, aug_b = cache_split(genx, alternate, first, None)
        for base, aug in ((train_a, aug_a), (train_b, aug_b)):
            for field in ("source", "good", "weight"):
                torch.testing.assert_close(getattr(base, field), getattr(aug, field), atol=0, rtol=0)
    s_min = minimum_correction_step(genx, cfg.corr_min_sigma)
    corr_options = {"correction_min": s_min, "c_max": cfg.corr_clip_norm}

    val_rng = torch.Generator(device=device).manual_seed(cfg.seed + 1)
    val_bank = [noise_batch(genx, group, torch.arange(len(group.weight), device=device)
                            .repeat_interleave(cfg.val_repeats), val_rng, **opts)
                for group, opts in ((val_a, {}), (val_b, corr_options))]
    check = None
    if not skip_overfit:
        probe_rng = torch.Generator(device=device).manual_seed(cfg.seed + 2)
        fixed = [noise_batch(genx, group, torch.randperm(len(group.weight), device=device,
                                                         generator=probe_rng)[:4], probe_rng, **opts)
                 for group, opts in ((train_a, {}), (train_b, corr_options))]
        check = overfit(adapter, genx, fixed, cfg)

    rng = torch.Generator(device=device).manual_seed(cfg.seed)
    optimizer = optimizer_for(adapter, genx.model, cfg)
    use_cosine = getattr(cfg, "lr_scheduler", "plateau") == "cosine"
    if use_cosine:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.max_epochs, eta_min=cfg.min_lr)
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=cfg.lr_factor, patience=cfg.lr_patience, min_lr=cfg.min_lr)
    metadata = {"genx": genx.identity, "features": features, "training": vars(cfg), "splits": splits}
    history = []
    best_loss = stopping_reference = float("inf")
    val_ema = None
    stale = 0
    with (output / "metrics.jsonl").open("x") as metrics:
        for epoch in range(1, cfg.max_epochs + 1):
            adapter.train()
            group_a, group_b = (aug_a, aug_b) if alternate and epoch % 2 == 0 else (train_a, train_b)
            sums = torch.zeros(2, device=device)
            weights = torch.zeros_like(sums)
            order = torch.randperm(len(train_a.weight), device=device, generator=rng)
            for indices in order.split(cfg.batch_size):
                b_indices = torch.randint(len(train_b.weight), (cfg.b_batch_size,), device=device, generator=rng)
                batches = (noise_batch(genx, group_a, indices, rng),
                           noise_batch(genx, group_b, b_indices, rng, **corr_options))
                batch_weights = torch.stack([w.sum() for _, w in batches])
                sums += torch.stack(update(adapter, optimizer, batches, cfg)) * batch_weights
                weights += batch_weights
            train_clean, train_corr = (sums / weights).tolist()
            adapter.eval()
            with torch.no_grad():
                clean, corr, total = (float(v) for v in joint_loss(adapter, val_bank, cfg))
            val_ema = total if val_ema is None else 0.2 * total + 0.8 * val_ema
            row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
                   "train_clean_loss": train_clean, "train_corr_loss": train_corr,
                   "train_total_loss": train_clean + cfg.corr_weight * train_corr,
                   "val_clean_loss": clean, "val_corr_loss": corr,
                   "val_total_loss": total, "val_ema_loss": val_ema}
            metrics.write(json.dumps(row, allow_nan=False) + "\n")
            metrics.flush()
            history.append(row)
            scheduler.step() if use_cosine else scheduler.step(total)
            score = val_ema if use_cosine else total
            checkpoint = {**metadata, "epoch": epoch, "val_total_loss": total, "val_ema_loss": val_ema}
            if score < best_loss:
                best_loss, best_epoch = score, epoch
                adapter.save(output / "best.pt", checkpoint)
            adapter.save(output / "last.pt", checkpoint)
            if score < stopping_reference - cfg.min_delta:
                stopping_reference, stale = score, 0
            else:
                stale += 1
            if epoch == 1 or epoch % 25 == 0 or epoch == cfg.max_epochs:
                print(
                    f"epoch={epoch:03d} lr={row['lr']:.2e} "
                    f"train={row['train_total_loss']:.4f} (A={train_clean:.4f}, B={train_corr:.4f}) "
                    f"val={total:.4f} ema={val_ema:.4f} (A={clean:.4f}, B={corr:.4f}) best={best_loss:.4f}@{best_epoch}",
                    flush=True,
                )
            if cfg.early_stopping_patience > 0 and epoch >= cfg.min_epochs and stale >= cfg.early_stopping_patience:
                print(f"Early stopping at epoch {epoch} (best={best_loss:.4f} at epoch {best_epoch})", flush=True)
                break

    after = genx.frozen_state()
    summary = {"epochs": epoch, "best_epoch": best_epoch, "best_val_total_loss": best_loss,
               "selection_metric": "val_ema_loss" if use_cosine else "val_total_loss",
               "best_epoch_raw_val_loss": history[best_epoch - 1]["val_total_loss"],
               "corr_min_timestep": s_min, "zero_init_parity": parity, "overfit": check,
               "frozen_before": before, "frozen_after": after, "frozen_unchanged": before == after}
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    if before != after:
        raise RuntimeError("GenX parameters or buffers changed during training")
    plot_losses(history, output / "loss_curves.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-overfit", action="store_true")
    args = parser.parse_args()
    cfg = SimpleNamespace(**yaml.safe_load(args.config.read_text()))
    if args.max_epochs is not None:
        cfg.max_epochs = args.max_epochs
    for key in ("whole_grasp", "train_root", "test_root"):
        setattr(cfg, key, str(Path(getattr(cfg, key)).resolve()))
    device = torch.device("cuda:0" if args.device == "cuda" else args.device)
    run(cfg, args.output, device, args.skip_overfit)


if __name__ == "__main__":
    main()
