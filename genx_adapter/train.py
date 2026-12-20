"""Train the existing residual Adapter with legacy folds or a manifest validation split."""
import argparse
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F
from tensorboardX import SummaryWriter
import yaml

from .data import load_scenes
from .frozen_genx import FrozenGenX, file_sha256
from .model import ConditionalResMLP, load_adapter


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 42
    batch_size: int = 8
    epochs: int = 40
    overfit_steps: int = 120
    lr: float = 3e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    position_weight: float = 1.0
    rotation_weight: float = 1.0
    early_stopping_patience: int = 0
    lr_scheduler: str = "none"
    lr_patience: int = 10
    lr_factor: float = 0.5
    min_lr: float = 1e-6


def sample_metrics(adapter, batch, cfg, *local_features):
    x_t, eps_base, t, conditions, target = batch
    residual = adapter(x_t, eps_base, t, conditions, *local_features)
    pos = F.mse_loss(residual[:, :3], target[:, :3], reduction="none").mean(-1)
    rot = F.mse_loss(residual[:, 3:], target[:, 3:], reduction="none").mean(-1)
    return {"loss": cfg.position_weight * pos + cfg.rotation_weight * rot,
            "position_mse": pos, "rotation_mse": rot,
            "residual_l2": residual.norm(dim=-1), "base_noise_l2": eps_base.norm(dim=-1)}


def losses(adapter, batch, cfg):
    values = sample_metrics(adapter, batch, cfg)
    return tuple(values[key].mean() for key in ("loss", "position_mse", "rotation_mse"))


def optimizer_for(adapter, upstream, cfg, *, param_groups=None):
    opt = torch.optim.AdamW(adapter.parameters() if param_groups is None else param_groups,
                            lr=cfg.lr, weight_decay=cfg.weight_decay)
    opt_ids = {id(p) for group in opt.param_groups for p in group["params"]}
    if opt_ids != {id(p) for p in adapter.parameters()} or opt_ids & {id(p) for p in upstream.parameters()}:
        raise RuntimeError("optimizer contains unexpected parameters")
    return opt


def update(adapter, optimizer, batch, cfg, *, details=False):
    optimizer.zero_grad(set_to_none=True)
    metrics = sample_metrics(adapter, batch, cfg)
    values = tuple(metrics[key].mean() for key in ("loss", "position_mse", "rotation_mse"))
    values[0].backward()
    norm = float(torch.nn.utils.clip_grad_norm_(adapter.parameters(), cfg.grad_clip, error_if_nonfinite=True))
    if not torch.isfinite(values[0]) or norm <= 0:
        raise RuntimeError("loss or gradient failed the training check")
    optimizer.step()
    result = [float(v.detach()) for v in values], norm
    return (*result, {k: v.detach() for k, v in metrics.items()}) if details else result


def random_batch(genx, prepared, indices, rng):
    clean, obs, conditions = prepared
    n = len(indices)
    t = torch.randint(genx.pos.config.num_train_timesteps, (n,), generator=rng, device=clean.device)
    noise = torch.randn((n, 6), generator=rng, device=clean.device)
    obs = obs.expand(n, -1) if len(obs) == 1 else obs[indices]
    conditions = conditions.expand(n, -1) if len(conditions) == 1 else conditions[indices]
    return genx.training_batch(clean[indices], obs, conditions, t, noise)


class MetricGroups:
    """Sample-weighted diagnostics without changing the training objective."""
    def __init__(self):
        self.groups = {k: {} for k in ("overall", "by_scene", "by_candidate", "by_timestep")}

    def add(self, metrics, timesteps, lineage):
        values = {k: v.detach().cpu().tolist() for k, v in metrics.items()}
        times = timesteps.detach().cpu().tolist()
        for i, (scene, candidate) in enumerate(lineage):
            for category, key in (("overall", "all"), ("by_scene", scene),
                                  ("by_candidate", f"{scene}|{candidate}"), ("by_timestep", str(times[i]))):
                row = self.groups[category].setdefault(key, {"n": 0, **{k: 0.0 for k in values}})
                row["n"] += 1
                for name, entries in values.items():
                    row[name] += entries[i]

    def result(self):
        return {category: {key: {k: value if k == "n" else value / row["n"]
                                 for k, value in row.items()} for key, row in groups.items()}
                for category, groups in self.groups.items()}


def validate_groups(adapter, bank, cfg, lineage):
    result = MetricGroups()
    offset = 0
    adapter.eval()
    with torch.no_grad():
        for batch in bank:
            n = len(batch[0])
            result.add(sample_metrics(adapter, batch, cfg), batch[2], lineage[offset:offset + n])
            offset += n
    if offset != len(lineage):
        raise ValueError("validation lineage does not match fixed noise bank")
    return result.result()


def stopping_state(best_loss, bad_epochs, val_loss):
    if not math.isfinite(val_loss):
        raise RuntimeError("non-finite validation loss")
    improved = best_loss is None or val_loss < best_loss
    return (val_loss if improved else best_loss, 0 if improved else bad_epochs + 1, improved)


def validation_bank(genx, prepared, seed):
    clean, obs, conditions = prepared
    device = clean.device
    rng = torch.Generator(device=device).manual_seed(seed)
    steps = genx.pos.config.num_train_timesteps
    poses = clean.repeat_interleave(steps, dim=0)
    timesteps = torch.arange(steps, device=device).repeat(len(clean))
    noise = torch.randn(poses.shape, device=device, generator=rng)
    return [
        genx.training_batch(x, obs.expand(len(x), -1), conditions.expand(len(x), -1), t, eps)
        for x, t, eps in zip(poses.split(64), timesteps.split(64), noise.split(64), strict=True)
    ]


@torch.no_grad()
def validate(adapter, bank, cfg):
    adapter.eval()
    values = [0.0, 0.0, 0.0]
    count = 0
    for batch in bank:
        n = len(batch[0])
        values = [total + n * float(value) for total, value in zip(values, losses(adapter, batch, cfg))]
        count += n
    results = [total / count for total in values]
    if not torch.isfinite(torch.tensor(results)).all():
        raise RuntimeError("non-finite validation loss")
    return results


def record_metrics(writer, handle, event_writer, name, step, row):
    writer.writerow(row)
    handle.flush()
    for key, value in row.items():
        if value is not None and key not in {"epoch", "step"}:
            event_writer.add_scalar(f"{name}/{key}", value, step)
    event_writer.flush()


def overfit(genx, prepared, adapter, cfg, output, event_writer):
    fixed_indices = torch.linspace(0, len(prepared[0]) - 1, 4, device=genx.device).round().long()
    rng = torch.Generator(device=genx.device).manual_seed(cfg.seed + 101)
    batch = random_batch(genx, prepared, fixed_indices, rng)
    opt = optimizer_for(adapter, genx.model, cfg)
    rows = []
    with (output / "overfit.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "step", "loss", "position_mse", "rotation_mse", "grad_norm_before_clip",
        ])
        writer.writeheader()
        for step in range(cfg.overfit_steps + 1):
            total, pos, rot = validate(adapter, [batch], cfg)
            if step == cfg.overfit_steps:
                grad = None
            else:
                adapter.train()
                _, grad = update(adapter, opt, batch, cfg)
            row = {"step": step, "loss": total, "position_mse": pos, "rotation_mse": rot,
                   "grad_norm_before_clip": grad}
            rows.append(row)
            record_metrics(writer, handle, event_writer, "overfit", step, row)
            if step % 20 == 0 or step == cfg.overfit_steps:
                print(f"overfit step {step}/{cfg.overfit_steps}: total={total:.6g} "
                      f"position={pos:.6g} rotation={rot:.6g}", flush=True)
    if rows[-1]["loss"] >= rows[0]["loss"] * 0.05:
        raise RuntimeError(f"overfit gate failed: {rows[0]['loss']} -> {rows[-1]['loss']}")
    return {
        "batch_indices": fixed_indices.tolist(), "start": rows[0], "end": rows[-1],
        "min_gradient_norm": min(r["grad_norm_before_clip"] for r in rows[:-1]),
        "max_gradient_norm": max(r["grad_norm_before_clip"] for r in rows[:-1]),
    }


def fit(genx, train, bank, cfg, output, name, metadata, event_writer,
        *, initial_weights=None, train_captures=None, validation_captures=None):
    torch.manual_seed(cfg.seed)
    rng = torch.Generator(device=genx.device).manual_seed(cfg.seed + 200)
    adapter = ConditionalResMLP()
    if initial_weights is not None:
        adapter, initial_metadata = load_adapter(initial_weights, expected_genx=genx.identity)
        if initial_metadata["features"] != metadata["features"]:
            raise ValueError("initial Adapter feature definition differs from current data")
    adapter = adapter.to(genx.device)
    if sum(p.numel() for p in adapter.parameters()) != 694662:
        raise ValueError("unexpected Adapter architecture")
    opt = optimizer_for(adapter, genx.model, cfg)
    schedule = (torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=cfg.lr_factor, patience=cfg.lr_patience,
        threshold=0.0, threshold_mode="abs", min_lr=cfg.min_lr)
        if cfg.lr_scheduler == "plateau" else None)
    detailed = train_captures is not None
    train_lineage, val_lineage = [], []
    if detailed:
        # Mixed-scene batches use the same native cached embeddings, indexed per pose.
        merged = tuple(torch.cat([part[i].expand(len(part[0]), -1) for part in train]) for i in range(3))
        train_lineage = [(scene.scene_id, cid) for scene in train_captures for cid in scene.candidate_ids]
        val_lineage = [(scene.scene_id, cid) for scene in validation_captures
                       for cid in scene.candidate_ids for _ in range(genx.pos.config.num_train_timesteps)]
    rows = []

    columns = [
        "epoch", "train_loss", "train_position_mse", "train_rotation_mse",
        "val_loss", "val_position_mse", "val_rotation_mse", "max_grad_norm_before_clip",
        "learning_rate",
    ]
    if detailed:
        columns += ["train_residual_l2", "val_residual_l2", "train_base_noise_l2", "val_base_noise_l2",
                    "mean_grad_norm_before_clip", "next_learning_rate", "optimizer_steps"]
    best = None
    best_loss, bad_epochs, optimizer_steps = None, 0, 0
    diagnostics_path = output / f"{name}_diagnostics.jsonl"
    if detailed:
        diagnostics_path.write_text("")
    with (output / f"{name}.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for epoch in range(cfg.epochs + 1):
            sums = [0.0, 0.0, 0.0]
            samples = 0
            max_gradient = 0.0
            gradients = []
            train_groups = MetricGroups()
            used_lr = opt.param_groups[0]["lr"]
            adapter.train()
            if epoch > 0:
                # Legacy stages use single-scene batches; experiments mix correctly indexed embeddings.
                for prepared in ([merged] if detailed else train):
                    order = torch.randperm(len(prepared[0]), generator=rng, device=genx.device)
                    for indices in order.split(cfg.batch_size):
                        batch = random_batch(genx, prepared, indices, rng)
                        values, grad, batch_metrics = update(adapter, opt, batch, cfg, details=True)
                        if detailed:
                            lineage = [train_lineage[i] for i in indices.tolist()]
                            train_groups.add(batch_metrics, batch[2], lineage)
                        gradients.append(grad)
                        optimizer_steps += 1
                        sums = [total + len(indices) * value for total, value in zip(sums, values)]
                        samples += len(indices)
                        max_gradient = max(max_gradient, grad)
            train_values = [total / samples for total in sums] if samples else [None] * 3
            val_groups = validate_groups(adapter, bank, cfg, val_lineage) if detailed else None
            val_all = val_groups["overall"]["all"] if val_groups else None
            val_values = ([val_all[k] for k in ("loss", "position_mse", "rotation_mse")] if val_all
                          else validate(adapter, bank, cfg) if bank else [None] * 3)
            if schedule is not None and epoch > 0:
                schedule.step(val_values[0])
            row = dict(zip(columns[:9], (epoch, *train_values, *val_values,
                                        max_gradient if epoch else None, used_lr), strict=True))
            if detailed:
                train_result = train_groups.result()
                train_all = train_result["overall"].get("all", {})
                row.update(train_residual_l2=train_all.get("residual_l2"), val_residual_l2=val_all["residual_l2"],
                           train_base_noise_l2=train_all.get("base_noise_l2"), val_base_noise_l2=val_all["base_noise_l2"],
                           mean_grad_norm_before_clip=sum(gradients) / len(gradients) if gradients else None,
                           next_learning_rate=opt.param_groups[0]["lr"], optimizer_steps=optimizer_steps)
                with diagnostics_path.open("a") as detail_handle:
                    for split, groups in (("train", train_result), ("validation", val_groups)):
                        detail_handle.write(json.dumps({"epoch": epoch, "split": split, **groups}, allow_nan=False) + "\n")
                        for category, entries in groups.items():
                            for group, metrics in entries.items():
                                for key, value in metrics.items():
                                    if key != "n":
                                        event_writer.add_scalar(f"{name}/{split}/{category}/{group}/{key}", value, epoch)
            rows.append(row)
            record_metrics(writer, handle, event_writer, name, epoch, row)
            checkpoint_metadata = {**metadata, "stage": name, "epoch": epoch}
            best_loss, bad_epochs, improved = stopping_state(best_loss, bad_epochs, row["val_loss"]) if bank else (None, 0, False)
            if bank and improved:
                best = row
                adapter.save(output / f"{name}_best.pt", {
                    **checkpoint_metadata, "selection": "minimum_validation_loss",
                    "validation_loss": row["val_loss"],
                })
            if epoch:
                adapter.save(output / f"{name}_last.pt", {
                    **checkpoint_metadata, "selection": "last_epoch",
                })
                train_text = (f"train={train_values[0]:.6g} "
                              f"pos={train_values[1]:.6g} rot={train_values[2]:.6g}")
                val_text = (f"val={val_values[0]:.6g} "
                            f"pos={val_values[1]:.6g} rot={val_values[2]:.6g}") if bank else "val=unavailable"
                print(f"{name} epoch {epoch}/{cfg.epochs}: {train_text} | {val_text}", flush=True)
                if cfg.early_stopping_patience and bad_epochs >= cfg.early_stopping_patience:
                    print(f"early stopping: {bad_epochs} epochs without validation improvement", flush=True)
                    break
    if detailed:
        best_adapter, _ = load_adapter(output / f"{name}_best.pt", expected_genx=genx.identity)
        sample = bank[0]
        with torch.no_grad():
            expected = best_adapter.to(genx.device)(*sample[:4]).cpu()
        torch.save({"inputs": tuple(t.cpu() for t in sample[:4]), "expected": expected}, output / "load_probe.pt")
        # Export only the Adapter in the original format; last optimizer state is separate.
        best_adapter.save(output / "adapter.pt", {**metadata, "epoch": best["epoch"], "selection": "minimum_validation_loss"})
        torch.save({"epoch": rows[-1]["epoch"], "optimizer": opt.state_dict(),
                    "lr_scheduler": schedule.state_dict() if schedule else None,
                    "best_validation_loss": best_loss, "bad_epochs": bad_epochs}, output / "training_state_last.pt")
    return adapter, {
        "start": rows[0], "first_train": rows[1], "end": rows[-1],
        "best_validation": best,
        "last_checkpoint": f"{name}_last.pt",
        "best_checkpoint": f"{name}_best.pt" if bank else None,
        "epochs_completed": rows[-1]["epoch"], "optimizer_steps": optimizer_steps,
        "early_stopped": rows[-1]["epoch"] < cfg.epochs,
    }


def parse_args():
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=Path)
    config_args, _ = config_parser.parse_known_args()
    parser = argparse.ArgumentParser(description=__doc__, parents=[config_parser])
    parser.add_argument("--whole-grasp", type=Path, default=Path("whole-grasp"))
    parser.add_argument("--genx-root", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--audit", type=Path, default=Path("genx_adapter/docs/M05_MANUAL_RECORDS.jsonl"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--init-weights", type=Path, help="Initialize Adapter only; optimizer starts fresh.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--stage", choices=("all", "overfit", "folds", "refit", "experiment"), default="all")
    parser.add_argument("--print-config", action="store_true", help="Print resolved settings and exit before loading GenX.")
    training_defaults = asdict(TrainConfig())
    for name, default in training_defaults.items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(default), default=default)
    if config_args.config:
        try:
            settings = yaml.safe_load(config_args.config.read_text())
            if not isinstance(settings, dict):
                raise ValueError("configuration must be a YAML mapping")
            training = settings.pop("training", {})
            if not isinstance(training, dict):
                raise ValueError("training must be a mapping")
            allowed = {"whole_grasp", "genx_root", "data", "audit", "device", "stage", "init_weights"}
            if set(settings) - allowed or set(training) - set(training_defaults):
                raise ValueError("unknown configuration keys")
            parser.set_defaults(**settings, **training)
        except (OSError, ValueError, yaml.YAMLError) as error:
            parser.error(str(error))
    args = parser.parse_args()
    values = {name: getattr(args, name) for name in training_defaults}
    for name in ("seed", "batch_size", "epochs", "overfit_steps", "early_stopping_patience", "lr_patience"):
        value = values[name]
        minimum = 0 if name in {"seed", "early_stopping_patience", "lr_patience"} else 1
        if type(value) is not int or value < minimum:
            parser.error(f"{name} must be an integer >= {minimum}")
    for name in ("lr", "weight_decay", "grad_clip", "position_weight", "rotation_weight", "lr_factor", "min_lr"):
        value = values[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            parser.error(f"{name} must be a finite number")
        if value < 0 or (name in {"lr", "grad_clip"} and value == 0):
            parser.error(f"invalid {name}: {value}")
    if values["position_weight"] + values["rotation_weight"] <= 0:
        parser.error("at least one loss weight must be positive")
    if values["lr_scheduler"] not in {"none", "plateau"} or not 0 < values["lr_factor"] < 1 or not 0 <= values["min_lr"] <= values["lr"]:
        parser.error("invalid learning rate schedule")
    if args.stage not in {"all", "overfit", "folds", "refit", "experiment"} or args.device not in {"cpu", "cuda"}:
        parser.error("invalid stage or device in configuration")
    if (args.init_weights or cfg_has_schedule(values)) and args.stage != "experiment":
        parser.error("initial weights, early stopping and LR decay require --stage experiment")
    if args.stage == "experiment" and not args.data.is_file():
        parser.error("experiment stage requires a clean split manifest")
    if not args.output and not args.print_config:
        parser.error("--output is required")
    if args.output and args.output.exists():
        parser.error("output already exists; choose a new run directory")
    return args, TrainConfig(**values)


def cfg_has_schedule(values):
    return values["early_stopping_patience"] > 0 or values["lr_scheduler"] != "none"


def checkpoint_metadata(upstream, features, cfg, captures, audit):
    return {
        "genx": upstream.identity, "features": features, "training": asdict(cfg),
        "training_targets": [variant for scene in captures for variant in scene.variant_ids],
        "candidate_groups_by_scene": {
            scene.scene_id: sorted(set(scene.candidate_ids)) for scene in captures
        },
        "audit_sha256": file_sha256(audit),
        "residual_strength_reference": 1.0,
    }


def run(args, cfg, event_writer):
    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(2)
    output = args.output
    start = perf_counter()
    torch.manual_seed(cfg.seed)
    split_check = None
    if args.stage == "experiment":
        from .round2 import inspect_dataset
        split_check = inspect_dataset(args.data)
        (output / "dataset_check.json").write_text(json.dumps(split_check, indent=2) + "\n")
    captures, features = load_scenes(args.data, args.audit, args.whole_grasp)
    fixed_validation = []
    if args.data.is_file() and args.stage in {"all", "folds", "experiment"}:
        fixed_validation, validation_features = load_scenes(
            args.data, args.audit, args.whole_grasp, split="validation")
        if validation_features != features:
            raise ValueError("training and validation feature metadata differ")
    upstream = FrozenGenX(args.genx_root or args.whole_grasp / "third_party/GraspGenX",
                          [scene.meta for scene in captures + fixed_validation], device)
    initial_state = upstream.frozen_state()
    zero_adapter = ConditionalResMLP().to(device)
    prepared_all, parity = [], []
    for scene in captures + fixed_validation:
        print(f"preparing {scene.scene_id}: frozen features and zero-Adapter check", flush=True)
        inputs, checks = upstream.prepare_scene(scene, zero_adapter, cfg.seed)
        prepared_all.append(inputs)
        parity.append(checks)
        (output / "startup_parity.json").write_text(json.dumps({
            "optimizer_steps": 0, "scenes": parity,
            "complete": len(parity) == len(captures + fixed_validation),
        }, indent=2) + "\n")
    prepared = prepared_all[:len(captures)]
    check, after_overfit = None, None
    if args.stage in {"all", "overfit"}:
        check = overfit(upstream, prepared[0], zero_adapter, cfg, output, event_writer)
        after_overfit = upstream.frozen_state()
        if after_overfit != initial_state:
            raise RuntimeError("GenX changed during overfit")
        print(f"overfit {check['start']['loss']:.6g} -> {check['end']['loss']:.6g}; frozen GenX verified", flush=True)

    fold_reports = []
    if fixed_validation:
        bank = [batch for i, inputs in enumerate(prepared_all[len(captures):])
                for batch in validation_bank(upstream, inputs, cfg.seed + 300 + i)]
        metadata = checkpoint_metadata(upstream, features, cfg, captures, args.audit)
        metadata["validation_scenes"] = [s.scene_id for s in fixed_validation]
        if args.stage == "experiment":
            metadata.update(manifest_sha256=file_sha256(args.data), validation_seed=cfg.seed + 300,
                            initialization_sha256=file_sha256(args.init_weights) if args.init_weights else None,
                            initialization="M1_finetune" if args.init_weights else "from_scratch",
                            test_scenes_excluded=True)
        _, report = fit(upstream, prepared, bank, cfg, output, "validation", metadata, event_writer,
                        initial_weights=args.init_weights,
                        train_captures=captures if args.stage == "experiment" else None,
                        validation_captures=fixed_validation if args.stage == "experiment" else None)
        fold_reports.append({"name": "validation", "train_scenes": [s.scene_id for s in captures],
                             "validation_scenes": metadata["validation_scenes"],
                             "test_scenes_excluded": True, **report})
    elif args.stage == "experiment":
        raise ValueError("experiment stage requires a nonempty independent validation split")
    elif args.stage in {"all", "folds"}:
        for test_index, heldout in enumerate(captures):
            train_index = 1 - test_index
            train_scene = captures[train_index]
            if set(train_scene.candidate_ids) & set(heldout.candidate_ids):
                raise RuntimeError("candidate groups overlap between scenes")
            bank = validation_bank(upstream, prepared[test_index], cfg.seed + 300 + test_index)
            name = f"holdout_{heldout.object_class}"
            metadata = checkpoint_metadata(upstream, features, cfg, [train_scene], args.audit)
            metadata["validation_scene"] = heldout.scene_id
            _, report = fit(upstream, [prepared[train_index]], bank, cfg, output, name, metadata, event_writer)
            fold_reports.append({
                "name": name, "train_scene": train_scene.scene_id, "validation_scene": heldout.scene_id,
                "train_targets": len(train_scene.variant_ids), "validation_targets": len(heldout.variant_ids),
                "train_candidate_ids": sorted(set(train_scene.candidate_ids)),
                "validation_candidate_ids": sorted(set(heldout.candidate_ids)),
                "validation_noised_samples": len(heldout.variant_ids) * upstream.pos.config.num_train_timesteps,
                **report,
            })

    refit, weight_hash = None, None
    if args.stage in {"all", "refit"}:
        metadata = checkpoint_metadata(upstream, features, cfg, captures, args.audit)
        adapter, refit = fit(upstream, prepared, None, cfg, output, "refit_all", metadata, event_writer)
        weights = output / "adapter.pt"
        adapter.eval()
        adapter.save(weights, {**metadata, "stage": "refit_all", "epoch": cfg.epochs, "selection": "last_epoch"})
        weight_hash = file_sha256(weights)
        probe_rng = torch.Generator(device=device).manual_seed(cfg.seed + 400)
        sample = random_batch(upstream, prepared[-1], torch.arange(4, device=device), probe_rng)
        with torch.no_grad():
            prediction = adapter(*sample[:4])
        torch.save({"inputs": tuple(t.cpu() for t in sample[:4]), "expected": prediction.cpu()}, output / "load_probe.pt")
    final_state = upstream.frozen_state()
    if initial_state != final_state:
        raise RuntimeError("GenX state changed during training")
    if args.stage == "experiment":
        weight_hash = file_sha256(output / "adapter.pt")
    metrics = {
        "torch": str(torch.__version__), "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "stage": args.stage, "config": asdict(cfg),
        "adapter_parameters": sum(p.numel() for p in zero_adapter.parameters()),
        "frozen_genx_parameters": sum(p.numel() for p in upstream.model.parameters()),
        "genx_state_sha256": {"before": initial_state, "after_overfit": after_overfit, "after_fit": final_state},
        "optimizer_only_adapter": True, "genx_eval_no_grad_no_parameter_change": True,
        "zero_output_parity": parity, "overfit": check, "folds": fold_reports, "refit_all": refit,
        "weights_sha256": weight_hash,
        "dataset_check": split_check,
        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
        "seconds": perf_counter() - start,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    from .scripts.plot_m1 import plot_curves
    plot_curves(output)
    print(f"saved run to {output}; frozen GenX verified; loss curves exported", flush=True)


def main():
    args, cfg = parse_args()
    settings = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key not in {*asdict(cfg), "config", "output", "print_config"}
    }
    settings["training"] = asdict(cfg)
    if args.print_config:
        print(yaml.safe_dump(settings, allow_unicode=True, sort_keys=False))
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable in this process")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "resolved_config.yaml").write_text(yaml.safe_dump(settings, allow_unicode=True, sort_keys=False))
    with SummaryWriter(str(args.output / "tensorboard"), flush_secs=1) as event_writer:
        run(args, cfg, event_writer)


if __name__ == "__main__":
    main()
