"""Render residual-Adapter total, position and rotation losses from training CSVs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt


def plot_curves(run):
    stages = [("overfit", "Fixed 4-target overfit", "step"),
              ("validation", "Manifest validation scenes", "epoch"),
              ("holdout_banana", "Validation on banana", "epoch"),
              ("holdout_radish", "Validation on radish", "epoch"),
              ("refit_all", "All 48 targets", "epoch")]
    available = [(name, title, x_key) for name, title, x_key in stages if (run / f"{name}.csv").is_file()]
    if not available:
        raise ValueError(f"no Adapter loss CSV files found in {run}")
    figure, axes = plt.subplots(len(available), 3, figsize=(14, 3 * len(available)),
                                layout="constrained", squeeze=False)
    for row_axes, (name, title, x_key) in zip(axes, available, strict=True):
        with (run / f"{name}.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        for axis, suffix, label in zip(row_axes, ("loss", "position_mse", "rotation_mse"),
                                       ("Weighted total loss", "Position MSE", "Rotation MSE"), strict=True):
            series = [(suffix, "Fixed batch")] if name == "overfit" else [
                (f"train_{suffix}", "Train"), (f"val_{suffix}", "Validation")]
            for key, legend in series:
                points = [(int(row[x_key]), float(row[key])) for row in rows if row.get(key)]
                if points:
                    axis.plot(*zip(*points), label=legend)
            if name == "overfit":
                axis.set_yscale("log")
            axis.set(title=f"{title} — {label}", xlabel=x_key.capitalize(), ylabel=label)
            axis.grid(alpha=.25)
            axis.legend()
    figure.savefig(run / "loss_curves.png", dpi=150)
    plt.close(figure)
    if (run / "validation_diagnostics.jsonl").exists():
        plot_diagnostics(run)


def plot_diagnostics(run):
    with (run / "validation.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    figure, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    series = [
        ("Learning rate", ["learning_rate", "next_learning_rate"]),
        ("Gradient L2 before clipping", ["max_grad_norm_before_clip", "mean_grad_norm_before_clip"]),
        ("Adapter residual L2", ["train_residual_l2", "val_residual_l2"]),
        ("Frozen GenX noise prediction L2", ["train_base_noise_l2", "val_base_noise_l2"]),
        ("Position residual MSE", ["train_position_mse", "val_position_mse"]),
        ("Rotation residual MSE", ["train_rotation_mse", "val_rotation_mse"]),
    ]
    for axis, (title, keys) in zip(axes.flat, series, strict=True):
        for key in keys:
            points = [(int(r['epoch']), float(r[key])) for r in rows if r.get(key)]
            if points:
                axis.plot(*zip(*points), label=key)
        axis.set(title=title, xlabel="Epoch")
        axis.grid(alpha=.25)
        axis.legend(fontsize=8)
    figure.savefig(run / "training_diagnostics.png", dpi=150)
    plt.close(figure)
    details = [json.loads(line) for line in (run / "validation_diagnostics.jsonl").read_text().splitlines()]
    validation = [r for r in details if r['split'] == 'validation']
    if not validation:
        return
    timesteps = sorted({int(t) for r in validation for t in r['by_timestep']})
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for axis, metric in zip(axes, ('position_mse', 'rotation_mse'), strict=True):
        values = np.array([[r['by_timestep'].get(str(t), {}).get(metric, np.nan) for t in timesteps]
                           for r in validation])
        heat = axis.imshow(values, aspect='auto', origin='lower', interpolation='nearest')
        axis.set(title=f"Fixed validation {metric}", xlabel="Diffusion timestep", ylabel="Epoch")
        figure.colorbar(heat, ax=axis)
    figure.savefig(run / "timestep_errors.png", dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    plot_curves(parser.parse_args().run)


if __name__ == "__main__":
    main()
