"""Train and test the CPU candidate reranker on seed-disjoint retained pools."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .build_m3_dataset import FEATURES
from .frozen_genx import file_sha256


BETAS = (0, .05, .1, .2, .5, 1, 2)


def model():
    return nn.Sequential(nn.Linear(558, 64), nn.SiLU(), nn.Linear(64, 32),
                         nn.SiLU(), nn.Linear(32, 1), nn.Flatten(0))


def load_data(root):
    manifest = json.loads((root / "dataset_manifest.json").read_text())
    for name in ("features.pt", "candidates.jsonl"):
        if file_sha256(root / name) != manifest["sha256"][name]:
            raise ValueError(f"dataset hash mismatch: {name}")
    x = torch.load(root / "features.pt", weights_only=True, map_location="cpu")
    rows = [json.loads(line) for line in (root / "candidates.jsonl").read_text().splitlines()]
    if x.shape != (len(rows), 558) or manifest["feature_layout"] != FEATURES:
        raise ValueError("feature shape or schema mismatch")
    by_group = {}
    for i, row in enumerate(rows):
        if row["retained_by_topk"]:
            by_group.setdefault((row["split"], row["scene"], row["seed"], row["lambda"]), []).append(i)
    splits = {}
    for (split, scene, seed, strength), indices in by_group.items():
        indices.sort(key=lambda i: rows[i]["rank"])
        group = [rows[i] for i in indices]
        if len(group) != 40 or seed != manifest["split_seeds"][split]:
            raise ValueError("invalid retained pool or split")
        labels = torch.tensor([-1 if r["joint_label"] is None else r["joint_label"] for r in group],
                              dtype=torch.float32)
        splits.setdefault(split, []).append((x[indices], labels, group))
    if set(splits) != {"train", "validation", "test"} or any(len(g) != 8 for g in splits.values()):
        raise ValueError("missing independent seed split")
    return splits


def group_loss(net, x, labels, *, hard_negative_count=10, hard_negative_weight=1.0):
    known = labels >= 0
    logits = net(x[known])
    targets = labels[known]
    if not len(targets):
        return None
    weights = torch.ones_like(targets)
    hard = (targets == 0).nonzero(as_tuple=True)[0][:hard_negative_count]
    weights[hard] = hard_negative_weight
    bce = (F.binary_cross_entropy_with_logits(logits, targets, reduction="none") * weights).sum() / weights.sum()
    positive = logits[targets == 1]
    # Rows are in original descending order.
    negative = logits[hard]
    pair = F.softplus(negative[None, :] - positive[:, None]).mean() if len(positive) and len(negative) else bce.new_zeros(())
    return bce + .5 * pair, bce, pair, len(positive) * len(negative)


def ranking(rows, order):
    selected = rows[int(order[0])]
    ranked = [rows[int(i)] for i in order]
    passed = [i for i, row in enumerate(ranked, 1) if row["joint_label"] == 1]
    return {"hit1": bool(passed and passed[0] == 1), "hit5": bool(passed and passed[0] <= 5),
            "best_rank": passed[0] if passed else None, "genx_score": selected["score"],
            "label": selected["joint_label"], "candidate": [selected["sampler_pass"], selected["sample_index"]]}


@torch.inference_mode()
def predict(net, groups, center, scale):
    return [net((x - center) / scale).sigmoid().numpy() for x, _, _ in groups]


def sort_scores(scores):
    return np.argsort(-np.asarray(scores), kind="stable")


def validate_beta(groups, predictions, beta):
    reports = [ranking(rows, sort_scores([r["score"] + beta * p for r, p in zip(rows, prob, strict=True)]))
               for (_, _, rows), prob in zip(groups, predictions, strict=True)]
    return (sum(r["hit1"] for r in reports), sum(r["hit5"] for r in reports),
            -sum(r["best_rank"] or 41 for r in reports))


def test(run, splits):
    weight_path = run / "reranker.pt"
    checkpoint = torch.load(weight_path, map_location="cpu", weights_only=True)
    if checkpoint["dataset_sha256"] != file_sha256(run / "dataset_manifest.json"):
        raise ValueError("checkpoint dataset differs")
    net = model().eval()
    net.load_state_dict(checkpoint["state_dict"], strict=True)
    center, scale, beta = checkpoint["center"], checkpoint["scale"], checkpoint["beta"]
    groups = splits["test"]
    predicted = predict(net, groups, center, scale)
    results, times = [], []
    for (x, labels, rows), probability in zip(groups, predicted, strict=True):
        scores = np.array([r["score"] for r in rows])
        blocks = x.split([512, 6, 17, 6, 7, 9, 1], dim=-1)
        with torch.inference_mode():
            for repeat in range(110):
                started = perf_counter()
                features = torch.cat(blocks, dim=-1)
                sort_scores(scores + beta * net((features - center) / scale).sigmoid().numpy())
                if repeat >= 10:
                    times.append((perf_counter() - started) * 1000)
        methods = {
            "genx": np.arange(len(rows)),
            "oracle": sort_scores((labels.numpy() == 1).astype(int)),
            "mlp": sort_scores(probability),
            "fusion": sort_scores(scores + beta * probability),
        }
        by_method = {name: ranking(rows, ordering) for name, ordering in methods.items()}
        for entry in by_method.values():
            entry["changed_from_genx"] = entry["candidate"] != by_method["genx"]["candidate"]
        results.append({"scene": rows[0]["scene"], "lambda": rows[0]["lambda"], "methods": by_method})
    aggregate = {}
    for subset, data in (("all", results), ("lambda_0.5", [r for r in results if r["lambda"] == .5])):
        aggregate[subset] = {}
        for method in ("genx", "oracle", "mlp", "fusion"):
            values = [r["methods"][method] for r in data]
            aggregate[subset][method] = {
                "groups": len(values), "hit1": sum(v["hit1"] for v in values),
                "hit5": sum(v["hit5"] for v in values),
                "mean_best_rank": mean([v["best_rank"] or 41 for v in values]),
                "top1_unknown": sum(v["label"] is None for v in values),
                "mean_selected_genx_score": mean(v["genx_score"] for v in values),
            }
    report = {"beta": beta, "best_epoch": checkpoint["epoch"], "test_seed": groups[0][2][0]["seed"],
              "aggregate": aggregate, "groups": results,
              "timing": {"scope": "CPU, 40 prepared feature blocks to ranking; concat, normalization, forward, sigmoid and sort",
                         "n": len(times), "median_ms": float(np.median(times)), "p95_ms": float(np.quantile(times, .95))}}
    (run / "test_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(aggregate, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--test-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(3003)
    splits = load_data(args.run)
    if args.test_only:
        test(args.run, splits)
        return
    train, validation = splits["train"], splits["validation"]
    known = torch.cat([x[label >= 0] for x, label, _ in train])
    center = known.mean(dim=0)
    std = known.std(dim=0, unbiased=False)
    scale = torch.where(std >= .01, std, torch.ones_like(std))
    with torch.random.fork_rng(devices=[]):
        batch_net = model()
        batch_optimizer = torch.optim.AdamW(batch_net.parameters(), lr=1e-3)
        x, labels, _ = train[0]
        x = (x - center) / scale
        before = float(group_loss(batch_net, x, labels)[0].detach())
        for _ in range(20):
            batch_optimizer.zero_grad(set_to_none=True)
            loss = group_loss(batch_net, x, labels)[0]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(batch_net.parameters(), 1.0, error_if_nonfinite=True)
            batch_optimizer.step()
        after = float(group_loss(batch_net, x, labels)[0].detach())
        if not after < before:
            raise RuntimeError("fixed-pool gradient smoke test failed")
    (args.run / "smoke.json").write_text(json.dumps({"steps": 20, "before": before, "after": after}) + "\n")
    net = model()
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    log, best = [], None
    for epoch in range(1, 81):
        net.train()
        losses = [group_loss(net, (x - center) / scale, labels) for x, labels, _ in train]
        losses = [row for row in losses if row is not None]
        total = torch.stack([row[0] for row in losses]).mean()
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True))
        if not torch.isfinite(total) or norm <= 0:
            raise RuntimeError("nonfinite training or missing gradient")
        optimizer.step()
        net.eval()
        predictions = predict(net, validation, center, scale)
        with torch.no_grad():
            val_losses = [group_loss(net, (x - center) / scale, labels) for x, labels, _ in validation]
            val_bce = mean(float(item[1]) for item in val_losses if item is not None)
        objectives = {beta: validate_beta(validation, predictions, beta) for beta in BETAS}
        beta = max(BETAS, key=lambda b: (*objectives[b], -b))
        objective = (*objectives[beta], -val_bce, -beta)
        log.append({"epoch": epoch, "train_loss": float(total.detach()),
                    "train_bce": mean(float(row[1].detach()) for row in losses),
                    "train_pairwise": mean(float(row[2].detach()) for row in losses),
                    "pairs": sum(row[3] for row in losses), "grad_norm": norm,
                    "validation_bce": val_bce, "validation_top1": objectives[beta][0],
                    "validation_top5": objectives[beta][1], "beta": beta})
        if best is None or objective > best:
            best = objective
            torch.save({"state_dict": net.state_dict(), "center": center, "scale": scale,
                        "epoch": epoch, "beta": beta, "feature_layout": FEATURES,
                        "validation_objectives": [[b, list(v)] for b, v in objectives.items()],
                        "dataset_sha256": file_sha256(args.run / "dataset_manifest.json")},
                       args.run / "reranker.pt")
    with (args.run / "learning.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(log[0]))
        writer.writeheader()
        writer.writerows(log)
    print(f"train loss {log[0]['train_loss']:.4f} -> {log[-1]['train_loss']:.4f}; run --test-only to evaluate fixed checkpoint")


if __name__ == "__main__":
    main()
