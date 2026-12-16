"""Train a full-candidate MLP and build fixed-budget candidate pools."""
import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.distance import cdist
import torch

from .build_m3_dataset import FEATURES, assemble_group, group_key, unique_index
from .frozen_genx import file_sha256
from .train_m3 import group_loss, model, sort_scores


BUDGET = 40
STRENGTHS = (0., .1, .5, 1.)
BETAS = (0., .05, .1, .2, .35, .5, 1., 2.)
DIVERSITY_PENALTIES = (.025, .05, .10, .20)
MIN_QUALITY_RATIO = .95
MIN_DIVERSITY_RATIO = .90


@dataclass
class Group:
    rows: list
    features: torch.Tensor
    labels: torch.Tensor
    scores: np.ndarray
    passes: np.ndarray
    table_pass: np.ndarray
    poses: np.ndarray

    @property
    def key(self):
        r = self.rows[0]
        return (r["scene_id"], r["seed"], r["lambda"])

    def genx_order(self):
        # Original policy: rank within each pass, take 20 per pass, then merge by score.
        by_pass = [np.flatnonzero(self.passes == p) for p in (0, 1)]
        pool = np.sort(np.concatenate([idx[sort_scores(self.scores[idx])[:20]] for idx in by_pass]))
        return pool[sort_scores(self.scores[pool])]


def dataset(reference, independent):
    manifest_path = reference / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    sources = {"m3_manifest": file_sha256(manifest_path)}
    for name in ("candidates.jsonl", "features.pt"):
        sources[name] = file_sha256(reference / name)
        if sources[name] != manifest["sha256"][name]:
            raise ValueError(f"M2.6 data hash differs: {name}")
    rows = [json.loads(line) for line in (reference / "candidates.jsonl").read_text().splitlines()]
    features = torch.load(reference / "features.pt", map_location="cpu", weights_only=True)
    if len(rows) != 3072 or features.shape != (3072, 558) or manifest["feature_layout"] != FEATURES:
        raise ValueError("unexpected M2.6 candidate data")
    reference_generation = reference / "generation.json"
    reference_checked = reference / "candidate_checks.json"
    old_generation = json.loads(reference_generation.read_text())
    old_checked = unique_index(json.loads(reference_checked.read_text()), group_key)
    if file_sha256(reference_checked) != manifest["sha256"]["candidate_checks.json"]:
        raise ValueError("M3 check manifest mismatch")
    # The original manifest keyed hashes by basename; the M2 reference and M3 run
    # were both named generation.json. Cross-check against the authenticated M3 joins.
    old_features, old_rows = [], []
    for group in old_generation["runs"]:
        key = group_key(group)
        split = {42: "train", 43: "validation", 44: "test"}[key[1]]
        vectors, candidates = assemble_group(group, old_checked[key]["candidates"], split)
        old_features.extend(vectors)
        old_rows.extend(candidates)
    if old_rows != rows or not torch.equal(torch.tensor(np.asarray(old_features), dtype=torch.float32), features):
        raise ValueError("M3 source no longer reproduces the archived dataset")
    sources["m3_generation"] = file_sha256(reference_generation)
    generation_file = independent / "generation.json"
    checked_file = independent / "candidate_checks.json"
    new = json.loads(generation_file.read_text())
    checked = unique_index(json.loads(checked_file.read_text()), group_key)
    generated = unique_index(new["runs"], group_key)
    if len(checked) != 8 or set(checked) != set(generated) or {key[1] for key in generated} != {45}:
        raise ValueError("missing independent seed 45 groups")
    identity = {k: old_generation[k] for k in ("weights_sha256", "genx_state_sha256")}
    if any(new[k] != v for k, v in identity.items()):
        raise ValueError("frozen model hashes differ")
    extra_features = []
    for key, group in generated.items():
        vectors, candidates = assemble_group(group, checked[key]["candidates"], "final")
        extra_features.extend(vectors)
        rows.extend(candidates)
    features = torch.cat((features, torch.tensor(np.asarray(extra_features), dtype=torch.float32)))
    if features.shape != (4096, 558) or not torch.isfinite(features).all():
        raise ValueError("invalid candidate features")
    sources.update(seed45_generation=file_sha256(generation_file), seed45_checks=file_sha256(checked_file))
    seen = set()
    pairing = {}
    groups = {}
    for i, row in enumerate(rows):
        scene, seed, strength = group_key(row)
        pair = (scene, seed, row["sampler_pass"], row["sample_index"])
        key = (*pair, strength)
        if key in seen:
            raise ValueError(f"duplicate candidate {key}")
        seen.add(key)
        pairing.setdefault(pair, set()).add(strength)
        expected = 0 if not row["table_pass"] else 1 if row["ik"] == "pass" else None
        if row["joint_label"] != expected:
            raise ValueError(f"incorrect known/unknown label for {key}")
        groups.setdefault((scene, seed, strength), []).append(i)

    if any(strengths != set(STRENGTHS) for strengths in pairing.values()):
        raise ValueError("incomplete paired trajectories")
    by_seed = {seed: [] for seed in (42, 43, 44, 45)}
    for (_, seed, _), indices in sorted(groups.items()):
        order = sorted(indices, key=lambda i: rows[i]["rank"])
        subset = [rows[i] for i in order]
        if len(subset) != 128 or [r["rank"] for r in subset] != list(range(1, 129)):
            raise ValueError("expected all 128 candidates")
        group = Group(
            subset, features[order],
            torch.tensor([-1 if r["joint_label"] is None else r["joint_label"] for r in subset],
                         dtype=torch.float32),
            np.array([r["score"] for r in subset]),
            np.array([r["sampler_pass"] for r in subset]),
            np.array([r["table_pass"] for r in subset]),
            np.array([r["pose_base_asset"] for r in subset]),
        )
        if group.genx_order().tolist() != [j for j, r in enumerate(subset) if r["retained_by_topk"]]:
            raise ValueError("old and recomputed original Top-40 differ")
        by_seed[seed].append(group)
    if any(len(groups) != 8 for groups in by_seed.values()):
        raise ValueError("each seed must contain both scenes and all four strengths")
    return by_seed, {"sources": sources, "frozen": identity, "rows": len(rows), "paired_groups": len(pairing),
                     "split": {"training": 42, "validation": 43, "reference": 44, "final": 45},
                     "feature_layout": FEATURES}


def distances(poses):
    translation = cdist(poses[:, :3, 3], poses[:, :3, 3])
    rot = poses[:, :3, :3].reshape(len(poses), 9)
    rotation = np.degrees(np.arccos(np.clip((rot @ rot.T - 1) / 2, -1, 1)))
    return translation, rotation


def select_diverse(score, similarity, penalty):
    if penalty == 0:
        return sort_scores(score)[:BUDGET]
    selected = [int(np.argmax(score))]
    max_similarity = similarity[selected[0]].copy()
    for _ in range(1, BUDGET):
        objective = score - penalty * max_similarity
        objective[selected] = -np.inf
        best = int(np.argmax(objective))
        selected.append(best)
        np.maximum(max_similarity, similarity[best], out=max_similarity)
    return np.array(selected)


def similarity_matrix(metric):
    t, r = metric
    return np.exp(-0.5 * ((t / .05)**2 + (r / 30.)**2))


def pool_metrics(group, order, metric):
    if len(order) != BUDGET or len(np.unique(order)) != BUDGET:
        raise ValueError("candidate budget or uniqueness violated")
    labels = group.labels.numpy()[order]
    hits = np.flatnonzero(labels == 1)
    stop = int(hits[0] + 1) if len(hits) else BUDGET
    idx = np.triu_indices(BUDGET, k=1)
    t, r = [values[np.ix_(order, order)][idx] for values in metric]
    return {"feasible": len(hits), "rate": len(hits) / BUDGET,
            "unknown": int(np.count_nonzero(labels < 0)), "hit1": bool(labels[0] == 1),
            "hit5": bool(np.any(labels[:5] == 1)), "best_rank": int(hits[0] + 1) if len(hits) else None,
            "top1_label": None if labels[0] < 0 else int(labels[0]),
            "mean_genx_score": float(group.scores[order].mean()), "top1_genx_score": float(group.scores[order[0]]),
            "translation_diversity_mm": float(1000 * np.median(t)), "rotation_diversity_deg": float(np.median(r)),
            "cad_checks_to_first_or_exhaustion": stop,
            "ik_calls_to_first_or_exhaustion": int(group.table_pass[order[:stop]].sum()),
            "ik_calls_if_check_all": int(group.table_pass[order].sum())}


def aggregate(rows):
    total = sum(r["feasible"] for r in rows)
    result = {
        "groups": len(rows), "feasible": total, "rate": total / (BUDGET * len(rows)),
        "mean_pool_feasible_count": total / len(rows), "unknown": sum(r["unknown"] for r in rows),
        "hit1": sum(r["hit1"] for r in rows), "hit5": sum(r["hit5"] for r in rows),
    }
    for key in ("mean_genx_score", "top1_genx_score", "translation_diversity_mm", "rotation_diversity_deg",
                "cad_checks_to_first_or_exhaustion", "ik_calls_to_first_or_exhaustion", "ik_calls_if_check_all"):
        result[key] = float(np.mean([r[key] for r in rows]))
    return result


def evaluate_fusion(groups, probs, metrics, similarities, beta, penalty=0.):
    return aggregate([
        pool_metrics(g, select_diverse(g.scores + beta * probability, similarity, penalty), metric)
        for g, probability, metric, similarity in zip(groups, probs, metrics, similarities, strict=True)
    ])


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["feature_layout"] != FEATURES:
        raise ValueError("reranker feature schema mismatch")
    net = model().eval()
    net.load_state_dict(checkpoint["state_dict"], strict=True)
    return net, checkpoint


@torch.inference_mode()
def probability(net, checkpoint, features):
    return net((features - checkpoint["center"]) / checkpoint["scale"]).sigmoid().numpy()


def within_floors(candidate, baseline):
    return (candidate["mean_genx_score"] >= MIN_QUALITY_RATIO * baseline["mean_genx_score"]
            and all(candidate[key] >= MIN_DIVERSITY_RATIO * baseline[key]
                    for key in ("translation_diversity_mm", "rotation_diversity_deg")))


def fit(train, validation, output, manifest):
    torch.manual_seed(3101)
    known = torch.cat([g.features[g.labels >= 0] for g in train])
    center = known.mean(dim=0)
    std = known.std(dim=0, unbiased=False)
    scale = torch.where(std >= .01, std, torch.ones_like(std))
    net = model()
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    val_metrics = [distances(g.poses) for g in validation]
    baseline = aggregate([pool_metrics(g, g.genx_order(), metric)
                          for g, metric in zip(validation, val_metrics, strict=True)])
    log, best_objective, selected = [], None, None
    normalizer = {"center": center, "scale": scale}
    for epoch in range(1, 81):
        net.train()
        losses = [group_loss(net, (g.features - center) / scale, g.labels,
                             hard_negative_count=20, hard_negative_weight=2.) for g in train]
        loss = torch.stack([item[0] for item in losses]).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True))
        if not torch.isfinite(loss) or grad <= 0:
            raise RuntimeError("nonfinite loss or gradient during M3.1")
        optimizer.step()
        net.eval()
        probs = [probability(net, normalizer, g.features) for g in validation]
        scores = {beta: evaluate_fusion(validation, probs, val_metrics, [None] * len(validation), beta)
                  for beta in BETAS}
        for beta, values in scores.items():
            passes = within_floors(values, baseline) and values["hit1"] >= baseline["hit1"]
            objective = (passes, values["feasible"], values["hit1"], values["hit5"],
                         values["mean_genx_score"], -beta)
            if best_objective is None or objective > best_objective:
                best_objective = objective
                selected = {**normalizer, "format": "genx-pool-reranker-m31-v1",
                            "state_dict": {key: value.detach().clone() for key, value in net.state_dict().items()},
                            "feature_layout": FEATURES, "epoch": epoch, "beta": beta,
                            "validation_fusion": values, "validation_floors_and_top1_met": passes,
                            "data": manifest}
        log.append({"epoch": epoch, "train_loss": float(loss.detach()), "gradient_norm": grad,
                    "bce": float(torch.stack([item[1].detach() for item in losses]).mean()),
                    "pairwise": float(torch.stack([item[2].detach() for item in losses]).mean()),
                    "pairs": sum(item[3] for item in losses),
                    "best_validation_feasible": best_objective[1], "best_validation_hit1": best_objective[2]})
    net.load_state_dict(selected["state_dict"])
    probs = [probability(net, normalizer, g.features) for g in validation]
    similarities = [similarity_matrix(metric) for metric in val_metrics]
    sweep = {penalty: evaluate_fusion(validation, probs, val_metrics, similarities, selected["beta"], penalty)
             for penalty in DIVERSITY_PENALTIES}
    fusion = selected["validation_fusion"]
    # Keep the diversity arm separate even when no nonzero penalty meets validation eligibility.
    eligible = [p for p, v in sweep.items() if within_floors(v, baseline)
                and v["feasible"] >= fusion["feasible"] - len(validation)]
    def dispersion(p):
        v = sweep[p]
        return (v["translation_diversity_mm"] / baseline["translation_diversity_mm"]
                + v["rotation_diversity_deg"] / baseline["rotation_diversity_deg"])

    penalty = max(eligible or list(sweep), key=lambda p: (dispersion(p), -p))
    selected.update(diversity_penalty=penalty, validation_genx=baseline,
                    diversity_passed_validation_floors=bool(eligible),
                    validation_diversity_sweep=[[p, values] for p, values in sweep.items()])
    torch.save(selected, output / "pool_reranker.pt")
    with (output / "training.csv").open("w", newline="") as f:
        csv_writer = csv.DictWriter(f, fieldnames=list(log[0]))
        csv_writer.writeheader()
        csv_writer.writerows(log)
    print(f"epoch={selected['epoch']} beta={selected['beta']} diversity={penalty}, "
          f"loss={log[0]['train_loss']:.4f}->{log[-1]['train_loss']:.4f}", flush=True)


def test_groups(groups, old, new, benchmark=False):
    old_net, old_checkpoint = old
    net, checkpoint = new
    results, timings = [], {}
    for group in groups:
        metric = distances(group.poses)

        def current_m3():
            baseline = group.genx_order()
            p = probability(old_net, old_checkpoint, group.features[baseline])
            return baseline[sort_scores(group.scores[baseline] + old_checkpoint["beta"] * p)]

        def full_mlp():
            return sort_scores(probability(net, checkpoint, group.features))[:BUDGET]

        def full_fusion():
            p = probability(net, checkpoint, group.features)
            return sort_scores(group.scores + checkpoint["beta"] * p)[:BUDGET]

        def diverse():
            p = probability(net, checkpoint, group.features)
            similarity = similarity_matrix(distances(group.poses))
            return select_diverse(group.scores + checkpoint["beta"] * p, similarity,
                                  checkpoint["diversity_penalty"])

        methods = {"genx_top40": group.genx_order, "m3_top40": current_m3,
                   "genx_global_top40": lambda: sort_scores(group.scores)[:BUDGET], "full_mlp": full_mlp,
                   "full_fusion": full_fusion, "diverse_fusion": diverse}
        report = {}
        for name, select in methods.items():
            order = select()
            report[name] = {"metrics": pool_metrics(group, order, metric),
                            "candidate_ids": [[group.rows[i]["sampler_pass"], group.rows[i]["sample_index"]]
                                              for i in order]}
            if benchmark:
                for _ in range(10):
                    select()
                samples = timings.setdefault(name, [])
                for _ in range(80):
                    started = perf_counter()
                    select()
                    samples.append(1000 * (perf_counter() - started))
        labels = group.labels.numpy()
        row = group.rows[0]
        generated_feasible = int(np.count_nonzero(labels == 1))
        results.append({"scene_id": row["scene_id"], "scene": row["scene"], "seed": row["seed"],
                        "lambda": row["lambda"], "generated_count": len(labels),
                        "generated_feasible": generated_feasible,
                        "oracle_pool_feasible_upper_bound": min(BUDGET, generated_feasible),
                        "generated_unknown": int(np.count_nonzero(labels < 0)), "methods": report})
    summaries = {}
    for name, rows in [("all", results), *((str(v), [r for r in results if r["lambda"] == v]) for v in STRENGTHS)]:
        summaries[name] = {
            "generated_feasible": sum(r["generated_feasible"] for r in rows),
            "generated_count": sum(r["generated_count"] for r in rows),
            "oracle_pool_feasible_upper_bound": sum(r["oracle_pool_feasible_upper_bound"] for r in rows),
            "methods": {method: aggregate([r["methods"][method]["metrics"] for r in rows])
                        for method in rows[0]["methods"]},
        }
    elapsed = {name: {"n": len(values), "median_ms": float(np.median(values)),
                      "p95_ms": float(np.quantile(values, .95))} for name, values in timings.items()}
    return {"groups": results, "summaries": summaries, "timing": elapsed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("genx_adapter/outputs/m3"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--test-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    all_seeds, manifest = dataset(args.reference, args.run / "seed45")
    if not args.test_only:
        fit(all_seeds[42], all_seeds[43], args.run, manifest)
        return
    old = load_checkpoint(args.reference / "reranker.pt")
    if old[1]["dataset_sha256"] != manifest["sources"]["m3_manifest"]:
        raise ValueError("M3 comparison checkpoint does not match the reference data")
    new = load_checkpoint(args.run / "pool_reranker.pt")
    if new[1]["data"] != manifest:
        raise ValueError("M3.1 checkpoint data differs")
    result = {"manifest": manifest, "epoch": new[1]["epoch"], "beta": new[1]["beta"],
              "checkpoint_sha256": file_sha256(args.run / "pool_reranker.pt"),
              "m3_checkpoint_sha256": file_sha256(args.reference / "reranker.pt"),
              "diversity_penalty": new[1]["diversity_penalty"],
              "timing_scope": "single-thread CPU from prepared candidates and features; warmed",
              "timing_excludes": "point encoding, feature assembly, true safety checks or planning",
              "reference_44": test_groups(all_seeds[44], old, new),
              "final_45": test_groups(all_seeds[45], old, new, benchmark=True)}
    (args.run / "pool_metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["final_45"]["summaries"]["all"], indent=2), flush=True)


if __name__ == "__main__":
    main()
