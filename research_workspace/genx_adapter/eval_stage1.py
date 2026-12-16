"""Paired 20-step GenX sampling with offline CAD clearance and endpoint IK."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist
import torch

from .dataset_1201 import load_1201_splits, table_condition
from .evaluate_m2 import angles, audit_candidate, geometry_context
from .frozen_genx import FrozenGenX, file_sha256
from .infer import sample
from .model import load_adapter
from .round2 import write_json


def evaluate_run(genx, adapter, scene, strength, seed, context, workers):
    poses, scores, *_ = sample(genx, scene, adapter, strength, seed, count=64, passes=2)
    retained = np.argsort(-scores.reshape(2, 64), kind="stable")[:, :20] + np.array([[0], [64]])
    rows = ({"pose_base_asset": pose, "score": float(score)} for pose, score in zip(poses, scores))
    checks = workers.map(audit_candidate, ((row, *context) for row in rows), chunksize=8)
    passes = np.asarray([(r["table_pass"], r["ik"]["status"] == "pass") for r in checks])
    passes = np.column_stack((passes, passes.all(axis=1)))
    top = poses[retained.ravel()]
    i, j = np.triu_indices(len(top), 1)
    return (passes.sum(axis=0), passes[retained.ravel()].sum(axis=0),
            1000 * pdist(top[:, :3, 3]), angles(top[i, :3, :3], top[j, :3, :3]))


def summarize(runs):
    all_counts, top_counts, translations, rotations = zip(*runs)

    def rates(counts, size):
        totals = np.sum(counts, axis=0)
        n = len(runs) * size
        return {"n": n, **dict(zip(("table_pass_rate", "endpoint_ik_pass_rate", "joint_pass_rate"),
                                   (totals / n).tolist()))}

    top40 = rates(top_counts, 40)
    top40.update(translation_diversity_median_mm=float(np.median(np.concatenate(translations))),
                 rotation_diversity_median_deg=float(np.median(np.concatenate(rotations))))
    return {"runs": len(runs), "all128": rates(all_counts, 128), "top40": top40}


def report(rows):
    lines = ["# Stage 1 离线评估 / Offline evaluation", "",
             "每场景、每种子生成 2 × 64 个抓取，每次保留评分最高的 20 个。"
             " Each scene and seed uses two 64-grasp, 20-step passes. Top-40 retains 20 per pass.",
             "", "通过率涵盖桌面 CAD 净空、终点 IK 和两项同时通过。"
             " Rates use all candidates in the indicated pool. Unsuccessful IK solves count as unconfirmed.",
             "", "| Split | λ | CAD 128 | IK 128 | Joint 128 | CAD 40 | IK 40 | Joint 40 | Δt₄₀ (mm) | ΔR₄₀ (°) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        rates = [row[pool][key] for pool in ("all128", "top40")
                 for key in ("table_pass_rate", "endpoint_ik_pass_rate", "joint_pass_rate")]
        top = row["top40"]
        cells = [row["split"], f"{row['lambda']:g}", *(f"{r:.1%}" for r in rates),
                 f"{top['translation_diversity_median_mm']:.2f}", f"{top['rotation_diversity_median_deg']:.2f}"]
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "多样性取每组 Top-40 内姿态对距离的合并中位数。"
                  " Diversity pools within-run Top-40 pairs across scenes and seeds. "
                  "Per-object results are in `eval_summary.json`."])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", choices=["val", "test"], default=["val", "test"])
    parser.add_argument("--lambdas", nargs="+", type=float, default=[0., 0.5, 0.75, 1.])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    device = torch.device("cuda:0" if args.device == "cuda" else args.device)
    adapter, metadata = load_adapter(args.weights)
    cfg = metadata["training"]
    whole_grasp = Path(cfg["whole_grasp"])
    use_plane = metadata["features"].get("use_recorded_table_plane", False)
    _, val, test, features, _ = load_1201_splits(
        cfg["train_root"], cfg["test_root"], whole_grasp, expected_splits=metadata.get("splits", {}),
        use_recorded_table_plane=use_plane)
    scenes = [(split, scene) for split in args.splits for scene in {"val": val, "test": test}[split]]
    genx = FrozenGenX(whole_grasp / "third_party/GraspGenX", [s.meta for _, s in scenes], device)
    if genx.identity != metadata["genx"] or features != metadata["features"]:
        raise ValueError("Checkpoint GenX or conditioning features differ from the evaluation captures")
    adapter.to(device).requires_grad_(False)
    groups, objects = defaultdict(list), defaultdict(list)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as workers:
        for split, scene in scenes:
            context = geometry_context(scene.meta, whole_grasp)
            if use_plane:
                normal, height = table_condition(scene.meta, use_recorded_table_plane=True)
                context = (*context[:4], np.r_[normal, -height], *context[5:])
            for seed in args.seeds:
                for strength in args.lambdas:
                    result = evaluate_run(genx, adapter, scene, strength, seed, context, workers)
                    groups[split, strength].append(result)
                    objects[split, strength, scene.object_id].append(result)
            print(f"{split} {scene.scene_id} complete", flush=True)

    rows = [{"split": split, "lambda": strength, **summarize(runs)}
            for (split, strength), runs in groups.items()]
    by_object = [{"split": split, "lambda": strength, "object_id": obj, **summarize(runs)}
                 for (split, strength, obj), runs in objects.items()]
    write_json(args.output / "eval_summary.json", {
        "weights_sha256": file_sha256(args.weights), "seeds": args.seeds, "steps": genx.identity["inference_steps"],
        "use_recorded_table_plane": use_plane,
        "scenes": {s: [scene.scene_id for split, scene in scenes if split == s] for s in args.splits},
        "passes": 2, "per_pass": 64, "top_per_pass": 20, "by_split_lambda": rows, "by_object": by_object})
    (args.output / "EVAL_REPORT.md").write_text(report(rows))


if __name__ == "__main__":
    main()
