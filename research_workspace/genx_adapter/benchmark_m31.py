"""Replay the seed-45 ranked pools through actual offline CAD and endpoint IK."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .build_m3_dataset import candidate_key, group_key, unique_index
from .evaluate_m2 import geometry_context, table_clearance
from .frozen_genx import file_sha256
from .scripts.audit_compact import read_capture, read_pose, replay


def check_until_pass(ordered, context):
    vertices, chain, asset_to_tip, seed, height, margin, pregrasp = context
    ik_calls = 0
    for i, candidate in enumerate(ordered, 1):
        grasp = read_pose(candidate["pose_base_asset"])
        if table_clearance(grasp, vertices, height, pregrasp) < margin:
            if candidate["table_pass"]:
                raise ValueError("recomputed table label differs")
            continue
        if not candidate["table_pass"]:
            raise ValueError("recomputed table label differs")
        ik_calls += 1
        ik = replay(chain, grasp @ asset_to_tip, seed, "q_generation_start")
        if ik["status"] != candidate["ik"]["status"]:
            raise ValueError("recomputed IK label differs")
        if ik["status"] == "pass":
            return i, ik_calls
    return len(ordered), ik_calls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--whole-grasp", type=Path, default=Path("whole-grasp"))
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("repeat must be positive")
    pool_path = args.run / "pool_metrics.json"
    checks_path = args.run / "seed45/candidate_checks.json"
    report = json.loads(pool_path.read_text())
    if file_sha256(checks_path) != report["manifest"]["sources"]["seed45_checks"]:
        raise ValueError("check source differs from the pool experiment")
    checked = unique_index(json.loads(checks_path.read_text()), group_key)
    contexts = {}
    for archive in sorted(args.data.glob("*/scene_*.zip")):
        meta = json.loads(read_capture(archive)["scene_meta.json"])
        contexts[meta["scene_id"]] = geometry_context(meta, args.whole_grasp)
    groups = []
    for g in report["final_45"]["groups"]:
        key = group_key(g)
        rows = unique_index(checked[key]["candidates"], candidate_key)
        context = contexts[g["scene_id"]]
        methods = {}
        for name, result in g["methods"].items():
            ordered = [rows[tuple(identifier)] for identifier in result["candidate_ids"]]
            expected = (result["metrics"]["cad_checks_to_first_or_exhaustion"],
                        result["metrics"]["ik_calls_to_first_or_exhaustion"])
            if check_until_pass(ordered, context) != expected:
                raise ValueError(f"warm-up checks differ for {key}/{name}")
            methods[name] = (ordered, [])
        names = list(methods)
        for repeat in range(args.repeat):
            for name in names[repeat % len(names):] + names[:repeat % len(names)]:
                ordered, times = methods[name]
                started = perf_counter()
                check_until_pass(ordered, context)
                times.append(1000 * (perf_counter() - started))
        groups.append({"scene": g["scene"], "lambda": g["lambda"],
                       "elapsed_ms": {name: samples for name, (_, samples) in methods.items()}})
    ranking_timing = report["final_45"]["timing"]
    summary = {}
    for name in ranking_timing:
        samples = np.array([g["elapsed_ms"][name] for g in groups])
        mean_group_median = float(np.median(samples, axis=1).mean())
        summary[name] = {"check_p50_ms": float(np.median(samples)),
                         "check_p95_ms": float(np.quantile(samples, .95)),
                         "mean_of_group_check_medians_ms": mean_group_median,
                         "check_median_mean_plus_ranking_median_ms":
                             mean_group_median + ranking_timing[name]["median_ms"]}
    (args.run / "proxy_timing.json").write_text(json.dumps({
        "scope": "serial CPU CAD then bounded SciPy endpoint IK to first pass, seed 45; excludes full planning",
        "pool_metrics_sha256": file_sha256(pool_path), "repeat": args.repeat,
        "summary": summary, "groups": groups,
    }, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
