"""Select the Stage 1 1207 base, profile latency, or compare all four 1207 models."""

import argparse
from contextlib import ExitStack
import json

from diag_guidance import centering_priority
from diag_stage2_head_to_head import (
    LAYOUTS, ROOT, SEEDS, SerialCudaWorker, capture_inputs, capture_result, dump,
    load_layout, run_benchmark, scaling, summarize_methods,
)


DEV_CHECKPOINTS = {name: name for name in ("stage1_1207_run01", "stage1_1207_reg")}
DEV_REPORT = ROOT / "outputs/diag_stage1_1207_dev.json"
LATENCY_REPORT = ROOT / "outputs/diag_stage2_1207_latency.json"
HEAD_TO_HEAD_REPORT = ROOT / "outputs/diag_stage2_1207_head_to_head.json"
HEAD_TO_HEAD_CHECKPOINTS = dict(stage1="stage1_1207_run01", stage2A="stage2A_1207_v2",
                                stage2B1="stage2B1_1207_v2", teacher="stage1_1207_run01")
REG_J15_REPORT = ROOT / "outputs/diag_phase4_stage2_1207_reg_j15.json"
REG_J15_CHECKPOINTS = dict(stage1="stage1_1207_reg", teacher="stage1_1207_reg",
                          stage2A="stage2A_1207_reg_j15", stage2B1="stage2B1_1207_reg_j15")


def select(worker):
    runs = []
    identities = {}
    for layout in LAYOUTS["dev"]:
        env = load_layout(ROOT / "layouts" / f"{layout}.yaml", scene_seed=0)
        try:
            inputs = capture_inputs(env)
            for seed in SEEDS:
                run, infos = capture_result(env, inputs, layout, "dev", seed,
                                            len(runs) % len(DEV_CHECKPOINTS), worker,
                                            checkpoints=DEV_CHECKPOINTS)
                runs.append(run)
                for name, info in infos.items():
                    identity = info["checkpoint_sha256"]
                    if identities.setdefault(name, identity) != identity:
                        raise RuntimeError(f"Checkpoint changed during selection: {name}")
                counts = {name: result["metrics"]["effective_grasps"]
                          for name, result in run["methods"].items()}
                print(f"{layout} seed {seed}: {counts}", flush=True)
        finally:
            env.close()
    metrics, _ = summarize_methods(runs, DEV_CHECKPOINTS)

    def selection_key(name):
        row = metrics[name]
        return row["effective_grasps"], row["effective_and_ik_reachable"], -row["collision_rate"], centering_priority(row)

    selected = max(metrics, key=selection_key)
    report = dict(selected=selected, checkpoint_sha256=identities, methods=metrics, runs=runs,
                  settings=dict(scene_seed=0, diffusion_seeds=SEEDS, count=32, guidance_scale=0,
                                residual_strength=.5, denoising_steps=20, layouts=LAYOUTS["dev"]),
                  selection_rule="Maximize effective count, then effective+IK count, then minimize collision rate "
                                 "and mean centering error in that order.")
    dump(DEV_REPORT, report)
    print(json.dumps(dict(selected=selected, methods=metrics), indent=2), flush=True)


def profile(worker):
    selection = json.loads(DEV_REPORT.read_text())
    selected = selection["selected"]
    checkpoints = dict(stage2A="stage2A_1207_v2", stage2B1="stage2B1_1207_v2", teacher=selected)
    env = load_layout(ROOT / "layouts/apple_clutter.yaml", scene_seed=0)
    try:
        rows = scaling(capture_inputs(env), worker, smoke=False, checkpoints=checkpoints, repeats=9)
    finally:
        env.close()
    by_count = {}
    for row in rows:
        if row["model"] == "teacher" and row["checkpoint_sha256"] != selection["checkpoint_sha256"][selected]:
            raise RuntimeError("Teacher checkpoint differs from the selected Stage 1 checkpoint")
        by_count.setdefault(row["count"], {})[row["model"]] = row["inference_s"]
    speedup = {count: timings["teacher"] / timings["stage2B1"] for count, timings in by_count.items()}
    dump(LATENCY_REPORT, dict(checkpoints=checkpoints, batch_scaling=rows, b1_speedup=speedup))
    if any(ratio <= 1. for ratio in speedup.values()):
        raise RuntimeError("B1 did not beat Teacher v2 at every batch size")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    comparisons = {"head-to-head": (HEAD_TO_HEAD_CHECKPOINTS, HEAD_TO_HEAD_REPORT),
                   "head-to-head-reg-j15": (REG_J15_CHECKPOINTS, REG_J15_REPORT)}
    parser.add_argument("mode", choices=("dev", "latency", *comparisons))
    parser.add_argument("--smoke", action="store_true", help="Check one paired head-to-head block")
    args = parser.parse_args()
    if args.smoke and args.mode not in comparisons:
        parser.error("--smoke requires a head-to-head mode")
    with ExitStack() as stack:
        worker = SerialCudaWorker(stack)
        if args.mode in comparisons:
            checkpoints, output = comparisons[args.mode]
            run_benchmark(worker, smoke=args.smoke, checkpoints=checkpoints, output=output, include_scaling=False)
        else:
            (select if args.mode == "dev" else profile)(worker)


if __name__ == "__main__":
    main()
