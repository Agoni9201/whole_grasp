"""Compare the four fixed Stage 1/2 configurations on paired simulation grasps."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import os
import select
import subprocess
from tempfile import TemporaryFile

from diag_guidance import (
    CLOSING_STEP_MM, COLLISION_DEPTH_MM, CONTACT_DISTANCE_MM, ROOT, OpenGripperCollision, capture_inputs,
    load_layout, measure_contact, summarize_contacts, summarize_mode,
)
import numpy as np

from sim_backend import NeroIK
from sim_pipeline import genx_bridge
from sim_pipeline.common import ADAPTER, ASSET_TCP, dump


LAYOUTS = {
    "dev": ("apple_clutter", "real_cucumber_clutter", "real_tomato_corridor", "real_banana_between_packs"),
    "held_out": ("real_bottle_sideways", "real_tissue_side_occlusion", "real_red_cube_partial_stack"),
}
SEEDS = (42, 43, 44)
CHECKPOINTS = {
    "stage1": "stage1_1201_run01",
    "stage2A": "stage2A_global_v2",
    "stage2B1": "stage2B1_local_v2",
    "teacher": "stage1_1201_run01",
}
MODELS = tuple(CHECKPOINTS)
BATCH_MODELS = ("stage2A", "stage2B1", "teacher")
BATCH_SIZES = (32, 64, 128)
LOCKED_STEP = dict(eta_pos=3., eta_rot=4.5, clip_pos=.15, clip_rot=.15, pivot_mode="tcp")
LOCKED_GUIDANCE = dict(w_obs=12., clip_norm=.15, s_min=5, s_max=16, guidance_scale=3.)
LOCKED_ENERGY = dict(obs_margin_m=.008, w_table=12., table_margin_m=.015, support_mode="jaws")
OUTPUT = ROOT / "outputs/diag_stage2_head_to_head.json"


class SerialCudaWorker:
    def __init__(self, stack):
        self.stack = stack
        self.process = None

    def start(self, command, env):
        self.log = self.stack.enter_context(TemporaryFile(mode="w+b"))
        read_fd, write_fd = os.pipe()
        self.reply = self.stack.enter_context(os.fdopen(read_fd))
        try:
            self.process = self.stack.enter_context(subprocess.Popen(
                [*command, "--serve", str(write_fd)], env=env, stdin=subprocess.PIPE,
                stdout=self.log, stderr=subprocess.STDOUT, text=True, pass_fds=(write_fd,),
            ))
        finally:
            os.close(write_fd)
        self.stack.callback(self.stop)

    def stop(self):
        try:
            self.process.stdin.close()
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()

    def __call__(self, command, *, env, timeout, **kwargs):
        if self.process is None:
            self.start(command[:2], env)
        self.process.stdin.write(command[2] + "\n")
        self.process.stdin.flush()
        if not select.select([self.reply], [], [], timeout)[0]:
            raise subprocess.TimeoutExpired(command, timeout)
        status = self.reply.readline().strip()
        if status == "0":
            return subprocess.CompletedProcess(command, 0, "", "")
        size = os.fstat(self.log.fileno()).st_size
        tail = os.pread(self.log.fileno(), 8000, max(0, size - 8000)).decode(errors="replace")
        return subprocess.CompletedProcess(command, 1, "", tail)


def gpu_snapshot(worker):
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    )
    return [line for line in result.stdout.splitlines()
            if worker.process is None or line.split(",", 1)[0] != str(worker.process.pid)]


def generate(inputs, mode, seed, count, repeats, worker, *, checkpoints=CHECKPOINTS):
    checkpoint = ADAPTER / "outputs" / checkpoints[mode] / "best.pt"
    grasps, info = genx_bridge.generate(
        *inputs, generator="E2", checkpoint=checkpoint, strength=.5, guidance_scale=3. if mode == "teacher" else 0.,
        seed=seed, count=count, passes=1, topk=count, profile_repeats=repeats, worker_runner=worker,
    )
    if [g["sample_index"] for g in grasps] != list(range(count)) or info["denoising_steps"] != 20:
        raise RuntimeError("Unexpected sampler indices or denoising schedule")
    if info["strength"] != .5 or info["guidance_scale"] != (3. if mode == "teacher" else 0.):
        raise RuntimeError(f"Unexpected sampler strength or guidance scale: {mode}")
    if mode == "teacher":
        if (info["guidance_step"] != LOCKED_STEP or info["guidance_parameters"] != LOCKED_GUIDANCE
                or info["guidance_energy"] != LOCKED_ENERGY
                or info["obstacle_mode"] != "sdf" or len(info["guidance_gradient_norms"]) != 12):
            raise RuntimeError("Teacher settings differ from locked v2 J15")
    elif (info["guidance_parameters"] is not None or info["guidance_gradient_norms"]
          or any(info["guidance_step"][key] for key in ("eta_pos", "eta_rot"))):
        raise RuntimeError(f"{mode} enabled gradient guidance")
    if bool(info["conditioning"]["local_geo_dim"]) != (mode == "stage2B1"):
        raise RuntimeError(f"{mode} loaded the wrong adapter architecture")
    if mode in ("teacher", "stage2B1"):
        states = info["sdf_stats"]["state_counts"]
        if set(states) != {"unknown", "ray_confirmed_free", "observed_occupied", "inferred_occupied"}:
            raise RuntimeError(f"{mode} did not build the four-state field")
    elif info["sdf_stats"] is not None:
        raise RuntimeError(f"{mode} unexpectedly built an SDF")
    profiles = info["cuda_profile_trials"]
    if len(profiles) != repeats or any(p["peak_cuda_allocated_bytes"] <= 0 for p in profiles):
        raise RuntimeError("Missing CUDA measurements")
    return grasps, info


def pairing(infos):
    keys = ("initial_noise_sha256", "model_centered_points_sha256")
    reference = next(iter(infos.values()))
    for key in keys:
        if any(info[key] != reference[key] for info in infos.values()):
            raise RuntimeError(f"Pairing failed for {key}")
    if "teacher" in infos and "stage1" in infos:
        if infos["teacher"]["checkpoint_sha256"] != infos["stage1"]["checkpoint_sha256"]:
            raise RuntimeError("Stage 1 and Teacher differ in checkpoint")
    if "teacher" in infos and "stage2B1" in infos:
        if infos["teacher"]["sdf_stats"]["state_counts"] != infos["stage2B1"]["sdf_stats"]["state_counts"]:
            raise RuntimeError("B1 and Teacher used different evidence states")
    return {key: reference[key] for key in keys}


def capture_result(env, inputs, layout, split, seed, offset, worker, *, checkpoints=CHECKPOINTS):
    collision = OpenGripperCollision(env)
    ik = NeroIK(env, global_seeds=0)
    observation_q = np.asarray(inputs[2])
    world_base = env.T_world_base
    asset_link7 = ASSET_TCP @ np.linalg.inv(env.T_link7_tcp)
    modes = tuple(checkpoints)
    order = modes[offset:] + modes[:offset]
    results, infos = {}, {}
    for mode in order:
        grasps, info = generate(inputs, mode, seed, 32, 1, worker, checkpoints=checkpoints)
        rows = []
        for grasp in grasps:
            contact = measure_contact(grasp, collision)
            target = world_base @ np.asarray(grasp["pose_base_asset"]) @ asset_link7
            solution = ik._dls(target, observation_q)
            reachable = solution is not None
            if reachable:
                env.validate_q(solution)
            rows.append(dict(
                **contact, sample_index=grasp["sample_index"], pose_base_asset=grasp["pose_base_asset"],
                score=grasp["genx_score"], ik_reachable=reachable, ik_solution_q=solution,
            ))
        metrics = summarize_mode(rows, grasps, info)
        metrics.update(ik_reachable=sum(row["ik_reachable"] for row in rows),
                       effective_and_ik_reachable=sum(row["effective"] and row["ik_reachable"] for row in rows))
        results[mode] = dict(
            candidates=rows, metrics=metrics,
            initial_noise_sha256=info["initial_noise_sha256"],
            model_centered_points_sha256=info["model_centered_points_sha256"],
            cuda_profile_trials=info["cuda_profile_trials"], sdf_stats=info["sdf_stats"],
            step_trace=info["step_trace"], guidance_gradient_norms=info["guidance_gradient_norms"],
        )
        infos[mode] = info
    hashes = pairing(infos)
    return dict(
        layout=layout, split=split, seed=seed, execution_order=order, observation_q=observation_q,
        target_points=len(inputs[0]), environment_points=len(inputs[1]), table_plane_base=inputs[3],
        T_base_camera=inputs[4], **hashes, methods=results,
    ), infos


def wins_ties_losses(differences):
    return dict(wins=int((differences > 0).sum()), ties=int((differences == 0).sum()),
                losses=int((differences < 0).sum()))


def paired_translation_mm(run):
    methods = run["methods"]
    a, b1 = (methods[mode]["candidates"] for mode in ("stage2A", "stage2B1"))
    if [row["sample_index"] for row in a] != [row["sample_index"] for row in b1]:
        raise RuntimeError("Stage 2-A and B1 pose indices do not match")
    a_xyz, b1_xyz = (np.asarray([row["pose_base_asset"] for row in batch])[:, :3, 3] for batch in (a, b1))
    return 1000 * np.linalg.norm(b1_xyz - a_xyz, axis=1)


def summarize_translation(shifts):
    return dict(n=len(shifts), median_mm=float(np.median(shifts)), p95_mm=float(np.percentile(shifts, 95)),
                max_mm=float(np.max(shifts)), nonzero_count=int(np.count_nonzero(shifts)))


def summarize_methods(runs, modes):
    metrics = {}
    effective_arrays = {}
    for mode in modes:
        methods = [run["methods"][mode] for run in runs]
        candidates = [method["candidates"] for method in methods]
        rows = [row for batch in candidates for row in batch]
        effective = np.asarray([[row["effective"] for row in batch] for batch in candidates], dtype=int)
        effective_arrays[mode] = effective
        timing = [method["metrics"]["inference_s"] for method in methods]
        reachable = sum(row["ik_reachable"] for row in rows)
        effective_ik = sum(row["effective"] and row["ik_reachable"] for row in rows)
        obstacle = sum(any(name not in ("table", "target") and depth > COLLISION_DEPTH_MM
                           for name, depth in row["collision_depth_mm"].items()) for row in rows)
        table = sum(row["collision_depth_mm"].get("table", 0.) > COLLISION_DEPTH_MM for row in rows)
        target = sum(row["initial_target_collision"] for row in rows)
        metrics[mode] = dict(
            **summarize_contacts(rows),
            ik_reachable=reachable, ik_reachable_rate=reachable / len(rows),
            effective_and_ik_reachable=effective_ik, effective_and_ik_reachable_rate=effective_ik / len(rows),
            obstacle_collisions=obstacle, obstacle_collision_rate=obstacle / len(rows),
            table_collisions=table, table_collision_rate=table / len(rows),
            initial_target_collisions=target, initial_target_collision_rate=target / len(rows),
            mean_pairwise_translation_mm=float(np.mean([m["metrics"]["mean_pairwise_translation_mm"] for m in methods])),
            mean_pairwise_rotation_deg=float(np.mean([m["metrics"]["mean_pairwise_rotation_deg"] for m in methods])),
            mean_inference_s_per_32=float(np.mean(timing)), std_inference_s_per_32=float(np.std(timing)),
        )
    return metrics, effective_arrays


def summarize_vs_stage1(arrays):
    comparisons = {}
    for mode in ("teacher", "stage2A", "stage2B1"):
        diffs = arrays[mode] - arrays["stage1"]
        comparisons[mode] = dict(by_grasp=wins_ties_losses(diffs),
                                 by_layout_seed=wins_ties_losses(diffs.sum(axis=1)),
                                 net_gain=int(diffs.sum()))
    teacher_gain = comparisons["teacher"]["net_gain"]
    return dict(
        paired=comparisons,
        teacher_gain_fraction_captured={mode: comparisons[mode]["net_gain"] / teacher_gain if teacher_gain > 0 else None
                                        for mode in ("stage2A", "stage2B1")},
    )


def summarize(runs):
    metrics, effective_arrays = summarize_methods(runs, MODELS)
    effective_ik_arrays = {
        mode: np.asarray([[row["effective"] and row["ik_reachable"] for row in run["methods"][mode]["candidates"]]
                          for run in runs], dtype=int) for mode in MODELS
    }
    teacher_time = metrics["teacher"]["mean_inference_s_per_32"]
    for row in metrics.values():
        row["speedup_vs_teacher"] = teacher_time / row["mean_inference_s_per_32"]
    paired = {}
    for baseline in ("stage2A", "stage1"):
        diffs = effective_arrays["stage2B1"] - effective_arrays[baseline]
        paired[f"stage2B1_vs_{baseline}"] = dict(
            by_grasp=wins_ties_losses(diffs), by_layout_seed=wins_ties_losses(diffs.sum(axis=1)),
            net_effective_grasps=int(diffs.sum()),
        )
    shifts = np.concatenate([paired_translation_mm(run) for run in runs])
    counts = {mode: row["effective_grasps"] for mode, row in metrics.items()}
    teacher_gain = counts["teacher"] - counts["stage1"]
    b1_gain = counts["stage2B1"] - counts["stage1"]
    return dict(methods=metrics, paired_effective=paired, layout_seed_runs=len(runs),
                versus_stage1=dict(effective=summarize_vs_stage1(effective_arrays),
                                   effective_and_ik=summarize_vs_stage1(effective_ik_arrays)),
                stage2B1_vs_stage2A_translation=summarize_translation(shifts),
                teacher_gain_vs_stage1=teacher_gain, stage2B1_gain_vs_stage1=b1_gain,
                teacher_gain_fraction_captured=b1_gain / teacher_gain if teacher_gain > 0 else None)


def scaling(inputs, worker, *, smoke, checkpoints=CHECKPOINTS, repeats=3):
    rows = []
    for index, count in enumerate((32,) if smoke else BATCH_SIZES):
        infos = {}
        models = BATCH_MODELS[index:] + BATCH_MODELS[:index]
        for mode in models:
            _, infos[mode] = generate(inputs, mode, 42, count, 1 if smoke else repeats, worker,
                                      checkpoints=checkpoints)
        hashes = pairing(infos)
        for mode, info in infos.items():
            trials = info["cuda_profile_trials"]
            peak = max(t["peak_cuda_allocated_bytes"] for t in trials)
            row = dict(model=mode, count=count, seed=42, layout="apple_clutter", **hashes,
                       checkpoint_sha256=info["checkpoint_sha256"],
                       inference_s=info["inference_s"], peak_cuda_allocated_bytes=peak,
                       peak_cuda_allocated_mb=peak / 1e6, trials=trials)
            rows.append(row)
            print(f"Profile {mode} × {count}: {row['inference_s']:.3f} s, {peak / 1e6:.1f} MB", flush=True)
    return rows


def run_benchmark(worker, *, smoke, checkpoints=CHECKPOINTS, output=OUTPUT, include_scaling=True):
    runs, apple_inputs, models = [], None, {}
    started = datetime.now(timezone.utc).isoformat()
    other_cuda_processes = {"quality_start": gpu_snapshot(worker)}
    for split, layouts in LAYOUTS.items():
        for layout in layouts:
            env = load_layout(ROOT / "layouts" / f"{layout}.yaml", scene_seed=0)
            try:
                inputs = capture_inputs(env)
                if layout == "apple_clutter":
                    apple_inputs = inputs
                for seed in SEEDS[:1] if smoke else SEEDS:
                    run, infos = capture_result(env, inputs, layout, split, seed, len(runs) % len(MODELS), worker,
                                                checkpoints=checkpoints)
                    shifts = paired_translation_mm(run)
                    run["stage2B1_vs_stage2A_translation"] = summarize_translation(shifts)
                    runs.append(run)
                    for mode, info in infos.items():
                        signature = {key: info[key] for key in (
                            "checkpoint_sha256", "conditioning", "guidance_scale", "guidance_parameters",
                            "guidance_energy", "guidance_step", "denoising_steps",
                        )}
                        signature["checkpoint"] = f"../genx_adapter/outputs/{checkpoints[mode]}/best.pt"
                        models.setdefault(mode, signature)
                        if models[mode] != signature:
                            raise RuntimeError(f"Model identity changed during the run: {mode}")
                    counts = {mode: run["methods"][mode]["metrics"]["effective_grasps"] for mode in MODELS}
                    print(f"{layout} seed {seed}: {counts} effective / 32; "
                          f"B1 vs A median shift {np.median(shifts):.3f} mm; noise matched", flush=True)
            finally:
                env.close()
            if smoke:
                break
        if smoke:
            break
    other_cuda_processes["quality_end"] = gpu_snapshot(worker)
    if include_scaling:
        other_cuda_processes["scaling_start"] = gpu_snapshot(worker)
        batch_scaling = scaling(apple_inputs, worker, smoke=smoke, checkpoints=checkpoints)
        other_cuda_processes["scaling_end"] = gpu_snapshot(worker)
        for row in batch_scaling:
            if row["checkpoint_sha256"] != models[row["model"]]["checkpoint_sha256"]:
                raise RuntimeError("Scaling used a different checkpoint")
            if row["count"] == 32 and row["initial_noise_sha256"] != runs[0]["initial_noise_sha256"]:
                raise RuntimeError("Scaling batch 32 and quality benchmark used different noise")
    if smoke:
        return

    report = dict(
        started_utc=started, completed_utc=datetime.now(timezone.utc).isoformat(),
        settings=dict(
            scene_seed=0, diffusion_seeds=SEEDS, layouts=LAYOUTS, count=32, passes=1, topk=32, residual_strength=.5,
            device=info["device"], torch_version=info["torch_version"], frozen_genx=info["identity"],
            models=models, other_cuda_processes=other_cuda_processes,
        ),
        protocol=dict(
            observation="One initial wrist capture per layout at scene seed 0, reused for all diffusion seeds and modes.",
            collision=f"Open-gripper penetration of an obstacle, the table, or the target exceeding {COLLISION_DEPTH_MM:g} mm.",
            effective=f"Collision-free with both jaws within {CONTACT_DISTANCE_MM:g} mm of the target during "
                      f"the symmetric closing scan at {CLOSING_STEP_MM:g} mm steps per jaw.",
            centering_error="Absolute difference between the two first-contact openings, pooled over dual-contact candidates.",
            ik="One NeroIK._dls attempt from measured observation_q to the final link7 pose in world coordinates.",
            diversity="Mean within-batch pairwise asset-origin translation and SO(3) geodesic rotation.",
            pairing="Candidates matched by diffusion sample index with identical initial noise and point-cloud hashes.",
            pose_translation="Euclidean B1-to-A asset-origin displacement in the robot base frame, pooled by grasp.",
            autograd="Stage 1, Stage 2-A, and B1 run the sampler in torch.inference_mode with no guidance hook. "
                     "Teacher v2 enables gradients only for the 12 online guidance steps.",
            teacher_gain="For each metric, the captured fraction is the student's net gain versus "
                         "Stage 1 divided by the Teacher's net gain when the latter is positive.",
            timing="Synchronized inference wall time, including new scene SDF/evidence construction when used. "
                   "Starts after model loading and initial point-feature preprocessing. Each quality measurement "
                   "follows one warmup using the same request.",
        ),
        summary={split: summarize([r for r in runs if r["split"] == split]) for split in LAYOUTS},
        by_layout={layout: summarize([r for r in runs if r["layout"] == layout])
                   for layouts in LAYOUTS.values() for layout in layouts},
        by_seed={seed: summarize([r for r in runs if r["seed"] == seed]) for seed in SEEDS},
        runs=runs,
    )
    if include_scaling:
        report["batch_scaling"] = batch_scaling
    report["summary"]["overall"] = summarize(runs)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".json.tmp")
    dump(temporary, report)
    temporary.replace(output)
    print(f"Wrote {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Verify one full paired block without writing a report")
    args = parser.parse_args()
    with ExitStack() as stack:
        run_benchmark(SerialCudaWorker(stack), smoke=args.smoke)


if __name__ == "__main__":
    main()
