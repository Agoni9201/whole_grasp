"""Evaluate paired one-view and three-view Evidence Fields with fixed conditioning."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
from hashlib import sha256
from itertools import combinations

from diag_guidance import CLOSING_STEP_MM, COLLISION_DEPTH_MM, CONTACT_DISTANCE_MM, distance
from diag_stage2_head_to_head import (
    ADAPTER, ASSET_TCP, LOCKED_GUIDANCE, LOCKED_STEP,
    ROOT, SEEDS, NeroIK, OpenGripperCollision, SerialCudaWorker, dump, genx_bridge,
    load_layout, measure_contact, summarize_methods, summarize_mode, wins_ties_losses,
)

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from sim_backend import SimWristCamera
from sim_framework.active_bridge import ActivePerceptionBridge
from sim_framework._grasp_probe import evidence_views
from sim_framework.contracts import FrameworkConfig


LAYOUTS = ("apple_clutter", "real_tissue_side_occlusion", "real_cucumber_clutter", "real_tomato_corridor")
MODELS = {
    "teacher_v2": dict(checkpoint="stage1_1207_reg", strength=1., guidance_scale=3.),
    "b1": dict(checkpoint="stage2B1_1207_v2", strength=.5, guidance_scale=0.),
}
VIEW_COUNTS = {"single": 1, "multi": 3}
CELLS = tuple((model, mode) for model in MODELS for mode in VIEW_COUNTS)
COUNT = 32
OUTPUT = ROOT / "outputs/diag_multiview_nbv_evidence_ablation.json"
FRACTIONS = ("unknown_fraction", "free_fraction", "observed_occ_fraction", "inferred_occ_fraction")


class RecordingBridge(ActivePerceptionBridge):
    def _capture(self, label):
        super()._capture(label)
        self.capture_poses[label] = {
            name: (self.env.data.body(name).xpos.copy(), self.env.data.body(name).xmat.reshape(3, 3).copy())
            for name in self.env.object_names
        }


def capture(env):
    env.advance(1.2)
    instance_id = env.model.body("target").id
    with SimWristCamera(env, width=640, height=360) as camera:
        bridge = RecordingBridge(env, camera=camera, target_instance_id=instance_id,
                                 config=FrameworkConfig(center_view_first=False, nbv_mode="adaptive"),
                                 debug_log=lambda *_: None)
        bridge.capture_poses = {}
        bridge._capture("initial")
        initial = bridge.archive.build_instance_observation_from_archive(instance_id)
        q_initial = bridge.arm.get_joint_angles()
        state_spec = mj.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mj.mj_stateSize(env.model, state_spec))
        mj.mj_getState(env.model, env.data, state, state_spec)
        feedback, _ = bridge.acquire_and_select(instance_id, max_side_views=2, min_side_views=2)
        frames = bridge.archive.frames
        fused = bridge.archive.build_instance_observation_from_archive(instance_id)
        evidence = evidence_views(fused.views)

    center = np.median(initial.target_points_base, axis=0)
    separations = []
    for first, second in combinations(frames, 2):
        a, b = (frame.T_base_camera[:3, 3] for frame in (first, second))
        a_ray, b_ray = a - center, b - center
        cosine = (a_ray @ b_ray) / (np.linalg.norm(a_ray) * np.linalg.norm(b_ray))
        separations.append(dict(labels=[first.view_label, second.view_label],
                                baseline_mm=1000 * np.linalg.norm(a - b),
                                angle_deg=np.rad2deg(np.arccos(np.clip(cosine, -1., 1.)))))
    if (len(evidence) != 3 or feedback.used_side_views != 2
            or any(len(target) < 8 for _, target, _ in evidence)
            or any(item["baseline_mm"] < 50 or item["angle_deg"] < 10 for item in separations)):
        raise RuntimeError(f"Expected three distinct target-visible exposures: {bridge.last_trace}")

    exposures = []
    for frame, (environment, target, _) in zip(frames, evidence, strict=True):
        drift = {}
        for name, (position, rotation) in bridge.capture_poses[frame.view_label].items():
            p0, r0 = bridge.capture_poses["initial"][name]
            drift[name] = dict(translation_mm=1000 * np.linalg.norm(position - p0),
                               rotation_deg=np.rad2deg(Rotation.from_matrix(r0.T @ rotation).magnitude()))
        exposures.append(dict(label=frame.view_label, T_base_camera=frame.T_base_camera,
                              raw_target_points=len(target), raw_environment_points=len(environment),
                              object_pose_drift_from_initial=drift))

    # Evaluate both sets of candidates against the exact initial MuJoCo scene.
    mj.mj_setState(env.model, env.data, state, state_spec)
    mj.mj_forward(env.model, env.data)
    inputs = (initial.target_points_base, initial.environment_points_base, q_initial,
              env.table_plane_base, frames[0].T_base_camera)
    report = dict(views=exposures, pairwise_view_separation=separations, trace=bridge.last_trace,
                  feedback=feedback.to_dict(), observation_q=q_initial, table_plane_base=env.table_plane_base,
                  initial_target_points=len(inputs[0]), initial_environment_points=len(inputs[1]),
                  archive_merged_target_points=len(fused.target_points_base),
                  archive_merged_environment_points=len(fused.environment_points_base),
                  target_points_merged_for_inference=False, environment_points_merged_for_conditioning=False)
    return inputs, evidence, report


def verify_model(info, grasps, model, view_count):
    settings = MODELS[model]
    if ([row["sample_index"] for row in grasps] != list(range(COUNT)) or info["denoising_steps"] != 20
            or any(info[key] != settings[key] for key in ("strength", "guidance_scale"))):
        raise RuntimeError(f"Unexpected sampler configuration for {model}")
    if info["obstacle_mode"] != "sdf" or bool(info["conditioning"]["local_geo_dim"]) != (model == "b1"):
        raise RuntimeError(f"Incorrect field or adapter architecture for {model}")
    if model == "teacher_v2":
        if (info["guidance_step"] != LOCKED_STEP or info["guidance_parameters"] != LOCKED_GUIDANCE
                or len(info["guidance_gradient_norms"]) != 12):
            raise RuntimeError("Teacher guidance differs from the locked v2 configuration")
    elif info["guidance_parameters"] is not None or info["guidance_gradient_norms"]:
        raise RuntimeError("B1 enabled gradient guidance")
    stats = info["evidence_field_stats"]
    if stats["view_count"] != view_count or not np.isclose(sum(stats[k] for k in FRACTIONS), 1.):
        raise RuntimeError(f"Invalid Evidence Field statistics: {stats}")


def evaluate(env, collision, ik, inputs, evidence, model, seed, worker):
    settings = MODELS[model]
    checkpoint = ADAPTER / "outputs" / settings["checkpoint"] / "best.pt"
    grasps, info = genx_bridge.generate(
        *inputs, generator="E2", checkpoint=checkpoint, strength=settings["strength"],
        guidance_scale=settings["guidance_scale"], seed=seed, count=COUNT, passes=1, topk=COUNT,
        profile_repeats=1, worker_runner=worker, evidence_views=evidence, use_single_view_evidence=True,
    )
    verify_model(info, grasps, model, len(evidence))
    world_base = env.T_world_base
    asset_link7 = ASSET_TCP @ np.linalg.inv(env.T_link7_tcp)
    rows = []
    for grasp in grasps:
        contact = measure_contact(grasp, collision)
        endpoint = world_base @ np.asarray(grasp["pose_base_asset"]) @ asset_link7
        solution = ik._dls(endpoint, inputs[2])
        if solution is not None:
            env.validate_q(solution)
        rows.append(dict(**grasp, **contact, ik_reachable=solution is not None, ik_solution_q=solution))
    metrics = summarize_mode(rows, grasps, info)
    metrics.update(ik_reachable=sum(row["ik_reachable"] for row in rows),
                   effective_and_ik_reachable=sum(row["effective"] and row["ik_reachable"] for row in rows))
    return dict(candidates=rows, metrics=metrics, evidence_field_stats=info["evidence_field_stats"],
                sampler_report=info)


def compare_block(env, inputs, evidence, layout, seed, block_index, worker):
    collision = OpenGripperCollision(env)
    ik = NeroIK(env, global_seeds=0)
    offset = block_index % len(CELLS)
    order = CELLS[offset:] + CELLS[:offset]
    methods = {}
    for model, mode in order:
        key = f"{model}_{mode}"
        methods[key] = evaluate(env, collision, ik, inputs, evidence[:VIEW_COUNTS[mode]], model, seed, worker)

    samplers = [method["sampler_report"] for method in methods.values()]
    hashes = {}
    for key in ("initial_noise_sha256", "model_centered_points_sha256"):
        values = {info[key] for info in samplers}
        if len(values) != 1:
            raise RuntimeError(f"Failed pairing for {layout}, seed {seed}: {key}")
        hashes[key] = values.pop()
    for model in MODELS:
        single, multi = (methods[f"{model}_{mode}"]["sampler_report"] for mode in VIEW_COUNTS)
        if single["checkpoint_sha256"] != multi["checkpoint_sha256"]:
            raise RuntimeError(f"Checkpoint changed between conditions for {model}")
    for mode in VIEW_COUNTS:
        states = [methods[f"{model}_{mode}"]["sampler_report"]["sdf_stats"]["state_counts"] for model in MODELS]
        if states[0] != states[1]:
            raise RuntimeError(f"Evidence Field states differ between models for {mode}")
    return dict(layout=layout, scene_seed=0, seed=seed, methods=methods, execution_order=order,
                pairing_verified=True, **hashes)


def summarize_evidence(methods):
    fields = [method["evidence_field_stats"] for method in methods]
    view_counts = {field["view_count"] for field in fields}
    if len(view_counts) != 1:
        raise RuntimeError(f"Mixed view counts: {view_counts}")
    return dict(view_count=view_counts.pop(), build_ms=float(np.mean([field["build_ms"] for field in fields])),
                **{key: float(np.mean([field[key] for field in fields])) for key in FRACTIONS})


def summarize(runs):
    keys = [f"{model}_{mode}" for model, mode in CELLS]
    metrics, effective = summarize_methods(runs, keys)
    for key in keys:
        rows = [run["methods"][key] for run in runs]
        metrics[key]["evidence_field_stats"] = summarize_evidence(rows)
        per_seed = {seed: sum(run["methods"][key]["metrics"]["effective_grasps"]
                              for run in runs if run["seed"] == seed) for seed in sorted({r["seed"] for r in runs})}
        metrics[key]["effective_by_diffusion_seed"] = per_seed
        metrics[key]["effective_seed_mean"] = float(np.mean(list(per_seed.values())))
        metrics[key]["effective_seed_std"] = float(np.std(list(per_seed.values())))
    evidence = {mode: summarize_evidence([run["methods"][f"{model}_{mode}"]
                                          for run in runs for model in MODELS]) for mode in VIEW_COUNTS}
    paired = {}
    for model in MODELS:
        first, second = (f"{model}_{mode}" for mode in VIEW_COUNTS)
        difference = effective[second] - effective[first]
        paired[model] = dict(by_grasp=wins_ties_losses(difference),
                             by_layout_seed=wins_ties_losses(difference.sum(axis=1)),
                             net_effective_grasps=int(difference.sum()))
    return dict(layout_seed_pairs=len(runs), methods=metrics, evidence_field_stats=evidence,
                paired_effective=paired)


def print_tables(summaries):
    def pair(rows, formatter):
        return "→".join(formatter(row) for row in rows)

    print("| Layout | Views | Unknown % | Free % | Observed occ. % | Inferred occ. % | Build ms |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for layout, group in summaries.items():
        fields = [group["evidence_field_stats"][mode] for mode in VIEW_COUNTS]
        cells = [pair(fields, lambda r: str(r["view_count"]))]
        cells.extend(pair(fields, lambda r: f"{100 * r[key]:.2f}") for key in FRACTIONS)
        cells.append(pair(fields, lambda r: f"{r['build_ms']:.1f}"))
        print("| " + " | ".join([layout, *cells]) + " |")
    print()
    print("| Layout | Model | n/arm | Eff.+IK | Effective | Collision % | Both jaws contact % | IK % | "
          "Centering error mean/median mm | Diversity mm/° | s/32 |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for layout, group in summaries.items():
        for model in MODELS:
            rows = [group["methods"][f"{model}_{mode}"] for mode in VIEW_COUNTS]
            cells = [str(rows[0]["grasps"])]
            cells.extend(pair(rows, lambda r: str(r[key]))
                         for key in ("effective_and_ik_reachable", "effective_grasps"))
            cells.extend(pair(rows, lambda r: f"{100 * r[key]:.1f}")
                         for key in ("collision_rate", "both_jaws_contact_rate", "ik_reachable_rate"))
            cells.append(pair(rows, lambda r: f"{distance(r['centering_error_mean_mm'])}/"
                                              f"{distance(r['centering_error_median_mm'])}"))
            cells.append(pair(rows, lambda r: f"{r['mean_pairwise_translation_mm']:.1f}/"
                                              f"{r['mean_pairwise_rotation_deg']:.1f}"))
            cells.append(pair(rows, lambda r: f"{r['mean_inference_s_per_32']:.3f}"))
            print("| " + " | ".join([layout, model, *cells]) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Evaluate one layout and seed without writing the full report")
    args = parser.parse_args()
    layouts = LAYOUTS[:1] if args.smoke else LAYOUTS
    seeds = SEEDS[:1] if args.smoke else SEEDS
    started = datetime.now(timezone.utc).isoformat()
    captures, runs = {}, []
    with ExitStack() as stack:
        worker = SerialCudaWorker(stack)
        for layout in layouts:
            path = ROOT / "layouts" / f"{layout}.yaml"
            env = load_layout(path, scene_seed=0)
            try:
                inputs, evidence, acquisition = capture(env)
                captures[layout] = dict(layout_file=str(path.relative_to(ROOT)),
                                        layout_sha256=sha256(path.read_bytes()).hexdigest(), **acquisition)
                resumed = [view.get("continued_past_stop_reason") for view in acquisition["trace"]["views"]]
                print(f"{layout}: {len(evidence)} exposures, continued past adaptive stop {resumed}", flush=True)
                for seed in seeds:
                    run = compare_block(env, inputs, evidence, layout, seed, len(runs), worker)
                    runs.append(run)
                    counts = {key: row["metrics"]["effective_grasps"] for key, row in run["methods"].items()}
                    print(f"{layout} seed {seed}: {counts}; paired noise {run['initial_noise_sha256'][:12]}", flush=True)
            finally:
                env.close()

    summaries = {layout: summarize([run for run in runs if run["layout"] == layout]) for layout in layouts}
    summaries["Overall"] = summarize(runs)
    if not args.smoke:
        if len(runs) != 12 or any(row["grasps"] != 384 for row in summaries["Overall"]["methods"].values()):
            raise RuntimeError("Incomplete four-layout ablation")
        checkpoint_hashes = {}
        for model in MODELS:
            hashes = {run["methods"][f"{model}_single"]["sampler_report"]["checkpoint_sha256"] for run in runs}
            if len(hashes) != 1:
                raise RuntimeError(f"Checkpoint changed across runs for {model}")
            checkpoint_hashes[model] = hashes.pop()
        report = dict(
            started_utc=started, completed_utc=datetime.now(timezone.utc).isoformat(), status="complete",
            settings=dict(scene_seed=0, diffusion_seeds=seeds, grasps_per_batch=COUNT, models=MODELS,
                          checkpoint_sha256=checkpoint_hashes, denoising_steps=20, passes=1, topk=COUNT,
                          nbv_mode="adaptive", nbv_proposal_generator="heuristic", center_view_first=False,
                          side_view_budget=2, minimum_side_views=2, view_counts=VIEW_COUNTS,
                          target_points_merged_for_inference=False, environment_points_merged_for_conditioning=False,
                          fixed_conditioning="Initial voxelized target/environment clouds, camera frame, table plane and arm joints.",
                          mapping="Per-view unmerged depth rays, same raw initial exposure and fixed first-view grid anchor.",
                          collision="Open gripper versus layout obstacles, table and target at the sampled endpoint.",
                          collision_penetration_threshold_mm=COLLISION_DEPTH_MM,
                          contact_distance_threshold_mm=CONTACT_DISTANCE_MM, closing_step_mm=CLOSING_STEP_MM,
                          effective="Collision-free with both jaws contacting the target during the symmetric closing scan.",
                          ik="Single DLS solve from the observation joints to the grasp endpoint.",
                          diversity="Mean pairwise asset translation and relative rotation within each 32-sample batch.",
                          inference="Mean over one warm-start CUDA trial per batch, including field construction.",
                          evidence_build_time="Arithmetic mean of build_ms across models, layouts and seeds in scope."),
            acquisitions=captures, summaries=summaries, runs=runs,
        )
        temporary = OUTPUT.with_suffix(".json.tmp")
        dump(temporary, report)
        temporary.replace(OUTPUT)
    print_tables(summaries)


if __name__ == "__main__":
    main()
