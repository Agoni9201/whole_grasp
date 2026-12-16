#!/usr/bin/env python3
"""Compare frozen GenX, the residual Adapter and guided Adapter on one wrist frame."""
from dataclasses import asdict
import argparse
import hashlib
from pathlib import Path
import sys
from time import sleep

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim_backend import SimSceneManager, SimWristCamera
import mujoco as mj
from sim_backend.scenes import FAMILIES, STANDARD_FAMILIES, TARGET_OBJECTS
from sim_framework.contracts import GraspCandidate, ObservationArchive, ObservationFrame
from sim_framework.executor import UnifiedExecutor
from sim_framework.layout_loader import load_layout
from sim_pipeline.common import ASSET_TCP, TABLE_FILTER_MARGIN, dump
from sim_pipeline.config_loader import DEFAULT_CONFIG_PATH, guided_residual_s_min, load_grasp_config
from sim_pipeline.genx_bridge import generate
from sim_pipeline.planner import swept_table_clearance
from sim_pipeline.visualizer import TrialVisualizer


def parse_args():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    pre_args, _ = pre.parse_known_args()
    cfg = load_grasp_config(pre_args.config)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=pre_args.config, help="YAML config file (default config/grasp_config.yaml)")
    scene = parser.add_mutually_exclusive_group()
    scene.add_argument("--layout", type=Path)
    scene.add_argument("--family", choices=(*FAMILIES, *STANDARD_FAMILIES))
    parser.add_argument("--target-object", choices=TARGET_OBJECTS)
    parser.add_argument("--table", choices=("tilted", "horizontal"))
    parser.add_argument("--scene-seed", type=int, default=0)
    parser.add_argument("--seed", type=int, default=cfg["seed"])
    parser.add_argument("--count", type=int, default=cfg["count"], help="samples per pass")
    parser.add_argument("--passes", type=int, default=cfg["passes"])
    parser.add_argument("--adapter-ckpt", type=Path, default=cfg["adapter_ckpt"])
    parser.add_argument("--strength", type=float, default=cfg["residual_strength"], help="Adapter residual strength")
    parser.add_argument("--guidance-scale", type=float, default=cfg["guidance_scale"])
    parser.add_argument("--table-margin", type=float, default=cfg["table_margin_m"])
    parser.add_argument("--viz-dir", type=Path, default=Path("outputs/grasp_comparison"))
    parser.add_argument("--output", type=Path, default=Path("outputs/grasp_comparison.json"))
    parser.add_argument("--preview", action="store_true", help="open the Open3D overlay")
    parser.add_argument("--execute-all", action="store_true", help="execute each selected grasp from the captured state")
    parser.add_argument("--viewer", action="store_true", help="show the execution in MuJoCo")
    parser.add_argument("--keep-open", action="store_true", help="keep the last MuJoCo result visible")
    args = parser.parse_args()
    if args.layout and (args.target_object or args.table):
        parser.error("set target and table in the YAML when using --layout")
    if (min(args.count, args.passes) < 1 or not np.isfinite(args.guidance_scale) or args.guidance_scale < 0
            or not np.isfinite(args.strength) or args.strength < 0):
        parser.error("count and passes must be positive and strength/guidance_scale must be finite and nonnegative")
    args.residual_s_min = guided_residual_s_min(cfg, args.adapter_ckpt, args.guidance_scale)
    return args


def _pose_delta(baseline, selected):
    if baseline is None or selected is None:
        return None
    a, b = (np.asarray(c.pose_base_tcp) for c in (baseline, selected))
    return dict(translation_mm=float(1000 * np.linalg.norm(b[:3, 3] - a[:3, 3])),
                rotation_deg=float(np.rad2deg(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude())))


def _compare(env, args, observation, frame):
    variants = [("E0", "E0", 0., [.19, .53, 1.]),
                ("Adapter", "E2", 0., [.16, .84, .30]),
                ("Adapter+Guidance", "E2", args.guidance_scale, [1., .33, .13])]
    model_runs, groups = [], []
    baseline = None
    executor = UnifiedExecutor(env)
    q, plane = env.data.qpos[env.q_indices].copy(), env.table_plane_base
    print(f"[Config] {args.config} | ckpt={args.adapter_ckpt} | residual_strength={args.strength} | "
          f"guidance_scale={args.guidance_scale} | count={args.count} | table_margin={args.table_margin*1000:.1f}mm",
          flush=True)
    for label, mode, scale, color in variants:
        checkpoint = args.adapter_ckpt if mode == "E2" else None
        rows, info = generate(observation.target_points_base, observation.environment_points_base,
                              q, plane, frame.T_base_camera, generator=mode, checkpoint=checkpoint,
                              strength=args.strength, guidance_scale=scale, seed=args.seed,
                              residual_s_min=args.residual_s_min if scale else 0,
                              count=args.count, passes=args.passes, topk=args.count)
        candidates = []
        for row in rows:
            asset = np.asarray(row["pose_base_asset"])
            tcp = asset @ ASSET_TCP
            clearance = swept_table_clearance(asset, tcp, plane)
            candidates.append(GraspCandidate(f"{label}:{row['generator_index']}", asset, tcp,
                                             row["genx_score"], label, 1,
                                             dict(table_clearance_m=clearance,
                                                  table_pass=clearance >= args.table_margin)))
        ranked = sorted(candidates, key=lambda c: -c.score)
        passing = [c for c in ranked if c.meta["table_pass"]]
        selected = None
        for candidate in passing:
            preflight = executor.execute_pick("target", candidate, preflight_only=True)
            candidate.meta["preflight_passed"] = preflight.preflight_passed
            candidate.meta["preflight_failure"] = preflight.failure_reason
            if preflight.preflight_passed:
                selected = candidate
                break
        if mode == "E0":
            baseline = selected
        model_runs.append(dict(model=label, total_candidates=len(ranked), table_pass_count=len(passing),
                               highest_score=ranked[0].score, selected_score=selected.score if selected else None,
                               selected=selected.to_dict() if selected else None,
                               delta_vs_e0=_pose_delta(baseline, selected),
                               delta_vs_adapter=_pose_delta(groups[1][3], selected) if len(groups) == 2 else None,
                               candidates=[c.to_dict() for c in ranked], inference_s=info["inference_s"],
                               model_info=info))
        groups.append((label, color, passing[:8], selected))
    for run in model_runs[1:]:
        if any(run["model_info"][key] != model_runs[0]["model_info"][key] for key in
               ("model_centered_points_sha256", "initial_noise_sha256")):
            raise RuntimeError("Compared sampler runs consumed different points or initial noise")
    return model_runs, groups


def _print_comparison(runs):
    print("\n| Model | Table ≥ -15 mm | Max score | Selected score | ΔTCP vs E0 (mm) | ΔR vs E0 (deg) | CUDA (s) |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for run in runs:
        diff = run["delta_vs_e0"]
        translation = f"{diff['translation_mm']:.2f}" if diff else "—"
        rotation = f"{diff['rotation_deg']:.2f}" if diff else "—"
        score = f"{run['selected_score']:.4f}" if run["selected"] else "—"
        print(f"| {run['model']} | {run['table_pass_count']}/{run['total_candidates']} | "
              f"{run['highest_score']:.4f} | {score} | {translation} | {rotation} | {run['inference_s']:.3f} |", flush=True)
    guided_delta = runs[-1]["delta_vs_adapter"]
    if guided_delta is not None:
        print(f"Adapter+Guidance vs Adapter: {guided_delta['translation_mm']:.3f} mm, "
              f"{guided_delta['rotation_deg']:.3f} deg", flush=True)


def _execute_all(env, snapshot, runs, groups, keep_open):
    force_limits = env.model.actuator_forcerange.copy()
    for run, (label, _, _, selected) in zip(runs, groups):
        if selected is None:
            print(f"[MuJoCo] {label}: no candidate passed motion preflight after table filtering", flush=True)
            run["execution"] = None
            continue
        if env.viewer is not None and not env.viewer.is_running():
            print("[MuJoCo] viewer closed", flush=True)
            break
        env.model.actuator_forcerange[:] = force_limits
        mj.mj_setState(env.model, env.data, snapshot, mj.mjtState.mjSTATE_INTEGRATION)
        mj.mj_forward(env.model, env.data)
        # Forward rebuilds kinematics and contacts but updates solver warm-start state.
        mj.mj_setState(env.model, env.data, snapshot, mj.mjtState.mjSTATE_INTEGRATION)
        restored = np.empty_like(snapshot)
        mj.mj_getState(env.model, env.data, restored, mj.mjtState.mjSTATE_INTEGRATION)
        run["execution_initial_state_sha256"] = hashlib.sha256(restored.tobytes()).hexdigest()
        if env.viewer is not None:
            env.viewer.sync()
        print(f"[MuJoCo] {label}: executing {selected.candidate_id}", flush=True)
        result = UnifiedExecutor(env).execute_pick("target", selected)
        run["execution"] = asdict(result)
        print(f"[MuJoCo] {label}: hold={result.Y_phys}, lift={1000 * result.lift_dz_m:.1f} mm, "
              f"stage={result.failure_stage}, reason={result.failure_reason}", flush=True)
        if env.viewer is not None and env.viewer.is_running():
            env.viewer.sync()
            sleep(2)
    if keep_open and env.viewer is not None:
        while env.viewer.is_running():
            env.viewer.sync()
            sleep(.05)


def main():
    args = parse_args()
    family = args.family or "single_side_occluded"
    target = args.target_object or (None if family in STANDARD_FAMILIES else "banana")
    env = (load_layout(args.layout, scene_seed=args.scene_seed, viewer=args.viewer)
           if args.layout else SimSceneManager().build(family, args.scene_seed, table=args.table or "tilted",
                                                      viewer=args.viewer, target_object=target))
    try:
        env.advance(1.2)
        state_kind = mj.mjtState.mjSTATE_INTEGRATION
        snapshot = np.empty(mj.mj_stateSize(env.model, state_kind))
        mj.mj_getState(env.model, env.data, snapshot, state_kind)
        archive = ObservationArchive.for_scene(env)
        with SimWristCamera(env, width=640, height=360) as camera:
            frame = ObservationFrame.from_sim_frame(camera.read(), "center")
        archive.add_frame(frame)
        observation = archive.build_instance_observation_from_archive(int(env.model.body("target").id))
        runs, groups = _compare(env, args, observation, frame)
        _print_comparison(runs)
        viz = TrialVisualizer(args.viz_dir, interactive=args.preview)
        viz.grasp_overlay("grasp_comparison", "E0 blue | Adapter green | Guided orange | solid = selected",
                          observation, groups, plane=env.table_plane_base)
        payload = dict(layout=str(args.layout.resolve()) if args.layout else None,
                       family=family if not args.layout else None,
                       target_object=env.target_object, scene_seed=args.scene_seed, seed=args.seed,
                       table_margin_m=TABLE_FILTER_MARGIN, selection="highest_score_after_table_filter_and_preflight",
                       observation=dict(target_points=len(observation.target_points_base),
                                        environment_points=len(observation.environment_points_base),
                                        initial_state_sha256=hashlib.sha256(snapshot.tobytes()).hexdigest()),
                       comparison_png=str((args.viz_dir / "grasp_comparison.png").resolve()), models=runs)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        dump(args.output, payload)
        if args.execute_all:
            _execute_all(env, snapshot, runs, groups, args.keep_open)
            dump(args.output, payload)
    finally:
        env.close()


if __name__ == "__main__":
    main()
