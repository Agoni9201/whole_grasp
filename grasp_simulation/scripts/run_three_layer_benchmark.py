#!/usr/bin/env python3
"""Run 3-layer closed-loop grasping (L3 VLM/Rule + L2 Adaptive NBV + L1 Unified Executor) on S1-S4."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim_backend.scenes import FAMILIES, TARGET_OBJECTS
from sim_framework.contracts import NBV_MODES, FrameworkConfig
from sim_framework.state_machine import run_three_layer_episode
from sim_pipeline.config_loader import DEFAULT_CONFIG_PATH, load_grasp_config


_SCENARIOS = tuple(FAMILIES) + ("S1_Light", "S2_Moderate_Blind", "S3_Heavy_Blocked", "S4_MultiLayer")


def parse_args():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    pre_args, _ = pre.parse_known_args()
    gcfg = load_grasp_config(pre_args.config)

    p = argparse.ArgumentParser(description="3-layer closed-loop grasping benchmark & interactive demo")
    p.add_argument("--config", type=Path, default=pre_args.config, help="YAML config file (default config/grasp_config.yaml)")
    scene = p.add_mutually_exclusive_group()
    scene.add_argument("--scenarios", nargs="+", choices=_SCENARIOS)
    scene.add_argument("--layout", type=Path, help="use one editable YAML layout")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--target-object", choices=TARGET_OBJECTS)
    p.add_argument("--table", choices=("tilted", "horizontal"))
    p.add_argument("--camera-mode", choices=("clean", "noisy_orbbec"), default="clean")
    p.add_argument("--fast-gate", choices=("on", "off"), default="on")
    p.add_argument("--vlm-mode", choices=("vlm", "rule", "no_clear"), default="rule")
    p.add_argument("--nbv-mode", choices=NBV_MODES, default="adaptive")
    p.add_argument("--generator", choices=("heuristic", "graspgenx", "adapter"))
    p.add_argument("--adapter-ckpt", type=Path, help="Adapter checkpoint file or directory")
    p.add_argument("--strength", type=float, help="Adapter residual strength (defaults to config/grasp_config.yaml)")
    p.add_argument("--guidance-scale", type=float, help="nonnegative clean-estimate guidance step size")
    p.add_argument("--debug-viz", action="store_true", help="log decisions and probes, render SoM and grasp overlays")
    p.add_argument("--max-side-views-target", type=int, default=2)
    p.add_argument("--max-side-views-obstacle", type=int, default=1)
    p.add_argument("--clear-max-rounds", type=int, default=3)
    p.add_argument("--viewer", action="store_true", help="open interactive MuJoCo 3D viewer")
    p.add_argument("--keep-open", action="store_true", help="keep MuJoCo window open after episode finishes")
    p.add_argument("--save-som-dir", type=Path, help="optional directory to save 448x448 SoM step images")
    p.add_argument("--output", type=Path, default=Path("outputs/three_layer_benchmark.json"),
                   help="JSON path for full benchmark results")
    args = p.parse_args()
    if args.layout and (args.target_object or args.table):
        p.error("set target and table in the YAML when using --layout")
    if args.guidance_scale is not None and (not np.isfinite(args.guidance_scale) or args.guidance_scale < 0):
        p.error("--guidance-scale must be finite and nonnegative")
    if args.strength is not None and (not np.isfinite(args.strength) or args.strength < 0):
        p.error("--strength must be finite and nonnegative")
    if args.adapter_ckpt is not None or args.strength is not None:
        if args.generator not in (None, "adapter"):
            p.error("--adapter-ckpt and --strength require the adapter generator")
        args.generator = "adapter"
    resolved = gcfg["resolved_model"]
    if args.generator is None:
        args.grasp_model = resolved["grasp_model"]
        args.generator = resolved["framework_generator"]
        args.adapter_ckpt = resolved["adapter_ckpt"]
        args.strength = resolved["residual_strength"]
        args.guidance_scale = resolved["guidance_scale"] if args.guidance_scale is None else args.guidance_scale
    elif args.generator == "adapter":
        args.adapter_ckpt = args.adapter_ckpt or gcfg["adapter_ckpt"]
        args.strength = gcfg["residual_strength"] if args.strength is None else args.strength
        args.guidance_scale = gcfg["guidance_scale"] if args.guidance_scale is None else args.guidance_scale
        args.grasp_model = "adapter_guided" if args.guidance_scale > 0 else "adapter"
    elif args.generator == "graspgenx":
        args.adapter_ckpt = None
        args.strength = 0.0
        args.guidance_scale = 0.0 if args.guidance_scale is None else args.guidance_scale
        args.grasp_model = "graspgenx_guided" if args.guidance_scale > 0 else "graspgenx"
    else:
        args.adapter_ckpt = None
        args.strength = 0.0
        args.guidance_scale = 0.0
        args.grasp_model = "heuristic"
    args.vlm_config = gcfg["vlm"]
    args.center_view_first = bool(gcfg.get("center_view_first", True))
    args.scenarios = ([args.layout.stem] if args.layout
                      else args.scenarios or ["S1_Light", "S2_Moderate_Blind", "S3_Heavy_Blocked", "S4_MultiLayer"])
    return args


def _summarize(rows: list[dict]) -> dict:
    n = max(1, len(rows))
    keys = ("perception", "vlm", "probe", "nbv_select", "side_motion", "generation", "execution", "total_wall")
    return {
        "episodes": len(rows),
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "avg_side_views": float(np.mean([r["total_side_views"] for r in rows])),
        "avg_clear_rounds": float(np.mean([r["total_clear_rounds"] for r in rows])),
        "unnecessary_clear_rate": float(np.mean([r["unnecessary_clear"] for r in rows])),
        "avg_vlm_calls": float(np.mean([r["vlm_calls"] for r in rows])),
        "avg_time_s": {k: round(float(np.mean([r["time_breakdown_s"].get(k, 0.0) for r in rows])), 3) for k in keys},
    }


def main():
    args = parse_args()
    cfg = FrameworkConfig(
        fast_gate=(args.fast_gate == "on"),
        vlm_mode=args.vlm_mode,
        nbv_mode=args.nbv_mode,
        generator=args.generator,
        max_side_views_target=args.max_side_views_target,
        max_side_views_obstacle=args.max_side_views_obstacle,
        clear_max_rounds=args.clear_max_rounds,
        center_view_first=args.center_view_first,
    )
    print(
        f"[GraspModel] mode={args.grasp_model} (generator={args.generator}) | "
        f"ckpt={args.adapter_ckpt or 'None'} | residual_strength={args.strength} | "
        f"guidance_scale={args.guidance_scale} | center_view_first={args.center_view_first}",
        flush=True,
    )
    if args.vlm_mode == "vlm":
        vc = args.vlm_config
        key_state = "configured" if vc.get("api_key") else "MISSING (will fallback to rule)"
        print(f"[L3 VLM] endpoint={vc.get('api_base')} | model={vc.get('model_name')} | "
              f"api_key={key_state} | timeout={vc.get('timeout_s')}s", flush=True)
    results = []
    for scenario in args.scenarios:
        for seed in args.seeds:
            som_dir = (args.save_som_dir / f"{scenario}_s{seed}") if args.save_som_dir else None
            debug_dir = (args.output.with_suffix("").with_name(args.output.stem + "_debug") / f"{scenario}_s{seed}"
                         if args.debug_viz else None)
            res = run_three_layer_episode(
                scenario=scenario,
                scene_seed=seed,
                target_object=args.target_object or "red_cube",
                table=args.table or "tilted",
                config=cfg,
                viewer=args.viewer,
                keep_open=args.keep_open,
                save_som_dir=som_dir,
                camera_mode=args.camera_mode,
                layout=args.layout,
                adapter_checkpoint=args.adapter_ckpt,
                guidance_scale=args.guidance_scale,
                residual_strength=args.strength,
                vlm_config=args.vlm_config,
                debug_viz_dir=debug_dir,
            )
            row = res.to_dict()
            results.append(row)
            print(
                f"[{scenario:17s} s={seed}] status={res.status:10s} SR={int(res.success)} "
                f"views={res.total_side_views} clears={res.total_clear_rounds} "
                f"arbiter={res.vlm_calls} fast={res.fast_gate_bypasses} "
                f"wall={res.time_breakdown_s['total_wall']:.2f}s",
                flush=True,
            )

    summary = _summarize(results)
    per_scenario = {s: _summarize([r for r in results if r["scenario"] == s]) for s in args.scenarios}
    payload = {"config": cfg.to_dict(), "overall": summary, "per_scenario": per_scenario, "episodes": results}
    if args.layout or args.debug_viz or args.adapter_ckpt:
        payload["workbench"] = dict(layout=str(args.layout.resolve()) if args.layout else None,
                                    debug_viz=args.debug_viz,
                                    adapter_checkpoint=str(args.adapter_ckpt.resolve()) if args.adapter_ckpt else None,
                                    residual_strength=args.strength,
                                    guidance_scale=args.guidance_scale)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== Three-Layer Benchmark Summary ===")
    print("| Scenario | SR | Avg Side Views | Avg Clears | Unnec. Clear | Total Wall (s) |")
    print("|---|---:|---:|---:|---:|---:|")
    for s, st in per_scenario.items():
        print(
            f"| {s} | {st['success_rate']*100:.1f}% | {st['avg_side_views']:.2f} | "
            f"{st['avg_clear_rounds']:.2f} | {st['unnecessary_clear_rate']*100:.1f}% | "
            f"{st['avg_time_s']['total_wall']:.2f} |"
        )
    print(
        f"| **OVERALL** | **{summary['success_rate']*100:.1f}%** | **{summary['avg_side_views']:.2f}** | "
        f"**{summary['avg_clear_rounds']:.2f}** | **{summary['unnecessary_clear_rate']*100:.1f}%** | "
        f"**{summary['avg_time_s']['total_wall']:.2f}** |"
    )


if __name__ == "__main__":
    main()
