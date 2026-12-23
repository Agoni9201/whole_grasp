#!/usr/bin/env python3
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sim_pipeline.cli import arguments
from sim_pipeline.closed_loop import run_trial
from sim_pipeline.common import dump
from sim_pipeline.fusion_nbv import STRATEGIES


def main():
    opts=vars(arguments())
    opts.pop("config")
    dest=opts.pop("output")
    paired=opts.pop("paired")
    dest.parent.mkdir(parents=True,exist_ok=True)
    if paired:
        if opts["revo_power_support"] is not None and opts["checkpoint"] is None:
            raise ValueError("Paired power support requires an explicit Revo 2 --checkpoint for E2")
        dest.mkdir(exist_ok=True)
        rows=[]
        for strategy,mode,scale in product(STRATEGIES,("E0","E2"),(0.,opts["guidance_scale"] or .15)):
            trial = dict(opts, strategy=strategy, generator=mode, guidance_scale=scale)
            if mode == "E0":
                trial["checkpoint"] = None
            if not scale:
                trial["revo_power_support"] = None
            if not scale or mode == "E0":
                trial["residual_s_min"] = 0
            r=run_trial(**trial)
            print(f"[Paired] {strategy} {mode} ckpt={r['model'].get('checkpoint')} guidance_scale={scale}", flush=True)
            dump(dest/(r["scene_id"]+".json"),r)
            rows.append(dict(scene_id=r["scene_id"],strategy=strategy,generator=mode,guidance_scale=scale,
                             trial_success=r["trial_success"],wall_s=r["wall_s"]))
            dump(dest/"paired_results.json",rows)
    else:
        r=run_trial(**opts)
        dump(dest,r)
        if r["viz_dir"]:
            print("Preview assets",r["viz_dir"],flush=True)
        print(r["scene_id"],r["model"]["generator"],"Y_phys",r["physical_grasp_success"],"wall_s",round(r["wall_s"],3))


if __name__=="__main__":
    main()
