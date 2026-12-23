#!/usr/bin/env python3
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim_pipeline.cli import arguments
from sim_pipeline.compact_v3_collector import collect


if __name__ == "__main__":
    opts = vars(arguments(batch=True))
    opts.pop("config", None)
    dest = opts.pop("output")
    families = opts.pop("families")
    target_objects = opts.pop("target_objects")
    seeds = opts.pop("seeds")
    q_inits = opts.pop("q_inits")
    for family, target_object, seed, q in product(families, target_objects, seeds, q_inits):
        print(collect(dest, family, seed, q, target_object=target_object, **opts), flush=True)
