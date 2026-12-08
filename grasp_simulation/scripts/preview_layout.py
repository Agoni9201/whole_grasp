#!/usr/bin/env python3
"""Open a MuJoCo viewer for a YAML tabletop layout."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim_framework.layout_loader import load_layout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", type=Path, required=True)
    args = parser.parse_args()
    env = load_layout(args.layout, viewer=True)
    try:
        print(f"{args.layout} | {', '.join(env.object_names)}", flush=True)
        while env.viewer.is_running():
            env.step(5)
    finally:
        env.close()


if __name__ == "__main__":
    main()
