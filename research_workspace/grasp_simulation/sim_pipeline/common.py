import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
HARDWARE = PROJECT / "whole_grasp_latest"
ADAPTER = PROJECT / "genx_adapter"
sys.path.append(str(PROJECT))
sys.path.append(str(HARDWARE))
from real_nero_grasp.graspgenx_integration import canonical_to_tcp
from real_nero_grasp.paths import DEFAULT_IK_URDF

ARGS = SimpleNamespace(tcp_offset=[.165, 0., -.025, 0., 0., 0.], tool_approach_axis="x", tcp_gripper_width_axis="z")
ASSET_TCP = canonical_to_tcp(ARGS)
MARGIN = .002
TABLE_FILTER_MARGIN = .002
TABLE_FILTER_MARGIN = -.015
PRE = .085


def dump(path, obj):
    def convert(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x).__name__)
    path.write_text(json.dumps(obj, default=convert, allow_nan=False, indent=2) + "\n")
