import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
HARDWARE = PROJECT / "whole_grasp_latest"
ADAPTER = PROJECT / "genx_adapter"
sys.path.append(str(PROJECT))
sys.path.append(str(HARDWARE))
from real_nero_grasp.paths import DEFAULT_IK_URDF

ASSET_TCP = np.array([[0., 0., -1., 0.], [0., 1., 0., 0.], [1., 0., 0., 0.090], [0., 0., 0., 1.]], dtype=float)
REVO2_ASSETS_DIR = ROOT / "assets"
REVO2_GRIPPER_NAME = "revo2_right"
REVO2_COLL_MESH = ROOT / "assets/x_grippers/revo2_right/coll_mesh.obj"
MARGIN = .002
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
