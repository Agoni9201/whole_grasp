"""Exercise the collection shell entry through its final Python arguments."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

from real_nero_grasp.cli import parse_args


def test_collect_entry_reserves_one_mm_without_relaxing_runtime(tmp_path, monkeypatch):
    project = Path(__file__).resolve().parents[1]
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in ("collect_genx_adapter.sh", "run_grasp_safe.sh", "run_grasp.sh"):
        shutil.copyfile(project / "scripts" / name, scripts / name)
    conda = tmp_path / "conda"
    (conda / "bin").mkdir(parents=True)
    captured = tmp_path / "arguments.txt"
    fake_python = conda / "bin/python"
    fake_python.write_text('#!/bin/sh\nprintf \'%s\\n\' "$@" > "$CAPTURE_ARGS"\n')
    fake_python.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith("MOTION_")}
    env.update(CONDA_PREFIX=str(conda), CAPTURE_ARGS=str(captured),
               MPLCONFIGDIR=str(tmp_path / "mpl"), YOLO_CONFIG_DIR=str(tmp_path / "yolo"))
    subprocess.run(["bash", str(scripts / "collect_genx_adapter.sh"), "box"],
                   env=env, cwd=tmp_path, check=True, capture_output=True, text=True)
    monkeypatch.chdir(project)
    monkeypatch.setattr(sys, "argv", captured.read_text().splitlines())
    args = parse_args()
    assert args.genx_adapter_collect and args.grasp_generator == "graspgenx"
    assert args.graspgenx_finger_path_margin == .001
    assert args.motion_runtime_stop_clearance == .001
    assert args.motion_runtime_target_approach_finger_clearance_slack == .002
    assert args.motion_runtime_collision_guard and args.grasp_motion_path_guard
