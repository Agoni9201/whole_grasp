"""Exercise the Adapter's worker boundary with no device or robot connection."""

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from real_nero_grasp.cli import parse_args
from real_nero_grasp.genx_training_log import run_worker_with_state
from real_nero_grasp.grasp_workflow import _recoverable_grasp_generation_failure
from real_nero_grasp.graspgenx_integration import (
    GenXAdapterError, adapter_options, generate_graspgenx_candidates,
)
from tools.genx_adapter_inference import DenoisingAdapter


def test_mode_settings_and_dual_zero_bypass(tmp_path, monkeypatch):
    cfg = tmp_path / "pipeline.yaml"
    cfg.write_text("genx_adapter: {model: E2, lambda_position: 0.0, lambda_rotation: 0.25}\n")
    flags = ["main", "--phase", "grasp", "--grasp-generator", "graspgenx", "--calib-json", "test.json"]
    monkeypatch.setattr(sys, "argv", flags)
    assert parse_args().genx_adapter_model == "E0"
    assert adapter_options(parse_args()) is None
    for model in ("E1", "E2", "E3"):
        monkeypatch.setattr(sys, "argv", [*flags, "--genx-adapter-model", model])
        assert adapter_options(parse_args()) == dict(model=model, lambda_position=.75, lambda_rotation=.75)
    monkeypatch.setattr(sys, "argv", [*flags, "--config", str(cfg)])
    assert adapter_options(parse_args()) == dict(model="E2", lambda_position=0., lambda_rotation=.25)
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--genx-adapter-lambda-rotation", "0"])
    assert adapter_options(parse_args()) is None


def test_adapter_passes_real_timestep_and_cleans_hook_on_switch_and_error(monkeypatch):
    bundle = Path(__file__).resolve().parents[1] / "genx_adapter"
    monkeypatch.syspath_prepend(str(bundle))
    from genx_adapter.data import scene_geometry

    class NativeHead(torch.nn.Module):
        def forward(self, observation, timestep, noisy):
            return torch.ones_like(noisy)

    generator = SimpleNamespace(diffusion_head=NativeHead(), num_diffusion_iters_eval=20)
    camera = np.eye(4)
    camera[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    camera[:3, 3] = [.2, .1, -.1]
    center_camera = np.array([.3, .1, .2])
    expected_frame = camera.copy()
    expected_frame[:3, 3] = [.1, .4, .1]
    expected_geometry = scene_geometry(np.array([[.1, .4, .12]]), expected_frame,
        [0, 0, 1], -.008, .005, np.zeros(7), np.tile([-1., 1.], (7, 1)))

    def attach(position, rotation, value):
        worker = DenoisingAdapter.__new__(DenoisingAdapter)
        worker.generator, worker.elapsed_s, worker.report = generator, 0., {"passes": []}
        worker.scene_geometry = scene_geometry
        worker.camera, worker.table = camera, (-.008, .005)
        worker.table_normal = [0., 0., 1.]
        worker.joints, worker.limits = np.zeros(7), np.tile([-1., 1.], (7, 1))
        worker.environment = np.array([[.1, .4, .12]])
        worker.position, worker.rotation = position, rotation

        def residual(noisy, base, timestep, conditions):
            torch.testing.assert_close(conditions[0, 512:], expected_geometry)
            torch.testing.assert_close(conditions[0, :512], torch.arange(512.).float())
            torch.testing.assert_close(base, torch.ones_like(noisy))
            return torch.full_like(noisy, value)

        worker.adapter = residual
        return worker

    observation = torch.arange(1024.).repeat(2, 1)
    noisy = torch.zeros(2, 6)
    for strengths, value, expected in (((.75, 0.), 2., [2.5] * 3 + [1.] * 3),
                                       ((0., .5), 4., [1.] * 3 + [3.] * 3)):
        worker = attach(*strengths, value)
        with worker.installed():
            for _ in range(2):
                worker.begin_pass(center_camera)
                for step in range(19, -1, -1):
                    result = generator.diffusion_head(observation, torch.tensor(step), noisy)
                    torch.testing.assert_close(result[0], torch.tensor(expected))
        assert worker.metadata()["applied_steps"] == 40
        assert not generator.diffusion_head._forward_hooks

    worker = attach(.75, .75, float("nan"))
    with pytest.raises(ValueError, match="non-finite noise"), worker.installed():
        worker.begin_pass(center_camera)
        generator.diffusion_head(observation, torch.tensor(19), noisy)
    assert not generator.diffusion_head._forward_hooks
    torch.testing.assert_close(generator.diffusion_head(observation, torch.tensor(19), noisy), torch.ones_like(noisy))


def test_worker_handshake_sends_the_logged_joint_snapshot_and_world_points(tmp_path):
    ready, release = tmp_path / "ready.json", tmp_path / "release.json"
    snapshot = {"value_rad": [0.1] * 7, "status": "available"}
    scene = SimpleNamespace(meta={})
    points = np.array([[.1, .2, .3]], dtype=np.float32)

    def prepare():
        assert ready.exists()
        return snapshot, points

    code = ("import pathlib,time; "
            f"pathlib.Path({str(ready)!r}).touch(); r=pathlib.Path({str(release)!r});"
            "\nwhile not r.exists(): time.sleep(.01)\n")
    run_worker_with_state([sys.executable, "-c", code], scene=scene, ready=ready,
                          release=release, timeout=3, adapter_context=prepare)
    state = json.loads(release.read_text())
    assert state["q_generation_start"] == scene.meta["q_generation_start"] == snapshot
    np.testing.assert_array_equal(np.load(state["environment_base_path"]), points)


def test_adapter_worker_failure_is_terminal_and_exposes_reason(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["main", "--phase", "grasp", "--grasp-generator", "graspgenx",
        "--genx-adapter-model", "E2", "--calib-json", "test.json"])
    args = parse_args()
    cloud = SimpleNamespace(points=np.zeros((100, 3)))
    args.graspgenx_table_only = True  # No recorder or training_object_path.

    def fail(command, *, stdout, **kwargs):
        stdout.write("ValueError: Adapter E2 checkpoint SHA-256 mismatch\n")
        raise subprocess.CalledProcessError(1, command)

    with pytest.raises(GenXAdapterError, match="checkpoint SHA-256 mismatch") as raised:
        generate_graspgenx_candidates(cloud, np.eye(4), args, tmp_path, runner=fail,
                                     adapter_context=lambda: None)
    assert not _recoverable_grasp_generation_failure(raised.value)
