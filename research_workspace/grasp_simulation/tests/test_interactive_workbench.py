"""Acceptance tests using the shipped layouts, real CUDA checkpoints and MuJoCo."""
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest

from sim_backend import SimWristCamera
from sim_framework.contracts import ObservationArchive, ObservationFrame
from sim_framework.layout_loader import load_layout
from sim_pipeline.common import ADAPTER
from sim_pipeline.genx_bridge import DEFAULT_WORKBENCH_CHECKPOINT, generate

ROOT = Path(__file__).resolve().parents[1]
LAYOUTS = ROOT / "layouts"


def _run_script(name, *args):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MUJOCO_GL="egl")
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / name), *map(str, args)],
                            cwd=ROOT, env=env, capture_output=True, text=True, timeout=240)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def _assert_se3(poses):
    assert poses.shape[1:] == (4, 4) and np.isfinite(poses).all()
    np.testing.assert_allclose(poses[:, 3], np.tile([0, 0, 0, 1], (len(poses), 1)), atol=1e-9)
    r = poses[:, :3, :3]
    np.testing.assert_allclose(r @ r.transpose(0, 2, 1), np.broadcast_to(np.eye(3), r.shape), atol=1e-8)
    np.testing.assert_allclose(np.linalg.det(r), 1., atol=1e-8)


@pytest.mark.parametrize("name", ["banana_side_bottle", "apple_clutter", "multilayer_stack"])
def test_yaml_layouts_settle(name):
    env = load_layout(LAYOUTS / f"{name}.yaml")
    try:
        env.advance(2.0)  # Allow the sideways bottle to finish rolling before sampling stability.
        speeds = []
        for _ in range(6):
            speeds.extend(np.linalg.norm(env.data.joint(name + "_free").qvel[:3]) for name in env.object_names)
            env.advance(.05)
        assert max(speeds) < .001
        for obstacle in env.obstacle_layout:
            if "support_body" in obstacle:
                body_id = env.model.body(obstacle["body"]).id
                assert env.model.body(obstacle["support_body"]).id in env.contact_partners(body_id)
        print(f"{name}: max settled speed={1e3 * max(speeds):.4f} mm/s")
    finally:
        env.close()


def test_cuda_latest_and_legacy_checkpoints():
    env = load_layout(LAYOUTS / "banana_side_bottle.yaml")
    try:
        env.advance(1.2)
        archive = ObservationArchive.for_scene(env)
        with SimWristCamera(env, width=640, height=360) as camera:
            frame = ObservationFrame.from_sim_frame(camera.read(), "center")
        archive.add_frame(frame)
        obj, obstacles, _ = archive.build_instance_observation_from_archive(int(env.model.body("target").id))
        inputs = (obj, obstacles, env.data.qpos[env.q_indices].copy(), env.table_plane_base, frame.T_base_camera)
    finally:
        env.close()

    def sample(mode, checkpoint=None, guidance=None, strength=1.):
        rows, info = generate(*inputs, generator=mode, checkpoint=checkpoint, guidance_scale=guidance,
                              strength=strength, count=16, topk=16)
        poses = np.array([row["pose_base_asset"] for row in rows])
        scores = np.array([row["genx_score"] for row in rows])
        _assert_se3(poses)
        assert np.all((scores >= 0) & (scores <= 1))
        assert "NVIDIA" in info["device"]
        assert info["denoising_steps"] == 20
        return poses, scores, info

    e0, e0_scores, e0_info = sample("E0")
    for checkpoint, dimension in (
        (DEFAULT_WORKBENCH_CHECKPOINT, 84),
        (ADAPTER / "outputs/stage1_1201_run02_500ep/best.pt", 84),
        (ADAPTER / "outputs/round2_full300/E2/validation_best.pt", 39),
    ):
        plain, plain_scores, plain_info = sample("E2", checkpoint, 0.)
        guided, _, guided_info = sample("E2", checkpoint, .15)
        for info in (plain_info, guided_info):
            assert info["conditioning"]["geometry_dim"] == dimension
            assert info["conditioning"]["scene_dim"] == 512 + dimension
            assert info["initial_noise_sha256"] == e0_info["initial_noise_sha256"]
            assert info["model_centered_points_sha256"] == e0_info["model_centered_points_sha256"]
        assert not plain_info["guidance_gradient_norms"]
        assert len(guided_info["guidance_gradient_norms"]) == 12
        assert min(guided_info["guidance_gradient_norms"]) > 0
        residual_delta = np.max(np.abs(plain - e0))
        guide_delta = np.max(np.abs(guided - plain))
        assert residual_delta > 1e-4 and guide_delta > 1e-5
        assert np.max(np.abs(guided - e0)) > 1e-4
        print(f"{checkpoint.parent.name} | {dimension} geometry | residual Δmax={residual_delta:.5f} "
              f"| guidance Δmax={guide_delta:.5f} | {guided_info['device']}")
        if checkpoint == DEFAULT_WORKBENCH_CHECKPOINT:
            # The native CUDA kernels can round independently across worker processes.
            tolerance = 2e-5
            omitted, omitted_scores, _ = sample("E2", checkpoint)
            np.testing.assert_allclose(omitted, plain, atol=tolerance, rtol=0)
            np.testing.assert_allclose(omitted_scores, plain_scores, atol=tolerance, rtol=0)
            disabled, disabled_scores, _ = sample("E2", checkpoint, 0., strength=0.)
            np.testing.assert_allclose(disabled, e0, atol=tolerance, rtol=0)
            np.testing.assert_allclose(disabled_scores, e0_scores, atol=tolerance, rtol=0)
            print(f"Zero guidance equals omitted, max pose delta={np.max(np.abs(omitted - plain)):.2e}; "
                  f"zero residual + zero guidance vs E0={np.max(np.abs(disabled - e0)):.2e}")


def test_headless_comparison_json_and_nonblack_png(tmp_path):
    output = tmp_path / "comparison.json"
    stdout = _run_script("compare_grasp_models.py", "--layout", LAYOUTS / "banana_side_bottle.yaml",
                         "--viz-dir", tmp_path / "viz", "--output", output, "--execute-all")
    payload = json.loads(output.read_text())
    models = payload["models"]
    assert [run["model"] for run in models] == ["E0", "Adapter", "Adapter+Guidance"]
    assert len({run["model_info"]["initial_noise_sha256"] for run in models}) == 1
    assert len({run["model_info"]["model_centered_points_sha256"] for run in models}) == 1
    for run in models:
        assert 0 < run["table_pass_count"] <= run["total_candidates"] == 32
        assert run["table_pass_count"] == sum(c["meta"]["table_pass"] for c in run["candidates"])
        assert run["inference_s"] > 0
        assert run["selected"]["meta"]["table_pass"] and run["selected"]["meta"]["preflight_passed"]
        assert run["execution_initial_state_sha256"] == payload["observation"]["initial_state_sha256"]
        assert run["execution"]["execution_started"]
        _assert_se3(np.array([c["pose_base_tcp"] for c in run["candidates"]]))
    assert models[1]["delta_vs_e0"]["translation_mm"] > 1
    assert models[2]["delta_vs_adapter"]["translation_mm"] > .01
    image = cv2.imread(payload["comparison_png"])
    assert image is not None and image.shape == (800, 1280, 3)
    pixels = image[85:-85, 160:-160]
    assert pixels.std() > 15 and np.mean(pixels.max(axis=2) > 85) > .01
    print("\n".join(line for line in stdout.splitlines() if line.startswith(("|", "[MuJoCo]"))))


def test_headless_debug_stack_clears_and_lifts(tmp_path):
    output = tmp_path / "stack.json"
    stdout = _run_script("run_three_layer_benchmark.py", "--layout", LAYOUTS / "multilayer_stack.yaml",
                         "--debug-viz", "--output", output)
    episode, = json.loads(output.read_text())["episodes"]
    assert episode["success"] and episode["status"] == "SUCCESS"
    assert episode["cleared_objects"] == ["obs_top", "obs_mid"]
    execution = episode["decision_log"][-1]["execution"]
    assert execution["physical_grasp_success"] and execution["lift_dz_m"] > .065
    for marker in ("可见物体", "[L3 决策]", "[L2 探针]", "Occ=", "Unk=", "blockers=", "[L2 结束]",
                   "[L1 选姿]", "[L1 执行]"):
        assert marker in stdout
    artifacts = tmp_path / "stack_debug" / "multilayer_stack_s0"
    assert len(list(artifacts.glob("step_*_som.png"))) == len(episode["decision_log"])
    assert cv2.imread(str(artifacts / "step_00_som.png")).shape == (448, 448, 3)
    assert len(list(artifacts.glob("grasp_*.png"))) == stdout.count("[L1 选姿]") >= 3
    print(f"multilayer_stack: cleared {episode['cleared_objects']}, "
          f"lift={1e3 * execution['lift_dz_m']:.2f} mm, hold={execution['physical_grasp_success']}")
