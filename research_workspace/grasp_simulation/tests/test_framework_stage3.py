"""Stage 3 end-to-end verification: full 3-layer closed-loop across S1_Light, S2_Moderate_Blind, S3_Heavy_Blocked, S4_MultiLayer."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from sim_framework import active_bridge, state_machine
from sim_framework.contracts import FrameworkConfig, ObservationFrame, PerceptionGraspFeedback, VLMDecision
from sim_framework.executor import ExecutionResult
from sim_framework.layout_loader import load_layout
from sim_framework.state_machine import ThreeLayerController, run_three_layer_episode


def test_s1_light_fast_gate_zero_vlm_zero_side_view(tmp_path):
    cfg = FrameworkConfig(fast_gate=True, vlm_mode="rule", nbv_mode="adaptive", generator="heuristic")
    res = run_three_layer_episode("S1_Light", scene_seed=0, config=cfg, save_som_dir=tmp_path / "s1")
    assert res.success is True
    assert res.vlm_calls == 0
    assert res.fast_gate_bypasses >= 1
    assert res.total_side_views == 0
    assert res.total_clear_rounds == 0
    assert res.unnecessary_clear is False
    som = cv2.imread(str(tmp_path / "s1" / "step_00_som.png"))
    assert som is not None and som.shape == (448, 448, 3)
    print(f"S1_Light: SR=1, vlm={res.vlm_calls}, fast={res.fast_gate_bypasses}, views={res.total_side_views}, clears={res.total_clear_rounds}, wall={res.time_breakdown_s['total_wall']:.2f}s")


def test_s2_moderate_blind_adaptive_side_view_zero_clear():
    cfg = FrameworkConfig(fast_gate=True, vlm_mode="rule", nbv_mode="adaptive", generator="heuristic")
    res = run_three_layer_episode("S2_Moderate_Blind", scene_seed=0, config=cfg)
    assert res.success is True
    assert res.total_side_views == 1
    assert res.total_clear_rounds == 0
    assert res.unnecessary_clear is False
    print(f"S2_Moderate_Blind: SR=1, views={res.total_side_views}, clears={res.total_clear_rounds}, wall={res.time_breakdown_s['total_wall']:.2f}s")


def test_s3_heavy_blocked_zero_blind_fly_clear_then_grasp():
    cfg = FrameworkConfig(fast_gate=True, vlm_mode="rule", nbv_mode="adaptive", generator="heuristic")
    res = run_three_layer_episode("S3_Heavy_Blocked", scene_seed=0, config=cfg)
    assert res.success is True
    assert res.total_clear_rounds == 1
    assert res.total_side_views == 0
    assert len(res.cleared_objects) == 1
    print(f"S3_Heavy_Blocked: SR=1, views={res.total_side_views}, clears={res.total_clear_rounds} ({res.cleared_objects}), wall={res.time_breakdown_s['total_wall']:.2f}s")


def test_s4_multilayer_top_first_two_round_clear_then_grasp():
    cfg = FrameworkConfig(fast_gate=True, vlm_mode="rule", nbv_mode="adaptive", generator="heuristic", clear_max_rounds=3)
    res = run_three_layer_episode("S4_MultiLayer", scene_seed=0, config=cfg)
    assert res.success is True
    assert res.total_clear_rounds == 2
    assert res.cleared_objects == ["obs_top", "obs_mid"]
    print(f"S4_MultiLayer: SR=1, views={res.total_side_views}, clears={res.total_clear_rounds} ({res.cleared_objects}), wall={res.time_breakdown_s['total_wall']:.2f}s")


def test_no_clear_ablation_fails_closed_on_s3():
    cfg = FrameworkConfig(fast_gate=False, vlm_mode="no_clear", nbv_mode="adaptive", generator="heuristic")
    res = run_three_layer_episode("S3_Heavy_Blocked", scene_seed=0, config=cfg)
    assert res.success is False
    assert res.status == "ABORTED"
    assert res.total_clear_rounds == 0
    assert res.total_side_views == 0
    print(f"S3 no_clear ablation: status={res.status}, views={res.total_side_views}, clears={res.total_clear_rounds}")


def test_sampler_config_and_independent_cli_overrides(tmp_path, monkeypatch):
    from scripts.run_three_layer_benchmark import parse_args
    from sim_pipeline.cli import arguments

    cfg = tmp_path / "model.yaml"
    cfg.write_text("grasp_model: stage2\nstage2_ckpt: /tmp/model.pt\nguidance_scale: 3\n"
                   "residual_strength: 0.5\ncount: 40\npasses: 2\ntopk: 32\nseed: 17\n")
    argv = ["run", "--config", str(cfg), "--output", str(tmp_path / "unused")]
    monkeypatch.setattr(sys, "argv", argv)
    assert arguments(batch=True).checkpoint == Path("/tmp/model.pt")
    for flags in ([], ["--strength", "0.5"], ["--generator", "adapter"], ["--adapter-ckpt", "other.pt"]):
        monkeypatch.setattr(sys, "argv", argv + flags)
        args = parse_args()
        assert args.guidance_scale == 0 and args.strength == .5
        assert args.sampling == dict(count=40, passes=2, topk=32, seed=17)
    monkeypatch.setattr(sys, "argv", argv + ["--guidance-scale", "3", "--topk", "20"])
    args = parse_args()
    assert args.grasp_model == "stage2_guided" and args.sampling["topk"] == 20


def test_ours_schedule_across_simulation_entry_points(tmp_path, monkeypatch):
    from scripts.run_three_layer_benchmark import parse_args
    from scripts.compare_grasp_models import parse_args as compare
    from sim_pipeline.cli import arguments
    from sim_pipeline.config_loader import load_grasp_config

    cfg = tmp_path / "model.yaml"
    settings = "grasp_model: stage1_guided\nstage1_ckpt: /tmp/stage1.pt\n"
    cfg.write_text(settings)
    argv = ["run", "--config", str(cfg), "--output", str(tmp_path / "unused")]
    monkeypatch.setattr(sys, "argv", argv)
    assert parse_args().sampling["residual_s_min"] == compare().residual_s_min == arguments().residual_s_min == 5
    assert arguments(batch=True).residual_s_min == 5
    monkeypatch.setattr(sys, "argv", argv + ["--guidance-scale", "0"])
    assert parse_args().sampling.get("residual_s_min", 0) == compare().residual_s_min == arguments().residual_s_min == 0
    monkeypatch.setattr(sys, "argv", argv + ["--adapter-ckpt", "/tmp/stage2.pt"])
    assert parse_args().sampling["residual_s_min"] == compare().residual_s_min == 0
    monkeypatch.setattr(sys, "argv", argv + ["--generator", "E0"])
    assert arguments().residual_s_min == arguments().guidance_scale == 0
    monkeypatch.setattr(sys, "argv", argv)
    cfg.write_text(settings + "stage1_guided_residual_s_min: 0\n")
    assert parse_args().sampling["residual_s_min"] == compare().residual_s_min == arguments().residual_s_min == 0
    for value in ("-1", "20", "true", "1.5"):
        cfg.write_text(settings + f"stage1_guided_residual_s_min: {value}\n")
        with pytest.raises(ValueError, match="residual_s_min"):
            load_grasp_config(cfg)


@pytest.mark.parametrize("source", ["rule", "vlm"])
def test_target_preflight_collision_prioritizes_collider_in_l3_feedback(monkeypatch, request, source):
    env = load_layout(Path(__file__).resolve().parents[1] / "layouts/apple_clutter.yaml")
    request.addfinalizer(env.close)
    monkeypatch.setattr(state_machine, "UnifiedExecutor", Mock())
    arbiter = Mock()
    arbiter.decide.side_effect = [
        VLMDecision("ATTEMPT_GRASP", [], "try target", 0.0, "rule"),
        VLMDecision("ABORT", [], "stop after feedback", 0.0, source),
    ]
    controller = ThreeLayerController(env, FrameworkConfig(max_admitted_candidates=2), arbiter=arbiter)
    target_id = controller.target_id
    tissue_id, post_id, cube_id = (env.model.body(name).id for name in ("obs_tissue", "obs_post", "obs_cube"))
    probe_ratios = {str(post_id): .6, str(cube_id): .2, str(target_id): .1}
    candidates = [SimpleNamespace(candidate_id=name, pose_base_tcp=np.eye(4)) for name in ("first", "second")]
    probe = Mock()
    probe.evaluate.side_effect = lambda candidate: SimpleNamespace(candidate=candidate, outcome="supported", report=dict)
    probe.blocking_ratio.return_value = probe_ratios
    monkeypatch.setattr(active_bridge, "GraspProbe", Mock(return_value=probe))
    monkeypatch.setattr(controller.bridge, "_generate", Mock(return_value=candidates))
    monkeypatch.setattr(controller.bridge, "_endpoint_ik", Mock(return_value=np.zeros(7)))
    controller.archive.add_frame(ObservationFrame(
        np.zeros((4, 4, 3), dtype=np.uint8), np.full((4, 4), .5), np.eye(3), np.eye(4),
        np.full((4, 4), target_id), "initial", 0,
    ))
    controller.executor.execute_pick.side_effect = [
        ExecutionResult("target", "target", "first", preflight_passed=True),
        ExecutionResult("target", "target", "second", preflight_passed=True),
        ExecutionResult("target", "target", "first", failure_stage="preflight",
                        failure_reason="grasp: collision:nero_gripper_link1/obs_tissue"),
        ExecutionResult("target", "target", "second", failure_stage="preflight",
                        failure_reason="grasp: collision:nero_gripper_link1/table"),
    ]

    result = controller.run_episode()

    assert result.vlm_calls == 2
    assert result.vlm_api_calls == int(source == "vlm")
    assert result.decision_log[0]["feedback"]["status"] == "GRASPABLE"
    assert controller.bridge.last_blocking_ratio == probe_ratios
    assert controller.executor.execute_pick.call_count == 4
    controller.executor.retract_to_observation.assert_not_called()
    feedback = arbiter.decide.call_args.kwargs["feedback"]
    assert feedback.failure_reason == "EXECUTION_FAILED"
    assert feedback.blocking_instance_ids == [tissue_id, post_id, cube_id]
    assert list(feedback.blocking_ratio) == list(map(str, feedback.blocking_instance_ids))
    assert feedback.blocking_ratio == {str(tissue_id): 1.0, str(post_id): .6, str(cube_id): .2}


@pytest.mark.parametrize("mode", ["target", "clear_obstacle"])
def test_physical_failure_recovers_observation_pose_before_next_capture(monkeypatch, request, mode):
    env = load_layout(Path(__file__).resolve().parents[1] / "layouts/apple_clutter.yaml")
    request.addfinalizer(env.close)
    env.advance(1.2)
    body_name = "target" if mode == "target" else "obs_tissue"
    body_id = env.model.body(body_name).id
    arbiter = Mock()
    arbiter.decide.side_effect = [
        VLMDecision("ATTEMPT_GRASP", [], "try target", 0.0, "rule") if mode == "target" else
        VLMDecision("CLEAR_OBSTACLE", [body_id], "clear blocker", 0.0, "rule"),
        VLMDecision("ABORT", [], "stop after re-observing", 0.0, "rule"),
    ]
    controller = ThreeLayerController(env, FrameworkConfig(fast_gate=False), arbiter=arbiter)
    executor = controller.executor
    observation_q = executor.observation_q.copy()
    pose = env.T_base_tcp()
    pose[:3, :3] = [[0, 1, 0], [0, 0, -1], [-1, 0, 0]]
    pose[:3, 3] = [-.38, -.14, .06]
    low_q = executor.ik.solve(pose, observation_q, first_feasible=True)
    monkeypatch.setattr(controller.bridge, "acquire_and_select",
                        Mock(return_value=(PerceptionGraspFeedback(body_id, "GRASPABLE", True), object())))

    def fail_execution(body, attempted_mode, *_args, **_kwargs):
        assert (body, attempted_mode) == (body_name, mode)
        executor.arm.move_joints(low_q)
        executor.arm.close_gripper(.04, .75)
        assert env.T_base_tcp()[2, 3] < .08
        return ExecutionResult(body, mode, "test", preflight_passed=True, execution_started=True,
                               failure_stage="close", failure_reason="missing_payload_contact"), []

    capture = controller._capture_initial_frame
    captures = []

    def capture_from_observation(label, times):
        np.testing.assert_allclose(executor.arm.get_joint_angles(), observation_q, atol=np.deg2rad(.5))
        assert executor.arm.get_gripper_feedback().value >= .098
        captures.append(label)
        return capture(label, times)

    move = executor._move
    stages = []

    def move_with_interrupted_lift(motion):
        stages.append(motion.stage)
        if mode == "clear_obstacle" and stages == ["retreat"]:
            raise RuntimeError("simulated lift interruption")
        return move(motion)

    monkeypatch.setattr(controller, "_execute_candidates", fail_execution)
    monkeypatch.setattr(controller, "_capture_initial_frame", capture_from_observation)
    monkeypatch.setattr(executor, "_move", move_with_interrupted_lift)

    result = controller.run_episode()

    assert captures == ["center_r0", "center_r1"]
    assert stages == (["retreat"] if mode == "target" else ["retreat", "retreat"]) + ["return_observation"]
    assert result.status == "ABORTED"


@pytest.mark.parametrize(
    ("clear_outcomes", "expected_status", "expected_captures"),
    [
        pytest.param(("slip", "success"), "SUCCESS", ["center_r0", "center_r2", "center_r3"], id="retry-clear"),
        pytest.param(("slip",), "SUCCESS", ["center_r0", "center_r2"], id="grasp-after-slip"),
        pytest.param(("preflight",), "CLEAR_FAILED", ["center_r0"], id="preflight-failure"),
        pytest.param(("slip", "slip"), "CLEAR_FAILED", ["center_r0", "center_r2"], id="second-slip"),
    ],
)
def test_clear_obstacle_reobserves_once_after_physical_slip(monkeypatch, clear_outcomes, expected_status, expected_captures):
    target = SimpleNamespace(id=1, name="target")
    obstacle = SimpleNamespace(id=2, name="obstacle")
    bodies = {"target": target, "obstacle": obstacle, obstacle.id: obstacle, "table": SimpleNamespace(id=3)}
    env = SimpleNamespace(model=SimpleNamespace(body=bodies.__getitem__), object_names=["target", "obstacle"])
    monkeypatch.setattr(state_machine, "UnifiedExecutor", Mock())
    monkeypatch.setattr(state_machine, "ActivePerceptionBridge", Mock())
    controller = ThreeLayerController(env, FrameworkConfig(fast_gate=False, vlm_mode="rule", clear_max_rounds=1))

    initial_visibility = (target.id, obstacle.id)
    visible_ids = initial_visibility
    captures = []
    attempted_clears = []
    outcomes = iter(clear_outcomes)

    def capture(label, _times):
        seg = np.repeat([visible_ids] * 4, 4, axis=1)
        frame = ObservationFrame(np.zeros((4, 8, 3), dtype=np.uint8), np.full((4, 8), .5),
                                 np.eye(3), np.eye(4), seg, label, len(captures))
        assert not controller.archive.frames
        controller.archive.add_frame(frame)
        captures.append(label)
        return frame

    def acquire(object_id, **_options):
        if object_id == target.id and visible_ids == initial_visibility:
            feedback = PerceptionGraspFeedback(
                object_id, "UNGRASPABLE", True, failure_reason="OBSTACLE_BLOCKED",
                blocking_instance_ids=[obstacle.id], blocking_ratio={str(obstacle.id): 1.0},
            )
            return feedback, None
        return PerceptionGraspFeedback(object_id, "GRASPABLE", True), object()

    def execute(body, mode, slot, _times, *, cleared_ids):
        nonlocal visible_ids
        if mode == "target":
            return ExecutionResult(body, mode, "test", success=True, physical_grasp_success=True), []
        assert body == obstacle.name
        outcome = next(outcomes)
        attempted_clears.append((outcome, slot))
        if outcome == "slip" and len(clear_outcomes) > 1:
            visible_ids = (obstacle.id, obstacle.id)
        elif outcome != "preflight":
            visible_ids = (target.id, target.id)
        if outcome == "success":
            return ExecutionResult(body, mode, "test", success=True, preflight_passed=True, execution_started=True), []
        if outcome == "preflight":
            return ExecutionResult(body, mode, "test", failure_stage="preflight"), []
        return ExecutionResult(body, mode, "test", preflight_passed=True, execution_started=True,
                               failure_stage="lift", failure_reason="lost_payload_during_lift"), []

    monkeypatch.setattr(controller, "_capture_initial_frame", capture)
    controller.bridge.acquire_and_select.side_effect = acquire
    monkeypatch.setattr(controller, "_execute_candidates", execute)

    result = controller.run_episode()

    assert captures == expected_captures
    assert controller.executor.retract_to_observation.call_count == int(clear_outcomes[0] == "slip")
    assert attempted_clears == [(outcome, 0) for outcome in clear_outcomes]
    assert result.total_clear_rounds == clear_outcomes.count("success")
    assert result.status == expected_status
    assert result.success is (expected_status == "SUCCESS")
