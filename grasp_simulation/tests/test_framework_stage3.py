"""Stage 3 end-to-end verification: full 3-layer closed-loop across S1_Light, S2_Moderate_Blind, S3_Heavy_Blocked, S4_MultiLayer."""
from pathlib import Path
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


def test_target_preflight_collision_prioritizes_collider_in_l3_feedback(monkeypatch, request):
    env = load_layout(Path(__file__).resolve().parents[1] / "layouts/apple_clutter.yaml")
    request.addfinalizer(env.close)
    monkeypatch.setattr(state_machine, "UnifiedExecutor", Mock())
    arbiter = Mock()
    arbiter.decide.side_effect = [
        VLMDecision("ATTEMPT_GRASP", [], "try target", 0.0, "rule"),
        VLMDecision("ABORT", [], "stop after feedback", 0.0, "rule"),
    ]
    controller = ThreeLayerController(env, FrameworkConfig(), arbiter=arbiter)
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
        ExecutionResult("target", "target", "first", failure_stage="preflight",
                        failure_reason="grasp: collision:nero_gripper_link1/obs_tissue"),
        ExecutionResult("target", "target", "second", failure_stage="preflight",
                        failure_reason="grasp: collision:nero_gripper_link1/table"),
    ]

    result = controller.run_episode()

    assert result.decision_log[0]["feedback"]["status"] == "GRASPABLE"
    assert controller.bridge.last_blocking_ratio == probe_ratios
    assert controller.executor.execute_pick.call_count == 2
    feedback = arbiter.decide.call_args.kwargs["feedback"]
    assert feedback.failure_reason == "EXECUTION_FAILED"
    assert feedback.blocking_instance_ids == [tissue_id, post_id, cube_id]
    assert list(feedback.blocking_ratio) == list(map(str, feedback.blocking_instance_ids))
    assert feedback.blocking_ratio == {str(tissue_id): 1.0, str(post_id): .6, str(cube_id): .2}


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
    assert attempted_clears == [(outcome, 0) for outcome in clear_outcomes]
    assert result.total_clear_rounds == clear_outcomes.count("success")
    assert result.status == expected_status
    assert result.success is (expected_status == "SUCCESS")
