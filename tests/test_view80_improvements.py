from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from real_nero_grasp.cli import parse_args
from real_nero_grasp.experiment_policy import rank_views
from real_nero_grasp.grasp_candidates import (
    _ordered_equivalent_jaw_width_signs,
    recommend_grasp_candidate,
)
from real_nero_grasp.grasp_geometry import (
    _axis_vector,
    _rotation_from_axis_constraints,
    grasp_tcp_axis_diagnostics,
    grasp_to_tcp_poses,
)
from real_nero_grasp.probabilistic_nbv.visibility import (
    VisibilityConfig,
    grazing_reliability,
)


def test_grazing_reliability_curve():
    assert grazing_reliability(0.0, start_deg=55.0, end_deg=75.0, min_weight=0.65) == pytest.approx(1.0)
    assert grazing_reliability(35.0, start_deg=55.0, end_deg=75.0, min_weight=0.65) == pytest.approx(1.0)
    assert grazing_reliability(55.0, start_deg=55.0, end_deg=75.0, min_weight=0.65) == pytest.approx(1.0)
    assert grazing_reliability(60.0, start_deg=55.0, end_deg=75.0, min_weight=0.65) == pytest.approx(0.9125)
    assert grazing_reliability(65.0, start_deg=55.0, end_deg=75.0, min_weight=0.65) == pytest.approx(0.825)
    assert grazing_reliability(75.0, start_deg=55.0, end_deg=75.0, min_weight=0.65) == pytest.approx(0.65)
    assert grazing_reliability(85.0, start_deg=55.0, end_deg=75.0, min_weight=0.65) == pytest.approx(0.65)
    # Default backward-compatible min_weight=1.0 produces no discount.
    assert grazing_reliability(75.0, start_deg=55.0, end_deg=75.0, min_weight=1.0) == pytest.approx(1.0)


def test_visibility_config_validates_grazing_parameters():
    cfg = VisibilityConfig(grazing_decay_start_deg=55.0, grazing_decay_end_deg=75.0, grazing_min_weight=0.65)
    assert cfg.grazing_min_weight == pytest.approx(0.65)
    with pytest.raises(ValueError):
        VisibilityConfig(grazing_decay_start_deg=75.0, grazing_decay_end_deg=55.0, grazing_min_weight=0.65)
    with pytest.raises(ValueError):
        VisibilityConfig(grazing_min_weight=0.0)


def test_rank_views_grazing_decay_prefers_mid_tilt_but_keeps_75deg_fallback(monkeypatch):
    import real_nero_grasp.experiment_policy as ep

    @dataclass(frozen=True)
    class _RankedItem:
        candidate_id: int
        total_gain: float

    # View 28 (35 deg) vs View 79 (75 deg), matching real-run 13:52 Round 2 geometry/evidence.
    candidates = [
        SimpleNamespace(candidate_id=28, tilt_deg=35.0, T_base_cam=np.eye(4), joints_rad=np.zeros(7)),
        SimpleNamespace(candidate_id=79, tilt_deg=75.0, T_base_cam=np.eye(4), joints_rad=np.zeros(7)),
    ]
    ranked = (
        _RankedItem(candidate_id=28, total_gain=2.0),
        _RankedItem(candidate_id=79, total_gain=2.0),
    )
    snapshot = SimpleNamespace(
        ready=True,
        reason="ok",
        raw_count=1,
        filtered_count=1,
        selected=[
            SimpleNamespace(
                candidate_index=0,
                score=1.0,
                T_base_tcp=np.eye(4),
                T_base_pregrasp_tcp=np.eye(4),
            )
        ],
    )
    target = np.array([[0.0, 0.0, 0.02]], dtype=float)
    scene = np.array([[0.0, 0.0, 0.02], [0.2, 0.0, 0.0]], dtype=float)
    history = [SimpleNamespace(intrinsics={})]

    # Patch contact_evidence and visible_validation_gain so we control exact per-view evidence.
    monkeypatch.setattr(
        ep.ev,
        "contact_evidence",
        lambda *_a, **_k: {
            "target_points": np.array([[0.0, 0.0, 0.02]]),
            "target_normals": np.array([[0.0, 0.0, 1.0]]),
            "target_weights": np.array([1.0]),
        },
    )

    # Case 1: 75 deg has slightly higher raw evidence (1.0) than 35 deg (0.90),
    # like real run 13:52 Round 2 (#79 3.10 vs #28 2.92).
    # Give unique T_base_cam translations to distinguish candidate 28 vs 79 in mock gain.
    candidates[0].T_base_cam = np.eye(4)
    candidates[0].T_base_cam[0, 3] = 28.0
    candidates[1].T_base_cam = np.eye(4)
    candidates[1].T_base_cam[0, 3] = 79.0

    gains = {28.0: 0.90, 79.0: 1.00}
    monkeypatch.setattr(
        ep.ev,
        "visible_validation_gain",
        lambda T_base_cam, *_a, **_k: gains[float(T_base_cam[0, 3])],
    )

    order_raw, det_raw = rank_views(
        ranked, candidates, snapshot, target, scene, history, np.zeros(7), lambda *_a: True,
        grazing_start_deg=55.0, grazing_end_deg=75.0, grazing_min_weight=1.0,
    )
    assert order_raw[0].candidate_id == 79
    score_map_raw = {item["id"]: item for item in det_raw["scores"]}
    assert score_map_raw[79]["grazing_weight"] == pytest.approx(1.0)

    order_decayed, det_decayed = rank_views(
        ranked, candidates, snapshot, target, scene, history, np.zeros(7), lambda *_a: True,
        grazing_start_deg=55.0, grazing_end_deg=75.0, grazing_min_weight=0.65,
    )
    assert order_decayed[0].candidate_id == 28
    score_map_decayed = {item["id"]: item for item in det_decayed["scores"]}
    assert score_map_decayed[28]["grazing_weight"] == pytest.approx(1.0)
    assert score_map_decayed[79]["grazing_weight"] == pytest.approx(0.65)
    assert score_map_decayed[79]["combined"] == pytest.approx(score_map_raw[79]["combined"] * 0.65)

    # Case 2: Heavy top occlusion — 35 deg has zero geometry & zero evidence, 75 deg sees the target.
    # 75 deg is NOT deleted and still wins as fallback.
    gains_occluded = {28.0: 0.0, 79.0: 1.0}
    monkeypatch.setattr(
        ep.ev,
        "visible_validation_gain",
        lambda T_base_cam, *_a, **_k: gains_occluded[float(T_base_cam[0, 3])],
    )
    ranked_occluded = (
        _RankedItem(candidate_id=28, total_gain=0.0),
        _RankedItem(candidate_id=79, total_gain=2.0),
    )
    order_fallback, _ = rank_views(
        ranked_occluded, candidates, snapshot, target, scene, history, np.zeros(7), lambda *_a: True,
        grazing_start_deg=55.0, grazing_end_deg=75.0, grazing_min_weight=0.65,
    )
    assert order_fallback[0].candidate_id == 79


def test_jaw_symmetry_flip_reduces_orientation_delta_for_genx():
    # Use a tilted orientation away from euler gimbal lock.
    current_R = R.from_euler("xyz", [0.3, 1.1, -0.4]).as_matrix()
    current_tcp = np.concatenate(([0.0, 0.0, 0.3], R.from_matrix(current_R).as_euler("xyz")))

    # Grasp rotated 150 deg around local x (approach axis) relative to current_R.
    R_150 = R.from_rotvec(np.deg2rad(150.0) * np.array([1.0, 0.0, 0.0])).as_matrix()
    T_camera_tcp = np.eye(4, dtype=float)
    T_camera_tcp[:3, :3] = current_R @ R_150
    T_camera_tcp[:3, 3] = np.array([-0.35, -0.25, 0.02])

    args_off = SimpleNamespace(
        topdown_grasp=False,
        use_current_rpy=False,
        fixed_rpy=None,
        graspnet_approach_axis="x",
        graspnet_width_axis="y",
        tool_approach_axis="x",
        tcp_gripper_width_axis="z",
        grasp_allow_jaw_symmetry_flip=False,
        graspgenx_table_only=False,
        genx_residual_collect=False,
        grasp_advance=0.0,
        graspgenx_contact_advance=0.0,
        use_graspnet_depth_advance=False,
        min_grasp_z=None,
        pregrasp_offset=0.045,
        lift_height=0.05,
        approach_tilt_deg=5.0,
    )
    args_on = SimpleNamespace(**vars(args_off))
    args_on.grasp_allow_jaw_symmetry_flip = True

    approach = T_camera_tcp[:3, :3] @ _axis_vector("x")
    width = T_camera_tcp[:3, :3] @ _axis_vector("z")
    virtual_R = _rotation_from_axis_constraints("x", approach, "y", width)
    grasp = SimpleNamespace(
        rotation_matrix=virtual_R,
        translation=T_camera_tcp[:3, 3].copy(),
        nero_tcp_pose_camera=T_camera_tcp,
    )
    T_base_camera = np.eye(4, dtype=float)

    signs_off, angles_off = _ordered_equivalent_jaw_width_signs(grasp, T_base_camera, current_tcp, args_off)
    assert signs_off == [1.0]
    assert np.rad2deg(angles_off[1.0]) == pytest.approx(150.0, abs=1e-4)

    signs_on, angles_on = _ordered_equivalent_jaw_width_signs(grasp, T_base_camera, current_tcp, args_on)
    assert signs_on == [-1.0, 1.0]
    assert np.rad2deg(angles_on[-1.0]) == pytest.approx(30.0, abs=1e-4)
    assert np.rad2deg(angles_on[1.0]) == pytest.approx(150.0, abs=1e-4)

    # Verify grasp_to_tcp_poses actually applies the 180-deg flip on GenX nero_tcp_pose_camera
    # while keeping TCP xyz and approach axis identical and flipping width axis cleanly.
    _, tcp_pos, _ = grasp_to_tcp_poses(grasp, T_base_camera, args_on, current_tcp, width_sign=1.0)
    _, tcp_neg, _ = grasp_to_tcp_poses(grasp, T_base_camera, args_on, current_tcp, width_sign=-1.0)
    assert np.allclose(tcp_pos[:3], tcp_neg[:3], atol=1e-9)
    diag_neg = grasp_tcp_axis_diagnostics(grasp, T_base_camera, args_on, tcp_neg, width_sign=-1.0)
    assert diag_neg["approach_angle_deg"] == pytest.approx(0.0, abs=1e-4)
    assert diag_neg["width_angle_deg"] == pytest.approx(0.0, abs=1e-4)
    delta_neg = (R.from_euler("xyz", tcp_neg[3:]) * R.from_matrix(current_R).inv()).magnitude()
    assert np.rad2deg(delta_neg) == pytest.approx(30.0, abs=1e-4)


def test_stability_tolerance_band_rules_and_real_log_replay():
    args = SimpleNamespace(graspgenx_table_first=True, grasp_stability_tolerance_delta=0.05)

    # Rule 1: A (0.95, 145 deg) vs B (0.94, 40 deg), gap=0.01 <= 0.05 -> choose ergonomic B.
    rows_close = [
        {
            "idx": 0,
            "experiment_priority": 0.95,
            "generator_score": 0.95,
            "jaw_selected_orientation_delta_deg": 145.0,
            "workflow_preflight_route_l2_deg": 260.0,
            "workflow_preflight_route_max_step_deg": 145.0,
            "workflow_preflight_wrist_sweep_deg": 270.0,
            "handover_free_hold_length_m": 0.055,
            "genx_table_clearance_m": 0.006,
        },
        {
            "idx": 1,
            "experiment_priority": 0.94,
            "generator_score": 0.94,
            "jaw_selected_orientation_delta_deg": 40.0,
            "workflow_preflight_route_l2_deg": 90.0,
            "workflow_preflight_route_max_step_deg": 45.0,
            "workflow_preflight_wrist_sweep_deg": 75.0,
            "handover_free_hold_length_m": 0.065,
            "genx_table_clearance_m": 0.010,
        },
    ]
    chosen_close = recommend_grasp_candidate(rows_close, args)
    assert chosen_close["idx"] == 1
    assert chosen_close["stability_band_member"] is True

    # Rule 2: A (0.95, 145 deg) vs B (0.65, 40 deg), gap=0.30 > 0.05 -> strictly keep A.
    rows_far = [dict(rows_close[0]), dict(rows_close[1], experiment_priority=0.65, generator_score=0.65)]
    chosen_far = recommend_grasp_candidate(rows_far, args)
    assert chosen_far["idx"] == 0
    assert rows_far[1]["stability_band_member"] is False

    # Rule 3: Delta=0 preserves legacy strict highest-score behavior.
    args_off = SimpleNamespace(graspgenx_table_first=True, grasp_stability_tolerance_delta=0.0)
    chosen_off = recommend_grasp_candidate([dict(rows_close[0]), dict(rows_close[1])], args_off)
    assert chosen_off["idx"] == 0

    # Rule 4: Replay today's real-run idx=1 (0.9202, 145.5 deg) vs idx=3 (0.9128, 82.5 deg) -> selects idx=3.
    real_replay_rows = [
        {
            "idx": 1,
            "experiment_priority": 0.9202,
            "generator_score": 0.8991,
            "jaw_selected_orientation_delta_deg": 145.5,
            "genx_table_clearance_m": 0.0059,
            "handover_free_hold_length_m": 0.050,
        },
        {
            "idx": 3,
            "experiment_priority": 0.9128,
            "generator_score": 0.8910,
            "jaw_selected_orientation_delta_deg": 82.5,
            "genx_table_clearance_m": 0.0080,
            "handover_free_hold_length_m": 0.060,
        },
    ]
    chosen_replay = recommend_grasp_candidate(real_replay_rows, args)
    assert chosen_replay["idx"] == 3


def test_grasp_config_yaml_loads_new_parameters(monkeypatch):
    cfg_path = Path(__file__).resolve().parents[1] / "config" / "grasp_config.yaml"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--config",
            str(cfg_path),
            "--table-guard-enable",
            "--grasp-motion-path-guard",
            "--motion-runtime-collision-guard",
            "--motion-runtime-torque-guard",
            "--no-motion-neutral-pregrasp-fallback",
        ],
    )
    args = parse_args()
    assert args.grasp_allow_jaw_symmetry_flip is True
    assert args.grasp_target_valid_plans == 4
    assert args.grasp_stability_tolerance_delta == pytest.approx(0.05)
    assert args.grasp_required_view_count == 0
    assert args.active_side_view_count == 2


def test_adaptive_single_or_multiview_stop_policy():
    from real_nero_grasp.probabilistic_nbv.stop_condition import (
        ObservationDecision,
        StopPolicyConfig,
        evaluate_stop_condition,
    )

    cfg = StopPolicyConfig(adaptive_stop_enabled=True, max_total_views=3)
    # Single view already has a safe executable grasp -> stop immediately, no extra views.
    res_ready = evaluate_stop_condition(
        1, selected_view=SimpleNamespace(candidate_id=11), best_gain=0.8,
        safe_grasp_ready=True, config=cfg,
    )
    assert res_ready.decision is ObservationDecision.PROCEED_TO_GRASP
    assert res_ready.reason == "adaptive_safe_grasp"

    # Single view has NO safe grasp yet -> continue to observe next NBV view.
    res_need_more = evaluate_stop_condition(
        1, selected_view=SimpleNamespace(candidate_id=11), best_gain=0.8,
        safe_grasp_ready=False, config=cfg,
    )
    assert res_need_more.decision is ObservationDecision.CONTINUE_OBSERVE


def test_probabilistic_nbv_optimizer_uses_eta_and_l1_without_short_circuit():
    from real_nero_grasp.probabilistic_nbv.selector import _options
    from real_nero_grasp.probabilistic_nbv.view_optimizer import (
        ValidatedTrajectory,
        select_safe_next_view,
    )

    cfg_path = Path(__file__).resolve().parents[1] / "config" / "probabilistic_nbv.yaml"
    args_prob = SimpleNamespace(
        probabilistic_nbv_config=str(cfg_path),
        active_view_strategy="probabilistic_nbv",
        active_side_view_count=2,
    )
    _, _, opt_prob = _options(args_prob)
    assert opt_prob.prioritize_gain is False
    assert opt_prob.max_full_plannings_in_near_optimal == 2
    assert opt_prob.eta == pytest.approx(0.90)
    assert opt_prob.proxy_cost_norm == "l1"

    # Reproduce #79 (gain=0.84, huge joint travel) vs #28 (gain=0.81, small joint travel):
    # 0.81 / 0.84 = 0.964 >= 0.90 -> must pick #28 via L1 proxy instead of short-circuiting on #79.
    current = np.zeros(7, dtype=float)
    cand_79 = SimpleNamespace(candidate_id=79, joints_rad=np.full(7, 1.5, dtype=float))
    cand_28 = SimpleNamespace(candidate_id=28, joints_rad=np.full(7, 0.2, dtype=float))
    scores = (
        SimpleNamespace(candidate_id=79, total_gain=0.84),
        SimpleNamespace(candidate_id=28, total_gain=0.81),
    )
    res = select_safe_next_view(
        scores,
        (cand_79, cand_28),
        current,
        terminal_collision_fn=lambda c, q: True,
        trajectory_plan_fn=lambda c, q0, q1: ValidatedTrajectory(plan=("ok", c.candidate_id), motion_time_s=None),
        config=opt_prob,
    )
    assert res.selected.candidate_id == 28
    assert res.reason == "smallest_joint_displacement_proxy"


def test_probe_row_evidence_completeness_gate(monkeypatch):
    from real_nero_grasp.probabilistic_nbv.selector import _probe_row_evidence_check
    import real_nero_grasp.perception_evidence as pe

    args = SimpleNamespace(
        recommended_grasp_contact_side_points=25,
        nbv_probe_max_sweep_unknown_fraction=0.25,
        gripper_open_width=0.100,
        gripper_hardware_max_width=0.100,
        motion_path_open_finger_back=0.065,
        motion_path_open_finger_front=0.005,
        motion_path_open_finger_radius=0.007,
        recommended_grasp_contact_band=0.006,
    )
    base_row = {
        "tcp_width_sign": 1.0,
        "_workflow_grasp_tcp": [0.0, 0.0, 0.02, 0.0, 0.0, 0.0],
        "physical_aperture_variants": [
            {"width_sign": 1.0, "ok": True, "left_contact_points": 40, "right_contact_points": 32},
        ],
    }

    # Case 1: One side lacks contact points (< 25) -> reject early stop.
    row_one_side = dict(
        base_row,
        physical_aperture_variants=[
            {"width_sign": 1.0, "ok": True, "left_contact_points": 44, "right_contact_points": 12},
        ],
    )
    ok, det = _probe_row_evidence_check(row_one_side, (), None, args)
    assert ok is False and det["reason"] == "insufficient_bilateral_contact"

    # Case 2: Unobstructed object, but closing corridor has > 25% unknown blind spot -> reject early stop.
    monkeypatch.setattr(pe, "contact_evidence", lambda *a, **k: {"sweep_unknown_fraction": 0.42})
    ok_blind, det_blind = _probe_row_evidence_check(base_row, (object(),), np.zeros((10, 3)), args)
    assert ok_blind is False and det_blind["reason"] == "corridor_unknown_too_high"

    # Case 3: Bilateral contact >= 25 AND corridor unknown <= 0.25 -> allow early stop.
    monkeypatch.setattr(pe, "contact_evidence", lambda *a, **k: {"sweep_unknown_fraction": 0.036})
    ok_good, det_good = _probe_row_evidence_check(base_row, (object(),), np.zeros((10, 3)), args)
    assert ok_good is True and det_good["reason"] == "evidence_complete"
