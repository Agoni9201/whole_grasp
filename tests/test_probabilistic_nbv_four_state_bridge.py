"""Offline unit tests for VoxelMap -> 4-state SDF bridge, local obstacle erase, and unified stop policy."""

from pathlib import Path
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from real_nero_grasp.probabilistic_nbv import (
    ActiveObservationSession,
    CandidatePool,
    FourStateVoxel,
    ObservationCandidate,
    ObservationDecision,
    SessionConfig,
    StopPolicyConfig,
    evaluate_stop_condition,
    export_four_state_sdf,
)
from real_nero_grasp.probabilistic_nbv.voxel_map import SemanticLabel, VoxelMap


def _set_occupied(voxel_map: VoxelMap, point_base, label: SemanticLabel):
    idx = voxel_map.world_to_grid(np.asarray(point_base, dtype=float).reshape(1, 3))[0]
    assert voxel_map.in_bounds(idx)
    x, y, z = idx
    voxel_map.log_odds[x, y, z] = 2.5
    voxel_map.obs_count[x, y, z] = 2
    voxel_map.occ_count[x, y, z] = 2
    voxel_map.semantic_label[x, y, z] = label
    return x, y, z


def _set_free(voxel_map: VoxelMap, point_base):
    idx = voxel_map.world_to_grid(np.asarray(point_base, dtype=float).reshape(1, 3))[0]
    assert voxel_map.in_bounds(idx)
    x, y, z = idx
    voxel_map.log_odds[x, y, z] = -2.5
    voxel_map.obs_count[x, y, z] = 2
    voxel_map.free_count[x, y, z] = 2
    return x, y, z


def _sdf_index(exported, point_base):
    voxel = np.rint((np.asarray(point_base, dtype=float) - exported.origin) @ exported.base_to_voxel).astype(int)
    return int(voxel[2]), int(voxel[1]), int(voxel[0])  # (z, y, x)


def test_export_four_state_sdf_classification_hanging_free_and_target_exclusion():
    center = np.array([0.40, 0.00, 0.00])
    table_plane = np.array([0.0, 0.0, 1.0, 0.0])
    vm = VoxelMap(center, table_plane)

    # Target voxels at center -> must NOT be exported as OBSERVED_OCCUPIED.
    target_pt = np.array([0.40, 0.00, 0.030])
    _set_occupied(vm, target_pt, SemanticLabel.TARGET)

    # Hanging non-target obstacle at z=0.080, with FREE rays at z=0.020..0.035 underneath
    # and UNKNOWN at z=0.050..0.070 underneath.
    obs_top = np.array([0.48, 0.00, 0.080])
    _set_occupied(vm, obs_top, SemanticLabel.NON_TARGET)
    for z in (0.020, 0.025, 0.030, 0.035):
        _set_free(vm, [0.48, 0.00, z])

    target_points = np.array([
        [0.395, -0.005, 0.030],
        [0.405, 0.005, 0.030],
        [0.400, 0.000, 0.030],
    ])
    exported = export_four_state_sdf(vm, target_points)

    # Target point is NOT marked as obstacle.
    tz, ty, tx = _sdf_index(exported, target_pt)
    assert exported.states[tz, ty, tx] != FourStateVoxel.OBSERVED_OCCUPIED
    assert exported.distances[tz, ty, tx] > 0.0

    # Hanging obstacle top is OBSERVED_OCCUPIED with negative distance.
    oz, oy, ox = _sdf_index(exported, obs_top)
    assert exported.states[oz, oy, ox] == FourStateVoxel.OBSERVED_OCCUPIED
    assert exported.distances[oz, oy, ox] < 0.0

    # Unobserved column directly under hanging obstacle -> INFERRED_OCCUPIED with negative distance.
    iz, iy, ix = _sdf_index(exported, [0.48, 0.00, 0.060])
    assert exported.states[iz, iy, ix] == FourStateVoxel.INFERRED_OCCUPIED
    assert exported.distances[iz, iy, ix] < 0.0

    # Ray-confirmed FREE underneath hanging obstacle -> remains RAY_CONFIRMED_FREE (NOT filled solid!).
    fz, fy, fx = _sdf_index(exported, [0.48, 0.00, 0.025])
    assert exported.states[fz, fy, fx] == FourStateVoxel.RAY_CONFIRMED_FREE
    assert exported.distances[fz, fy, fx] > 0.0

    counts = exported.state_counts()
    assert counts["observed_occupied"] >= 1
    assert counts["inferred_occupied"] >= 1
    assert counts["ray_confirmed_free"] >= 1
    assert sum(counts.values()) == exported.states.size


def test_export_four_state_sdf_matches_genx_adapter_grid_and_torch_export():
    workspace_root = str(Path(__file__).resolve().parents[2])
    if workspace_root not in sys.path:
        sys.path.insert(0, workspace_root)
    from genx_adapter.four_state_sdf import _build_four_state_arrays

    # Tilted table plane.
    normal = np.array([0.1, -0.05, 1.0])
    normal /= np.linalg.norm(normal)
    table_plane = np.array([*normal, -0.02])
    center = np.array([0.40, 0.00, 0.02])
    vm = VoxelMap(center, table_plane)

    obs_pt = np.array([0.4625, 0.0225, 0.0895])
    for dx in (-0.005, 0.0, 0.005):
        for dy in (-0.005, 0.0, 0.005):
            for dz in (-0.005, 0.0, 0.005):
                _set_occupied(vm, obs_pt + [dx, dy, dz], SemanticLabel.NON_TARGET)
    target_pts = np.array([[0.40, 0.00, 0.05], [0.41, 0.00, 0.05]])

    exported = export_four_state_sdf(vm, target_pts)
    cam = np.eye(4)
    cam[:3, 3] = [0.20, 0.00, 0.45]
    _, _, ref_origin, ref_b2v, ref_last, ref_basis = _build_four_state_arrays(
        [(obs_pt[None, :], target_pts, cam)],
        table_plane,
    )

    np.testing.assert_allclose(exported.origin, ref_origin, atol=1e-12)
    np.testing.assert_allclose(exported.base_to_voxel, ref_b2v, atol=1e-12)
    np.testing.assert_array_equal(exported.last_voxel, ref_last)
    np.testing.assert_allclose(exported.basis, ref_basis, atol=1e-12)

    oz, oy, ox = _sdf_index(exported, obs_pt)
    assert exported.states[oz, oy, ox] == FourStateVoxel.OBSERVED_OCCUPIED
    assert exported.distances[oz, oy, ox] < 0.0

    torch = pytest.importorskip("torch")
    sdf = exported.to_torch_obstacle_sdf(device="cpu")
    pts_t = torch.tensor([[obs_pt.tolist(), [0.35, 0.00, 0.15]]], dtype=torch.float32)
    dists, known = sdf.query(pts_t)
    assert float(dists[0, 0]) < 0.0
    assert bool(known[0, 0]) is True


def test_voxel_map_erase_region_and_session_erase_cleared_obstacle():
    center = np.array([0.40, 0.00, 0.00])
    table_plane = np.array([0.0, 0.0, 1.0, 0.0])

    # 1) Direct VoxelMap.erase_region
    vm = VoxelMap(center, table_plane)
    target_idx = _set_occupied(vm, [0.40, 0.00, 0.03], SemanticLabel.TARGET)
    cleared_pt = np.array([0.42, 0.00, 0.03])
    cleared_idx = _set_occupied(vm, cleared_pt, SemanticLabel.NON_TARGET)
    keep_idx = _set_occupied(vm, [0.55, 0.00, 0.03], SemanticLabel.NON_TARGET)

    v0 = vm.version
    erased = vm.erase_region(cleared_pt[None, :], dilate_voxels=1, non_target_only=True)
    assert erased >= 1
    assert vm.version == v0 + 1
    assert vm.unobserved_mask()[cleared_idx]
    assert vm.semantic_label[cleared_idx] == SemanticLabel.UNKNOWN
    # Target and untouched obstacle remain intact.
    assert vm.occupied_mask()[target_idx] and vm.semantic_label[target_idx] == SemanticLabel.TARGET
    assert vm.occupied_mask()[keep_idx] and vm.semantic_label[keep_idx] == SemanticLabel.NON_TARGET

    # 2) ActiveObservationSession.erase_cleared_obstacle with budget recovery + verification frame
    T_cam = np.diag([1.0, -1.0, -1.0, 1.0])
    T_cam[:3, 3] = [0.40, 0.00, 0.45]
    candidate = ObservationCandidate(
        candidate_id=0,
        source="fixed_grid",
        source_tilt_deg=20.0,
        source_azimuth_deg=0.0,
        tilt_deg=20.0,
        azimuth_deg=0.0,
        radius_m=0.45,
        roll_deg=0.0,
        prism_clearance_mm=20.0,
        joint_limit_margin_deg=10.0,
        direction_change_deg=0.0,
        joints_deg=np.zeros(7),
        T_base_cam=T_cam,
        T_base_flange=T_cam,
        offline_path_status="direct",
    )
    pool = CandidatePool(center, table_plane, np.eye(4), (candidate,))
    adapter = Mock()
    cfg = SessionConfig(initial_views=1, max_additional_views=1, max_total_views=2, repeat_executed_candidate=True)
    session = ActiveObservationSession(pool, cfg, genx_adapter=adapter)

    h, w = 60, 60
    intr = dict(fx=120.0, fy=120.0, cx=30.0, cy=30.0, width=w, height=h)
    depth = np.full((h, w), 0.45, dtype=np.float32)  # table at z=0
    target_mask = np.zeros((h, w), dtype=bool)
    target_mask[27:33, 27:33] = True
    depth[target_mask] = 0.42  # target at z=0.03
    non_target_mask = np.zeros((h, w), dtype=bool)
    non_target_mask[27:33, 40:46] = True
    depth[non_target_mask] = 0.37  # obstacle at z=0.08

    target_pts = np.array([
        [0.39, -0.01, 0.03], [0.41, -0.01, 0.03], [0.39, 0.01, 0.03],
        [0.41, 0.01, 0.03], [0.40, 0.00, 0.03],
    ])
    rec0 = session.record_observation(
        depth, intr, T_cam, target_pts, target_mask=target_mask, non_target_mask=non_target_mask
    )
    assert rec0.valid
    rec1 = session.record_observation(
        depth, intr, T_cam, target_pts, target_mask=target_mask, non_target_mask=non_target_mask, candidate_id=0
    )
    assert rec1.valid
    assert not session.can_observe_more

    # Locate obstacle voxels to erase.
    obs_mask = session.voxel_map.occupied_mask() & (session.voxel_map.semantic_label == SemanticLabel.NON_TARGET)
    assert np.any(obs_mask)
    obs_indices = np.argwhere(obs_mask)
    obs_pts = session.voxel_map.grid_to_world(obs_indices)

    prev_version = session.voxel_map.version
    erased_n = session.erase_cleared_obstacle(obs_pts, reason="box_removed", dilate_voxels=1)
    assert erased_n > 0
    assert session.voxel_map.version == prev_version + 1
    assert adapter.invalidate.call_count == 1
    assert "local_erase:box_removed" in session.reset_reasons
    assert session.target_region is not None
    assert not np.any(session.voxel_map.occupied_mask() & (session.voxel_map.semantic_label == SemanticLabel.NON_TARGET))
    # Budget reopened for verification frame.
    assert session.can_observe_more

    # Record verification frame where obstacle is gone -> erased voxels become FREE!
    depth_after = depth.copy()
    depth_after[non_target_mask] = 0.45
    rec2 = session.record_observation(
        depth_after, intr, T_cam, target_pts, target_mask=target_mask, candidate_id=0
    )
    assert rec2.valid
    ix, iy, iz = obs_indices.T
    assert np.any(session.voxel_map.free_mask()[ix, iy, iz])


def test_stop_policy_unified_adaptive_early_stops_at_frame_one():
    default_cfg = StopPolicyConfig()
    assert default_cfg.adaptive_stop_enabled is False

    unified = StopPolicyConfig.unified_adaptive(max_total_views=4)
    assert unified.adaptive_stop_enabled is True
    assert unified.max_total_views == 4

    ev = evaluate_stop_condition(
        valid_observation_count=1,
        selected_view=object(),
        best_gain=0.85,
        safe_grasp_ready=True,
        config=unified,
    )
    assert ev.decision == ObservationDecision.PROCEED_TO_GRASP
    assert ev.reason == "adaptive_safe_grasp"


def test_generate_graspgenx_candidates_serializes_four_state_sdf_npz(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from real_nero_grasp import graspgenx_integration as gi

    normal = np.array([0.08, -0.04, 1.0])
    normal /= np.linalg.norm(normal)
    table_plane = np.array([*normal, -0.02])
    vm = VoxelMap(np.array([0.40, 0.00, 0.02]), table_plane)
    _set_occupied(vm, [0.4625, 0.0225, 0.0895], SemanticLabel.NON_TARGET)
    target_pts = np.array([[0.40, 0.00, 0.05], [0.41, 0.00, 0.05]])
    exported = export_four_state_sdf(vm, target_pts)

    proposal_cloud = SimpleNamespace(
        points=np.random.default_rng(0).uniform([-0.03, -0.03, 0.35], [0.03, 0.03, 0.42], size=(120, 3))
    )
    args = SimpleNamespace(
        topdown_grasp=False,
        fixed_rpy=None,
        use_current_rpy=False,
        use_graspnet_depth_advance=False,
        graspgenx_table_only=False,
        graspgenx_table_first=False,
        graspgenx_contact_advance="fixed",
        graspgenx_num_grasps=8,
        graspgenx_topk_per_pass=4,
        graspgenx_timeout=30.0,
        graspgenx_table_margin=0.005,
        pregrasp_offset=0.08,
        graspgenx_seed=42,
        table_plane=table_plane.tolist(),
        table_z=0.02,
        gripper_open_width=0.10,
        tcp_offset=(0.165, 0.0, -0.025, 0.0, 0.0, 0.0),
        tool_approach_axis="x",
        tcp_gripper_width_axis="z",
        ik_urdf=str(tmp_path / "nero.urdf"),
        ik_base_link="base_link",
        ik_tip_link="link7",
        graspgenx_python="python3",
        genx_adapter_model="Ours",
        manual_grasp_select=False,
        select_grasp_candidate=False,
        manual_topk=4,
    )
    monkeypatch.setattr(gi, "graspgenx_worker_launch", lambda *_a, **_kw: (["true"], {}))
    monkeypatch.setattr(
        gi,
        "adapter_options",
        lambda _args: {"model": "Ours", "lambda_position": 0.5, "lambda_rotation": 0.5},
    )

    captured_requests = []

    def fake_runner(cmd, **_kw):
        req_path = tmp_path / "graspgenx" / "request.json"
        req = json.loads(req_path.read_text(encoding="utf-8"))
        captured_requests.append(req)
        out_path = Path(req["output_json"])
        out_path.write_text(
            json.dumps({"source": "GraspGenX diffusion, nero_2f_100", "candidates": []}),
            encoding="utf-8",
        )

    data = gi.generate_graspgenx_candidates(
        proposal_cloud,
        np.eye(4),
        args,
        tmp_path,
        runner=fake_runner,
        adapter_context=object(),
        proposal_only=True,
        four_state_sdf=exported,
    )
    assert data["source"] == "GraspGenX diffusion, nero_2f_100"
    assert len(captured_requests) == 1
    req = captured_requests[0]
    sdf_path = Path(req["adapter"]["four_state_sdf_path"])
    assert sdf_path.is_file() and sdf_path.name == "four_state_sdf.npz"
    with np.load(sdf_path, allow_pickle=False) as arc:
        np.testing.assert_allclose(arc["distances"], exported.distances)
        np.testing.assert_array_equal(arc["states"], exported.states)
        np.testing.assert_allclose(arc["origin"], exported.origin)
        np.testing.assert_allclose(arc["base_to_voxel"], exported.base_to_voxel)
        np.testing.assert_array_equal(arc["last_voxel"], exported.last_voxel)
        np.testing.assert_allclose(arc["basis"], exported.basis)
        assert float(arc["voxel_size_m"]) == pytest.approx(exported.voxel_size_m)
        np.testing.assert_allclose(arc["table_plane"], table_plane, atol=1e-6)


def test_load_four_state_sdf_npz_preserves_states_and_tilted_base_link_frame(tmp_path):
    torch = pytest.importorskip("torch")
    from tools.genx_adapter_inference import load_four_state_sdf_npz
    from genx_adapter.energy_guidance import LocalObstacleSDF, MultiViewEvidenceField

    normal = np.array([0.08, -0.04, 1.0])
    normal /= np.linalg.norm(normal)
    table_plane = np.array([*normal, -0.02])
    vm = VoxelMap(np.array([0.40, 0.00, 0.02]), table_plane)
    obs_pt = np.array([0.4625, 0.0225, 0.0895])
    for dx in (-0.005, 0.0, 0.005):
        for dy in (-0.005, 0.0, 0.005):
            for dz in (-0.005, 0.0, 0.005):
                _set_occupied(vm, obs_pt + [dx, dy, dz], SemanticLabel.NON_TARGET)
    free_pt = np.array([0.4625, 0.0225, 0.0395])
    for dx in (-0.005, 0.0, 0.005):
        for dy in (-0.005, 0.0, 0.005):
            for dz in (-0.005, 0.0, 0.005):
                _set_free(vm, free_pt + [dx, dy, dz])
    target_pts = np.array([[0.40, 0.00, 0.05], [0.41, 0.00, 0.05]])
    exported = export_four_state_sdf(vm, target_pts)

    npz_path = tmp_path / "four_state_sdf.npz"
    np.savez(
        npz_path,
        distances=exported.distances,
        states=exported.states,
        origin=exported.origin,
        base_to_voxel=exported.base_to_voxel,
        last_voxel=exported.last_voxel,
        basis=exported.basis,
        voxel_size_m=np.asarray(exported.voxel_size_m, dtype=np.float64),
        table_plane=table_plane,
    )

    field = load_four_state_sdf_npz(npz_path, device="cpu")
    assert isinstance(field, MultiViewEvidenceField)
    assert isinstance(field, LocalObstacleSDF)
    np.testing.assert_array_equal(field.states.cpu().numpy(), exported.states)

    pts_t = torch.tensor([[obs_pt.tolist(), free_pt.tolist(), [0.30, 0.15, 0.15]]], dtype=torch.float32)
    dists, known = field.query(pts_t)
    assert float(dists[0, 0]) < 0.0 and bool(known[0, 0]) is True
    assert float(dists[0, 1]) > 0.0 and bool(known[0, 1]) is True
    assert bool(known[0, 2]) is False  # UNKNOWN voxel

    ev = field.query_evidence_field(pts_t[0])
    assert torch.isfinite(ev["grad_sdf"]).all()
    assert float(ev["p_unknown"][2]) > 0.5


def test_workflow_plan_observed_target_forwards_and_cleans_four_state_sdf():
    from types import SimpleNamespace
    from real_nero_grasp.types import ActiveViewResult
    from real_nero_grasp.workflow import _plan_observed_target

    sentinel_sdf = object()
    result = ActiveViewResult(
        target_cloud=object(),
        scene_cloud=object(),
        T_base_camera=np.eye(4),
        probabilistic_nbv_four_state_sdf=sentinel_sdf,
    )
    args = SimpleNamespace()
    seen = []

    def fake_plan(_arm, passed_args, *_a, **_kw):
        seen.append(getattr(passed_args, "_probabilistic_nbv_four_state_sdf", None))
        return "planned"

    out = _plan_observed_target(fake_plan, object(), args, result, None, None, "out", {}, "target")
    assert out == "planned"
    assert seen == [sentinel_sdf]
    assert not hasattr(args, "_probabilistic_nbv_four_state_sdf")


def test_selector_infer_forwards_adapter_context_and_four_state_sdf_when_adapter_enabled(tmp_path, monkeypatch):
    import yaml
    from types import SimpleNamespace
    from real_nero_grasp import graspgenx_integration as gi
    from real_nero_grasp.probabilistic_nbv import selector as sel

    center = np.array([0.40, 0.00, 0.00])
    table_plane = np.array([0.0, 0.0, 1.0, 0.0])
    T_cam = np.diag([1.0, -1.0, -1.0, 1.0])
    T_cam[:3, 3] = [0.40, 0.00, 0.45]
    candidate = ObservationCandidate(
        candidate_id=0,
        source="fixed_grid",
        source_tilt_deg=20.0,
        source_azimuth_deg=0.0,
        tilt_deg=20.0,
        azimuth_deg=0.0,
        radius_m=0.45,
        roll_deg=0.0,
        prism_clearance_mm=20.0,
        joint_limit_margin_deg=10.0,
        direction_change_deg=0.0,
        joints_deg=np.zeros(7),
        T_base_cam=T_cam,
        T_base_flange=T_cam,
        offline_path_status="direct",
    )
    pool = CandidatePool(center, table_plane, np.eye(4), (candidate,))

    cfg_path = tmp_path / "nbv.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "sources": {"selection_json": "test.json"},
        "scoring": {"distance_model": "M3"},
        "raycast": {"model": "R1_soft"},
        "grasp_potential": {"enabled": True, "grasp_potential_weight": 1.0},
        "selection": {"eta": 0.90, "adaptive_stop_enabled": True},
    }), encoding="utf-8")

    h, w = 60, 60
    depth = np.full((h, w), 0.45, dtype=np.float32)
    mask = np.zeros((h, w), dtype=bool)
    mask[27:33, 27:33] = True
    depth[mask] = 0.42
    xyz_img = np.zeros((h, w, 3), dtype=np.float32)
    xyz_img[:, :, 2] = depth

    target_pts = np.array([
        [0.39, -0.01, 0.03], [0.41, -0.01, 0.03], [0.39, 0.01, 0.03],
        [0.41, 0.01, 0.03], [0.40, 0.00, 0.03],
    ])
    cloud = SimpleNamespace(points=target_pts)
    arm = SimpleNamespace(get_joint_angles=lambda: np.zeros(7))

    args = SimpleNamespace(
        active_view=True,
        active_view_strategy="probabilistic_nbv",
        probabilistic_nbv_config=str(cfg_path),
        execute=True,
        active_path_guard=True,
        motion_runtime_collision_guard=True,
        grasp_motion_path_guard=True,
        motion_mode="ik_joint",
        calib_json="dummy.json",
        handeye_convention="flange_to_cam",
        table_plane=table_plane.tolist(),
        _last_capture_out_dir=str(tmp_path),
        _last_capture_xyz_img=xyz_img,
        _last_target_mask=mask,
        _last_capture_intr={"fx": 120.0, "fy": 120.0, "cx": 30.0, "cy": 30.0},
        _last_capture_bgr=None,
        enable_clear_obstacle=False,
        active_target_reselect="none",
        preview_active_clouds=False,
        genx_adapter_model="Ours",
        graspgenx_table_margin=0.005,
        gripper_open_width=0.10,
        tcp_offset=(0.165, 0.0, -0.025, 0.0, 0.0, 0.0),
        tool_approach_axis="x",
        tcp_gripper_width_axis="z",
    )

    monkeypatch.setattr(sel, "load_candidate_pool", lambda *_a, **_kw: pool)
    monkeypatch.setattr(sel, "planning_health_check", lambda *_a, **_kw: None)
    monkeypatch.setattr(sel, "_archive_table_view", lambda *_a, **_kw: tmp_path)
    monkeypatch.setattr(sel.legacy, "crop_table_capture", lambda t, s, o, *_a, **_kw: (t, s, o))
    monkeypatch.setattr(sel.legacy, "update_unfused_view", lambda *_a, **_kw: None)
    monkeypatch.setattr(sel.legacy, "_active_target_shape_profile", lambda *_a, **_kw: {})
    monkeypatch.setattr(sel, "make_repository_view_checks", lambda *_a, **_kw: SimpleNamespace(
        ik_check_fn=None, terminal_collision_fn=lambda *_: True,
        trajectory_plan_fn=lambda *_: None, timing=None,
    ))
    monkeypatch.setattr(sel, "select_safe_next_view", lambda *_a, **_kw: SimpleNamespace(
        selected=None, reason="no_safe_executable_view", checks=(), motion_time_s=None,
        proxy_cost=None, timing={},
    ))
    monkeypatch.setattr(sel, "_probe_grasp", lambda *_a, **_kw: True)

    genx_calls = []
    sentinel_ctx = object()
    monkeypatch.setattr(gi, "adapter_options", lambda _a: {"model": "Ours"})
    monkeypatch.setattr(gi, "adapter_scene_context", lambda *_a, **_kw: sentinel_ctx)

    def fake_genx(c, pose, a, out_dir, **kwargs):
        genx_calls.append(kwargs)
        return {"source": "GraspGenX diffusion, nero_2f_100", "candidates": []}

    monkeypatch.setattr(gi, "generate_graspgenx_candidates", fake_genx)

    from real_nero_grasp.types import ActiveViewResult

    hooks = SimpleNamespace(
        single_view_active_result=lambda t, s, pose, reason="single_view", **_kw: ActiveViewResult(
            t, s, pose, reason=reason, motion_scene_cloud=s, motion_environment_cloud=s
        ),
        handeye_transform=lambda *_a, **_kw: np.eye(4),
        transform_cloud=lambda cl, _T: cl,
        points_from_cloud=lambda cl: np.asarray(cl.points, dtype=float),
        preview_fused_cloud=lambda *_a, **_kw: None,
    )

    res = sel.run_probabilistic_nbv_active_view(
        arm, args, cloud, cloud, T_cam, {"label": "obj"}, tmp_path, hooks=hooks,
    )

    assert len(genx_calls) == 1
    assert genx_calls[0]["proposal_only"] is True
    assert genx_calls[0]["adapter_context"] is sentinel_ctx
    assert genx_calls[0]["four_state_sdf"] is not None
    assert res.probabilistic_nbv_four_state_sdf is not None
    assert res.probabilistic_nbv_voxel_map is not None

