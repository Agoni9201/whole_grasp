"""Stage 2 verification: L2 ActivePerceptionBridge (adaptive 0/1/2 NBV, blocked vs unknown, archive reuse)."""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sim_backend import SimSceneManager, UnreachablePose
from sim_framework._grasp_probe import GraspProbe
from sim_framework.active_bridge import ActivePerceptionBridge, _accepts_evidence_views, _grasp_entropy_voxels
from sim_framework.contracts import FrameworkConfig, ObservationArchive, ObservationFrame
from sim_framework.executor import UnifiedExecutor
from sim_framework.generators import GraspGenXAdapterGenerator, HeuristicAntipodalGenerator
from sim_pipeline import genx_bridge, gpu_worker
from sim_pipeline.common import ASSET_TCP


def test_s1_light_zero_side_view_early_stop():
    env = SimSceneManager().build("S1_Light", scene_seed=0, table="tilted")
    env.advance(1.2)
    try:
        cfg = FrameworkConfig(nbv_mode="adaptive", generator="heuristic")
        archive = ObservationArchive.for_scene(env)
        executor = UnifiedExecutor(env, archive=archive, config=cfg)
        bridge = ActivePerceptionBridge(env, archive, config=cfg)
        gen = HeuristicAntipodalGenerator()

        target_id = env.model.body("target").id
        fb, cand = bridge.acquire_and_select(target_id, generator=gen)
        assert fb.status == "GRASPABLE"
        assert fb.perception_sufficient is True
        assert fb.used_side_views == 0
        assert cand is not None
        assert [frame.view_label for frame in archive.frames] == ["initial"]
        assert bridge.last_trace["views"] == []
        assert set(fb.time_breakdown_s) >= {"perception", "probe", "generation"}

        res = executor.execute_pick("target", cand, mode="target")
        assert res.Y_phys is True
        print(f"S1 adaptive: used_side_views={fb.used_side_views}, Y_phys={res.Y_phys}, probe_s={fb.time_breakdown_s['probe']:.3f}")
    finally:
        env.close()


@pytest.mark.parametrize("nbv_mode", ["adaptive", "geometry_nbv"])
def test_s2_moderate_blind_side_view_and_direct_grasp(nbv_mode):
    env = SimSceneManager().build("S2_Moderate_Blind", scene_seed=0, table="tilted")
    env.advance(1.2)
    try:
        cfg = FrameworkConfig(nbv_mode=nbv_mode, generator="heuristic", max_side_views_target=2)
        archive = ObservationArchive.for_scene(env)
        executor = UnifiedExecutor(env, archive=archive, config=cfg)
        bridge = ActivePerceptionBridge(env, archive, config=cfg)
        gen = HeuristicAntipodalGenerator()

        target_id = env.model.body("target").id
        fb, cand = bridge.acquire_and_select(target_id, generator=gen)
        assert fb.status == "GRASPABLE"
        assert fb.perception_sufficient is True
        assert 1 <= fb.used_side_views <= 2
        assert cand is not None
        assert bridge.last_trace["nbv_mode"] == nbv_mode
        assert len(bridge.last_trace["views"]) == fb.used_side_views
        for vtrace in bridge.last_trace["views"]:
            assert "lazy_ik_checked" in vtrace and vtrace["lazy_ik_checked"] < vtrace.get("total_candidates", 64)
            assert {"novel_source_ratio", "azimuth_deg", "tilt_deg", "position", "view_label", "lazy_ik_calls"} <= vtrace.keys()
            assert vtrace["expected_entropy_drop_bits"] >= 0
            assert "est_time_s" not in vtrace
            assert vtrace["motion_duration_s"] > 0
            assert vtrace["voi_bits_per_s"] == pytest.approx(
                vtrace["expected_entropy_drop_bits"] / (vtrace["motion_duration_s"] + .5))

        res = executor.execute_pick("target", cand, mode="target")
        assert res.Y_phys is True
        print(f"S2 {nbv_mode}: used_side_views={fb.used_side_views}, trace_views={len(bridge.last_trace['views'])}, Y_phys={res.Y_phys}")
    finally:
        env.close()


def test_s3_heavy_blocked_zero_side_view_and_zero_move_archive_reuse():
    env = SimSceneManager().build("S3_Heavy_Blocked", scene_seed=0, table="tilted")
    env.advance(1.2)
    try:
        cfg = FrameworkConfig(nbv_mode="adaptive", generator="heuristic", max_side_views_target=2, max_side_views_obstacle=1)
        archive = ObservationArchive.for_scene(env)
        executor = UnifiedExecutor(env, archive=archive, config=cfg)
        bridge = ActivePerceptionBridge(env, archive, config=cfg)
        gen = HeuristicAntipodalGenerator()

        # 1) Query target: must detect OBSTACLE_BLOCKED with 0 side views (no blind flying!)
        target_id = env.model.body("target").id
        fb_t, cand_t = bridge.acquire_and_select(target_id, generator=gen)
        assert fb_t.status == "UNGRASPABLE"
        assert fb_t.perception_sufficient is True
        assert fb_t.used_side_views == 0
        assert fb_t.failure_reason == "OBSTACLE_BLOCKED"
        assert cand_t is None
        assert len(fb_t.blocking_instance_ids) >= 1
        blocker_id = fb_t.blocking_instance_ids[0]
        blocker_name = env.model.body(blocker_id).name
        assert blocker_name != "target"
        assert fb_t.blocking_ratio[str(blocker_id)] > 0.0

        ignored = set(fb_t.blocking_instance_ids)
        fb_ignored, cand_ignored = bridge.acquire_and_select(target_id, max_side_views=0, ignore_blocker_ids=ignored)
        assert cand_ignored is None
        assert fb_ignored.blocking_instance_ids == []
        assert fb_ignored.blocking_ratio == {}
        assert fb_ignored.failure_reason != "OBSTACLE_BLOCKED"
        for row in bridge.last_trace["probe_rounds"][0]["candidates"]:
            assert ignored.isdisjoint(row["blocker_penetration_m"])

        # 2) Switch to blocking obstacle: zero-move reuse of existing archive, 0 side views -> GRASPABLE!
        frames_before = len(archive.frames)
        fb_o, cand_o = bridge.acquire_and_select(blocker_id, generator=gen, max_side_views=1)
        assert len(archive.frames) == frames_before  # zero extra capture!
        assert fb_o.status == "GRASPABLE"
        assert fb_o.used_side_views == 0
        assert cand_o is not None

        clear_res = None
        for c in bridge.last_admitted_candidates:
            clear_res = executor.execute_pick(blocker_name, c, mode="clear_obstacle", clear_slot_index=0)
            if clear_res.preflight_passed:
                break
        assert clear_res is not None and clear_res.success is True
        print(
            f"S3 blocked: target used_side_views={fb_t.used_side_views}, reason={fb_t.failure_reason}, "
            f"blocker={blocker_name}({blocker_id}), ratio={fb_t.blocking_ratio}, "
            f"zero-move obstacle used_side_views={fb_o.used_side_views}, cleared={clear_res.success}"
        )
    finally:
        env.close()


def test_blocking_ratio_excludes_through_table_candidates_unless_all_fail():
    config = FrameworkConfig()
    empty = np.empty((0, 3))
    probe = GraspProbe((empty, empty, []), np.array([0., 0., 1., 0.]), config)
    through_table = SimpleNamespace(table_clearance_m=config.table_margin - .001,
                                    blockers=Counter({12: .010}))
    clear_of_table = SimpleNamespace(table_clearance_m=config.table_margin,
                                     blockers=Counter({7: .004}))

    assert probe.blocking_ratio([through_table, clear_of_table]) == {"7": 1.}
    assert probe.blocking_ratio([through_table]) == {"12": 1.}


def test_grasp_entropy_voxels_accumulate_the_top_eight_proposal_weights():
    rows = []
    for score in range(1, 10):
        points = np.array([[.001, 0., 0.], [.002, 0., 0.], [.016 * score, 0., 0.]])
        rows.append(SimpleNamespace(candidate=SimpleNamespace(score=score), outcome="unknown",
                                    verify_points=points, verify_normals=np.tile([0., 0., 1.], (3, 1))))

    points, _, weights = _grasp_entropy_voxels(rows)
    expected_scores = np.arange(2, 10)
    np.testing.assert_allclose(points[:, 0], np.r_[.001, .016 * expected_scores])
    np.testing.assert_allclose(weights, np.r_[1., expected_scores / expected_scores.sum()])


def test_ablation_adaptive_vs_fixed_3view_on_s1():
    env = SimSceneManager().build("S1_Light", scene_seed=0, table="tilted")
    env.advance(1.2)
    try:
        gen = HeuristicAntipodalGenerator()
        cfg = FrameworkConfig(nbv_mode="adaptive", generator="heuristic")
        archive_a = ObservationArchive.for_scene(env)
        exec_a = UnifiedExecutor(env, archive=archive_a, config=cfg)
        bridge_a = ActivePerceptionBridge(env, archive_a, config=cfg)
        target_id = env.model.body("target").id
        fb_a, cand_a = bridge_a.acquire_and_select(target_id, generator=gen, nbv_mode="adaptive")

        archive_f = ObservationArchive.for_scene(env)
        bridge_f = ActivePerceptionBridge(env, archive_f, config=cfg)
        fb_f, cand_f = bridge_f.acquire_and_select(target_id, generator=gen, nbv_mode="fixed_3view", max_side_views=2)

        assert fb_a.status == "GRASPABLE" and fb_a.used_side_views == 0
        assert fb_f.status == "GRASPABLE" and fb_f.used_side_views == 2
        assert cand_a is not None and cand_f is not None
        print(f"Ablation S1: adaptive views={fb_a.used_side_views} vs fixed_3view views={fb_f.used_side_views}")
    finally:
        env.close()


def test_center_view_first_matches_real_robot_workflow():
    env = SimSceneManager().build("S2_Moderate_Blind", scene_seed=0, table="tilted")
    env.advance(1.2)
    try:
        cfg = FrameworkConfig(nbv_mode="adaptive", generator="heuristic", max_side_views_target=2, center_view_first=True)
        archive = ObservationArchive.for_scene(env)
        executor = UnifiedExecutor(env, archive=archive, config=cfg)
        bridge = ActivePerceptionBridge(env, archive, config=cfg)
        gen = HeuristicAntipodalGenerator()

        target_id = env.model.body("target").id
        fb, cand = bridge.acquire_and_select(target_id, generator=gen)
        labels = [frame.view_label for frame in archive.frames]
        assert labels[0] == "initial"
        assert f"center_{target_id}" in labels
        assert labels.index(f"center_{target_id}") == 1
        assert bridge.last_trace["center_view"]["trigger"] == "explicit"
        assert fb.used_side_views == len(labels) - 1
        assert fb.status == "GRASPABLE"
        assert cand is not None
        res = executor.execute_pick("target", cand, mode="target")
        assert res.Y_phys is True
    finally:
        env.close()


@pytest.mark.parametrize("mode, expected_views", [("adaptive", 1), ("single_view", 0)])
def test_missing_depth_uses_center_only_with_view_budget(monkeypatch, mode, expected_views):
    camera = np.diag([1., -1., -1., 1.])
    camera[:3, 3] = [.1, .02, .35]
    pixels = np.ones((4, 4), dtype=int)
    intrinsics = np.array([[100., 0., 1.5], [0., 100., 1.5], [0., 0., 1.]])
    frame = ObservationFrame(np.zeros((4, 4, 3), np.uint8), np.zeros((4, 4)),
                             intrinsics, camera, pixels, "initial", 0)
    bridge = ActivePerceptionBridge.__new__(ActivePerceptionBridge)
    bridge.env = SimpleNamespace(table_plane_base=np.array([0., 0., 1., 0.]))
    bridge.archive = ObservationArchive([frame])
    bridge.config, bridge.target_instance_id = FrameworkConfig(), 1
    bridge.debug_log = None
    center_goals, moves = [], []
    joints = np.zeros(7)
    bridge.arm = SimpleNamespace(move_joints=lambda goal, **kwargs: moves.append(goal))

    def center_view(center):
        center_goals.append(center)
        return joints, joints, {}

    def capture(label):
        bridge.archive.add_frame(replace(frame, depth_m=np.full((4, 4), .3), view_label=label))

    monkeypatch.setattr(bridge, "_select_center_view", center_view)
    monkeypatch.setattr(bridge, "_capture", capture)
    candidate = SimpleNamespace(candidate_id="recovered")
    monkeypatch.setattr(bridge, "_generate", lambda _, observation, times:
                        [candidate] if len(observation.target_points_base) else [])
    monkeypatch.setattr(bridge, "_probe", lambda memory, *args, **kwargs: SimpleNamespace(
        all_blocked=False, candidate=memory[0] if memory else None, blocking_ratio={}))
    feedback, selected = bridge.acquire_and_select(1, max_side_views=1, nbv_mode=mode, generator="heuristic")
    assert feedback.used_side_views == len(center_goals) == len(moves) == expected_views
    if expected_views:
        np.testing.assert_allclose(center_goals[0], [.1, .02, 0.])
        assert bridge.last_trace["center_view"]["trigger"] == "no_target_depth"
        assert feedback.status == "GRASPABLE" and selected is candidate
    else:
        assert feedback.failure_reason == "NO_TARGET_DEPTH"


def test_l2_admits_only_candidates_with_full_pick_trajectory(monkeypatch, request):
    env = SimSceneManager().build("S1_Light", scene_seed=0)
    request.addfinalizer(env.close)
    env.advance(1.2)
    executor = UnifiedExecutor(env)
    bridge = ActivePerceptionBridge(env, executor=executor)
    target = env.model.body("target").id
    _, good = bridge.acquire_and_select(target, nbv_mode="single_view")
    tcp = np.asarray(good.pose_base_tcp).copy()
    tcp[0, 3] += .001
    bad = replace(good, candidate_id="lift_unreachable", pose_base_tcp=tcp,
                  pose_base_asset=tcp @ np.linalg.inv(ASSET_TCP))
    assert bridge._endpoint_ik(tcp, bridge.arm.get_joint_angles()) is not None

    line = executor._line

    def reject_lift(start, end, q):
        if np.isclose(start[0, 3], tcp[0, 3]) and np.isclose(end[2, 3] - start[2, 3], .08):
            raise UnreachablePose("test lift waypoint")
        return line(start, end, q)

    def supported(_, candidate):
        return SimpleNamespace(candidate=candidate, outcome="supported", report=lambda: {})

    monkeypatch.setattr(executor, "_line", reject_lift)
    monkeypatch.setattr(GraspProbe, "evaluate", supported)
    monkeypatch.setattr(GraspProbe, "blocking_ratio", lambda *_: {})
    monkeypatch.setattr(bridge, "_generate", lambda *_: [bad, good])
    rejected = executor.execute_pick("target", bad, preflight_only=True)
    assert rejected.failure_reason == "test lift waypoint"
    feedback, selected = bridge.acquire_and_select(target, nbv_mode="single_view")
    assert feedback.status == "GRASPABLE" and selected is good
    assert bridge.last_admitted_candidates == [good]
    probe = bridge.last_trace["probe_rounds"][0]
    assert probe["endpoint_ik_checked"] == probe["trajectory_preflight_checked"] == 2
    assert probe["trajectory_failures"] == [{"candidate_id": bad.candidate_id, "reason": rejected.failure_reason}]


def test_evidence_flag_overrides_kwargs_without_breaking_external_generators():
    external = SimpleNamespace(generate=lambda **kwargs: None)
    assert _accepts_evidence_views(external)
    external.supports_evidence_views = False
    assert not _accepts_evidence_views(external)
    assert _accepts_evidence_views(GraspGenXAdapterGenerator())
    assert not _accepts_evidence_views(HeuristicAntipodalGenerator())


def test_nbv_evidence_contains_only_views_from_current_archive(monkeypatch):
    def exposure(offset):
        camera = np.eye(4)
        camera[0, 3] = offset
        depth = np.full((4, 4), .25)
        depth[-1, 0] = np.nan
        depth[-1, 1] = 3.
        ids = np.full(depth.shape, 2)
        ids[:3] = 1
        return SimpleNamespace(rgb=np.zeros((*depth.shape, 3), np.uint8), depth_m=depth, K=np.eye(3),
                               seg_body_ids=ids, T_base_camera=camera, hardware_ms=0)

    initial, side, changed = map(exposure, (0., .13, -.19))
    frames = iter((initial, side, changed))
    joints = np.zeros(7)
    bridge = ActivePerceptionBridge.__new__(ActivePerceptionBridge)
    bridge.env = SimpleNamespace(table_plane_base=np.array([0., 0., 1., 0.]))
    bridge.archive = ObservationArchive()
    bridge.config, bridge.target_instance_id = FrameworkConfig(), 1
    bridge.camera = SimpleNamespace(read=lambda: next(frames))
    bridge.arm = SimpleNamespace(get_joint_angles=lambda: joints, move_joints=lambda *args, **kwargs: None)
    bridge.debug_log = None
    monkeypatch.setattr(bridge, "_select_view", lambda *args: (joints, joints, {}))
    monkeypatch.setattr(bridge, "_source_novelty", lambda *args: 0.)
    monkeypatch.setattr(bridge, "_probe", lambda *args, **kwargs: SimpleNamespace(
        all_blocked=False, all_falsified=False, candidate=None, blocking_ratio={}))
    calls = []

    def generate(obj, env, plane, camera, joints, *, source_view_count, evidence_views):
        assert source_view_count == len(evidence_views)
        calls.append(evidence_views)
        return []

    backend = SimpleNamespace(generate=generate)
    feedback, _ = bridge.acquire_and_select(1, generator=backend, max_side_views=1)
    assert feedback.used_side_views == 1
    assert bridge.last_trace["views"][0]["regenerated"]
    assert [len(views) for views in calls] == [1, 2]
    bridge.archive.clear()
    bridge.acquire_and_select(1, generator=backend, nbv_mode="single_view")
    assert [len(views) for views in calls] == [1, 2, 1]
    for views, exposures in zip(calls, [(initial,), (initial, side), (changed,)]):
        for (env, target, camera), frame in zip(views, exposures):
            np.testing.assert_array_equal(camera, frame.T_base_camera)
            np.testing.assert_allclose(env, np.array([[.5, .75, .25], [.75, .75, .25]]) + camera[:3, 3])
            rows, cols = np.indices((3, 4))
            expected = np.column_stack((cols.ravel() / 4, rows.ravel() / 4, np.full(12, .25)))
            np.testing.assert_allclose(target, expected + camera[:3, 3])

    def legacy_generate(obj, env, plane, camera, joints, *, source_view_count):
        assert source_view_count == 1
        return []

    bridge.acquire_and_select(1, generator=SimpleNamespace(generate=legacy_generate), nbv_mode="single_view")


@pytest.mark.parametrize("local_dim", [0, 1], ids=["teacher", "teacher-and-b1"])
def test_genx_worker_shares_fused_field_and_preserves_single_view(monkeypatch, tmp_path, local_dim):
    monkeypatch.syspath_prepend(str(genx_bridge.PROJECT))
    import torch
    from genx_adapter import energy_guidance, frozen_genx, infer, local_geometry, model
    from genx_adapter.data import FEATURES
    from genx_adapter.scripts import audit_compact

    cpu = torch.device("cpu")
    monkeypatch.setattr(torch, "device", lambda _: cpu)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "mock")
    monkeypatch.setattr(torch.cuda, "Event", lambda **kwargs: SimpleNamespace(
        record=lambda: None, elapsed_time=lambda _: 0.))
    identity = dict(checkpoint_names={}, source_sha256={}, effective_schedulers={})
    metadata = tmp_path / "outputs/deployment_transfer_20261125/metadata"
    metadata.mkdir(parents=True)
    (metadata / "genx_identity.json").write_text(json.dumps(identity))
    checkpoint = tmp_path / "adapter.pt"
    checkpoint.touch()
    monkeypatch.setattr(genx_bridge, "ADAPTER", tmp_path)
    monkeypatch.setattr(genx_bridge, "model_root", lambda: tmp_path)
    monkeypatch.setattr(audit_compact, "load_chain", lambda *args: [[None, None, None, -1., 1.]] * 7)

    class Head(torch.nn.Module):
        def forward(self, observation, time, noise):
            return noise

    head = Head()
    genx = SimpleNamespace(identity=identity, generator=SimpleNamespace(diffusion_head=head))
    monkeypatch.setattr(frozen_genx, "FrozenGenX", lambda *args: genx)
    adapter = torch.nn.Identity()
    adapter.config = SimpleNamespace(scene_dim=sum(width for _, width in FEATURES["scene_fields"]),
                                     local_geo_dim=local_dim)
    monkeypatch.setattr(model, "load_adapter", lambda *args, **kwargs: (adapter, {"features": FEATURES}))

    def field(name):
        def penetration(sweep, margin):
            calls.append(("teacher", name))
            margins.append(margin)
            return torch.zeros(1)

        return SimpleNamespace(states=torch.tensor([0, 0, 1, 2, 3]), penetration=penetration)

    fused_field, legacy_field = field("fused"), field("legacy")
    calls, requests, energies, margins = [], [], [], []
    camera, side = np.eye(4), np.eye(4)
    side[0, 3] = .2
    target = np.tile([0., 0., .2], (8, 1)).astype(np.float32)
    env = np.array([[0., .1, .1]], dtype=np.float32)
    plane = np.array([0., 0., 1., 0.])
    views = [(env, target, camera), (env + .1, target[:0], side)]

    def build_fused(*, views, table_plane, device):
        calls.append("fuse")
        np.testing.assert_array_equal(table_plane, plane)
        assert device == cpu
        for actual, expected in zip(views, expected_order, strict=True):
            for part, reference in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(part, reference)
        return fused_field

    def build_legacy(*args):
        calls.append("legacy-build")
        return legacy_field

    def local_from_scene(*args, **kwargs):
        calls.append(("b1", kwargs))
        return SimpleNamespace(field=kwargs.get("field", legacy_field))

    class PoseEnergy:
        world, verts, tcp_local = torch.eye(4), torch.zeros((1, 3)), torch.zeros(3)

        def __init__(self, margin):
            self.margin = margin

        def __call__(self, pose, obstacle_penetration):
            return obstacle_penetration(pose.new_zeros((len(pose), 1, 3)), self.margin)

    def pose_energy(*args, settings, obstacle_field):
        energies.append((settings, obstacle_field))
        return PoseEnergy(settings.obs_margin_m)

    def descend(pose, energy, *args):
        energy(pose, None)
        return pose, pose, pose

    timesteps = [5]
    residual_calls = []

    def sample(*args, local_geometry):
        assert (local_geometry is not None) == bool(local_dim)
        if local_geometry is not None:
            assert local_geometry.field is (fused_field if "fuse" in calls else legacy_field)
        initial = torch.zeros((1, 6))
        for s in timesteps:
            result = head(torch.zeros((1, 512)), s, initial)
            if s < requests[-1][0]["residual_s_min"]:
                assert torch.equal(result, initial)
        passes = requests[-1][0]["passes"]
        return np.repeat(np.eye(4)[None], passes, axis=0), np.ones(passes), initial, [], None, None

    monkeypatch.setattr(energy_guidance, "build_four_state_sdf", build_fused)
    monkeypatch.setattr(energy_guidance, "build_obstacle_sdf", build_legacy)
    monkeypatch.setattr(energy_guidance.OnlineGraspEnergy, "from_scene", pose_energy)
    monkeypatch.setattr(local_geometry.LocalGeometry, "from_scene", local_from_scene)
    monkeypatch.setattr(energy_guidance, "clean_estimate", lambda genx, noise, eps, time: (noise, torch.tensor(.5)))
    monkeypatch.setattr(energy_guidance, "guidance_descent", descend)

    def adapter_residual(genx, adapter, noise, base, timestep, *args, strength):
        assert strength == requests[-1][0]["strength"]
        residual_calls.append(timestep)
        return torch.ones_like(noise)

    monkeypatch.setattr(infer, "adapter_residual", adapter_residual)
    monkeypatch.setattr(infer, "sample", sample)
    model_cache = {}

    def run_worker(command, **kwargs):
        folder = Path(command[-1])
        request = json.loads((folder / "request.json").read_text())
        requests.append((request, (folder / "points.npz").read_bytes()))
        packed_views = request.get("evidence_view_cameras", [])
        with np.load(folder / "points.npz") as points:
            assert set(points.files) == {"obj", "env"} | {
                f"view_{index}_{kind}" for index in range(len(packed_views)) for kind in ("env", "obj")}
        gpu_worker.run(folder, model_cache)
        if packed_views:
            assert (folder / "report.json").read_text() == (folder / "model.json").read_text()
            stats = json.loads((folder / "report.json").read_text())["evidence_field_stats"]
            assert stats.pop("build_ms") >= 0
            assert stats == dict(view_count=len(packed_views), unknown_fraction=.4, free_fraction=.2,
                                 observed_occ_fraction=.2, inferred_occ_fraction=.2)
        return SimpleNamespace(returncode=0)

    backend = GraspGenXAdapterGenerator(checkpoint=checkpoint, guidance_scale=3., strength=.75,
                                        count=1, worker_runner=run_worker)
    for packed, expected_order in ((views, views), (views[::-1], views)):
        backend.generate(target, env, plane, camera, np.zeros(7), evidence_views=packed)
        np.testing.assert_array_equal(requests[-1][0]["evidence_view_cameras"], [view[2] for view in packed])
        b1_calls = [("b1", {"field": fused_field})] if local_dim else []
        assert calls == ["fuse", *b1_calls, ("teacher", "fused")]
        assert energies[-1] == (energy_guidance.ONLINE_GUIDANCE, fused_field)
        assert margins[-1] == .008
        calls.clear()

    j15 = dict(obs_margin_m=.008, w_table=12., table_margin_m=.015, support_mode="jaws")

    def single(evidence_views, **energy_options):
        rows, report = genx_bridge.generate(target, env, np.zeros(7), plane, camera, generator="E2",
                                             checkpoint=checkpoint, guidance_scale=3., count=1,
                                             evidence_views=evidence_views, worker_runner=run_worker, **energy_options)
        assert "evidence_field_stats" not in report
        assert report["guidance_energy"] == dict(j15, **energy_options)
        assert calls == ([("b1", {})] if local_dim else ["legacy-build"]) + [("teacher", "legacy")]
        calls.clear()
        return rows, report["sdf_stats"], report["initial_noise_sha256"], report["model_centered_points_sha256"]

    assert single(None) == single([views[1]])
    assert requests[-1] == requests[-2]
    single(None, table_margin_m=None)
    assert requests[-1][0]["guidance_energy"] == {"table_margin_m": None}

    expected_order = views[:1]
    _, report = genx_bridge.generate(target, env, np.zeros(7), plane, camera, generator="E2",
                                     checkpoint=checkpoint, guidance_scale=3., count=1,
                                     evidence_views=expected_order, use_single_view_evidence=True,
                                     worker_runner=run_worker)
    assert report["evidence_field_stats"]["view_count"] == 1
    assert calls == ["fuse", *b1_calls, ("teacher", "fused")]
    calls.clear()

    energy_options = dict(obs_margin_m=.003, w_table=2., table_margin_m=0., support_mode="belly")
    _, report = genx_bridge.generate(target, env, np.zeros(7), plane, camera, generator="E2",
                                     checkpoint=checkpoint, guidance_scale=3., count=1, evidence_views=views[:1],
                                     use_single_view_evidence=True, worker_runner=run_worker, **energy_options)
    assert requests[-1][0]["guidance_energy"] == report["guidance_energy"] == energy_options
    settings, field_used = energies[-1]
    assert {key: vars(settings)[key] for key in energy_options} == energy_options
    assert field_used is fused_field and margins[-1] == .003
    assert calls == ["fuse", *b1_calls, ("teacher", "fused")]
    calls.clear()

    _, report = genx_bridge.generate(target, env, np.zeros(7), plane, camera, generator="E2",
                                     checkpoint=checkpoint, guidance_scale=3., count=1,
                                     obstacle_mode="unsigned_points", worker_runner=run_worker, **energy_options)
    assert energies[-1] == (settings, legacy_field)
    assert report["obstacle_mode"] == "unsigned_points"
    assert calls == ([("b1", {})] if local_dim else ["legacy-build"])

    if not local_dim:
        timesteps[:] = list(range(19, -1, -1)) * 2
        for cutoff in (5, 0):
            residual_calls.clear()
            _, report = genx_bridge.generate(target, env, np.zeros(7), plane, camera, generator="E2",
                checkpoint=checkpoint, guidance_scale=3., residual_s_min=cutoff, count=1, passes=2,
                worker_runner=run_worker)
            assert residual_calls == report["residual_timesteps"] == list(range(19, cutoff - 1, -1)) * 2
            assert len(report["guidance_gradient_norms"]) == 24
