"""Stage 2 verification: L2 ActivePerceptionBridge (adaptive 0/1/2 NBV, blocked vs unknown, archive reuse)."""
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from sim_backend import SimSceneManager
from sim_framework._grasp_probe import GraspProbe
from sim_framework.active_bridge import ActivePerceptionBridge, _grasp_entropy_voxels
from sim_framework.contracts import FrameworkConfig, ObservationArchive
from sim_framework.executor import UnifiedExecutor
from sim_framework.generators import HeuristicAntipodalGenerator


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
            entropy_bits = vtrace["expected_entropy_drop_bits"]
            time_s = vtrace["est_time_s"]
            assert entropy_bits >= 0
            assert time_s >= .8
            assert vtrace["voi_bits_per_s"] == pytest.approx(entropy_bits / time_s)
            assert vtrace["utility"] == vtrace["voi_bits_per_s"]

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
            assert ignored.isdisjoint(row["blocker_samples"])
            assert ignored.isdisjoint(row["opening_blocking_instance_ids"])
            assert ignored.isdisjoint(row["closing_blocking_instance_ids"])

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
                                    blockers=Counter({12: 10}), sample_count=20)
    clear_of_table = SimpleNamespace(table_clearance_m=config.table_margin,
                                     blockers=Counter({7: 4}), sample_count=10)

    assert probe.blocking_ratio([through_table, clear_of_table]) == {"7": pytest.approx(.4)}
    assert probe.blocking_ratio([through_table]) == {"12": pytest.approx(.5)}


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
        assert fb.status == "GRASPABLE"
        assert cand is not None
        res = executor.execute_pick("target", cand, mode="target")
        assert res.Y_phys is True
    finally:
        env.close()
